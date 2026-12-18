"""Warm committed-boundary switching: same-prefix controls and separate split diagnostics."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

XP, DS = 'xpress_r4', 'dspark_b7'


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ('root', 'assets', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--expected-gpu', required=True)
    p.add_argument('--threshold', type=float, choices=(0., .8), required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    status = dict(passed=False, phase='loading', records=0, cap=256, repeats=3,
                  depths=[2, 8], threshold=a.threshold, measured_blocks=3,
                  scope=__doc__, memory_scope='Both packages resident; split diagnostic only')
    def save():
        (a.output/'status.json').write_text(json.dumps(status, indent=2)+'\n')
    save()
    try:
        import torch
        from sllm_psd.scheduler_package import load_package
        from sllm_psd.native_request_backend import NativeRequestBackend
        from sllm_psd.merged_serving_plan import SOURCES
        torch.set_num_threads(1)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        xp = load_package(a.root, XP, a.assets, expected_gpu=a.expected_gpu)
        ds = load_package(a.root, DS, a.assets, expected_gpu=a.expected_gpu,
                          shared_target=xp.target, shared_tokenizer=xp.tokenizer,
                          dspark_confidence_threshold=a.threshold)
        packages = {XP: xp, DS: ds}
        status.update(device=torch.cuda.get_device_name(), sources=list(SOURCES), upstreams=xp.sources)
        cohort = json.loads((a.root/'experiments/gcp-scheduler-cohort-20261119.json').read_bytes())['main']
        inputs = []
        for source in SOURCES:
            r = next(r for r in cohort if r['id'] == source)
            assert hashlib.sha256(r['prompt'].encode()).hexdigest() == r['prompt_sha256']
            text = xp.tokenizer.apply_chat_template([dict(role='user', content=r['prompt'])],
                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs.append(xp.tokenizer.encode(text, return_tensors='pt').to('cuda'))
        def prepared(index, src, depth):
            backend = NativeRequestBackend(torch, packages, inputs[index], cap=256)
            session = backend.session
            for _ in range(depth):
                if session.done:
                    return None
                session.step(src)
            return None if session.done else session
        def timed(call):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            value = call()
            torch.cuda.synchronize()
            return value, time.perf_counter()-begin
        references, prefixes = {}, {}
        with torch.inference_mode(), (a.output/'calls.jsonl').open('x') as journal:
            def record(row):
                journal.write(json.dumps(row)+'\n')
                journal.flush()
                status['records'] += 1
                save()
            for package in packages.values():
                result = package.generate(inputs[0], 64)
                del result
            for index, source in enumerate(SOURCES):
                for src in (XP, DS):
                    for depth in status['depths']:
                        other = DS if src == XP else XP
                        for repeat in range(-1, 4):
                            kind = 'warm' if repeat < 0 else 'split' if repeat == 3 else 'clean'
                            for dst in ((src, other) if repeat % 2 == 0 else (other, src)):
                                status.update(phase=kind, cell=dict(source=source, src=src, dst=dst, depth=depth, repeat=repeat))
                                save()
                                gc.collect()
                                session = prepared(index, src, depth)
                                key = (source, src, depth)
                                if session is None:
                                    record(dict(kind='terminal_skip', requested_kind=kind, repeat=repeat,
                                                source_id=source, src=src, dst=dst, depth=depth))
                                    continue
                                prefix = session.known_ids()
                                if key in prefixes:
                                    assert prefix == prefixes[key], 'Prepared boundary changed'
                                prefixes[key] = prefix
                                before = session.start
                                target_cache = session.state['past_key_values_target']
                                metadata = {}
                                if kind == 'split':
                                    calls = []
                                    hook = xp.target.register_forward_pre_hook(lambda *args: calls.append(1))
                                    try:
                                        _, switch_seconds = timed(lambda: session.switch(dst))
                                        assert session.state['past_key_values_target'] is target_cache
                                        assert session.known_ids() == prefix and session.start == before
                                        assert not calls, 'Switch recomputed target'
                                    finally:
                                        hook.remove()
                                    metadata.update(switch_only_seconds=switch_seconds, target_calls_in_switch=len(calls), target_cache_reused=True)
                                    torch.cuda.reset_peak_memory_stats()
                                blocks = []
                                for block in range(3):
                                    if session.done:
                                        break
                                    src_before = session.mode
                                    progress, seconds = timed(lambda: session.step(dst))
                                    blocks.append(dict(index=block, src=src_before, dst=dst, seconds=seconds,
                                                       progress=progress, context_after=session.start, terminal=session.done))
                                assert blocks
                                actual = session.known_ids()
                                output_key = (*key, dst)
                                if output_key in references:
                                    assert actual == references[output_key], 'Switch diagnostic changed output'
                                references[output_key] = actual
                                if kind == 'split':
                                    metadata['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                                record(dict(kind=kind, source_id=source, src=src, dst=dst, depth=depth,
                                            repeat=repeat, prefix_ids=prefix, output_ids=actual, matched=True,
                                            total_block_seconds=sum(b['seconds'] for b in blocks),
                                            useful_tokens=sum(b['progress'] for b in blocks), blocks=blocks, **metadata))
                                del session
            status.update(passed=True, phase='completed')
    except BaseException as exc:
        status.update(phase='failed', error=repr(exc))
        raise
    finally:
        if (a.output/'calls.jsonl').exists():
            status['journal_sha256'] = hashlib.sha256((a.output/'calls.jsonl').read_bytes()).hexdigest()
        save()


if __name__ == '__main__':
    main()
