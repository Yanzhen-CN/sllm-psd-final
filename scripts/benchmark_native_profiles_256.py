"""Expanded native package profiling:128Math+128Code, separate clean/resource passes."""
import argparse
from contextlib import contextmanager, nullcontext
import gc
import hashlib
import inspect
import json
from pathlib import Path
import time

POLICIES = ('xpress', 'ds_full', 'ds_confidence')


@contextmanager
def diagnostic_hooks(torch, package, mode, kind):
    rows, originals = [], []
    def install(obj, name, label):
        original = getattr(obj, name)
        owned = name in obj.__dict__
        def wrapped(*args, **kwargs):
            current = label
            if label == 'target':
                current = 'target_prefill' if not any(r['label'].startswith('target_') for r in rows) else 'target_verify'
                ids = args[0] if args else kwargs['input_ids']
                row = dict(label=current, query_tokens=int(ids.shape[1]))
            else:
                row = dict(label=current)
            rows.append(row)
            if kind == 'stages':
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                row['_events'] = (start, end)
            with torch.profiler.record_function('package_cost/'+current) if kind == 'flops' else nullcontext():
                result = original(*args, **kwargs)
            if kind == 'stages':
                end.record()
            return result
        setattr(obj, name, wrapped)
        originals.append((obj, name, original, owned))
    try:
        install(package.target, 'forward', 'target')
        if mode == 'xpress':
            install(package.draft, 'forward', 'draft_backbone')
            install(package.head, 'forward', 'jacobi_refiner')
        else:
            for name, label in (('_forward_backbone', 'draft_backbone'),
                                ('compute_logits', 'draft_readout'),
                                ('sample_draft_tokens', 'markov_sampling'),
                                ('predict_confidence_step', 'confidence')):
                install(package.draft, name, label)
        yield rows
    finally:
        for obj, name, original, owned in reversed(originals):
            if owned:
                setattr(obj, name, original)
            else:
                delattr(obj, name)


def supported_flops(profiler):
    stages, operators = {}, {}
    for event in profiler.events():
        value = int(event.flops or 0)
        if not value:
            continue
        parent, label = event.cpu_parent, 'other'
        while parent is not None:
            if parent.name.startswith('package_cost/'):
                label = parent.name.split('/', 1)[1]
                break
            parent = parent.cpu_parent
        stages[label] = stages.get(label, 0)+value
        operators[event.name] = operators.get(event.name, 0)+value
    return dict(supported_flops=sum(stages.values()), supported_flops_by_stage=stages,
                supported_flops_by_operator=operators)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('root', 'assets', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--expected-gpu', required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--dataset',choices=['gsm8k','mbpp','both'],default='both')
    parser.add_argument('--cap', type=int, default=256)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if not 64 <= args.cap <= 512 or args.repeats < 3:
        raise ValueError('Invalid cost comparison settings')
    args.output.mkdir(parents=True, exist_ok=False)
    status = dict(passed=False, stage='loading', records=0, cap=args.cap, repeats=args.repeats,
                  policies=list(POLICIES), confidence_threshold=.8, shared_resident_packages=True,
                  clean_profile_hooks=False, scope=__doc__)
    def save():
        (args.output/'status.json').write_text(json.dumps(status, indent=2)+'\n')
    save()
    try:
        import torch
        from sllm_psd.scheduler_package import load_package
        from serving_cohort_256 import load_inputs
        cohort,cohort_sha=load_inputs(args.root,args.data_root)
        if args.dataset!='both':cohort=[r for r in cohort if r['task']==args.dataset]
        tasks=tuple(t for t in ('gsm8k','mbpp') if any(r['task']==t for r in cohort))
        SOURCES=tuple(r['id'] for r in cohort)
        torch.set_num_threads(1)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        xp = load_package(args.root, 'xpress_r4', args.assets, expected_gpu=args.expected_gpu)
        ds = load_package(args.root, 'dspark_b7', args.assets, expected_gpu=args.expected_gpu,
                          shared_target=xp.target, shared_tokenizer=xp.tokenizer,
                          dspark_confidence_threshold=.8,reuse_target_projections=True)
        from deepspec.eval import base_evaluator
        functions = dict(xpress_generate=xp.draft.spec_generate,
                         ds_generate=ds.evaluator.generate_one_sample,
                         ds_loop=base_evaluator.generate_decoding_sample,
                         ds_propose=ds.evaluator._propose, ds_update=ds.evaluator._update,
                         ds_verify=base_evaluator.verify_draft_tokens)
        status.update(device=torch.cuda.get_device_name(), source_ids=list(SOURCES), sources=xp.sources,
                      assets_sha256=hashlib.sha256(args.assets.read_bytes()).hexdigest(),
                      function_sha256={k: hashlib.sha256(inspect.getsource(v).replace('\r\n', '\n').encode()).hexdigest() for k, v in functions.items()},
                      block_sizes=dict(xpress=16, ds_full=7, ds_confidence=7),
                      timing_scope='Native GPU-complete request including prefill; excludes loading/tokenization/output CPU conversion',
                      memory_scope='Both drafter packages and shared target resident; separate unprofiled memory pass; not package-exclusive memory',
                      compute_scope='Supported Torch CPU-dispatch operator FLOPs only; fused/unsupported ops omitted, not energy or hardware counters')
        by_id={r['id']:r for r in cohort}
        status.update(cohort_sha256=cohort_sha,dataset_counts={t:128 for t in tasks},resource_subset_per_dataset=8 if len(tasks)==1 else 4)
        inputs = []
        for source in SOURCES:
            row = by_id[source]
            assert hashlib.sha256(row['prompt'].encode()).hexdigest() == row['prompt_sha256']
            text = xp.tokenizer.apply_chat_template([dict(role='user', content=row['prompt'])],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs.append(xp.tokenizer.encode(text, return_tensors='pt').to('cuda'))
        references = {}
        def generate(index, policy):
            if policy == 'xpress':
                return xp.generate(inputs[index], args.cap)
            ds.evaluator.args.confidence_threshold = 0. if policy == 'ds_full' else .8
            return ds.generate(inputs[index], args.cap)
        def output(result, index):
            ids = result.output_ids[0].tolist()
            assert len(ids) == int(inputs[index].shape[1])+int(result.num_output_tokens)
            return ids
        with torch.inference_mode(), (args.output/'calls.jsonl').open('x') as journal:
            def record(row):
                journal.write(json.dumps(row)+'\n')
                journal.flush()
                status['records'] += 1
                save()
            development=json.loads((args.root/'experiments/gcp-scheduler-cohort-20261119.json').read_bytes())['main']
            for policy in POLICIES:
                package=xp if policy=='xpress' else ds
                if policy!='xpress':ds.evaluator.args.confidence_threshold=0. if policy=='ds_full' else .8
                for task in tasks:
                    row=next(r for r in development if r['task']==task)
                    text=xp.tokenizer.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    warm_ids=xp.tokenizer.encode(text,return_tensors='pt').to('cuda')
                    package.generate(warm_ids,64)
            torch.cuda.synchronize()
            status['stage'] = 'clean'
            save()
            for repeat in range(args.repeats):
                for index in list(range(repeat % len(inputs), len(inputs)))+list(range(repeat % len(inputs))):
                    order = POLICIES[repeat % 3:]+POLICIES[:repeat % 3]
                    for policy in order:
                        torch.manual_seed(0)
                        torch.cuda.synchronize()
                        started = time.perf_counter()
                        result = generate(index, policy)
                        torch.cuda.synchronize()
                        seconds = time.perf_counter()-started
                        ids = output(result, index)
                        key = (index, policy)
                        if key in references:
                            assert ids == references[key], 'Native repeat output mismatch'
                        references[key] = ids
                        record(dict(kind='clean', policy=policy, source_id=SOURCES[index], repeat=repeat,
                                    dataset=cohort[index]['task'],seconds=seconds, input_tokens=int(inputs[index].shape[1]),
                                    new_tokens=int(result.num_output_tokens), output_ids=ids))
                        del result
            for kind in ('stages', 'flops', 'memory'):
                status['stage'] = kind
                save()
                diagnostic_indices=[i for task in tasks for i in [j for j,r in enumerate(cohort) if r['task']==task][:status['resource_subset_per_dataset']]]
                for index in diagnostic_indices:
                    source=SOURCES[index]
                    for policy in POLICIES:
                        package = xp if policy == 'xpress' else ds
                        torch.manual_seed(0)
                        gc.collect()
                        torch.cuda.synchronize()
                        baseline = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                      record_shapes=True, with_flops=True) if kind == 'flops' else nullcontext()
                        hooks = diagnostic_hooks(torch, package, policy, kind) if kind != 'memory' else nullcontext([])
                        with hooks as events, profiler as prof:
                            result = generate(index, policy)
                            torch.cuda.synchronize()
                        peak_allocated = torch.cuda.max_memory_allocated()
                        peak_reserved = torch.cuda.max_memory_reserved()
                        ids = output(result, index)
                        assert ids == references[index, policy], 'Diagnostic output mismatch'
                        if kind == 'stages':
                            for event in events:
                                start, end = event.pop('_events')
                                event['stream_elapsed_ms'] = float(start.elapsed_time(end))
                        details = supported_flops(prof) if kind == 'flops' else {}
                        record(dict(kind=kind, policy=policy, source_id=source, input_tokens=int(inputs[index].shape[1]),
                                    new_tokens=int(result.num_output_tokens), output_ids=ids, matched=True,dataset=cohort[index]['task'],
                                    events=events, baseline_allocated_bytes=baseline,
                                    peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                                    compute_note='Supported operators only; fused SDPA omitted, no hardware FLOPs or energy claim',
                                    supported_flops_per_useful_token=(details['supported_flops']/int(result.num_output_tokens) if kind=='flops' else None),
                                    **details))
                        del result
            status.update(passed=True, stage='completed')
    except BaseException as exc:
        status.update(stage='failed', error=repr(exc))
        raise
    finally:
        if (args.output/'calls.jsonl').exists():
            status['journal_sha256'] = hashlib.sha256((args.output/'calls.jsonl').read_bytes()).hexdigest()
        save()


if __name__ == '__main__':
    main()
