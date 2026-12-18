"""Matched paper-baseline pilot on the frozen R25 batch-zero requests."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

from . import expanded_profile
from .decode_trace import detailed_decode_trace
from .expanded_profile_common_stop import INPUTS, RecoveredEngine, run_regression
from .native_round_trace import NativeRoundTrace
from .pinned_asset_cache import verify_ready
from .static_composition_run import verify_protocol_binding

ARMS = ('dflash', 'dspark_b7', 'native', 'xpress_r4', 'dflash_b7')
LABELS = dict(zip(ARMS, ('DFlash', 'DSpark', 'DFlare', 'xPress', 'DFlash b7')))
DETAILED_STRATA = ('gsm_expanded', 'mbpp_full_extension')
REPEATS = 10
CAP = 512
EOS = 151645
PASSES = 4


def schedule(rows):
    detailed = Counter()
    for index, row in enumerate(rows):
        for arm in ARMS:
            yield row, arm, 'warm', 0
        for repetition in range(REPEATS):
            shift = (index + repetition) % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                yield row, arm, 'timed', repetition
        for arm in ARMS:
            yield row, arm, 'minimal', 0
        if row['stratum'] in DETAILED_STRATA and detailed[row['stratum']] < 4:
            detailed[row['stratum']] += 1
            for arm in ('dflash', 'native', 'xpress_r4', 'dspark_b7'):
                yield row, arm, 'detailed', 0


def preflight(root):
    protocol = root / 'results/summaries/iterations/R25/protocol.json'
    contract_path = root / 'experiments/expanded-profile-common-stop-contract.json'
    verify_protocol_binding(root, protocol, contract_path)
    with patch.object(expanded_profile, 'INPUTS', INPUTS):
        contract, _, groups = expanded_profile.preflight(root, contract_path)
    return contract, [row for row in groups['main'] if row['batch'] == 0], groups['engineering']


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


class PaperEngine(RecoveredEngine):
    def __init__(self, root, args, contract, output):
        super().__init__(root, args, contract, output)
        self.heads.clear()
        self.torch.cuda.empty_cache()
        if self.tokenizer.eos_token_id != EOS:
            raise ValueError('Shared tokenizer EOS differs from the pilot')

    def load_xpress(self, args, output):
        from bench_utils import load_draft_model_for_benchmark, spec_gen
        from refiners.xpress import _head_kwargs_from_args
        from refiners.xpress_head import XPressRefinerHead

        self.xpress_draft = load_draft_model_for_benchmark(args.dflash_dir, 'sdpa')
        draft = self.xpress_draft
        if draft.block_size != 16:
            raise ValueError('xPress requires the b16 draft')
        # verify_ready has already checked the pinned checkpoint bytes.
        checkpoint = self.torch.load(args.xpress_pt, map_location='cpu', weights_only=False)
        draft.load_state_dict(checkpoint['draft_state_dict'], strict=True)
        head = XPressRefinerHead(draft.config.vocab_size, draft.config.hidden_size, 16,
                                **_head_kwargs_from_args(checkpoint['args']))
        head.load_state_dict(checkpoint['refiner_state_dict'], strict=True)
        step = checkpoint.get('global_step')
        del checkpoint
        self.xpress_draft = draft.to('cuda').eval()
        self.xpress_head = head.to('cuda').to(self.torch.bfloat16).eval()
        self.xpress_head.fold_mixer_()
        self.xpress_reference = spec_gen
        dump(output / 'paper-loaded-bindings.json', {
            **{name: self.bindings[name] for name in ('target', 'dflash', 'dflare', 'dflash_b7', 'dspark_b7')},
            'xpress_r4': {'base': self.bindings['dflash'], 'cotrain_file': str(args.xpress_pt),
                          'global_step': step, 'passes': PASSES, 'fold_mixer': True,
                          'strict_draft_load': True, 'strict_head_load': True},
        })

    def xpress_generate(self, row, kind, reference=False):
        torch = self.torch
        inputs = self.inputs_for(row)
        if reference:
            text = self.tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            native_ids = self.tokenizer.encode(text, return_tensors='pt').to(inputs.device)
            if not torch.equal(inputs, native_ids):
                raise ValueError('Upstream and shared xPress prompt tokens differ')
            inputs = native_ids
        runtime = {'xpress_refine_passes': PASSES, 'xpress_refiner': self.xpress_head}
        trace = None
        widths, operations = [], []
        if kind in ('minimal', 'detailed'):
            trace = NativeRoundTrace(self.xpress_draft, self.target, torch, 16, inputs.shape[1],
                                     'xpress', self.xpress_head, components=kind == 'detailed')

        def observe(original):
            def forward(*args, **kwargs):
                ids = args[0] if args else kwargs['input_ids']
                widths.append(ids.shape[1])
                return original(*args, **kwargs)
            return forward

        hook = None
        try:
            with torch.inference_mode(), trace if trace is not None else nullcontext():
                if trace is not None:
                    trace.patch(self.target, 'forward', observe)
                    hook = self.xpress_head.register_forward_hook(lambda *_: operations.append(1))
                    if kind == 'detailed':
                        trace.recorder.wrap(self.xpress_head, 'refine_hidden_cache', 'refinement_hidden_prepare')
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                if reference:
                    response = self.xpress_reference(self.xpress_draft, self.target, self.tokenizer,
                        SimpleNamespace(temperature=0.0, draft_temperature=None), inputs, CAP, 16, runtime)
                else:
                    response = self.xpress_draft.spec_generate(target=self.target, input_ids=inputs,
                        max_new_tokens=CAP, block_size=16, stop_token_ids=[EOS], temperature=0.0,
                        return_dict=True, **runtime)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                peak = torch.cuda.max_memory_allocated()
        finally:
            if hook is not None:
                hook.remove()

        record = dict(status='ok', kind=kind, tokens=response.output_ids[0].tolist(),
                      input_tokens=int(response.num_input_tokens), generate_seconds=elapsed,
                      peak_torch_allocated_bytes=peak,
                      acceptance_lengths=[int(value) for value in response.acceptance_lengths])
        if trace is not None:
            rounds = trace.finish(response)
            record.update(rounds=rounds, query_widths=widths, head_operations=len(operations),
                          stages=trace.recorder.rows)
            if widths != [record['input_tokens']] + [16] * len(rounds) or len(operations) != PASSES * len(rounds):
                raise ValueError('xPress actual query widths or refinement call count disagree')
            if kind == 'detailed':
                pass_counts = Counter(span['round'] for span in record['stages'] if span['stage'] == 'refinement_pass')
                if pass_counts != Counter({row['round']: PASSES for row in rounds}):
                    raise ValueError('xPress did not record exactly four passes per round')
        return record

    def generate(self, row, mode, kind):
        if mode == 'xpress_r4':
            return self.xpress_generate(row, kind)
        if mode == 'dspark_b7' and kind == 'detailed':
            # Retain the R25 ledger alongside the synchronized component spans.
            with detailed_decode_trace(self.native_evaluators[mode], self.torch) as stages:
                result = super().generate(row, mode, 'minimal')
            return result | {'kind': kind, 'stages': stages}
        return super().generate(row, mode, kind)


def append_call(journal, invoke, row, **identity):
    try:
        record = invoke()
    except Exception as error:
        record = dict(status='failed', error=f'{type(error).__name__}: {error}')
    if record['status'] == 'ok':
        generated = record['tokens'][record['input_tokens']:]
        record.update(generated_tokens=len(generated),
                      stop='eos' if generated and generated[-1] == EOS else
                      'cap' if len(generated) == CAP else 'other')
    record.update(identity, id=row['id'], source_stratum=row['stratum'],
                  prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest())
    journal.write(json.dumps(record) + '\n')
    journal.flush()
    if record['status'] != 'ok':
        raise RuntimeError(f"Call failed for {row['id']}: {identity}: {record.get('error')}")
    return record


def xpress_regression(engine, rows, output):
    def signature(record):
        rounds = [(r['prefix_tokens'], r['native_progress'], r['clipped_progress']) for r in record.get('rounds', ())]
        return (record['input_tokens'], record['tokens'], record['acceptance_lengths'],
                record.get('query_widths'), record.get('head_operations'), rounds)

    with (output / 'xpress-regression.jsonl').open('x', encoding='utf-8') as journal:
        for row in rows:
            results = {}
            for kind in ('warm', 'minimal'):
                for reference in (True, False):
                    results[kind, reference] = append_call(journal,
                        lambda: engine.xpress_generate(row, kind, reference), row,
                        kind=kind, reference=reference)
                if signature(results[kind, True]) != signature(results[kind, False]):
                    raise ValueError(f"Upstream/shared xPress regression disagrees for {row['id']}")
            if signature(results['warm', False])[:3] != signature(results['minimal', False])[:3]:
                raise ValueError(f"xPress diagnostics changed decoding for {row['id']}")


def run_matrix(engine, rows, output):
    warm = {}
    counts = Counter()
    minimal_progress = {}
    with (output / 'calls.jsonl').open('x', encoding='utf-8') as journal:
        for row, mode, kind, repetition in schedule(rows):
            record = append_call(journal, lambda: engine.generate(row, mode, kind), row,
                                 mode=mode, label=LABELS[mode], kind=kind, repetition=repetition)
            key = (row['id'], mode)
            signature = (record['input_tokens'], record['tokens'],
                         record.get('acceptance_lengths', record.get('native_response')))
            if kind == 'warm':
                warm[key] = signature
            if signature != warm[key] or not math.isfinite(record['generate_seconds']) or record['generate_seconds'] <= 0:
                raise ValueError(f"Unstable call for {key} ({kind}, {repetition})")
            if kind in ('minimal', 'detailed'):
                rounds = record['rounds']
                progress = [block['clipped_progress'] for block in rounds]
                if sum(progress) != max(0, record['generated_tokens'] - 1):
                    raise ValueError(f'Output progress disagrees for {key}')
                width = 8 if mode.endswith('_b7') else 16
                if record['query_widths'] != [record['input_tokens']] + [width] * len(rounds):
                    raise ValueError(f'Actual query widths disagree for {key}')
                if mode == 'dspark_b7' and (record['head_operations'] != 7 * len(rounds)
                                            or record['confidence_operations'] != len(rounds)):
                    raise ValueError(f'DSpark operation counts disagree for {key}')
                trajectory = [(block['native_progress'], clipped)
                              for block, clipped in zip(rounds, progress, strict=True)]
                if kind == 'minimal':
                    minimal_progress[key] = trajectory
                elif trajectory != minimal_progress[key]:
                    raise ValueError(f'Diagnostic progress changed for {key}')
            counts[kind] += 1
    return dict(counts=counts, calls_sha256=hashlib.sha256((output / 'calls.jsonl').read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    contract, rows, engineering = preflight(root)
    planned = Counter(kind for _, _, kind, _ in schedule(rows))
    if args.preflight_only:
        print(json.dumps(dict(requests=len(rows), strata=Counter(r['stratum'] for r in rows),
                              engineering=len(engineering), planned_calls=planned, arms=LABELS)))
        return
    if args.assets is None or args.output is None:
        parser.error('Provide the pinned asset cache and a fresh output directory')
    if any(os.environ.get(name) for name in ('TIME_DRAFTER', 'TIME_BASE', 'TIME_REFINER')):
        parser.error('Unset upstream timing hooks before running')
    args.output.mkdir(parents=True, exist_ok=False)
    status = dict(status='started', phase='asset_verification', scope='paper baseline pilot', batch=0)
    status_path = args.output / 'status.json'
    dump(status_path, status)
    try:
        paths, checks = verify_ready(args.assets, root / contract['asset_plan'])
        dump(args.output / 'asset-byte-checks.json', checks)
        dump(args.output / 'design.json', dict(arms=LABELS, planned_calls=planned, max_new_tokens=CAP,
             stops=[EOS], xpress_passes=PASSES, requests=[row['id'] for row in rows],
             engineering=[row['id'] for row in engineering], contract=contract))
        (args.output / 'paper_baseline_profile.py').write_bytes(Path(__file__).read_bytes())
        engine_args = SimpleNamespace(**paths)
        status['phase'] = 'shared_setup'
        dump(status_path, status)
        engine = PaperEngine(root, engine_args, contract, args.output)
        status['phase'] = 'deepspec_regression'
        dump(status_path, status)
        if not run_regression(engine, engineering, args.output)['passed']:
            raise RuntimeError('DeepSpec builder/shared target regression failed')
        status['phase'] = 'xpress_setup_and_regression'
        dump(status_path, status)
        engine.load_xpress(engine_args, args.output)
        xpress_regression(engine, engineering, args.output)
        status['phase'] = 'baseline_matrix'
        dump(status_path, status)
        status.update(run_matrix(engine, rows, args.output), status='completed')
    except Exception as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        dump(status_path, status)


if __name__ == '__main__':
    main()
