"""Fixed mechanism combinations: clean full-call timing and separate diagnostics."""
import argparse
from contextlib import nullcontext
import hashlib
import inspect
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

from .static_composition_run import (INPUTS as SETUP_INPUTS, LocalEngine, json_ready,
                                     lf_sha, verify_protocol_binding, verify_snapshot)

MODES = ('dflash', 'native', 'seed', 'markov', 'xpress')
REPEATS = 10
INPUTS = tuple(dict.fromkeys((*SETUP_INPUTS, 'src/sllm_psd/integration_profile.py',
    'experiments/integration-dflash-identity.json', 'scripts/prepare_integration_models.py',
    'scripts/prepare_static_models.py', 'scripts/insomnia_integration_profile.sbatch')))


def preflight(root, contract_path):
    from .cohort_plan import load_plan, validate
    from .data import load_prepared
    root = Path(root).resolve()
    contract = json.loads(Path(contract_path).read_text(encoding='utf-8'))
    if (contract['scope'] != 'fixed_mechanism_integration_profile' or contract['modes'] != list(MODES)
            or contract['repetitions'] != REPEATS or contract['max_new_tokens'] != 512
            or set(contract['inputs_sha256']) != set(INPUTS)
            or contract['torch_version'] != '2.9.1+cu128'
            or contract['transformers_version'] != '5.10.2'
            or contract['gpu_name'] != 'NVIDIA RTX PRO 6000 Blackwell Server Edition'):
        raise ValueError('Unsupported full integration contract')
    for name, expected in contract['inputs_sha256'].items():
        if lf_sha(root / name) != expected:
            raise ValueError(f'Frozen integration input changed: {name}')
    selection = root / contract['cohort_plan']
    if not selection.resolve().is_relative_to(root) or hashlib.sha256(selection.read_bytes()).hexdigest() != contract['cohort_plan_sha256']:
        raise ValueError('Selection identity changed')
    plan = load_plan(selection)
    if set(plan['groups']) != {'comparison', 'confirmation'}:
        raise ValueError('Validate discovery and reserved confirmation before any setup')
    directory = (root / plan['data_dir']).resolve()
    if not directory.is_relative_to(root):
        raise ValueError('Data must stay within the project')
    plan = validate(plan, directory, groups=('comparison', 'confirmation'))
    rows = []
    for task, spec in plan['groups']['comparison'].items():
        available, _ = load_prepared(directory, task, spec['split'], -1)
        random.Random(plan['seed']).shuffle(available)
        rows.extend(available[spec['offset']:spec['offset'] + spec['count']])
    return contract, plan, rows


def call_order(request_index, repetitions=REPEATS):
    for repetition in range(repetitions):
        shift = (request_index + repetition) % len(MODES)
        for mode in MODES[shift:] + MODES[:shift]:
            yield repetition, mode


def assess(records):
    errors = []
    for identity in sorted({r['id'] for r in records}):
        calls = [r for r in records if r['id'] == identity]
        reference = next((r for r in calls if r['mode'] == 'native' and r['kind'] == 'warm'), None)
        if reference is None or reference['status'] != 'ok':
            errors.append(f'{identity}:native_reference_failed')
            continue
        for mode in MODES:
            arm = [r for r in calls if r['mode'] == mode]
            expected = [('detailed', 0), ('minimal', 0), ('warm', 0)] + [('timed', i) for i in range(REPEATS)]
            if sorted((r['kind'], r['repetition']) for r in arm) != sorted(expected):
                errors.append(f'{identity}:{mode}:incomplete_or_duplicate')
                continue
            own_reference = next(r for r in arm if r['kind'] == 'warm')
            for row in arm:
                label = f"{identity}:{mode}:{row['kind']}:{row['repetition']}"
                if row['status'] != 'ok':
                    errors.append(label + ':execution_failed')
                    continue
                if row['tokens'] != own_reference['tokens']:
                    errors.append(label + ':repeat_output_changed')
                if mode != 'dflash' and row['tokens'] != reference['tokens']:
                    errors.append(label + ':shared_backbone_output_changed')
                if row['kind'] in ('minimal', 'detailed'):
                    rounds = row['rounds']
                    if row['query_widths'] != [row['input_tokens']] + [16] * len(rounds):
                        errors.append(label + ':target_query_changed')
                    if row['recovery_calls'] != (len(rounds) if mode in ('seed', 'markov', 'xpress') else 0):
                        errors.append(label + ':recovery_count_changed')
                    if row['head_operations'] != len(rounds) * {'markov': 15, 'xpress': 4}.get(mode, 0):
                        errors.append(label + ':head_count_changed')
                    counterpart = next(r for r in arm if r['kind'] in ('minimal', 'detailed') and r['kind'] != row['kind'])
                    if [r['native_progress'] for r in rounds] != [r['native_progress'] for r in counterpart.get('rounds', [])]:
                        errors.append(label + ':diagnostic_acceptance_changed')
                    if mode == 'seed':
                        native = next(r for r in calls if r['mode'] == 'native' and r['kind'] == row['kind'])
                        if [r['native_progress'] for r in rounds] != [r['native_progress'] for r in native.get('rounds', [])]:
                            errors.append(label + ':seed_acceptance_changed')
    return {'passed': not errors, 'errors': errors}


class IntegrationEngine(LocalEngine):
    def __init__(self, root, args, contract, output):
        super().__init__(root, args, contract, output)
        from .native_imports import load_inference_leaf
        identity = json.loads((root / 'experiments/integration-dflash-identity.json').read_text(encoding='utf-8'))
        binding = verify_snapshot(args.dflash_dir, identity)
        leaf = load_inference_leaf(root / 'third_party/AngelSlim/angelslim/compressor/speculative/train/models/draft',
                                   'qwen_dflash', '_sllm_integration_dflash')
        self.dflash, info = leaf.QwenDFlashDraftModel.from_pretrained(args.dflash_dir,
            dtype=self.torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
            use_safetensors=True, output_loading_info=True)
        if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError(f'Incomplete native DFlash load: {info}')
        self.dflash.to('cuda').eval()
        if self.dflash.block_size != 16:
            raise ValueError('Native DFlash must use block16')
        self.bindings['dflash'] = binding | {'loading_info': json_ready(info)}
        (output / 'integration-loaded-bindings.json').write_text(json.dumps(self.bindings, indent=2) + '\n')
        functions = {}
        for name, model in (('dflash', self.dflash), ('dflare', self.draft)):
            for method in ('forward', 'spec_generate'):
                source = inspect.getsource(inspect.unwrap(getattr(model, method)))
                functions[name + '.' + method] = hashlib.sha256(source.encode()).hexdigest()
        (output / 'native-function-identities.json').write_text(json.dumps(functions, indent=2) + '\n')
        self.inputs = {}

    def generate(self, row, mode, kind):
        from .dflare_recovery_bridge import DFlareRecoveryContext, StaticRecoveryStage
        from .native_round_trace import NativeRoundTrace
        torch = self.torch
        if row['id'] not in self.inputs:
            text = self.tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            self.inputs[row['id']] = self.tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids.to('cuda')
        inputs = self.inputs[row['id']]
        draft = self.dflash if mode == 'dflash' else self.draft
        stage = None
        if mode in ('seed', 'markov', 'xpress'):
            stage = StaticRecoveryStage(mode, backbone_revision=self.revision,
                head_revision=self.bindings[mode]['checkpoint_revision'] if mode in self.heads else None,
                head=self.heads.get(mode), native_refine=self.refine, research_only=mode in self.heads)
        diagnostic = kind in ('minimal', 'detailed')
        trace = NativeRoundTrace(draft, self.target, torch, 16, inputs.shape[1], 'dflare',
                                 components=kind == 'detailed') if diagnostic else None
        widths, operations = [], []
        hook = None
        tokens = None
        record = {'status': 'ok', 'input_tokens': inputs.shape[1], 'kind': kind,
                  'measurement': 'synchronized diagnostic' if diagnostic else 'no diagnostic hooks; full generation including prefill'}
        # All method copying, tokenization and instrumentation setup precede timing.
        envelope_started = time.perf_counter()
        try:
            with torch.inference_mode(), trace if diagnostic else nullcontext():
                if diagnostic:
                    def observe(original):
                        def forward(*args, **kwargs):
                            ids = args[0] if args else kwargs['input_ids']
                            widths.append(ids.shape[1])
                            return original(*args, **kwargs)
                        return forward
                    trace.patch(self.target, 'forward', observe)
                    if mode in self.heads:
                        head = self.heads[mode].markov_w2 if mode == 'markov' else self.heads[mode]
                        hook = head.register_forward_hook(lambda *args: operations.append(1))
                    if kind == 'detailed':
                        if stage:
                            trace.recorder.wrap(stage, '__call__', 'dependency_recovery')
                        for index, layer in enumerate(draft.layers):
                            for name in ('k_proj_target', 'v_proj_target'):
                                if hasattr(layer.self_attn, name):
                                    trace.recorder.wrap(getattr(layer.self_attn, name), 'forward', f'context_{name}_{index}')
                with DFlareRecoveryContext(draft, stage) if stage else nullcontext():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    try:
                        tokens = draft.spec_generate(self.target, inputs, 512, [self.tokenizer.eos_token_id], 0.)
                    finally:
                        torch.cuda.synchronize()
                        record['generate_seconds'] = time.perf_counter() - started
                        record['peak_torch_allocated_bytes'] = torch.cuda.max_memory_allocated()
        except Exception as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
        finally:
            if hook is not None:
                hook.remove()
        if diagnostic:
            record['diagnostic_envelope_seconds'] = time.perf_counter() - envelope_started
        record['tokens'] = tokens[0].tolist() if tokens is not None else []
        if diagnostic:
            record.update(query_widths=widths, head_operations=len(operations), recovery_calls=stage.calls if stage else 0,
                          stages=trace.recorder.rows, rounds=trace.rounds)
            if tokens is not None:
                try:
                    record['rounds'] = trace.finish(SimpleNamespace(
                        acceptance_lengths=[r['native_progress'] for r in trace.rounds],
                        num_output_tokens=tokens.shape[1] - inputs.shape[1]))
                except Exception as error:
                    record.update(status='failed', error=f'{type(error).__name__}: {error}')
        return record


def run_matrix(engine, rows, output):
    records = []
    with (output / 'calls.jsonl').open('x', encoding='utf-8') as journal:
        def call(row, mode, kind, repetition):
            try:
                record = engine.generate(row, mode, kind)
            except Exception as error:
                record = {'status': 'failed', 'error': f'{type(error).__name__}: {error}', 'tokens': []}
            record.update(id=row['id'], mode=mode, kind=kind, repetition=repetition,
                          prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest())
            journal.write(json.dumps(record) + '\n')
            journal.flush()
            records.append(record)
        for index, row in enumerate(rows):
            for mode in MODES:
                call(row, mode, 'warm', 0)
            for repetition, mode in call_order(index):
                call(row, mode, 'timed', repetition)
            for kind in ('minimal', 'detailed'):
                for mode in MODES:
                    call(row, mode, kind, 0)
    result = assess(records)
    result.update(calls=len(records), requests=len(rows),
                  journal_sha256=hashlib.sha256((output / 'calls.jsonl').read_bytes()).hexdigest(),
                  dflash_matches_native_requests=sum(next(r for r in records if r['id'] == row['id'] and r['mode'] == 'dflash' and r['kind'] == 'warm')['tokens'] ==
                      next(r for r in records if r['id'] == row['id'] and r['mode'] == 'native' and r['kind'] == 'warm')['tokens'] for row in rows))
    (output / 'quality.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    for name in ('target-dir', 'dflare-dir', 'dflash-dir', 'markov-pt', 'xpress-pt'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    verify_protocol_binding(root, args.protocol, args.contract)
    contract, plan, rows = preflight(root, args.contract)
    if args.preflight_only:
        print(json.dumps({'requests': len(rows), 'confirmation_reserved': 16, 'ids': [r['id'] for r in rows]}))
        return
    if args.output is None or any(getattr(args, name) is None for name in ('target_dir', 'dflare_dir', 'dflash_dir', 'markov_pt', 'xpress_pt')):
        parser.error('Need a fresh output and all local model paths')
    args.output.mkdir(parents=True, exist_ok=False)
    status = {'status': 'started', 'scope': 'fixed integration performance and separate stage diagnostics'}
    try:
        for name in INPUTS:
            path = args.output / 'source' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((root / name).read_bytes())
        for name, path in (('protocol', args.protocol), ('contract', args.contract), ('original-selection', root / contract['cohort_plan'])):
            (args.output / (name + '.json')).write_bytes(path.read_bytes())
        (args.output / 'cohort-selection.json').write_text(json.dumps(plan, indent=2) + '\n')
        (args.output / 'study-contract.json').write_text(json.dumps({
            'round': 'R22', 'setup_component': 'R21 LocalEngine binding reused without computation changes',
            'normal_scope': 'uninstrumented full generate call after fixed configuration setup',
            'diagnostics': 'separate minimal and detailed calls; no diagnostic time used as normal throughput',
            'confirmation': 'reserved and preflighted, not executed',
            'cross_head_training_compatibility': 'unverified research composition',
            'scheduler_enabled': False}, indent=2) + '\n')
        setup = time.perf_counter()
        engine = IntegrationEngine(root, args, contract, args.output)
        (args.output / 'setup.json').write_text(json.dumps({'seconds': time.perf_counter() - setup,
            'memory_scope': 'Torch; target, both backbones and both heads jointly resident'}) + '\n')
        result = run_matrix(engine, rows, args.output)
        status.update(status='completed', quality_passed=result['passed'], calls=result['calls'])
    except Exception as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        (args.output / 'status.json').write_text(json.dumps(status, indent=2) + '\n')


if __name__ == '__main__':
    main()
