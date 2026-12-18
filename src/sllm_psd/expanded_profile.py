"""Frozen sharded fixed-path comparison, with native regression before timing."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

from .integration_profile import INPUTS as PRIOR_INPUTS, IntegrationEngine
from .static_composition_run import lf_sha, verify_protocol_binding

MODES = ('dflash', 'native', 'seed', 'markov', 'xpress', 'dflash_b7', 'dspark_b7')
LEGACY = MODES[:5]
REPEATS = 7
INPUTS = tuple(dict.fromkeys((*PRIOR_INPUTS, 'src/sllm_psd/expanded_profile.py',
    'src/sllm_psd/deepspec_native_session.py', 'src/sllm_psd/deepspec_native_trace.py',
    'src/sllm_psd/pinned_asset_cache.py', 'src/sllm_psd/native_regression.py', 'experiments/deepspec-native-b7-identities.json',
    'checkpoints.deepspec.lock.json', 'scripts/acquire_profile_assets.py',
    'scripts/insomnia_expanded_assets.sbatch', 'scripts/insomnia_expanded_profile.sbatch')))


def preflight(root, contract_path):
    from .data import load_prepared
    root = Path(root).resolve(); contract = json.loads(Path(contract_path).read_text(encoding='utf-8'))
    if (contract['scope'] != 'expanded_fixed_integration_profile' or contract['modes'] != list(MODES)
            or contract['repetitions'] != REPEATS or contract['max_new_tokens'] != 512
            or contract['batches'] != 9 or set(contract['inputs_sha256']) != set(INPUTS)
            or contract['torch_version'] != '2.9.1+cu128' or contract['transformers_version'] != '5.10.2'
            or contract['gpu_name'] != 'NVIDIA RTX PRO 6000 Blackwell Server Edition'):
        raise ValueError('Unsupported expanded contract')
    for name, expected in contract['inputs_sha256'].items():
        if lf_sha(root / name) != expected: raise ValueError('Expanded input changed: ' + name)
    for key in ('selection', 'asset_plan'):
        path = (root / contract[key]).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != contract[key + '_sha256']:
            raise ValueError('Frozen ' + key + ' changed')
    plan = json.loads((root / contract['selection']).read_text(encoding='utf-8'))
    directories = {}
    for name, spec in plan['datasets'].items():
        directory = (root / spec['directory']).resolve()
        if not directory.is_relative_to(root): raise ValueError('Dataset escapes project')
        digest = hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest()
        if digest not in spec['accepted_manifest_sha256']: raise ValueError('Dataset manifest changed')
        directories[name] = directory
    loaded, seen_ids, seen_prompts = {}, set(), set()
    groups = {}
    forbidden_ids = set(plan['forbidden_ids']); forbidden_prompts = set(plan['forbidden_prompt_sha256'])
    for group, entries in plan['groups'].items():
        groups[group] = []
        for entry in entries:
            key = (entry['dataset_source'], entry['task'], entry['split'])
            if key not in loaded:
                rows, _ = load_prepared(directories[key[0]], key[1], key[2], -1)
                loaded[key] = {r['id']: r for r in rows}
                if len(loaded[key]) != len(rows): raise ValueError('Duplicate dataset IDs')
            row = loaded[key][entry['id']]
            prompt_hash = hashlib.sha256(row['prompt'].encode()).hexdigest()
            if prompt_hash != entry['prompt_sha256']: raise ValueError('Selected prompt changed')
            if row['id'] in seen_ids or prompt_hash in seen_prompts: raise ValueError('Cross-phase overlap')
            if group != 'engineering' and (row['id'] in forbidden_ids or prompt_hash in forbidden_prompts):
                raise ValueError('History-used request selected')
            if group == 'engineering' and row['id'] not in forbidden_ids:
                raise ValueError('Regression must use declared old engineering requests')
            seen_ids.add(row['id']); seen_prompts.add(prompt_hash)
            groups[group].append(row | {k:v for k,v in entry.items() if k not in ('id', 'prompt_sha256')})
    if (len(groups['main']) != 208 or len(groups['engineering']) != 2
            or len(groups['future_combination_discovery']) != 192 or len(groups['future_scheduler_test']) != 192):
        raise ValueError('Whole-wave capacity changed')
    if [sum(r['batch'] == b for r in groups['main']) for b in range(9)] != [24] + [23]*8:
        raise ValueError('Frozen batch assignment changed')
    return contract, plan, groups


def schedule(rows):
    for index, row in enumerate(rows):
        for mode in MODES: yield row, mode, 'warm', 0
        for repetition in range(REPEATS):
            shift = (index + repetition) % len(MODES)
            for mode in MODES[shift:] + MODES[:shift]: yield row, mode, 'timed', repetition
        for mode in MODES: yield row, mode, 'minimal', 0
        if row['detailed']:
            for mode in LEGACY: yield row, mode, 'detailed', 0


def assess(records, rows):
    errors = []
    expected = [(r['id'], m, k, n) for r,m,k,n in schedule(rows)]
    if [(r['id'], r['mode'], r['kind'], r['repetition']) for r in records] != expected:
        errors.append('matrix_order_or_completeness')
    for row in rows:
        values = [r for r in records if r['id'] == row['id']]
        reference = next((r for r in values if r['mode'] == 'native' and r['kind'] == 'warm'), None)
        if reference is None or reference['status'] != 'ok': errors.append(row['id'] + ':native_failed'); continue
        for mode in MODES:
            arm = [r for r in values if r['mode'] == mode]
            own = next((r for r in arm if r['kind'] == 'warm'), None)
            if own is None: errors.append(row['id'] + ':' + mode + ':no_warm'); continue
            diagnostic = [r for r in arm if r['kind'] in ('minimal', 'detailed')]
            for call in arm:
                label = row['id'] + ':' + mode + ':' + call['kind']
                if call['status'] != 'ok': errors.append(label + ':failed'); continue
                if call['tokens'] != own['tokens']: errors.append(label + ':repeat_output')
                if mode in ('native', 'seed', 'markov', 'xpress') and call['tokens'] != reference['tokens']:
                    errors.append(label + ':shared_dflare_output')
                if call['kind'] in ('warm', 'timed') and any(k in call for k in ('rounds', 'query_widths', 'stages', 'head_operations')):
                    errors.append(label + ':normal_diagnostic_contamination')
            for call in diagnostic:
                if call['status'] != 'ok': continue
                blocks = call['rounds']
                if sum(b['clipped_progress'] for b in blocks) != len(call['tokens']) - call['input_tokens'] - 1:
                    errors.append(row['id'] + ':' + mode + ':anchor_coverage')
                query = 8 if mode.endswith('_b7') else 16
                if call['query_widths'] != [call['input_tokens']] + [query]*len(blocks):
                    errors.append(row['id'] + ':' + mode + ':actual_query')
                expected_heads = {'markov':15, 'xpress':4, 'dspark_b7':7}.get(mode, 0)*len(blocks)
                if call['head_operations'] != expected_heads: errors.append(row['id'] + ':' + mode + ':head_work')
                if mode == 'dspark_b7' and call['confidence_operations'] != len(blocks):
                    errors.append(row['id'] + ':confidence_work')
            if len(diagnostic) == 2 and all(r['status']=='ok' for r in diagnostic) and [b['native_progress'] for b in diagnostic[0]['rounds']] != [b['native_progress'] for b in diagnostic[1]['rounds']]:
                errors.append(row['id'] + ':' + mode + ':diagnostic_stability')
        minimal = {r['mode']: r for r in values if r['kind'] == 'minimal' and r['status'] == 'ok'}
        if 'seed' in minimal and 'native' in minimal:
            if [b['native_progress'] for b in minimal['seed']['rounds']] != [b['native_progress'] for b in minimal['native']['rounds']]:
                errors.append(row['id'] + ':seed_acceptance')
    return dict(passed=not errors, errors=errors, calls=len(records), requests=len(rows),
                scope='Execution self-check; independent raw audit is required')


class ExpandedEngine(IntegrationEngine):
    def __init__(self, root, args, contract, output):
        import torch
        if torch.cuda.device_count() != 1: raise ValueError('Expose exactly one allocated GPU')
        super().__init__(root, args, contract, output)
        from .deepspec_native_session import load_shared_native
        self.native_evaluators = {}
        for method in ('dflash', 'dspark'):
            evaluator, binding = load_shared_native(root, method, getattr(args, method + '_b7_dir'),
                self.target, self.tokenizer, 'cuda', self.bindings['target'])
            self.native_evaluators[method + '_b7'] = evaluator
            self.bindings[method + '_b7'] = binding
        (output / 'expanded-loaded-bindings.json').write_text(json.dumps(self.bindings, indent=2) + '\n')
        self.args = args

    def inputs_for(self, row):
        if row['id'] not in self.inputs:
            text = self.tokenizer.apply_chat_template([{'role':'user', 'content':row['prompt']}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            self.inputs[row['id']] = self.tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids.to('cuda')
        return self.inputs[row['id']]

    def generate(self, row, mode, kind):
        if mode in LEGACY: return super().generate(row, mode, kind)
        if mode not in self.native_evaluators or kind == 'detailed': raise ValueError('Unsupported native diagnostic kind')
        from deepspec.eval import base_evaluator as base
        from transformers import DynamicCache
        from .deepspec_native_trace import DeepSpecNativeTrace
        torch, evaluator, inputs = self.torch, self.native_evaluators[mode], self.inputs_for(row)
        diagnostic = kind == 'minimal'
        trace = DeepSpecNativeTrace(evaluator, base, DynamicCache, torch, inputs.shape[1]) if diagnostic else None
        record = dict(status='ok', input_tokens=inputs.shape[1], kind=kind,
            measurement='synchronized diagnostic' if diagnostic else 'no diagnostic hooks; full generation including prefill')
        response, hooks, operations, confidence = None, [], [], []
        envelope = time.perf_counter()
        try:
            with torch.inference_mode(), trace if diagnostic else nullcontext():
                if diagnostic and mode == 'dspark_b7':
                    hooks.append(evaluator.draft_model.markov_head.markov_w2.register_forward_hook(lambda *a:operations.append(1)))
                    hooks.append(evaluator.draft_model.confidence_head.register_forward_hook(lambda *a:confidence.append(1)))
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                try:
                    response = evaluator.generate_one_sample(input_ids=inputs, stop_token_ids=[self.tokenizer.eos_token_id])
                finally:
                    torch.cuda.synchronize()
                    record['generate_seconds'] = time.perf_counter() - started
                    record['peak_torch_allocated_bytes'] = torch.cuda.max_memory_allocated()
        except Exception as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
        finally:
            for hook in hooks: hook.remove()
        record['tokens'] = response.output_ids[0].tolist() if response is not None else []
        if response is not None:
            record['native_response'] = {k:getattr(response,k) for k in ('verify_count', 'acceptance_lengths', 'proposal_lengths', 'accepted_draft_lengths')}
        if diagnostic:
            record['diagnostic_envelope_seconds'] = time.perf_counter() - envelope
            try:
                result = trace.finish(response)
                record.update(rounds=result['rounds'], native_stage_ledger=result,
                    query_widths=[r['query_width'] for r in result['prefill']] + [r['actual_query_width'] for r in result['rounds']],
                    head_operations=len(operations), confidence_operations=len(confidence))
            except Exception as error:
                record.update(status='failed', error=f'{type(error).__name__}: {error}')
        return record


def run_matrix(engine, rows, output):
    records = []
    with (output / 'calls.jsonl').open('x', encoding='utf-8') as journal:
        for row, mode, kind, repetition in schedule(rows):
            try: result = engine.generate(row, mode, kind)
            except Exception as error: result = dict(status='failed', error=f'{type(error).__name__}: {error}', tokens=[])
            result.update(id=row['id'], source_stratum=row['stratum'], mode=mode, kind=kind, repetition=repetition,
                prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest())
            journal.write(json.dumps(result) + '\n'); journal.flush(); records.append(result)
    result = assess(records, rows)
    result['journal_sha256'] = hashlib.sha256((output / 'calls.jsonl').read_bytes()).hexdigest()
    (output / 'quality.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True); parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--batch', type=int); parser.add_argument('--output', type=Path)
    parser.add_argument('--assets', type=Path); parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args(); root = Path(__file__).resolve().parents[2]
    verify_protocol_binding(root, args.protocol, args.contract)
    contract, plan, groups = preflight(root, args.contract)
    if args.preflight_only:
        print(json.dumps(dict(main=len(groups['main']), future_discovery=len(groups['future_combination_discovery']),
            future_test=len(groups['future_scheduler_test']), engineering=len(groups['engineering'])))); return
    if args.batch not in range(9) or args.output is None or args.assets is None: parser.error('Need batch, fresh output and registered assets')
    from .pinned_asset_cache import verify_ready
    paths, checks = verify_ready(args.assets, root / contract['asset_plan'])
    rows = [r for r in groups['main'] if r['batch'] == args.batch]
    args.output.mkdir(parents=True, exist_ok=False)
    status = dict(status='started', batch=args.batch, scope='expanded fixed systems, not scheduler')
    try:
        for name in INPUTS:
            path = args.output / 'source' / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes((root / name).read_bytes())
        for key,path in [('protocol',args.protocol), ('contract',args.contract), ('selection',root/contract['selection']), ('asset-plan',root/contract['asset_plan'])]:
            (args.output / (key+'.json')).write_bytes(path.read_bytes())
        (args.output / 'asset-byte-checks.json').write_text(json.dumps(checks, indent=2)+'\n')
        engine_args = argparse.Namespace(**paths)
        setup = time.perf_counter(); engine = ExpandedEngine(root, engine_args, contract, args.output)
        (args.output / 'setup.json').write_text(json.dumps(dict(seconds=time.perf_counter()-setup, memory_scope='All seven fixed paths jointly resident'))+'\n')
        from .native_regression import run_regression
        regression = run_regression(engine, groups['engineering'], args.output)
        if not regression['passed']: raise RuntimeError('Native original-builder/shared-target GPU regression failed')
        import gc
        gc.collect(); engine.torch.cuda.synchronize(); engine.torch.cuda.empty_cache()
        result = run_matrix(engine, rows, args.output)
        status.update(status='completed', quality_passed=result['passed'], calls=result['calls'])
        if not result['passed']: raise RuntimeError('Expanded raw quality self-check failed')
    except Exception as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}'); raise
    finally:
        (args.output / 'status.json').write_text(json.dumps(status, indent=2)+'\n')


if __name__ == '__main__': main()
