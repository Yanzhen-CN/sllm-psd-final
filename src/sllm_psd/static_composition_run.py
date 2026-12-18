"""Local-weight static composition correctness entry; diagnostic costs, not speed claims."""
import argparse
from contextlib import nullcontext
import hashlib
import inspect
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace


MODES = ('native', 'seed', 'markov', 'xpress')
INPUTS = ('src/sllm_psd/static_composition_run.py', 'src/sllm_psd/dflare_recovery_bridge.py',
          'src/sllm_psd/static_checkpoint_binding.py', 'src/sllm_psd/native_imports.py',
          'src/sllm_psd/native_round_trace.py', 'src/sllm_psd/decode_trace.py',
          'src/sllm_psd/cohort_plan.py', 'src/sllm_psd/data.py', 'repos.lock.yaml',
          'checkpoints.native.lock.json', 'checkpoints.expansion.lock.json',
          'experiments/mechanism-integration-identities.json',
          'experiments/static-composition-target-identity.json')


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def json_ready(value):
    """Preserve loader metadata, including Transformers' set-valued key lists."""
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError('Metadata dictionary keys must be strings')
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((json_ready(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f'Unsupported metadata type: {type(value).__name__}')


def verify_snapshot(directory, record):
    """Check every declared model/config/tokenizer byte before local from_pretrained."""
    directory = Path(directory).resolve()
    if record.get('status') != 'pinned_public_metadata_verified':
        raise ValueError('Snapshot lacks a reviewed pinned identity')
    names = {entry['name'] for entry in record['files']}
    if 'config.json' not in names or not any(n.endswith('.safetensors') for n in names):
        raise ValueError('Incomplete snapshot identity')
    # Force safetensors loading later; also reject extra weight files that could
    # silently change which index/weight family the loader chooses.
    if {p.name for p in directory.glob('*.safetensors')} != {n for n in names if n.endswith('.safetensors')}:
        raise ValueError('Local snapshot has missing or extra safetensors')
    checked = []
    for entry in record['files']:
        name = entry['name']
        if Path(name).name != name:
            raise ValueError('Only audited flat snapshots are supported')
        path = directory / name
        with path.open('rb') as stream:
            size = path.stat().st_size
            if size != entry['size_bytes']:
                raise ValueError(f'Snapshot size mismatch: {name}')
            algorithm = 'sha256' if entry.get('lfs_sha256') else 'sha1'
            digest = hashlib.new(algorithm)
            if algorithm == 'sha1':
                digest.update(f'blob {size}\0'.encode())
            while block := stream.read(1024 * 1024):
                digest.update(block)
        expected = entry.get('lfs_sha256') or entry.get('git_blob_id')
        if not expected or digest.hexdigest() != expected:
            raise ValueError(f'Snapshot hash mismatch: {name}')
        checked.append({'name': name, 'size_bytes': size, 'algorithm': algorithm, 'digest': expected})
    return {'repo': record['repo'], 'revision': record['revision'], 'directory': str(directory),
            'files': checked, 'scope': 'actual local model/config/tokenizer bytes verified'}


def preflight(root, contract_path):
    from .cohort_plan import load_plan, validate
    from .data import load_prepared
    root = Path(root).resolve()
    contract = json.loads(Path(contract_path).read_text(encoding='utf-8'))
    if (contract.get('scope') != 'static_composition_correctness' or contract.get('modes') != list(MODES)
            or contract.get('repetitions') != 2 or contract.get('max_new_tokens') != 512
            or contract.get('torch_version') != '2.9.1+cu128'
            or contract.get('transformers_version') != '5.10.2'
            or contract.get('gpu_name') != 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
            or set(contract.get('inputs_sha256', {})) != set(INPUTS)):
        raise ValueError('Unsupported or incomplete correctness contract')
    for name in INPUTS:
        if lf_sha(root / name) != contract['inputs_sha256'][name]:
            raise ValueError(f'Frozen entry dependency changed: {name}')
    plan_path = (root / contract['cohort_plan']).resolve()
    if not plan_path.is_relative_to(root) or hashlib.sha256(plan_path.read_bytes()).hexdigest() != contract['cohort_plan_sha256']:
        raise ValueError('Cohort selection identity changed')
    plan = load_plan(plan_path)
    if set(plan['groups']) != {'comparison'}:
        raise ValueError('This is an explicit single-stage correctness contract, not a multi-stage preflight shortcut')
    data_dir = (root / plan['data_dir']).resolve()
    if not data_dir.is_relative_to(root):
        raise ValueError('Dataset snapshot must remain in this project')
    plan = validate(plan, data_dir, groups=('comparison',))
    rows = []
    for task in ('gsm8k', 'mbpp'):
        spec = plan['groups']['comparison'][task]
        available, _ = load_prepared(data_dir, task, spec['split'], -1)
        random.Random(plan['seed']).shuffle(available)
        rows.extend(available[spec['offset']:spec['offset'] + spec['count']])
    return contract, plan, rows


def verify_protocol_binding(root, protocol_path, contract_path):
    root = Path(root).resolve()
    protocol = json.loads(Path(protocol_path).read_text(encoding='utf-8'))
    expected = root / 'results/summaries/iterations' / protocol['id'] / 'protocol.json'
    if Path(protocol_path).resolve() != expected:
        raise ValueError('Use the registered frozen protocol path')
    registry = json.loads((root / 'experiments/iteration_registry.json').read_text(encoding='utf-8'))
    matches = [r for r in registry['rounds'] if r['id'] == protocol['id']]
    if len(matches) != 1 or any(matches[0].get(k) != v for k, v in protocol.items()):
        raise ValueError('Frozen protocol and registry differ')
    digest = hashlib.sha256(Path(contract_path).read_bytes()).hexdigest()
    if digest not in protocol['design']:
        raise ValueError('Execution contract was not frozen in this protocol')
    return protocol


def assess(records):
    reasons = []
    reference = next((r for r in records if r['mode'] == 'native' and r['category'] == 'warm'), None)
    if reference is None or reference.get('status') != 'ok':
        return {'passed': False, 'reasons': ['native_warm_reference_failed']}
    for mode in MODES:
        arm = [r for r in records if r['mode'] == mode]
        if len(arm) != 3 or sorted((r['category'], r['repetition']) for r in arm) != [('trial', 0), ('trial', 1), ('warm', 0)]:
            reasons.append(f'{mode}:incomplete_or_duplicate_calls')
            continue
        progress = None
        for row in arm:
            if row.get('status') != 'ok':
                reasons.append(f'{mode}:execution_failed')
                continue
            if row['tokens'] != reference['tokens']:
                reasons.append(f'{mode}:full_tokens_changed')
            if (not row['query_widths'] or row['query_widths'][0] != row['input_tokens']
                    or row['query_widths'][1:] != [16] * len(row['rounds'])):
                reasons.append(f'{mode}:target_call_contract_changed')
            current = [r['native_progress'] for r in row['rounds']]
            if progress is not None and progress != current:
                reasons.append(f'{mode}:repeat_acceptance_changed')
            progress = current
            if mode == 'seed' and current != [r['native_progress'] for r in reference['rounds']]:
                reasons.append('seed:native_acceptance_changed')
            if row['recovery_calls'] != (0 if mode == 'native' else len(current)):
                reasons.append(f'{mode}:recovery_call_count_changed')
            expected = len(current) * ({'markov': 15, 'xpress': 4}.get(mode, 0))
            if row['head_operations'] != expected:
                reasons.append(f'{mode}:head_operation_count_changed')
    return {'passed': not reasons, 'reasons': sorted(set(reasons))}


def run_matrix(engine, rows, output):
    """Persist every complete/failed call before evaluating any quality gate."""
    output = Path(output)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Need distinct nonempty correctness requests')
    findings = []
    with (output / 'calls.jsonl').open('x', encoding='utf-8') as journal:
        for index, row in enumerate(rows):
            records = []
            for category, repetition in (('warm', 0), ('trial', 0), ('trial', 1)):
                shift = (index + repetition) % len(MODES)
                for mode in MODES[shift:] + MODES[:shift]:
                    try:
                        detailed = category == 'trial' and repetition == 1
                        record = engine.generate(row, mode, detailed=detailed)
                    except Exception as error:
                        record = {'status': 'failed', 'error': f'{type(error).__name__}: {error}'}
                    record.update(id=row['id'], mode=mode, category=category, repetition=repetition,
                                  component_profile=category == 'trial' and repetition == 1,
                                  prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest())
                    journal.write(json.dumps(record) + '\n')
                    journal.flush()
                    records.append(record)
            findings.append({'id': row['id'], **assess(records)})
    return {'scope': 'instrumented correctness only; diagnostic intervals are not throughput evidence',
            'reference': 'native DFlare greedy, not AR or task accuracy',
            'requests': findings, 'calls': len(rows) * 12, 'quality_passed': all(r['passed'] for r in findings),
            'journal_sha256': hashlib.sha256((output / 'calls.jsonl').read_bytes()).hexdigest()}


class LocalEngine:
    def __init__(self, root, args, contract, output):
        from importlib.metadata import version
        import torch
        import transformers
        from .native_imports import load_inference_leaf
        from .static_checkpoint_binding import load_local_recovery
        from .dflare_recovery_bridge import instrument_dflare_source
        self.torch, self.output = torch, output
        if (torch.__version__ != contract['torch_version'] or transformers.__version__ != contract['transformers_version']
                or not torch.cuda.is_available() or contract['gpu_name'] != torch.cuda.get_device_name()):
            raise ValueError('Frozen runtime/GPU identity mismatch')
        (output / 'runtime.json').write_text(json.dumps({'torch': torch.__version__,
            'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name(),
            'cuda': torch.version.cuda, 'dtype': 'bfloat16', 'attention': 'sdpa',
            'python': sys.version,
            'packages': {name: version(name) for name in ('safetensors', 'huggingface-hub', 'numpy')},
            'scope': 'instrumented correctness only'}, indent=2) + '\n', encoding='utf-8')
        lock = json.loads((root / 'repos.lock.yaml').read_text(encoding='utf-8'))
        for record in lock['repositories']:
            if record['name'] not in ('AngelSlim', 'xPress'):
                continue
            cwd = root / record['local_path']
            if (subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cwd, text=True).strip() != record['commit']
                    or subprocess.check_output(['git', 'status', '--porcelain'], cwd=cwd, text=True).strip()):
                raise ValueError('Native checkout must be clean at the locked source revision')
        native = json.loads((root / 'checkpoints.native.lock.json').read_text(encoding='utf-8'))['models']
        identities = json.loads((root / 'experiments/mechanism-integration-identities.json').read_text(encoding='utf-8'))['models']
        target_identity = json.loads((root / 'experiments/static-composition-target-identity.json').read_text(encoding='utf-8'))
        if any((r['repo'], r['revision']) != (native[k]['repo'], native[k]['revision'])
               for k, r in (('target', target_identity), ('dflare', identities['dflare']))):
            raise ValueError('Checkpoint lock and identity audit differ')
        self.bindings = {}
        def preserve_binding(name, value):
            value = json_ready(value)
            self.bindings[name] = value
            with (output / 'binding-journal.jsonl').open('a', encoding='utf-8') as journal:
                journal.write(json.dumps({'component': name, 'binding': value}) + '\n')
                journal.flush()
        preserve_binding('target', verify_snapshot(args.target_dir, target_identity))
        preserve_binding('dflare', verify_snapshot(args.dflare_dir, identities['dflare']))
        self.revision = native['dflare']['revision']
        sys.path.insert(0, str(root / 'third_party/xPress'))
        from refiners.xpress import xpress_par_k_refine
        self.refine = xpress_par_k_refine
        self.heads = {}
        for mode, path, key in (('markov', args.markov_pt, 'xpress_markov'), ('xpress', args.xpress_pt, 'xpress')):
            self.heads[mode], binding = load_local_recovery(path, identities[key], mode=mode,
                applied_backbone_revision=self.revision, vocab_size=151936, hidden_size=4096,
                block_size=16, device='cuda', dtype=torch.bfloat16)
            preserve_binding(mode, binding)
        leaf = load_inference_leaf(root / 'third_party/AngelSlim/angelslim/compressor/speculative/train/models/draft',
                                   'qwen_dflare', '_sllm_static_dflare')
        self.target, target_info = transformers.AutoModelForCausalLM.from_pretrained(
            args.target_dir, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
            use_safetensors=True, output_loading_info=True)
        self.draft, draft_info = leaf.QwenDFlareDraftModel.from_pretrained(
            args.dflare_dir, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
            use_safetensors=True, output_loading_info=True)
        for info in (target_info, draft_info):
            if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
                raise ValueError(f'Incomplete pretrained load: {info}')
        preserve_binding('pretrained_loading_info', {'target': target_info, 'dflare': draft_info})
        self.target.to('cuda').eval(); self.draft.to('cuda').eval()
        if self.draft.block_size != 16 or len(self.draft.target_layer_ids) != 9:
            raise ValueError('Unexpected DFlare feature/block interface')
        instrument_dflare_source(inspect.getsource(inspect.unwrap(self.draft.spec_generate)))
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(args.target_dir, local_files_only=True)
        (output / 'loaded-bindings.json').write_text(json.dumps(self.bindings, indent=2) + '\n', encoding='utf-8')

    def generate(self, row, mode, detailed=False):
        from .dflare_recovery_bridge import DFlareRecoveryContext, StaticRecoveryStage
        from .native_round_trace import NativeRoundTrace
        torch = self.torch
        text = self.tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids.to('cuda')
        stage = None if mode == 'native' else StaticRecoveryStage(mode, backbone_revision=self.revision,
            head_revision=self.bindings[mode]['checkpoint_revision'] if mode in self.heads else None,
            head=self.heads.get(mode), native_refine=self.refine, research_only=mode in self.heads)
        widths, operations = [], []
        head_hook = None
        if mode in self.heads:
            observed = self.heads[mode].markov_w2 if mode == 'markov' else self.heads[mode]
            head_hook = observed.register_forward_hook(lambda *args: operations.append(1))
        trace = NativeRoundTrace(self.draft, self.target, torch, 16, inputs.shape[1], 'dflare', components=detailed)
        tokens = None
        failure = None
        started = time.perf_counter()
        try:
            with torch.inference_mode(), trace:
                def observe(original):
                    def call(*args, **kwargs):
                        ids = args[0] if args else kwargs['input_ids']
                        widths.append(ids.shape[1])
                        return original(*args, **kwargs)
                    return call
                trace.patch(self.target, 'forward', observe)
                if stage is not None and detailed:
                    trace.recorder.wrap(stage, '__call__', 'dependency_recovery')
                context = DFlareRecoveryContext(self.draft, stage) if stage is not None else nullcontext()
                with context:
                    if stage is not None and not (self.output / f'patched-{mode}.py').exists():
                        (self.output / f'patched-{mode}.py').write_bytes(context.source.encode())
                        (self.output / f'bridge-{mode}.json').write_text(json.dumps(context.provenance, indent=2) + '\n', encoding='utf-8')
                    tokens = self.draft.spec_generate(self.target, inputs, 512, [self.tokenizer.eos_token_id], 0.)
        except Exception as error:
            failure = f'{type(error).__name__}: {error}'
        finally:
            elapsed = time.perf_counter() - started
            if head_hook is not None:
                head_hook.remove()
        # Preserve raw tokens/events before any derived diagnostic validation.
        record = {'status': 'ok', 'tokens': tokens[0].tolist() if tokens is not None else [], 'input_tokens': inputs.shape[1],
                  'query_widths': widths, 'recovery_calls': stage.calls if stage else 0,
                  'head_operations': len(operations), 'stages': trace.recorder.rows,
                  'diagnostic_generate_seconds': elapsed,
                  'memory_scope': 'component diagnostic Torch allocations; all heads jointly resident',
                  'scope': 'synchronized diagnostic; no TPS or speedup conclusion'}
        if failure is not None:
            return record | {'status': 'failed', 'error': failure, 'rounds': trace.rounds}
        try:
            response = SimpleNamespace(acceptance_lengths=[r['native_progress'] for r in trace.rounds],
                                       num_output_tokens=tokens.shape[1] - inputs.shape[1])
            record['rounds'] = trace.finish(response)
        except Exception as error:
            record.update(status='failed', rounds=trace.rounds, error=f'{type(error).__name__}: {error}')
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--target-dir', type=Path)
    parser.add_argument('--dflare-dir', type=Path)
    parser.add_argument('--markov-pt', type=Path)
    parser.add_argument('--xpress-pt', type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    protocol = verify_protocol_binding(root, args.protocol, args.contract)
    contract, plan, rows = preflight(root, args.contract)
    if args.preflight_only:
        print(json.dumps({'requests': len(rows), 'ids': [r['id'] for r in rows], 'scope': 'no model load/GPU'}))
        return
    if any(getattr(args, key) is None for key in ('output', 'target_dir', 'dflare_dir', 'markov_pt', 'xpress_pt')):
        parser.error('Execution requires all four local model paths and a new output directory')
    if not args.output.resolve().is_relative_to((root / 'results/runs').resolve()):
        raise ValueError('Raw output must stay in results/runs')
    args.output.mkdir(parents=True, exist_ok=False)
    status = {'status': 'started', 'scope': 'static composition correctness only', 'gpu_performance_claim': False}
    (args.output / 'contract.json').write_bytes(args.contract.read_bytes())
    (args.output / 'protocol.json').write_bytes(args.protocol.read_bytes())
    (args.output / 'cohort-selection.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    (args.output / 'original-selection.json').write_bytes((root / contract['cohort_plan']).read_bytes())
    for name in INPUTS:
        destination = args.output / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((root / name).read_bytes())
    try:
        engine = LocalEngine(root, args, contract, args.output)
        result = run_matrix(engine, rows, args.output)
        (args.output / 'quality.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        status.update(status='completed', quality_passed=result['quality_passed'], calls=result['calls'])
    except Exception as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        (args.output / 'status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
