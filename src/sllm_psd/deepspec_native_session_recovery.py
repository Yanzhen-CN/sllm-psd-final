"""Explicit recovery of native source policy for isolated read-only deployments.

No weights, native generation or math changes. The trusted shared source root is
derived from the launcher's declared project results symlink; Git identity and
cleanliness remain mandatory. R23's original module remains unmodified.
"""
import json
from pathlib import Path
import subprocess
import sys

from .deepspec_native_session import bind_evaluator, native_functions, require_clean_loading


def resolve_source(root, relative):
    root = Path(root).resolve(); relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Source lock must use a project-relative path')
    results = root / 'results/runs'
    if results.is_symlink() and (results.resolve().name != 'runs' or results.resolve().parent.name != 'results'):
        raise ValueError('Shared results link must identify project/results/runs')
    project = results.resolve().parent.parent if results.is_symlink() else root
    upstream = (root / relative).resolve()
    if upstream != (project / relative).resolve():
        raise ValueError('Native source differs from declared project source')
    return upstream, project


def load_shared_native(root, method, draft_dir, target, tokenizer, device, target_binding, max_new_tokens=512):
    """Load only the verified native draft; reuse the original shared target object."""
    from .static_composition_run import json_ready, verify_snapshot
    import torch
    root = Path(root).resolve()
    source_lock = json.loads((root / 'repos.lock.yaml').read_text(encoding='utf-8'))
    source = next(r for r in source_lock['repositories'] if r['name'] == 'DeepSpec')
    upstream, shared_project = resolve_source(root, source['local_path'])
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=upstream, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=upstream, text=True).strip()
    if actual != source['commit'] or dirty:
        raise ValueError('Need the clean pinned native source')
    for name, module in tuple(sys.modules.items()):
        if name == 'deepspec' or name.startswith('deepspec.'):
            path = getattr(module, '__file__', None)
            if path and not Path(path).resolve().is_relative_to(upstream):
                raise ValueError('A different DeepSpec source is already imported')
    model_lock = json.loads((root / 'checkpoints.deepspec.lock.json').read_text(encoding='utf-8'))['models']
    if method not in ('dflash', 'dspark'):
        raise ValueError('Unknown native method')
    identities = json.loads((root / 'experiments/deepspec-native-b7-identities.json').read_text(encoding='utf-8'))['models']
    record = identities[method]
    if any(record[k] != model_lock[method][k] for k in ('repo', 'revision')):
        raise ValueError('Native identity and model lock differ')
    if any(target_binding.get(k) != model_lock['target'][k] for k in ('repo', 'revision')):
        raise ValueError('Shared target identity differs from original native target')
    binding = verify_snapshot(draft_dir, record)
    sys.path.insert(0, str(upstream))
    from deepspec.eval import base_evaluator as base
    from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator
    model, info = Qwen3DSparkEvaluator.draft_model_cls.from_pretrained(str(draft_dir),
        dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
        use_safetensors=True, output_loading_info=True)
    require_clean_loading(info)
    draft = model.to(device).eval()
    evaluator = bind_evaluator(Qwen3DSparkEvaluator, target, draft, tokenizer, device, method, max_new_tokens)
    binding.update(loading_info=json_ready(info), source_commit=actual, source_root=str(upstream), shared_project=str(shared_project), native_function_sha256=native_functions(evaluator, base),
        target_binding=target_binding, trained_block_size=7, confidence_threshold=0.0,
        confidence_collection=False, confidence_computation='native unchanged; threshold zero does not imply free scoring',
        scope='Shared-target native evaluator; no GPU regression or speed claim from binding alone')
    return evaluator, binding
