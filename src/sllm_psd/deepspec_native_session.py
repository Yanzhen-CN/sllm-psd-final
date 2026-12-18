"""Bind the unchanged native DeepSpec generator to an already loaded target.

No model download, proposal substitution, threshold selection or acceptance patch.
This is preparation for shared-runtime regression; GPU acceptance is a later gate.
"""
import hashlib
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def bind_evaluator(evaluator_type, target, draft, tokenizer, device, method, max_new_tokens=512, *, confidence_threshold=0.):
    if method not in ('dflash', 'dspark') or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
        raise ValueError('Unsupported native method or cap')
    if not math.isfinite(confidence_threshold) or not 0<=confidence_threshold<=1 or (method!='dspark' and confidence_threshold!=0):
        raise ValueError('Invalid native confidence configuration')
    if target.training or draft.training:
        raise ValueError('Native fixed comparison requires eval models')
    if int(draft.block_size) != 7 or int(draft.config.block_size) != 7:
        raise ValueError('Preserve the pinned trained b7 configuration')
    if (draft.markov_head is None) != (method == 'dflash'):
        raise ValueError('Native dependency-head presence differs from selected method')
    if target.config._attn_implementation != 'sdpa' or draft.config._attn_implementation != 'sdpa':
        raise ValueError('Native comparison requires SDPA')
    if any(i >= target.config.num_hidden_layers - 1 for i in draft.target_layer_ids):
        raise ValueError('Native draft must not consume the final target layer')
    evaluator = evaluator_type.__new__(evaluator_type)
    evaluator.device = device
    evaluator.target_model, evaluator.draft_model, evaluator.tokenizer = target, draft, tokenizer
    evaluator.args = SimpleNamespace(max_new_tokens=max_new_tokens, confidence_threshold=float(confidence_threshold), temperature=0.0)
    # Disable calibration collection, not the native confidence computation.
    evaluator.confidence_head_recorder = None
    return evaluator


def require_clean_loading(info):
    if any(info.values()):
        raise ValueError('Native pretrained loading contains missing/unexpected/mismatched/error metadata')


def native_functions(evaluator, base):
    functions = dict(generate=evaluator.generate_one_sample, propose=evaluator._propose,
        update=evaluator._update, backbone=evaluator.draft_model._forward_backbone,
        logits=evaluator.draft_model.compute_logits, sampling=evaluator.draft_model.sample_draft_tokens,
        native_loop=base.generate_decoding_sample, native_verify=base.verify_draft_tokens)
    return {name: hashlib.sha256(inspect.getsource(fn).replace('\r\n', '\n').encode()).hexdigest()
            for name, fn in functions.items()}


def load_shared_native(root, method, draft_dir, target, tokenizer, device, target_binding, max_new_tokens=512):
    """Load only the verified native draft; reuse the original shared target object."""
    from .static_composition_run import json_ready, verify_snapshot
    import torch
    root = Path(root).resolve()
    source_lock = json.loads((root / 'repos.lock.yaml').read_text(encoding='utf-8'))
    source = next(r for r in source_lock['repositories'] if r['name'] == 'DeepSpec')
    upstream = (root / source['local_path']).resolve()
    if not upstream.is_relative_to(root):
        raise ValueError('Native source must be in project checkout')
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
    binding.update(loading_info=json_ready(info), source_commit=actual, native_function_sha256=native_functions(evaluator, base),
        target_binding=target_binding, trained_block_size=7, confidence_threshold=0.0,
        confidence_collection=False, confidence_computation='native unchanged; threshold zero does not imply free scoring',
        scope='Shared-target native evaluator; no GPU regression or speed claim from binding alone')
    return evaluator, binding
