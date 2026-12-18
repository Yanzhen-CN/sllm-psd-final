"""Bind local static-composition heads to pinned file bytes; never swap backbone.

This loader performs setup only. It downloads nothing, runs no target model,
and does not qualify cross-backbone trained compatibility or performance.
"""
import hashlib
from pathlib import Path


def strict_parameter_load(head, state):
    """Require every learned parameter; reconstruct only native deterministic buffers."""
    import torch
    parameters = dict(head.named_parameters())
    buffers = dict(head.named_buffers())
    if set(parameters) - set(state) or set(state) - set(parameters) - set(buffers):
        raise ValueError('Missing learned weights or unexpected checkpoint entries')
    complete = dict(state)
    for name, parameter in parameters.items():
        value = complete[name]
        if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
            raise ValueError(f'Parameter shape/type mismatch: {name}')
    for name, buffer in buffers.items():
        if name != 'mix.tril':
            raise ValueError(f'Unaudited native buffer: {name}')
        if name in complete and not torch.equal(complete[name].cpu(), buffer.cpu()):
            raise ValueError('Checkpoint changes the deterministic causal mask')
        complete[name] = buffer
    head.load_state_dict(complete, strict=True)


def load_local_recovery(path, record, *, mode, applied_backbone_revision,
                        vocab_size, hidden_size, block_size, device='cpu', dtype=None):
    """Verify the pinned PT bytes before loading its head; ignore draft_state_dict.

    `record` is a reviewed pinned identity record from the repository audit.
    Original PT containers include training args, so deserialize only after the
    exact LFS SHA/size check, from the same open file. Cross-head use remains
    research-only even when file and learned-parameter identities are verified.
    """
    import torch
    if mode not in ('markov', 'xpress'):
        raise ValueError('Only audited recovery head families are supported')
    for revision in (record.get('revision'), applied_backbone_revision):
        if not isinstance(revision, str) or len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
            raise ValueError('Full checkpoint revision required')
    if record.get('status') != 'pinned_public_metadata_verified':
        raise ValueError('Unverified checkpoint identity record')
    config = record['config']
    if (config.get('vocab_size'), config.get('hidden_size'), config.get('block_size')) != (vocab_size, hidden_size, block_size):
        raise ValueError('Head interface differs from its pinned config')
    family = {'xpress': ['Qwen3XPressModel'], 'markov': ['Qwen3DSparkModel']}[mode]
    if config.get('architectures') != family:
        raise ValueError('Pinned checkpoint architecture does not match recovery mode')
    identity = next(f for f in record['files'] if f['name'] == 'refiner_cotrain.pt')
    digest = identity.get('lfs_sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Missing exact LFS digest')
    path = Path(path)
    with path.open('rb') as stream:
        if path.stat().st_size != identity['size_bytes']:
            raise ValueError('Local head checkpoint size mismatch')
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != digest:
            raise ValueError('Local head checkpoint hash mismatch')
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
    args = checkpoint.get('args')
    if args is None or 'draft_state_dict' not in checkpoint:
        raise ValueError('Expected the audited co-training container and training args')
    state = checkpoint['refiner_state_dict']
    if mode == 'xpress':
        from refiners.xpress import _head_kwargs_from_args
        from refiners.xpress_head import XPressRefinerHead
        head = XPressRefinerHead(vocab_size, hidden_size, block_size, **_head_kwargs_from_args(args))
    else:
        from refiners.deepspec.markov_head import VanillaMarkov
        if set(state) != {'w1.weight', 'w2.weight'}:
            raise ValueError('Expected the audited vanilla Markov state')
        head = VanillaMarkov(vocab_size=vocab_size, markov_rank=int(args.markov_rank))
        state = {'markov_w1.weight': state['w1.weight'], 'markov_w2.weight': state['w2.weight']}
    strict_parameter_load(head, state)
    head = head.to(device=device, dtype=dtype or torch.bfloat16).eval()
    head.requires_grad_(False)
    # Keep the native unfused mixer. It avoids silently changing serialized
    # weight identity and is mathematically supported by the native R4 routine.
    provenance = {'repo': record['repo'], 'checkpoint_revision': record['revision'],
                  'local_file': str(path.resolve()), 'file_sha256': actual,
                  'file_size_bytes': identity['size_bytes'], 'mode': mode,
                  'learned_parameters_loaded_strictly': True, 'mixer_folded': False,
                  'co_training_draft_state_ignored': True,
                  'applied_backbone_revision': applied_backbone_revision,
                  'cross_backbone_training_compatibility': 'unverified',
                  'scope': 'local_load_setup_only_no_gpu_quality_or_speed_evidence'}
    return head, provenance
