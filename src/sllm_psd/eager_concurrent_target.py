"""Lock-free forwarding for the source-audited, eager frozen Qwen3 target only.

Transformers 5.10.2 uses ContextVar collectors and installs output hooks once.
Do not apply this to other versions, compiled models, dynamic RoPE, training,
shared request KV, or concurrently constructed native sessions.
"""
import hashlib
from pathlib import Path

CAPTURE_SHA256 = '65fa93bcfd2314d2a680c08c3699773f2ffea44340e85cd0e6392698b83b37bb'
QWEN_SHA256 = 'fbdcfeeb1b54135ca67ba7df924da92f4b264e1252b517eea2de989289ebaeab'


def validate_eager_target(target):
    import torch
    import transformers
    if torch.__version__ != '2.9.1+cu128' or transformers.__version__ != '5.10.2':
        raise ValueError('Concurrent target requires the pinned eager runtime')
    from transformers.utils import output_capturing as capture
    from transformers.models.qwen3 import modeling_qwen3 as qwen
    for module, expected in ((capture,CAPTURE_SHA256),(qwen,QWEN_SHA256)):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ValueError('Concurrent target source differs from audited runtime')
    if type(target) is not qwen.Qwen3ForCausalLM or any(m.training for m in target.modules()):
        raise ValueError('Frozen eval Qwen3 target required')
    if target.model.rotary_emb.rope_type != 'default':
        raise ValueError('Dynamic rotary state is not audited for concurrent calls')
    if torch.compiler.is_compiling() or capture._active_collector.compiling:
        raise ValueError('Compiled output capture is not context-safe')
    if any(getattr(m,'_compiled_call_impl',None) is not None or hasattr(m,'_orig_mod') for m in target.modules()):
        raise ValueError('Use eager modules without compiled wrappers')
    # Install before any worker starts. Per-call collectors remain native.
    # Qwen3Model.forward owns @capture_outputs, NOT Qwen3ForCausalLM.forward.
    # Priming the outer CausalLM would recursively reinstall already warmed
    # inner hooks in this runtime and duplicate the feature tuple.
    capture.maybe_install_capturing_hooks(target.model)
    return dict(torch=torch.__version__,transformers=transformers.__version__,
                capture_sha256=CAPTURE_SHA256,qwen_sha256=QWEN_SHA256,
                context_local_hidden_states=True,target_enqueue_lock=False,
                hooks_installed_before_workers=True,compile_allowed=False)


class EagerConcurrentTarget:
    """No Python enqueue lock and no stream/device synchronization added.

    Model weights are shared; every call must supply a private request cache.
    All session construction/warmup is serial and precedes concurrent calls.
    Certification is source compatibility, not a GPU correctness/performance pass.
    """
    def __init__(self,target):
        self.certification = validate_eager_target(target)
        self.target = target
        self._forward = target.forward

    def __getattr__(self,name):
        return getattr(self.target,name)

    def __call__(self,*args,**kwargs):
        if self.target.forward != self._forward:
            raise RuntimeError('Shared target forward changed during independent execution')
        if kwargs.get('past_key_values') is None or kwargs.get('output_hidden_states') is not True:
            raise ValueError('Independent native verification needs private KV and real hidden states')
        return self.target(*args,**kwargs)
