"""Bind independent Target gates and timings to identical implementation bytes."""
import hashlib
from pathlib import Path

MODULES=('independent_dispatch','independent_native_workers','eager_concurrent_target',
         'concurrent_target_regression','batched_native_phases','batched_draft_forward',
         'native_class_workers','native_verification_batch','native_phase_backend',
         'native_request_backend','native_block_session','request_target','scheduler_package')


def implementation_identity(root):
    root=Path(root).resolve()
    import importlib
    result={}
    for name in MODULES:
        module=importlib.import_module('sllm_psd.'+name)
        actual=Path(module.__file__).resolve()
        expected=root/'src/sllm_psd'/f'{name}.py'
        if actual!=expected:
            raise ValueError('Imported implementation is outside the requested frozen root: '+name)
        result[name]=hashlib.sha256(actual.read_bytes()).hexdigest()
    return result
