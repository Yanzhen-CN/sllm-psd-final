"""Load a native inference leaf without importing unrelated training packages."""
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def load_inference_leaf(directory: Path, leaf: str, namespace: str):
    if namespace in sys.modules:
        raise RuntimeError(f'Inference namespace already used: {namespace}')
    package = ModuleType(namespace)
    package.__path__ = [str(directory)]
    package.__package__ = namespace
    package.__spec__ = importlib.machinery.ModuleSpec(namespace, loader=None, is_package=True)
    package.__spec__.submodule_search_locations = package.__path__
    sys.modules[namespace] = package
    name = f'{namespace}.{leaf}'
    spec = importlib.util.spec_from_file_location(name, directory / f'{leaf}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        for key in list(sys.modules):
            if key == namespace or key.startswith(namespace + '.'):
                del sys.modules[key]
        raise
    return module
