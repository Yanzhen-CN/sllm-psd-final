"""R24 source-layout recovery; reuse R23's unchanged matrix and generation."""
import json
from unittest.mock import patch

from . import expanded_profile as original
from .integration_profile import IntegrationEngine

INPUTS = original.INPUTS + ('src/sllm_psd/deepspec_native_session_recovery.py',
    'src/sllm_psd/expanded_profile_recovery.py', 'scripts/insomnia_expanded_assets_recovery.sbatch',
    'scripts/insomnia_expanded_profile_recovery.sbatch')


class RecoveredEngine(original.ExpandedEngine):
    def __init__(self, root, args, contract, output):
        import torch
        if torch.cuda.device_count() != 1: raise ValueError('Expose exactly one allocated GPU')
        IntegrationEngine.__init__(self, root, args, contract, output)
        from .deepspec_native_session_recovery import load_shared_native
        self.native_evaluators = {}
        for method in ('dflash', 'dspark'):
            evaluator, binding = load_shared_native(root, method, getattr(args, method + '_b7_dir'),
                self.target, self.tokenizer, 'cuda', self.bindings['target'])
            self.native_evaluators[method + '_b7'] = evaluator
            self.bindings[method + '_b7'] = binding
        (output / 'expanded-loaded-bindings.json').write_text(json.dumps(self.bindings, indent=2) + '\n')
        self.args = args


def main():
    # Explicit registered setup override; native inference functions are inherited.
    with patch.object(original, 'INPUTS', INPUTS), patch.object(original, 'ExpandedEngine', RecoveredEngine):
        original.main()


if __name__ == '__main__': main()
