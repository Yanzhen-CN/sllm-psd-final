"""Run the original and shared DeepSpec generators under the same stop policy."""
import json
from unittest.mock import patch

from . import expanded_profile, native_regression
from .expanded_profile_recovery import INPUTS as RECOVERY_INPUTS, RecoveredEngine

INPUTS = RECOVERY_INPUTS + (
    'src/sllm_psd/expanded_profile_common_stop.py',
    'scripts/insomnia_expanded_profile_common_stop.sbatch',
)
STOP_POLICY = {
    'stock_deepspec_stop_ids': [151645, 151643],
    'controlled_stop_ids': [151645],
}


def controlled_stops(stock_stops, tokenizer_eos):
    if (list(stock_stops) != STOP_POLICY['stock_deepspec_stop_ids']
            or [tokenizer_eos] != STOP_POLICY['controlled_stop_ids']):
        raise ValueError('Stop IDs differ from the frozen comparison policy')
    return [tokenizer_eos]


def run_regression(engine, rows, output):
    from deepspec.eval import base_evaluator

    resolve_stock_stops = base_evaluator.resolve_stop_token_ids

    def resolve_controlled_stops(model, tokenizer):
        stock = resolve_stock_stops(model, tokenizer)
        stops = controlled_stops(stock, engine.tokenizer.eos_token_id)
        if tokenizer.eos_token_id != stops[0]:
            raise ValueError('Original tokenizer EOS differs from shared tokenizer EOS')
        (output / 'native-stop-policy.json').write_text(
            json.dumps(STOP_POLICY, indent=2) + '\n', encoding='utf-8')
        return stops

    with patch.object(base_evaluator, 'resolve_stop_token_ids', resolve_controlled_stops):
        return original_regression(engine, rows, output)


original_regression = native_regression.run_regression


def main():
    with (patch.object(expanded_profile, 'INPUTS', INPUTS),
          patch.object(expanded_profile, 'ExpandedEngine', RecoveredEngine),
          patch.object(native_regression, 'run_regression', run_regression)):
        expanded_profile.main()


if __name__ == '__main__':
    main()
