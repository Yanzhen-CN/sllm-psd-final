"""Experimental static fusion/proposal/recovery composition; no scheduler or GPU claim.

Native source: Tencent AngelSlim, Apache-2.0, revision in repos.lock.yaml.
Preserve the pinned AngelSlim target/accept/cache loop. Expose full draft hidden
states to one fixed recovery mechanism. Cross-head trained compatibility is
unverified: only an explicitly labelled correctness experiment may use it.
"""
import ast
import hashlib
import inspect
import textwrap
import types


NATIVE_FUNCTION_SHA256 = 'eaa6c9a562d36d07972cde0f05334c4d2376941f028c44340792f01317f59b46'


class StaticRecoveryStage:
    def __init__(self, mode, *, backbone_revision, head_revision=None, head=None,
                 native_refine=None, research_only=False):
        if mode not in ('seed', 'markov', 'xpress'):
            raise ValueError('Unsupported recovery mechanism')
        for revision in (backbone_revision, head_revision):
            if revision is not None and (len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision)):
                raise ValueError('Use full checkpoint revisions')
        if not backbone_revision:
            raise ValueError('Missing backbone identity')
        if mode != 'seed' and (not research_only or head is None or head_revision is None):
            raise ValueError('Cross-head path requires explicit unvalidated correctness scope and head identity')
        if mode == 'xpress' and native_refine is None:
            raise ValueError('Pinned native refinement function required')
        self.mode, self.head, self.native_refine = mode, head, native_refine
        self.calls = 0
        self.provenance = {'backbone_revision': backbone_revision, 'head_revision': head_revision,
                           'mode': mode, 'static_per_generate': True, 'verification': 'native_full_width',
                           'cross_head_training_compatibility': 'unverified' if mode != 'seed' else 'not_applicable',
                           'scope': 'correctness_engineering_only', 'scheduler_enabled': False}

    def __call__(self, hidden, base, anchor, previous):
        import torch
        if (hidden.ndim != 3 or base.ndim != 3 or hidden.shape[0] != 1 or base.shape[0] != 1
                or hidden.shape[1] != base.shape[1] + 1 or base.shape[1] < 1
                or hidden.device != base.device or hidden.dtype != base.dtype
                or anchor.numel() != 1 or previous.numel() != 1
                or anchor.device != base.device or previous.device != base.device):
            raise ValueError('Invalid common proposal/recovery tensor contract')
        if self.mode == 'seed':
            tokens = base.argmax(-1)
        elif self.mode == 'markov':
            tokens, _ = self.head.sample_block_tokens(base, first_prev_token_ids=anchor.reshape(-1),
                                                     hidden_states=None, temperature=0.)
        else:
            # Fixed four-pass native mechanism, not another early-stop experiment.
            tokens = self.native_refine(self.head, hidden, base, anchor, previous, 4,
                                        lambda logits: logits.argmax(-1), lock=False)
        if tokens.shape != base.shape[:2] or tokens.dtype != torch.long or tokens.device != base.device:
            raise ValueError('Recovery output violates proposal token contract')
        self.calls += 1
        return tokens


def instrument_dflare_source(source):
    tree = ast.parse(textwrap.dedent(source))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('Expected one pinned native method')
    function = tree.body[0]
    if hashlib.sha256(ast.unparse(function).encode()).hexdigest() != NATIVE_FUNCTION_SHA256:
        raise ValueError('Pinned DFlare native method changed')
    loop = next(n for n in ast.walk(function) if isinstance(n, ast.While))
    index = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == 'draft_logits')
    forward = loop.body[index].value.args[0].value
    # The original nested forward is executed exactly once. Preserve full block
    # hidden for recovery, with the same 15-position LM projection as native.
    replacement = ast.parse('_sllm_hidden = FORWARD[:, -block_size:, :]\n'
                            'draft_logits = target.lm_head(_sllm_hidden[:, 1:, :])').body
    replacement[0].value.value = forward
    loop.body[index:index + 1] = replacement
    proposal = next(n for n in loop.body if isinstance(n, ast.Assign)
                    and ast.unparse(n.targets[0]) == 'block_output_ids[:, 1:]')
    proposal.value = ast.parse('_sllm_recover(_sllm_hidden, draft_logits, '
                               'block_output_ids[:, 0], output_ids[:, start - 1])', mode='eval').body
    guard = ast.parse("if temperature != 0:\n    raise ValueError('Static recovery bridge is greedy only')").body
    function.body[1:1] = guard
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + '\n'


class DFlareRecoveryContext:
    """Temporary process-local method copy; source checkout remains read-only."""
    def __init__(self, draft, stage):
        self.draft, self.stage = draft, stage

    def __enter__(self):
        self.original = self.draft.spec_generate
        function = inspect.unwrap(self.original)
        self.source = instrument_dflare_source(inspect.getsource(function))
        self.provenance = self.stage.provenance | {
            'native_function_sha256': NATIVE_FUNCTION_SHA256,
            'patched_function_sha256': hashlib.sha256(self.source.encode()).hexdigest(),
            'native_source_commit': '1d9525eb05535258b4f4eb2580b13bc5defa0a2c'}
        # Resolve the bound method so an explicit diagnostic wrapper on this
        # stage can record recovery cost without changing the head mechanism.
        namespace = dict(function.__globals__) | {'_sllm_recover': self.stage.__call__}
        exec(compile(self.source, function.__code__.co_filename + '#static-recovery', 'exec'), namespace)
        self.draft.spec_generate = types.MethodType(namespace[function.__name__], self.draft)
        return self

    def __exit__(self, *error):
        self.draft.spec_generate = self.original
