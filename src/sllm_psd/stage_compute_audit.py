"""Separate eager diagnostics: supported-operation FLOPs and nested stage spans.

Counts logical arithmetic from executed dispatcher operators, not GPU instruction
counts. Unsupported elementwise/selection/cache work is explicitly not zero cost.
Never enter this context during normal speed samples.
"""
from collections import Counter
from contextlib import contextmanager
import time


class StageComputeAudit:
    def __init__(self, torch, *, synchronize=False):
        from torch.utils.flop_counter import FlopCounterMode, flop_registry
        self.torch = torch
        self.counter = FlopCounterMode(display=False)
        self.registry = sorted(str(op) for op in flop_registry)
        self.synchronize = synchronize
        self.rows, self.stack, self.patches = [], [], []
        self.target_calls = 0
        self.inside_target = False

    @contextmanager
    def span(self, stage):
        if self.synchronize:
            self.torch.cuda.synchronize()
        row = dict(span_id=len(self.rows), parent_id=self.stack[-1]['span_id'] if self.stack else None,
                   stage=stage, completed=False)
        self.rows.append(row)
        self.stack.append(row)
        before = self.counter.get_total_flops()
        allocated = self.torch.cuda.memory_allocated() if self.torch.cuda.is_available() else None
        started = time.perf_counter()
        try:
            yield
            row['completed'] = True
        finally:
            if self.synchronize:
                self.torch.cuda.synchronize()
            row.update(inclusive_supported_flops=self.counter.get_total_flops()-before,
                       diagnostic_wall_ms=(time.perf_counter()-started)*1000,
                       allocated_bytes_before=allocated,
                       allocated_bytes_after=self.torch.cuda.memory_allocated() if allocated is not None else None)
            self.stack.pop()

    def wrap(self, obj, name, stage):
        original = getattr(obj, name)
        def call(*args, **kwargs):
            label = stage() if callable(stage) else stage
            with self.span(label):
                return original(*args, **kwargs)
        self.patches.append((obj, name, original))
        setattr(obj, name, call)

    def wrap_target(self, target):
        original = target.forward
        def call(*args, **kwargs):
            label = 'startup.target_prefill' if self.target_calls == 0 else 'V.target_forward'
            self.target_calls += 1
            previous = self.inside_target
            self.inside_target = True
            try:
                with self.span(label):
                    return original(*args, **kwargs)
            finally:
                self.inside_target = previous
        self.patches.append((target, 'forward', original))
        target.forward = call

    def finish(self):
        children = Counter()
        for row in self.rows:
            if row['parent_id'] is not None:
                children[row['parent_id']] += row['inclusive_supported_flops']
        totals = Counter()
        for row in self.rows:
            row['exclusive_supported_flops'] = row['inclusive_supported_flops']-children[row['span_id']]
            if row['exclusive_supported_flops'] < 0 or not row['completed']:
                raise ValueError('Incomplete or inconsistent compute span')
            totals[row['stage']] += row['exclusive_supported_flops']
        counted = self.counter.get_total_flops()
        attributed = sum(totals.values())
        if attributed > counted:
            raise ValueError('Double-counted supported FLOPs')
        return dict(spans=self.rows, exclusive_stage_supported_flops=dict(totals),
                    total_supported_flops=counted, unattributed_supported_flops=counted-attributed,
                    supported_operation_counts={str(k):v for k,v in self.counter.get_flop_counts().get('Global', {}).items()},
                    supported_registry=self.registry,
                    exclusions='Elementwise, normalization, indexing, sampling, cache copies and other unregistered ops; no hardware instruction/HBM/energy claim',
                    diagnostic_only=True, timing_scope='synchronized nested wall intervals' if self.synchronize else 'host submission intervals; not stage GPU latency')

    def __enter__(self):
        self.counter.__enter__()
        return self

    def __exit__(self, *error):
        for obj, name, original in reversed(self.patches):
            setattr(obj, name, original)
        self.patches.clear()
        return self.counter.__exit__(*error)


def attach_stages(audit, engine, mode):
    """Instrument original methods only; do not substitute generation algorithms."""
    import sys
    audit.wrap_target(engine.target)
    if mode in ('dspark_b7', 'dflash_b7'):
        evaluator = engine.native_evaluators[mode]
        draft = evaluator.draft_model
        audit.wrap(evaluator, '_propose', 'D.proposal_residual')
        audit.wrap(evaluator, '_init_context', 'startup.context')
        audit.wrap(evaluator, '_update', 'commit.context_update')
        audit.wrap(sys.modules['deepspec.eval.base_evaluator'], 'verify_draft_tokens', 'V.accept_commit_residual')
        for name, label in [('_forward_backbone','D.backbone'),('compute_logits','D.lm_head'),
                            ('sample_draft_tokens','F.markov_sampling'),('predict_confidence_step','V_allocation.confidence')]:
            audit.wrap(draft, name, label if mode == 'dspark_b7' or name != 'sample_draft_tokens' else 'D.token_selection')
    else:
        draft = engine.xpress_draft if mode == 'xpress_r4' else engine.dflash if mode == 'dflash' else engine.draft
        audit.wrap(draft, 'forward', 'D.backbone')
        audit.wrap(engine.target.model.embed_tokens, 'forward', lambda:'V.embedding' if audit.inside_target else 'D.embedding')
        audit.wrap(engine.target.lm_head, 'forward', lambda:'V.lm_head' if audit.inside_target else 'D.lm_head')
        if mode == 'xpress_r4':
            audit.wrap(sys.modules['refiners.xpress'], 'xpress_par_k_refine', 'F.refinement_residual')
            audit.wrap(engine.xpress_head, 'refine_hidden_cache', 'F.hidden_prepare')
            audit.wrap(engine.xpress_head, 'forward', 'F.refinement_pass')
    audit.wrap(sys.modules['transformers'].DynamicCache, 'crop', 'commit.cache_crop')
