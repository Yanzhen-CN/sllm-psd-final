"""Synchronized nested wall-time diagnostics around unmodified native methods.

Every boundary synchronizes CUDA. These records explain components; they must
never be substituted for uninstrumented throughput or GPU kernel utilization.
"""
from contextlib import contextmanager
import sys
import time


class SynchronizedSpans:
    def __init__(self, torch):
        self.torch = torch
        self.rows, self.stack, self.patches = [], [], []
        self.round = -1
        self.prefix_tokens = None

    def wrap(self, obj, attribute, stage, starts_round=False):
        original = getattr(obj, attribute)

        def measured(*args, **kwargs):
            if starts_round:
                self.round += 1
                self.prefix_tokens = int(kwargs['start'])
            label = stage(self) if callable(stage) else stage
            self.torch.cuda.synchronize()
            row = {'span_id': len(self.rows),
                   'parent_id': self.stack[-1]['span_id'] if self.stack else None,
                   'stage': label, 'round': self.round, 'prefix_tokens': self.prefix_tokens,
                   'allocated_bytes_before': self.torch.cuda.memory_allocated(),
                   'completed': False}
            self.rows.append(row)
            self.stack.append(row)
            started = time.perf_counter()
            try:
                result = original(*args, **kwargs)
                if starts_round:
                    row['retained_proposals'] = int(result.draft_token_count)
                if label == 'verification':
                    row['accepted_proposals'] = int(result.accepted_draft_tokens)
                    row['terminated_by_stop_token'] = bool(result.terminated_by_stop_token)
                row['completed'] = True
                return result
            finally:
                try:
                    self.torch.cuda.synchronize()
                    row['inclusive_wall_ms'] = (time.perf_counter() - started) * 1000
                    row['allocated_bytes_after'] = self.torch.cuda.memory_allocated()
                finally:
                    self.stack.pop()

        self.patches.append((obj, attribute, original))
        setattr(obj, attribute, measured)

    def finish(self):
        children = {}
        for row in self.rows:
            parent = row['parent_id']
            if parent is not None:
                children[parent] = children.get(parent, 0) + row['inclusive_wall_ms']
        for row in self.rows:
            # Residual includes Python, allocation, unlabelled operations and
            # instrumentation. It is not exclusive GPU kernel time.
            row['residual_wall_ms'] = max(0, row['inclusive_wall_ms'] - children.get(row['span_id'], 0))
        return self.rows

    def restore(self):
        for obj, attribute, original in reversed(self.patches):
            setattr(obj, attribute, original)
        self.patches.clear()


class CudaEventSpans(SynchronizedSpans):
    """Nested stream intervals, resolved after the request, no per-child sync."""
    def __init__(self, torch):
        super().__init__(torch)
        self.events = []

    def wrap(self, obj, attribute, stage, starts_round=False):
        if starts_round:
            raise ValueError('Round tracking is external for event spans')
        original = getattr(obj, attribute)

        def measured(*args, **kwargs):
            row = {'span_id': len(self.rows),
                   'parent_id': self.stack[-1]['span_id'] if self.stack else None,
                   'stage': stage(self) if callable(stage) else stage,
                   'round': self.round, 'prefix_tokens': self.prefix_tokens,
                   'allocated_bytes_before': self.torch.cuda.memory_allocated(), 'completed': False}
            begin = self.torch.cuda.Event(enable_timing=True)
            end = self.torch.cuda.Event(enable_timing=True)
            self.rows.append(row)
            self.events.append((begin, end))
            self.stack.append(row)
            started = time.perf_counter()
            begin.record()
            try:
                result = original(*args, **kwargs)
                row['completed'] = True
                return result
            finally:
                try:
                    end.record()
                    row['inclusive_wall_ms'] = (time.perf_counter() - started) * 1000
                    row['allocated_bytes_after'] = self.torch.cuda.memory_allocated()
                finally:
                    self.stack.pop()
        self.patches.append((obj, attribute, original))
        setattr(obj, attribute, measured)

    def finish(self):
        super().finish()
        for row, (begin, end) in zip(self.rows, self.events):
            row['cuda_stream_interval_ms'] = begin.elapsed_time(end)
        children = {}
        for row in self.rows:
            if row['parent_id'] is not None:
                key = row['parent_id']
                children[key] = children.get(key, 0) + row['cuda_stream_interval_ms']
        for row in self.rows:
            row['residual_cuda_stream_ms'] = max(0, row['cuda_stream_interval_ms'] - children.get(row['span_id'], 0))
        return self.rows


@contextmanager
def detailed_decode_trace(evaluator, torch):
    recorder = SynchronizedSpans(torch)
    try:
        recorder.wrap(evaluator, '_propose', 'proposal', starts_round=True)
        recorder.wrap(evaluator, '_init_context', 'initial_context')
        recorder.wrap(evaluator, '_update', 'next_context_update')
        base = sys.modules['deepspec.eval.base_evaluator']
        recorder.wrap(base, 'verify_draft_tokens', 'verification')
        recorder.wrap(evaluator.target_model, 'forward',
            lambda r: 'target_verify_forward' if any(s['stage'] == 'verification' for s in r.stack) else 'target_prefill')
        for name, stage in [('logits_to_probs', 'target_probability_transform'),
                            ('gather_token_probs', 'acceptance_probability_gather'),
                            ('sample_residual', 'rejection_correction_sample'),
                            ('sample_from_probs', 'target_token_sample')]:
            recorder.wrap(base, name, stage)
        draft = evaluator.draft_model
        for name, stage in [('_forward_backbone', 'draft_backbone'), ('compute_logits', 'draft_lm_head'),
                            ('sample_draft_tokens', 'dependency_sampling'),
                            ('predict_confidence_step', 'confidence_head')]:
            recorder.wrap(draft, name, stage)
        recorder.wrap(draft.fc, 'forward', 'context_projection')
        recorder.wrap(draft.hidden_norm, 'forward', 'context_normalization')
        for index, layer in enumerate(draft.layers):
            recorder.wrap(layer, 'forward', f'draft_layer_{index}')
            recorder.wrap(layer.self_attn, 'forward', f'draft_attention_{index}')
            recorder.wrap(layer.mlp, 'forward', f'draft_mlp_{index}')
        ops = sys.modules['deepspec.eval.dspark.draft_ops']
        recorder.wrap(ops, '_confident_prefix_length', 'confidence_prefix_selection')
        recorder.wrap(ops, 'logits_to_probs', 'draft_probability_transform')
        native = sys.modules['deepspec.eval.dspark.evaluator']
        recorder.wrap(native, 'extract_context_feature', 'confirmed_feature_extract')
        recorder.wrap(sys.modules['transformers'].DynamicCache, 'crop', 'cache_crop')
        yield recorder.rows
    finally:
        recorder.restore()
        recorder.finish()
