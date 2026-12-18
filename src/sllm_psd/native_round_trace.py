"""Paired drafter/verifier diagnostics for native xPress and AngelSlim loops.

Boundary hooks only: no replacement generation, acceptance or cache algorithm.
Round boundaries synchronize; children use CUDA events resolved after the
request. Neither interval is uninstrumented latency or GPU busy utilization.
"""
import sys
import time

from .decode_trace import CudaEventSpans


class NativeRoundTrace:
    def __init__(self, draft, target, torch, block_size, input_tokens, engine, refiner=None, components=True):
        self.draft, self.target, self.torch = draft, target, torch
        self.block_size, self.input_tokens, self.engine = block_size, input_tokens, engine
        self.refiner = refiner
        self.components = components
        self.recorder = CudaEventSpans(torch)
        self.rounds = []
        self.target_cache = None
        self.inside_target = False
        self.prefilled = False
        self.ended = None

    def patch(self, obj, attr, factory):
        original = getattr(obj, attr)
        self.recorder.patches.append((obj, attr, original))
        setattr(obj, attr, factory(original))

    def begin_round(self):
        self.torch.cuda.synchronize()
        now = time.perf_counter()
        if self.rounds:
            previous = self.rounds[-1]
            if 'commit_ended' not in previous:
                raise RuntimeError('Previous native round has no target-cache commit')
            previous['update_and_next_preparation_ms'] = (now - previous['commit_ended']) * 1000
        if self.target_cache is None:
            raise RuntimeError('Draft observed before target prefill')
        prefix = int(self.target_cache.get_seq_length())
        self.recorder.round += 1
        self.recorder.prefix_tokens = prefix
        self.torch.cuda.reset_peak_memory_stats()
        self.rounds.append({'round': self.recorder.round, 'prefix_tokens': prefix,
            'position': prefix - self.input_tokens, 'proposed_tokens': self.block_size - 1,
            'first_draft_round': self.recorder.round == 0,
            'allocated_before_draft_bytes': self.torch.cuda.memory_allocated(),
            'draft_started': now})

    def target_boundary(self, original):
        def run(*args, **kwargs):
            self.torch.cuda.synchronize()
            prefill = not self.prefilled
            if prefill:
                self.target_cache = kwargs['past_key_values']
            else:
                if not self.rounds:
                    raise RuntimeError('Verification without a paired draft')
                row = self.rounds[-1]
                now = time.perf_counter()
                row['draft_path_ms'] = (now - row['draft_started']) * 1000
                row['verify_started'] = now
                row['draft_peak_allocated_bytes'] = self.torch.cuda.max_memory_allocated()
                row['allocated_before_verify_bytes'] = self.torch.cuda.memory_allocated()
                self.torch.cuda.reset_peak_memory_stats()
            self.inside_target = True
            try:
                result = original(*args, **kwargs)
                self.torch.cuda.synchronize()
                if not prefill:
                    row['verify_ended'] = time.perf_counter()
                    row['target_forward_ms'] = (row['verify_ended'] - row['verify_started']) * 1000
                    row['verify_peak_allocated_bytes'] = self.torch.cuda.max_memory_allocated()
                    row['reserved_after_verify_bytes'] = self.torch.cuda.memory_reserved()
                self.prefilled = True
                return result
            finally:
                self.inside_target = False
        return run

    def embedding_boundary(self, original):
        def run(*args, **kwargs):
            if not self.inside_target:
                self.begin_round()
            return original(*args, **kwargs)
        return run

    def crop_boundary(self, original):
        def run(cache, *args, **kwargs):
            result = original(cache, *args, **kwargs)
            if cache is self.target_cache and self.rounds:
                self.torch.cuda.synchronize()
                row = self.rounds[-1]
                if 'verify_ended' not in row or 'commit_ended' in row:
                    raise RuntimeError('Unexpected native target cache crop')
                row['commit_ended'] = time.perf_counter()
                row['accept_commit_ms'] = (row['commit_ended'] - row['verify_ended']) * 1000
                row['native_progress'] = int(cache.get_seq_length()) - row['prefix_tokens']
            return result
        return run

    def __enter__(self):
        r = self.recorder
        try:
            if not self.components:
                self.patch(self.target, 'forward', self.target_boundary)
                self.patch(self.target.model.embed_tokens, 'forward', self.embedding_boundary)
                self.patch(sys.modules['transformers'].DynamicCache, 'crop', self.crop_boundary)
                return self
            r.wrap(self.target, 'forward', lambda _: 'target_prefill' if not self.prefilled else 'target_verify_forward')
            self.patch(self.target, 'forward', self.target_boundary)
            r.wrap(self.target.model.embed_tokens, 'forward',
                   lambda _: 'target_embedding' if self.inside_target else 'draft_embedding')
            self.patch(self.target.model.embed_tokens, 'forward', self.embedding_boundary)
            r.wrap(self.target.lm_head, 'forward',
                   lambda _: 'target_lm_head' if self.inside_target else 'draft_lm_head')
            r.wrap(self.draft, 'forward', 'draft_backbone')
            for index, layer in enumerate(self.draft.layers):
                r.wrap(layer, 'forward', f'draft_layer_{index}')
                r.wrap(layer.self_attn, 'forward', f'draft_attention_{index}')
                r.wrap(layer.mlp, 'forward', f'draft_mlp_{index}')
            cache = sys.modules['transformers'].DynamicCache
            r.wrap(cache, 'crop', 'cache_crop')
            self.patch(cache, 'crop', self.crop_boundary)
            if self.engine == 'xpress':
                module = sys.modules['model.dflash']
                r.wrap(module, 'extract_context_feature', 'confirmed_feature_extract')
                r.wrap(module, 'sample', 'token_selection')
                if self.refiner is not None:
                    r.wrap(sys.modules['refiners.xpress'], 'xpress_par_k_refine', 'refinement')
                    r.wrap(self.refiner, 'forward', 'refinement_pass')
            return self
        except BaseException:
            r.restore()
            raise

    def __exit__(self, *error):
        try:
            self.torch.cuda.synchronize()
            self.ended = time.perf_counter()
        finally:
            self.recorder.restore()
            self.recorder.finish()

    def finish(self, response):
        progress = [int(v) for v in response.acceptance_lengths]
        if len(progress) != len(self.rounds):
            raise RuntimeError('Native progress and paired round counts disagree')
        length = int(response.num_output_tokens)
        output = []
        for index, row in enumerate(self.rounds):
            if row.get('native_progress') != progress[index]:
                raise RuntimeError('Native accepted progress disagrees with target cache')
            if not 1 <= progress[index] <= self.block_size:
                raise RuntimeError('Native progress outside block capacity')
            clean = {k: v for k, v in row.items() if not k.endswith('_started') and not k.endswith('_ended')}
            clean['clipped_progress'] = max(0, min(progress[index], length - row['position'] - 1))
            clean['accepted_proposals_before_output_trim'] = progress[index] - 1
            clean['unused_verified_positions_before_output_trim'] = row['proposed_tokens'] - (progress[index] - 1)
            if index == len(self.rounds) - 1:
                clean['terminal_tail_ms'] = (self.ended - row['commit_ended']) * 1000
            clean['draft_plus_target_ms_per_token'] = ((row['draft_path_ms'] + row['target_forward_ms']) /
                clean['clipped_progress']) if clean['clipped_progress'] else None
            clean['scope'] = 'draft embedding entry to target entry; target forward; accept+commit; synchronized diagnostic'
            clean['measurement_level'] = 'component_events' if self.components else 'minimal_round_boundaries'
            output.append(clean)
        if sum(r['clipped_progress'] for r in output) != max(0, length - 1):
            raise RuntimeError('Paired progress does not cover saved generation after the initial anchor')
        return output
