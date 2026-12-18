"""Separate synchronized native diagnostics; never installed for normal timing.

Preserves native proposal, verify, EOS, bonus and cache algorithms. The verify
parent is split around the actual target call; remaining logic is not pure CPU
or launch time. All numbers include diagnostic perturbation.
"""
import time


class DeepSpecNativeTrace:
    def __init__(self, evaluator, base, cache_type, torch, input_tokens):
        self.evaluator, self.base, self.cache_type, self.torch = evaluator, base, cache_type, torch
        self.input_tokens = input_tokens
        self.rounds, self.patches, self.prefill = [], [], []
        self.target_cache = None
        self.inside_verify = False
        self.ended = None

    def now(self):
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def patch(self, obj, name, factory):
        original = getattr(obj, name)
        self.patches.append((obj, name, original))
        setattr(obj, name, factory(original))

    def restore(self):
        while self.patches:
            obj, name, original = self.patches.pop()
            setattr(obj, name, original)

    def proposal(self, original):
        def call(**kwargs):
            started = self.now()
            if self.rounds:
                previous = self.rounds[-1]
                if '_commit_ended' not in previous:
                    raise RuntimeError('Next proposal before native target-cache commit')
                previous['update_and_next_preparation_ms'] = (started - previous['_commit_ended']) * 1000
            prefix = int(kwargs['start'])
            row = dict(round=len(self.rounds), prefix_tokens=prefix, position=prefix - self.input_tokens)
            self.rounds.append(row)
            result = original(**kwargs)
            row['draft_path_ms'] = (self.now() - started) * 1000
            row['proposed_tokens'] = int(result.draft_token_count)
            row['proposal_query_width'] = int(result.verify_input_ids.shape[1])
            return result
        return call

    def target(self, original):
        def call(*args, **kwargs):
            inputs = kwargs.get('input_ids', args[0] if args else None)
            width = int(inputs.shape[1])
            started = self.now()
            if not self.inside_verify:
                if self.target_cache is not None:
                    raise RuntimeError('Unexpected native target call outside verification')
                self.target_cache = kwargs['past_key_values']
            else:
                row = self.rounds[-1]
                if 'target_forward_ms' in row:
                    raise RuntimeError('Multiple target calls in one verification')
                row['verify_input_preparation_ms'] = (started - row['_verify_started']) * 1000
                row['actual_query_width'] = width
            result = original(*args, **kwargs)
            ended = self.now()
            if self.inside_verify:
                row['target_forward_ms'] = (ended - started) * 1000
                row['_target_ended'] = ended
            else:
                self.prefill.append(dict(query_width=width, wall_ms=(ended - started) * 1000))
            return result
        return call

    def verify(self, original):
        def call(**kwargs):
            row = self.rounds[-1]
            row['_verify_started'] = self.now()
            self.inside_verify = True
            try:
                result = original(**kwargs)
                ended = self.now()
            finally:
                self.inside_verify = False
            if '_target_ended' not in row:
                raise RuntimeError('Native verification did not call target')
            row['verify_probability_accept_sample_ms'] = (ended - row['_target_ended']) * 1000
            row['_verify_ended'] = ended
            row['accepted_proposals_before_output_trim'] = int(result.accepted_draft_tokens)
            row['effective_proposals_after_eos'] = int(result.effective_proposal_length)
            row['terminated_by_stop_token'] = bool(result.terminated_by_stop_token)
            return result
        return call

    def crop(self, original):
        trace = self
        def call(cache, *args, **kwargs):
            result = original(cache, *args, **kwargs)
            if cache is trace.target_cache and trace.rounds:
                row = trace.rounds[-1]
                if '_verify_ended' not in row or '_commit_ended' in row:
                    raise RuntimeError('Unexpected native target crop boundary')
                row['_commit_ended'] = trace.now()
                row['accept_commit_cache_ms'] = (row['_commit_ended'] - row['_verify_ended']) * 1000
                row['native_progress'] = int(cache.get_seq_length()) - row['prefix_tokens']
            return result
        return call

    def __enter__(self):
        self.started = self.now()
        try:
            self.patch(self.evaluator, '_propose', self.proposal)
            self.patch(self.evaluator.target_model, 'forward', self.target)
            self.patch(self.base, 'verify_draft_tokens', self.verify)
            self.patch(self.cache_type, 'crop', self.crop)
            return self
        except BaseException:
            self.restore()
            raise

    def __exit__(self, *error):
        try:
            self.ended = self.now()
        finally:
            self.restore()

    def finish(self, response):
        if self.ended is None or len(self.prefill) != 1:
            raise RuntimeError('Incomplete native diagnostic envelope/prefill')
        if len(self.rounds) != int(response.verify_count) or len(self.rounds) != len(response.acceptance_lengths):
            raise RuntimeError('Native round counts disagree')
        output = []
        for index, row in enumerate(self.rounds):
            progress = row['native_progress']
            accepted = row['accepted_proposals_before_output_trim']
            expected = accepted + (0 if row['terminated_by_stop_token'] else 1)
            if progress != expected or progress != int(response.acceptance_lengths[index]):
                raise RuntimeError('Native EOS/bonus/cache progress disagree')
            if row['actual_query_width'] != row['proposal_query_width'] or row['actual_query_width'] != row['proposed_tokens'] + 1:
                raise RuntimeError('Native actual query differs from proposal')
            clean = {k:v for k,v in row.items() if not k.startswith('_')}
            clean['clipped_progress'] = max(0, min(progress, int(response.num_output_tokens) - row['position'] - 1))
            if index == len(self.rounds) - 1:
                clean['terminal_tail_ms'] = (self.ended - row['_commit_ended']) * 1000
            output.append(clean)
        if sum(r['clipped_progress'] for r in output) != max(0, int(response.num_output_tokens) - 1):
            raise RuntimeError('Output coverage after initial anchor disagrees')
        envelope = (self.ended - self.started) * 1000
        names = ('draft_path_ms', 'verify_input_preparation_ms', 'target_forward_ms',
                 'verify_probability_accept_sample_ms', 'accept_commit_cache_ms',
                 'update_and_next_preparation_ms', 'terminal_tail_ms')
        assigned = sum(r['wall_ms'] for r in self.prefill) + sum(r.get(k, 0) for r in output for k in names)
        residual = envelope - assigned
        if residual < -1e-4:
            raise RuntimeError('Native exclusive diagnostic ledger exceeds envelope')
        return dict(rounds=output, prefill=self.prefill, diagnostic_envelope_ms=envelope,
            setup_prefill_anchor_and_instrumentation_residual_ms=residual,
            scope='Separate synchronized diagnostics; no pure-kernel-launch/busy/online-scheduler inference')
