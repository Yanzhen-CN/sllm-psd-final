"""Engineering executor: original native loop bodies, one committed block at a time.

No model, candidate, refinement or verification operations are rewritten. The
outer request loop is stepped for budget admission. Regression gates are required.
"""
import ast
import hashlib
import inspect
import sys
import textwrap
from types import MethodType, SimpleNamespace

from .native_cycle_hooks import instrument_cycles


class BoundaryReached(Exception):
    pass


def compile_native_step(function, names):
    original = inspect.unwrap(function)
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.While)
             and ast.unparse(n.test) == 'start < max_length']
    if len(loops) != 1 or original.__closure__:
        raise ValueError('Expected one closure-free native decode loop')
    loop = loops[0]
    loop.body.append(ast.Break())
    assignments = [ast.Assign(targets=[ast.Name(id=n, ctx=ast.Store())],
        value=ast.Subscript(value=ast.Name(id='_sllm_state', ctx=ast.Load()),
                            slice=ast.Constant(n), ctx=ast.Load())) for n in sorted(names)]
    fn = ast.FunctionDef(name='_sllm_step', args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg='_sllm_state')], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=assignments+[loop, ast.Return(ast.Call(func=ast.Name(id='locals', ctx=ast.Load()),
                                                   args=[], keywords=[]))], decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = dict(original.__globals__)
    exec(compile(module, inspect.getsourcefile(original)+'<single-native-block>', 'exec'), namespace)
    step=namespace.pop('_sllm_step')
    def execute(state):
        result = step(state)
        result.pop('_sllm_state', None)
        return result
    execute.source_sha256 = hashlib.sha256(source.encode()).hexdigest()
    return execute


class NativeBlockSession:
    """Owns valid target state/history and exactly one active draft context."""
    def __init__(self, torch, packages, mode, ids, cap=256):
        self.torch, self.packages, self.mode = torch, packages, mode
        self.ids, self.cap = ids, cap
        self.templates, self.steps = {}, {}
        package = packages[mode]
        taps = tuple(package.draft.target_layer_ids)
        if any(tuple(p.draft.target_layer_ids) != taps for p in packages.values()):
            raise ValueError('Feature taps differ')
        self.taps = taps
        self.history = []
        original_target = package.target.forward
        count = 0
        def target(*args, **kwargs):
            nonlocal count
            out = original_target(*args, **kwargs)
            if count == 0:
                self.history.append(torch.cat([out.hidden_states[t+1] for t in taps], dim=-1))
            count += 1
            return out
        captured = None
        def callback(event, state):
            nonlocal captured
            if event == 'end':
                # The hook runs in a finally block. A pause must never replace
                # a real native model/verification exception with BoundaryReached.
                if sys.exc_info()[0] is not None:return
                captured = dict(state)
                raise BoundaryReached()
        package.target.forward = target
        if mode == 'xpress_r4':
            function = type(package.draft).spec_generate
            package.draft.spec_generate = MethodType(instrument_cycles(function, callback), package.draft)
            restore = lambda: delattr(package.draft, 'spec_generate')
        else:
            namespace = package.evaluator.generate_one_sample.__func__.__globals__
            function = namespace['generate_decoding_sample']
            namespace['generate_decoding_sample'] = instrument_cycles(function, callback)
            def restore(): namespace['generate_decoding_sample'] = function
        try:
            response=None
            try: response=package.generate(ids, cap)
            except BoundaryReached: pass
        finally:
            restore()
            package.target.forward = original_target
        if captured is None:
            # Native DeepSpec may finish on its prefill bonus before entering
            # the loop. This is a valid completed request, not a failed switch.
            if (response is not None and response.output_ids.shape[1]==ids.shape[1]+1 and
                torch.equal(response.output_ids[:,:ids.shape[1]],ids) and
                int(response.output_ids[0,-1].item())==151645):
                self.state=dict(start=ids.shape[1],max_length=ids.shape[1]+cap,
                                output_ids=response.output_ids)
                self._known_end=response.output_ids.shape[1];self._terminal=True
                return
            raise ValueError('No native block or valid prefill termination captured')
        self.state = captured
        self.function = function
        self.steps[mode] = compile_native_step(function, captured.keys())
        self.templates[mode] = self._template_state(captured)
        self._known_end=ids.shape[1]
        self._refresh_visible_output()
        if not self.done:self._retain()

    def _template_state(self,state):
        # A template supplies Python control metadata, not a second request's
        # target/draft KV or stale logits/features. Keep keys for compiled locals;
        # live state fields are explicitly installed when switching.
        dropped={'context','output','verification','proposal','past_key_values_target','past_key_values_draft'}
        return {k:None if k in dropped or self.torch.is_tensor(v) else v for k,v in state.items()}

    def _refresh_visible_output(self):
        s=self.state;end=min(self.start+1,int(s['max_length']))
        hits=s['output_ids'][0,self._known_end:end].eq(151645).nonzero(as_tuple=True)[0]
        eos=hits.numel()>0
        if eos:end=self._known_end+int(hits[0].item())+1
        self._known_end=end
        self._terminal=eos or self.start>=int(s['max_length'])

    @property
    def start(self): return int(self.state['start'])

    @property
    def done(self):
        return self._terminal

    def known_ids(self):
        return self.state['output_ids'][0, :self._known_end].tolist()

    def _retain(self):
        s = self.state
        if s['past_key_values_target'].get_seq_length() != self.start:
            raise ValueError('Target cache is not at committed boundary')
        features = s['target_hidden'] if self.mode in ('xpress_r4', 'ar') else s['context'].target_hidden_states
        covered = sum(t.shape[1] for t in self.history)
        missing = self.start-covered
        if missing < 0 or features.shape[1] != missing:
            raise ValueError('Native feature update and committed prefix disagree')
        self.history.append(features.clone())

    def install_template(self, other):
        """Template is captured on the same input outside the measured region."""
        if other.ids.shape != self.ids.shape or not self.torch.equal(other.ids, self.ids):
            raise ValueError('Template input differs')
        if self.done:return
        if other.mode not in other.templates:raise ValueError('No native template for destination')
        self.templates[other.mode] = dict(other.templates[other.mode])
        self.steps[other.mode] = other.steps[other.mode]

    def switch(self, mode):
        if mode == self.mode: return
        if self.done: raise ValueError('Cannot switch completed request')
        if mode == 'ar':
            self.state = {k:self.state[k] for k in ('start','max_length','output_ids',
                          'position_ids','past_key_values_target','num_input_tokens')}
            self.mode = mode
            return
        from transformers import DynamicCache
        torch = self.torch
        old = self.state
        new = dict(self.templates[mode])
        buffer = torch.full((1, int(old['max_length'])+32), 0, dtype=torch.long, device=old['output_ids'].device)
        buffer[:, :self.start+1] = old['output_ids'][:, :self.start+1]
        new.update(start=self.start, max_length=old['max_length'], output_ids=buffer,
                   position_ids=torch.arange(buffer.shape[1], device=buffer.device)[None],
                   past_key_values_target=old['past_key_values_target'])
        features = torch.cat(self.history, dim=1)
        if features.shape[1] != self.start: raise ValueError('Incomplete real feature history')
        if mode == 'xpress_r4':
            buffer[:, self.start+1:] = int(new['mask_token_id'])
            new.update(past_key_values_draft=DynamicCache(), target_hidden=features,
                       draft_prefill=False, acceptance_lengths=[])
        else:
            new.update(context=SimpleNamespace(past_key_values_draft=DynamicCache(),
                       target_hidden_states=features), acceptance_lengths=[], proposal_lengths=[],
                       accepted_draft_lengths=[])
        self.state, self.mode = new, mode

    def step(self, mode):
        if self.done: raise ValueError('No block after terminal boundary')
        before = self.start
        visible_before=self._known_end
        self.switch(mode)
        if mode == 'ar':
            s = self.state
            out = self.packages['xpress_r4'].target(
                s['output_ids'][:, before:before+1],
                position_ids=s['position_ids'][:, before:before+1],
                past_key_values=s['past_key_values_target'], use_cache=True,
                output_hidden_states=True)
            s['output_ids'][:, before+1] = out.logits[:, -1, :].argmax(dim=-1)
            s['start'] = before+1
            s['target_hidden'] = self.torch.cat([out.hidden_states[t+1] for t in self.taps], dim=-1)
        else:
            self.state = self.steps[mode](self.state)
        self.last_native_progress=self.start-before
        self._refresh_visible_output()
        # EOS handling differs in original packages; do not retain incomplete terminal features.
        if not self.done: self._retain()
        if self.start <= before and not self.done: raise ValueError('No native progress')
        # Native blocks may overshoot the cap or contain EOS before their end.
        # Count only newly exposed useful tokens, not discarded tail positions.
        return self._known_end-visible_before
