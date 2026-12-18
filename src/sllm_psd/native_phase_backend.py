"""Pause an original XP block after D+F, before target verification.

No speculative future features, new model operations, or upstream disk edits.
The extra phase stream synchronizations are real costs and must be measured.
"""
import ast
import hashlib
import inspect
import textwrap
import time
from contextlib import nullcontext
from functools import lru_cache


def compile_native_phases(function,names,verification_function='target'):
    # Code objects depend on native source/control locals, never a request's
    # tensors. Reuse warmed compilation across requests and legal switches.
    return _compile_native_phases(function,tuple(sorted(names)),verification_function)


@lru_cache(maxsize=32)
def _compile_native_phases(function,names,verification_function):
    original=inspect.unwrap(function)
    source=textwrap.dedent(inspect.getsource(original));tree=ast.parse(source)
    loops=[n for n in ast.walk(tree) if isinstance(n,ast.While) and ast.unparse(n.test)=='start < max_length']
    if len(loops)!=1 or original.__closure__:
        raise ValueError('Expected one closure-free native block loop')
    if '_sllm_state' in names:raise ValueError('Reserved phase-state name')
    if verification_function not in ('target','verify_draft_tokens'):
        raise ValueError('Unsupported native verification boundary')
    loop=loops[0]
    boundaries=[i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and
        isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id==verification_function]
    if len(boundaries)!=1:raise ValueError('Expected one top-level target verification call')
    index=boundaries[0]
    loop.body.insert(index,ast.Expr(value=ast.Yield(value=ast.Constant('verify_ready'))))
    loop.body.append(ast.Break())
    assignments=[ast.Assign(targets=[ast.Name(id=n,ctx=ast.Store())],
        value=ast.Subscript(value=ast.Name(id='_sllm_state',ctx=ast.Load()),slice=ast.Constant(n),ctx=ast.Load())) for n in sorted(names)]
    fn=ast.FunctionDef(name='_sllm_phases',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='_sllm_state')],
        kwonlyargs=[],kw_defaults=[],defaults=[]),body=assignments+[loop,ast.Return(ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[]))],decorator_list=[])
    namespace=dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),inspect.getsourcefile(original)+'<native-phases>','exec'),namespace)
    result=namespace.pop('_sllm_phases')
    result.source_sha256=hashlib.sha256(source.encode()).hexdigest()
    return result


class NativePhaseBackend:
    """Own one previously initialized/warmed NativeRequestBackend exclusively."""
    def __init__(self,backend,mode='xpress_r4',*,audit_target=False):
        self.backend=backend;self.session=backend.session;self.torch=backend.torch;self.stream=backend.stream
        if self.session.mode!='xpress_r4':raise ValueError('Construct phase backend from the common XP committed prefix')
        if mode not in ('xpress_r4','dspark_b7'):raise ValueError('Unsupported fixed phase package')
        self.mode=mode;self.audit_target=audit_target
        if self.done:self.factory=None
        elif mode=='xpress_r4':
            self.factory=compile_native_phases(self.session.function,self.session.state.keys())
        else:
            evaluator=self.session.packages[mode].evaluator
            function=evaluator.generate_one_sample.__func__.__globals__['generate_decoding_sample']
            self.factory=compile_native_phases(function,self.session.templates[mode].keys(),'verify_draft_tokens')
        self.phase='propose';self.generator=None;self.poisoned=False
        self.factories={mode:self.factory}
        from .request_target import RequestTarget
        self.target_router=RequestTarget(self.session.packages[mode].target)

    def select_mode(self,mode):
        if self.ready_phase!='propose' or mode not in ('xpress_r4','dspark_b7'):
            raise ValueError('Select a supported package only at a committed boundary')
        if mode not in self.factories:
            if mode=='xpress_r4':
                function=self.session.function
                boundary='target'
            else:
                evaluator=self.session.packages[mode].evaluator
                function=evaluator.generate_one_sample.__func__.__globals__['generate_decoding_sample']
                boundary='verify_draft_tokens'
            self.factories[mode]=compile_native_phases(function,self.session.templates[mode].keys(),boundary)
        self.mode=mode;self.factory=self.factories[mode]

    @property
    def done(self):return self.backend.done

    @property
    def ready_phase(self):return None if self.done or self.poisoned else self.phase

    def output(self):return self.backend.output()

    def verification_inputs(self):
        if self.ready_phase!='verify' or self.generator is None:
            raise ValueError('Need completed native D+F before collecting target inputs')
        from .native_verification_batch import VerificationInput
        state=self.generator.gi_frame.f_locals
        if self.mode=='xpress_r4':
            ids=state['verify_ids'];positions=state['verify_position_ids']
        else:
            ids=state['proposal'].verify_input_ids
            positions=state['position_ids'][:,state['start']:state['start']+ids.shape[1]]
        return VerificationInput(ids,positions,state['past_key_values_target'])

    def verification_confidence(self):
        """Read already-paid DS confidence only at the pre-target boundary."""
        if self.ready_phase!='verify' or self.generator is None or self.mode!='dspark_b7':
            raise ValueError('Confidence allocation requires a ready DS proposal')
        state=self.generator.gi_frame.f_locals;proposal=state['proposal']
        logits=proposal.confidence_logits
        return dict(mode=self.mode,context=int(state['start']),draft_tokens=int(proposal.draft_token_count),
                    temperature=float(state['temperature']),
                    logits=None if logits is None else logits.detach().float().cpu().reshape(-1).tolist())

    def select_verification_prefix(self,length):
        """Trim candidate tensors, preserving the native verifier and KV updates.

        Only greedy is initially gated. No target result or future acceptance is
        consulted. The generator owns this request-local mutable proposal.
        """
        if self.ready_phase!='verify' or self.generator is None or self.mode!='dspark_b7':
            raise ValueError('Prefix selection requires a ready DS proposal')
        state=self.generator.gi_frame.f_locals;proposal=state['proposal']
        if float(state['temperature'])!=0. or type(length) is not int or not 0<=length<=proposal.draft_token_count:
            raise ValueError('Invalid prefix or unsupported sampling mode')
        proposal.verify_input_ids=proposal.verify_input_ids[:,:length+1]
        if proposal.draft_probs is not None:proposal.draft_probs=proposal.draft_probs[:,:length]
        if proposal.confidence_logits is not None:proposal.confidence_logits=proposal.confidence_logits[:,:length]
        proposal.draft_token_count=length

    def run_phase(self,phase,*,verification=None):
        if self.poisoned or self.done or phase!=self.phase:raise ValueError('Illegal phase order or failed/completed request')
        torch=self.torch;started=time.perf_counter()
        try:
            with torch.inference_mode(),torch.cuda.stream(self.stream):
                if phase=='propose':
                    # Any initial fixed-package transition is paid in D+F;
                    # do not move it into untimed constructor preparation.
                    self.session.switch(self.mode)
                    self.before=self.session.start;self.visible_before=self.session._known_end
                    self.target_router.bind(self.session.state)
                    self.generator=self.factory(self.session.state)
                    if next(self.generator)!='verify_ready':raise ValueError('Native proposal did not reach verification boundary')
                    self.stream.synchronize()
                    self.proposal_seconds=time.perf_counter()-started;self.phase='verify'
                    return dict(phase=phase,phase_service_seconds=self.proposal_seconds,context=self.before)
                if verification is None:
                    guard=nullcontext()
                else:
                    expected,output=verification
                    guard=self.target_router.precomputed(torch,expected,output)
                with guard:
                    try:
                        next(self.generator)
                    except StopIteration as complete:
                        state=complete.value
                    else:raise ValueError('Unexpected second native phase yield')
                state.pop('_sllm_state',None);self.session.state=state
                self.session.last_native_progress=self.session.start-self.before
                self.session._refresh_visible_output()
                if not self.done:self.session._retain()
                if self.session.start<=self.before and not self.done:raise ValueError('No native progress')
                self.stream.synchronize()
                check={}
                if self.audit_target:
                    from .native_verification_batch import audit_greedy_commit
                    output=verification[1] if verification is not None else (
                        state['output'] if self.mode=='xpress_r4' else state['verification'].target_output)
                    check['greedy_target_audit']=audit_greedy_commit(torch,self.session,output,self.before,self.visible_before)
                verify_seconds=time.perf_counter()-started;self.phase='propose';self.generator=None
                return dict(phase=phase,phase_service_seconds=verify_seconds,
                    block=dict(progress=self.session._known_end-self.visible_before,
                        service_seconds=self.proposal_seconds+verify_seconds,context=self.before,
                        terminal=self.done,native_progress=self.session.last_native_progress,
                        context_after=self.session.start,visible_tokens=self.session._known_end,
                        cap_end=int(state['max_length']),**check))
        except BaseException:
            self.poisoned=True
            if self.generator is not None:self.generator.close()
            raise
