"""Native session bootstrap without mutating shared model methods or globals."""
from contextvars import ContextVar
from functools import lru_cache
import sys
from .native_block_session import NativeBlockSession,BoundaryReached,compile_native_step
from .native_request_backend import NativeRequestBackend
from .native_cycle_hooks import instrument_cycles

_capture=ContextVar('sllm_private_native_bootstrap',default=None)


def _end_first_block(event,state):
    active=_capture.get()
    if active is not None and event=='end' and sys.exc_info()[0] is None:
        active['state']=dict(state)
        raise BoundaryReached()


@lru_cache(maxsize=8)
def _instrumented(function):
    return instrument_cycles(function,_end_first_block)


class _PrefillTarget:
    def __init__(self,target,torch,history,taps):
        self.target,self.torch,self.history,self.taps=target,torch,history,taps
        self.calls=0

    def __getattr__(self,name):return getattr(self.target,name)

    def __call__(self,*args,**kwargs):
        out=self.target(*args,**kwargs)
        if self.calls==0:
            self.history.append(self.torch.cat([out.hidden_states[t+1] for t in self.taps],dim=-1))
        self.calls+=1
        return out


class IsolatedNativeBlockSession(NativeBlockSession):
    """Same captured end-of-first-native-block state as the legacy constructor.

    Invoke private cloned functions directly. Never change shared forward,
    spec_generate, evaluator.args, or its module's generate_decoding_sample.
    """
    def __init__(self,torch,packages,mode,ids,cap=256):
        if _capture.get() is not None:raise ValueError('Nested bootstrap is unsupported')
        self.torch,self.packages,self.mode=torch,packages,mode
        self.ids,self.cap=ids,cap
        self.templates,self.steps={},{}
        package=packages[mode]
        self.taps=tuple(package.draft.target_layer_ids)
        if any(tuple(p.draft.target_layer_ids)!=self.taps for p in packages.values()):
            raise ValueError('Feature taps differ')
        self.history=[]
        proxy=_PrefillTarget(package.target,torch,self.history,self.taps)
        active={}
        token=_capture.set(active)
        response=None
        try:
            try:
                if mode=='xpress_r4':
                    function=type(package.draft).spec_generate
                    response=_instrumented(function)(package.draft,target=proxy,input_ids=ids,
                        max_new_tokens=cap,block_size=16,stop_token_ids=[151645],temperature=0.,
                        return_dict=True,xpress_refine_passes=4,xpress_refiner=package.head,drafter_only=False)
                elif mode=='dspark_b7':
                    ev=package.evaluator
                    function=ev.generate_one_sample.__func__.__globals__['generate_decoding_sample']
                    response=_instrumented(function)(target_model=proxy,input_ids=ids,max_new_tokens=cap,
                        max_proposal_tokens=ev.max_proposal_tokens,temperature=float(ev.args.temperature),
                        stop_token_ids=[151645],init_context=ev._init_context,propose=ev._propose,
                        update=ev._update,post_verify=ev._post_verify)
                else:raise ValueError('Only frozen XP/DS packages supported')
            except BoundaryReached:pass
        finally:
            _capture.reset(token)
        captured=active.get('state')
        if captured is None:
            if (response is not None and response.output_ids.shape[1]==ids.shape[1]+1 and
                torch.equal(response.output_ids[:,:ids.shape[1]],ids) and int(response.output_ids[0,-1].item())==151645):
                self.state=dict(start=ids.shape[1],max_length=ids.shape[1]+cap,output_ids=response.output_ids)
                self._known_end=response.output_ids.shape[1];self._terminal=True
                return
            raise ValueError('No native block or valid prefill termination captured')
        # Later request-local paid-target routing expects the original alias.
        captured={name:package.target if value is proxy else value for name,value in captured.items()}
        self.state=captured;self.function=function
        self.steps[mode]=compile_native_step(function,captured.keys())
        self.templates[mode]=self._template_state(captured)
        self._known_end=ids.shape[1]
        self._refresh_visible_output()
        if not self.done:self._retain()


class IsolatedNativeRequestBackend(NativeRequestBackend):
    def __init__(self,torch,packages,ids,cap=128,*,stream):
        self.torch,self.stream=torch,stream
        with torch.inference_mode(),torch.cuda.stream(stream):
            self.session=IsolatedNativeBlockSession(torch,packages,'xpress_r4',ids,cap=cap)
            other=IsolatedNativeBlockSession(torch,packages,'dspark_b7',ids,cap=cap)
            self.session.install_template(other)
            stream.synchronize()
            self.initial_ids=self.session.known_ids()
            self.initial_useful=len(self.initial_ids)-ids.shape[1]
