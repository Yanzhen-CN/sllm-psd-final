"""Paid batched D/F inputs followed by unchanged native B1 commit semantics."""
import ast
import hashlib
import inspect
import textwrap
import time
from functools import lru_cache
from .native_phase_backend import NativePhaseBackend
from .native_class_workers import NativeClassWorkers
from .batched_draft_forward import propose_native_batch


@lru_cache(maxsize=32)
def compile_paid_proposal(function,names,mode):
    original=inspect.unwrap(function)
    if original.__closure__:raise ValueError('Closure-free native loop required')
    source=textwrap.dedent(inspect.getsource(original));tree=ast.parse(source)
    loops=[n for n in ast.walk(tree) if isinstance(n,ast.While) and ast.unparse(n.test)=='start < max_length']
    if len(loops)!=1:raise ValueError('One native committed block loop required')
    loop=loops[0];verify='target' if mode=='xpress_r4' else 'verify_draft_tokens'
    boundaries=[i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                and isinstance(n.value.func,ast.Name) and n.value.func.id==verify]
    if len(boundaries)!=1:raise ValueError('Native verification boundary changed')
    preamble=('verify_ids = _batch_proposal\nverify_position_ids = position_ids[:, start:start+verify_ids.shape[1]]\n'
              'use_xpress = True\nq_recorder = None\ndraft_prefill = False' if mode=='xpress_r4' else 'proposal = _batch_proposal')
    # Only replace original D/F with its paid batched result. Preserve all
    # original verification, acceptance, EOS, bonus and feature-update code.
    loop.body=ast.parse(preamble).body+[ast.Expr(value=ast.Yield(ast.Constant('verify_ready')))]+loop.body[boundaries[0]:]+[ast.Break()]
    assignments=[ast.Assign(targets=[ast.Name(id=n,ctx=ast.Store())],value=ast.Subscript(
        value=ast.Name(id='_sllm_state',ctx=ast.Load()),slice=ast.Constant(n),ctx=ast.Load())) for n in names]
    fn=ast.FunctionDef(name='_batch_native',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='_sllm_state')],
        kwonlyargs=[],kw_defaults=[],defaults=[]),body=assignments+[loop,ast.Return(ast.Call(ast.Name('locals',ast.Load()),[],[]))],decorator_list=[])
    namespace=dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),inspect.getsourcefile(original)+'<paid-batched-draft>','exec'),namespace)
    result=namespace.pop('_batch_native');result.source_sha256=hashlib.sha256(source.encode()).hexdigest()
    return result


class BatchedNativePhaseBackend(NativePhaseBackend):
    def select_mode(self,mode):
        if self.ready_phase!='propose' or mode not in ('xpress_r4','dspark_b7'):
            raise ValueError('Batch selection requires a supported committed boundary')
        self.mode=mode

    def begin_proposal(self,mode):
        if self.ready_phase!='propose':raise ValueError('Batch mode selection needs committed boundaries')
        self.select_mode(mode);src=self.session.mode;self.session.switch(mode)
        self.before=self.session.start;self.visible_before=self.session._known_end
        self.target_router.bind(self.session.state)
        return src

    def install_proposal(self,proposal,seconds):
        self.session.state['_batch_proposal']=proposal
        if self.mode=='xpress_r4':function=self.session.function
        else:function=self.session.packages[self.mode].evaluator.generate_one_sample.__func__.__globals__['generate_decoding_sample']
        self.factory=compile_paid_proposal(function,tuple(sorted(self.session.state)),self.mode)
        self.generator=self.factory(self.session.state)
        if next(self.generator)!='verify_ready':raise ValueError('Paid native proposal did not reach verify')
        self.proposal_seconds=seconds;self.phase='verify'


class BatchedClassWorkers(NativeClassWorkers):
    """All model D/F operations are batched; metadata and native commits stay per-row."""
    def __init__(self,*args,packages,**kwargs):
        super().__init__(*args,**kwargs);self.packages=packages

    def _run(self,task):
        if task.phase!='propose':return super()._run(task)
        torch=self.torch;stream=self.streams[task.group];start=time.perf_counter()
        backends=[self.backends[id] for id in task.requests]
        try:
            with torch.inference_mode(),torch.cuda.stream(stream):
                sources=[]
                for backend in backends:
                    backend.stream=stream;backend.backend.stream=stream
                    sources.append(backend.begin_proposal(task.mode))
                proposals,meta=propose_native_batch(torch,self.packages,[b.session for b in backends],task.mode)
                for backend,proposal in zip(backends,proposals):backend.install_proposal(proposal,time.perf_counter()-start)
                stream.synchronize()
            seconds=time.perf_counter()-start
            for backend in backends:backend.proposal_seconds=seconds
            return dict(progress={},terminal=[],outputs={},verification=None,service_seconds=seconds,
                execution_stream=getattr(stream,'cuda_stream',None),batched_draft=meta,
                events=[dict(id=id,src=src,dst=task.mode,phase='propose',phase_service_seconds=seconds,context=b.before)
                        for id,src,b in zip(task.requests,sources,backends)])
        except BaseException:
            for backend in backends:backend.poisoned=True
            raise
