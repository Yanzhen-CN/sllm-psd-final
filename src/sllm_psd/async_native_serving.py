"""Live arrivals and class-local asynchronous preparation/native D/F/V.

No global drain for admission. No physical GPU quota. Request initialization
MUST be the private isolated bootstrap, never the old forward-patching path.
"""
from concurrent.futures import FIRST_COMPLETED,wait
from types import SimpleNamespace as S
import math
import time

XP='xpress_r4'
DS='dspark_b7'


class BacklogPolicy:
    """Declared initial heuristic, not a learned compute-budget optimizer."""
    def __init__(self,method):
        if method not in ('xp','ds','adaptive'):raise ValueError('Unknown serving method')
        self.method=method;self.rounds=0;self.mode=XP;self.last_change=0

    def observe(self,task):
        if task.group=='ordinary' and task.phase=='verify':self.rounds+=1

    def choose(self,snapshot):
        before=self.mode
        reason='stay'
        if self.method=='xp':self.mode=XP;reason='fixed_xp'
        elif self.method=='ds':self.mode=DS;reason='fixed_ds'
        elif self.rounds<2:reason='initial_two_rounds'
        elif self.rounds-self.last_change<2:reason='minimum_residence'
        elif self.mode==XP and snapshot['protected_backlog']>0:
            self.mode=DS;reason='arrived_protected_backlog'
        elif self.mode==DS and snapshot['protected_backlog']==0 and snapshot['protected_active']<=2:
            self.mode=XP;reason='pressure_recovered'
        if self.mode!=before:self.last_change=self.rounds
        return self.mode,dict(reason=reason,ordinary_rounds=self.rounds,
            protected_backlog=snapshot['protected_backlog'],protected_active=snapshot['protected_active'],
            min_residence_rounds=2,recovery_active_threshold=2,kind='backlog_hysteresis_heuristic')


def execute_async_serving(specs,workers,*,method,capacity=16,batch_limit=8,admission_burst=1,timeout=600,clock=time.perf_counter):
    if not specs or capacity<2 or batch_limit<1 or type(admission_burst) is not int or admission_burst<1:
        raise ValueError('Invalid serving capacity or admission burst')
    if len({s['id'] for s in specs})!=len(specs):raise ValueError('Duplicate request IDs')
    for spec in specs:
        if spec['group'] not in ('protected','ordinary') or not math.isfinite(spec['arrival']) or spec['arrival']<0:
            raise ValueError('Invalid serving class/arrival')
    future=sorted(specs,key=lambda s:(s['arrival'],s['id']))
    pending={};live={};completed=[];tasks=[];decisions=[];events=[]
    prefill_budget={g:admission_burst for g in ('protected','ordinary')}
    policy=BacklogPolicy(method)
    origin=clock();sequence=0;peak=0
    now=lambda:clock()-origin
    def snapshot():
        return dict(protected_backlog=sum(s['group']=='protected' and s['arrival']<=now() for s in future),
            protected_active=sum(r.spec['group']=='protected' for r in live.values())+
                sum(t.group=='protected' and t.phase=='prepare' for t in pending.values()),
            ordinary_active=sum(r.spec['group']=='ordinary' for r in live.values()))
    def finish(key):
        r=live[key]
        output=workers.backends[key].output()
        ended=now()
        assert len(output)-r.spec['input_tokens']==r.generated
        completed.append(dict(**r.spec,admitted=r.admitted,finished=ended,
            response_seconds=ended-r.spec['arrival'],ttft_seconds=r.chunks[0]['time']-r.spec['arrival'],
            queue_seconds=r.admitted-r.spec['arrival'],committed_tokens=r.generated,
            chunks=r.chunks,verified_blocks=r.blocks,output=output))
        workers.release(key)
        del live[key]
        events.append(dict(kind='release',id=key,time=ended))
    try:
        while future or pending or live:
            if now()>timeout:raise TimeoutError('Serving pilot deadline exceeded')
            for f in [f for f in pending if f.done()]:
                task=pending.pop(f)
                result=f.result();ended=now()
                tasks.append(dict(id=task.id,group=task.group,phase=task.phase,mode=task.mode,
                    requests=list(task.requests),started=task.started,finished=ended,spec=getattr(task,'spec',None),result=result))
                if task.phase=='prepare':
                    key=task.requests[0];spec=task.spec
                    initial=result['initial_useful']
                    assert initial>0
                    live[key]=S(spec=spec,phase='propose',mode=XP,ready=ended,admitted=task.started,
                        generated=initial,blocks=0,chunks=[dict(time=ended,tokens=initial)])
                    events.append(dict(kind='admit',id=key,time=ended,prepare_started=task.started,
                                       other_channel_inflight=any(t.group!=task.group and not f.done() for f,t in pending.items())))
                    prefill_budget[task.group]=max(0,prefill_budget[task.group]-1)
                    if workers.backends[key].done:finish(key)
                elif task.phase=='propose':
                    for key in task.requests:live[key].phase='verify';live[key].ready=ended
                else:
                    assert set(result['progress'])==set(task.requests)
                    policy.observe(task)
                    for key,n in result['progress'].items():
                        r=live[key]
                        assert type(n) is int and n>=0
                        r.generated+=n;r.blocks+=1;r.phase='propose';r.ready=ended
                        if n:r.chunks.append(dict(time=ended,tokens=n))
                    for key in result['terminal']:finish(key)
                    prefill_budget[task.group]=admission_burst
            for group in ('protected','ordinary'):
                if any(t.group==group for t in pending.values()):continue
                ready=sorted((k for k,r in live.items() if r.spec['group']==group),key=lambda k:live[k].ready)
                verifying=[k for k in ready if live[k].phase=='verify']
                reserved=sum(t.phase=='prepare' for t in pending.values())
                available=next((s for s in future if s['group']==group and s['arrival']<=now()),None)
                # Bounded own-channel prefill burst; no cross-channel drain.
                # Default1 preserves the original32-source pilot behavior.
                if not verifying and available is not None and len(live)+reserved<capacity and (prefill_budget[group]>0 or not ready):
                    future.remove(available)
                    sequence+=1
                    task=S(id=sequence,group=group,phase='prepare',mode=XP,requests=(available['id'],),
                           spec=available,started=now())
                elif ready:
                    phase='verify' if verifying else 'propose'
                    selected=(verifying or ready)[:batch_limit]
                    if phase=='propose':
                        mode,reason=(XP,dict(reason='protected_xp')) if group=='protected' else policy.choose(snapshot())
                        for key in selected:
                            decisions.append(dict(id=key,task=sequence+1,time=now(),source=live[key].mode,destination=mode,
                                changed=live[key].mode!=mode,blocks=live[key].blocks,**reason))
                            live[key].mode=mode
                    else:
                        mode=live[selected[0]].mode
                        selected=[k for k in selected if live[k].mode==mode]
                    sequence+=1
                    task=S(id=sequence,group=group,phase=phase,mode=mode,requests=tuple(selected),started=now())
                else:continue
                pending[workers.submit(task)]=task
                peak=max(peak,len(live)+sum(t.phase=='prepare' for t in pending.values()))
                assert peak<=capacity
            if pending:wait(pending,timeout=.001,return_when=FIRST_COMPLETED)
            elif future:
                time.sleep(min(.001,max(0.,future[0]['arrival']-now())))
            elif live:raise RuntimeError('Live requests cannot advance')
        assert len(completed)==len(specs)
        return dict(requests=completed,tasks=tasks,decisions=decisions,events=events,
            elapsed_seconds=now(),peak_resident_requests=peak,capacity=capacity,batch_limit=batch_limit,
            admission_burst=admission_burst,
            cross_channel_phase_barriers=False,quiescent_admission=False,
            scope='Custom eager native serving harness; live arrivals and async private bootstrap; not vLLM')
    finally:
        if pending:wait(pending)


class AsyncNativeWorkers:
    def __init__(self,torch,packages,inputs,streams,*,audit_target=False):
        from .independent_native_workers import IndependentBatchedClassWorkers
        from .eager_concurrent_target import EagerConcurrentTarget
        self.torch,self.packages,self.inputs,self.streams=torch,packages,inputs,streams
        self.audit_target=audit_target
        self.native=IndependentBatchedClassWorkers(torch,packages[XP].target,{},streams,packages=packages)
        self.native.target=EagerConcurrentTarget(packages[XP].target)
        self.backends=self.native.backends

    def submit(self,task):return self.native.pools[task.group].submit(self._run,task)

    def _run(self,task):
        if task.phase!='prepare':return self.native._run(task)
        from .isolated_native_bootstrap import IsolatedNativeRequestBackend
        from .batched_native_phases import BatchedNativePhaseBackend
        begun=time.perf_counter();torch=self.torch;stream=self.streams[task.group]
        with torch.inference_mode(),torch.cuda.stream(stream):
            key=task.requests[0]
            ids=self.inputs[key].to('cuda')
            base=IsolatedNativeRequestBackend(torch,self.packages,ids,task.spec['cap'],stream=stream)
            self.backends[key]=BatchedNativePhaseBackend(base,audit_target=self.audit_target)
            return dict(initial_useful=base.initial_useful,initial_output=base.output(),
                        service_seconds=time.perf_counter()-begun,execution_stream=stream.cuda_stream)

    def release(self,key):self.backends.pop(key)

    def close(self):
        self.native.close()
        for stream in self.streams.values():stream.synchronize()
        self.backends.clear()
