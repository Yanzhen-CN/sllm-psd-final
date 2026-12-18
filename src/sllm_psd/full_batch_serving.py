"""Full proposal batches, bounded private GPU state and closed-loop replacement.

Outstanding requests include the CPU queue. Target subcalls may be smaller due
to native DS confidence widths. No global barrier or physical compute quota.
"""
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, wait
from statistics import mean
from types import SimpleNamespace as S
import time
from .async_native_serving import XP, DS

GROUPS=('protected','ordinary')


class OnlineReliefPolicy:
    """V2 bounded live probes; measured latency tradeoff, not a FLOP oracle.

    Compare H time/useful token under the two O modes, conditional on H query
    batch/context bucket. O progress floor and hysteresis prevent blind retreat.
    Timings are observational under contention, not isolated hardware costs.
    """
    def __init__(self, method):
        if method not in ('xp','ds','adaptive'):raise ValueError('Unknown policy')
        self.method=method;self.mode=XP;self.rounds=0;self.changed_at=0
        self.probe_end=None;self.last_probe=-40;self.hist=defaultdict(lambda:deque(maxlen=32))
        self.last_context={};self.observations=0

    def observe(self, task):
        if task['phase']=='propose':
            self.last_context[task['group']]=max((e.get('context',0) for e in task['result'].get('events',[])),default=0)//256
        if task['phase']!='verify':return
        n=sum(task['result']['progress'].values())
        if task['group']=='ordinary':self.rounds+=1
        if n:
            bucket=(len(task['requests']),self.last_context.get(task['group'],0))
            # Tags come from dispatch-time state, not whichever mode is current
            # when a concurrent task finishes.
            mode=task['ordinary_mode_at_dispatch']
            self.hist[task['group'],mode,bucket].append((task['finished']-task['started'])/n)
            self.observations+=1

    def estimates(self):
        paired=[]
        for group,mode,bucket in list(self.hist):
            if group!='protected' or mode!=XP:continue
            x=self.hist[group,XP,bucket];d=self.hist.get((group,DS,bucket),())
            if len(x)>=3 and len(d)>=3:paired.append((mean(x),mean(d),len(x),len(d),bucket))
        o={m:[v for (g,mode,b),vs in self.hist.items() if g=='ordinary' and mode==m for v in vs] for m in (XP,DS)}
        if not paired or any(len(v)<3 for v in o.values()):return None
        x=mean(v[0] for v in paired);d=mean(v[1] for v in paired)
        ox,od=mean(o[XP]),mean(o[DS])
        return dict(protected_relief=1-d/x,ordinary_delay_ratio=od/ox,
            utility=1-d/x-.02*max(0.,od/ox-1),matched_buckets=[list(v[4]) for v in paired],
            protected_samples_xp=sum(v[2] for v in paired),protected_samples_ds=sum(v[3] for v in paired),
            ordinary_samples={m:len(o[m]) for m in o})

    def choose(self, pressure):
        before=self.mode;reason='stay';est=self.estimates()
        if self.method=='xp':self.mode=XP;reason='fixed_xp'
        elif self.method=='ds':self.mode=DS;reason='fixed_ds'
        elif self.rounds<8:reason='collect_initial_xp'
        elif self.probe_end is not None and self.rounds<self.probe_end:
            self.mode=DS;reason='bounded_ds_probe'
        elif self.rounds-self.changed_at<4:reason='minimum_four_round_residence'
        else:
            self.probe_end=None
            if not pressure:self.mode=XP;reason='no_protected_demand'
            elif est is not None and est['protected_relief']>.01 and est['utility']>0 and est['ordinary_delay_ratio']<=4:
                self.mode=DS;reason='observed_relief_above_margin'
            elif self.rounds-self.last_probe>=40:
                self.mode=DS;self.last_probe=self.rounds;self.probe_end=self.rounds+4;reason='bounded_ds_probe'
            else:self.mode=XP;reason='insufficient_or_negative_relief'
        if self.mode!=before:self.changed_at=self.rounds
        return self.mode,dict(kind='online_relief_v2',reason=reason,ordinary_rounds=self.rounds,
            observations=self.observations,estimate=est,protected_demand=pressure)


def execute_full_batches(sources,workers,*,method,targets,capacity=32,batch=8,
                         warm_seconds=8.,measure_seconds=20.,finite=False,
                         timeout=600.,clock=time.perf_counter,offers=None,plateau=None,assembly=.1):
    """Finite B8 profile or fixed-population closed loop, followed by drain.

    Source dictionaries carry id/input_tokens/cap; worker.inputs resolves each
    generated key through source_id. Replacement cycles sources explicitly;
    repeated executions are NOT additional independent source samples.
    """
    if not sources or len({s['id'] for s in sources})!=len(sources):raise ValueError('Unique source list required')
    if set(targets)!=set(GROUPS) or any(type(v)is not int or v<0 for v in targets.values()):raise ValueError('Invalid class targets')
    enabled=[g for g in GROUPS if targets[g]]
    if not enabled or capacity<batch*len(enabled) or any(targets[g]<batch for g in enabled):raise ValueError('Need room and full cohort per enabled class')
    if batch<1 or warm_seconds<0 or measure_seconds<=0:raise ValueError('Invalid measurement window')
    if finite and sum(targets.values())!=len(sources):raise ValueError('Finite profile must cover each source exactly once')
    origin=clock();now=lambda:clock()-origin;cutoff=warm_seconds+measure_seconds
    pending={};live={};queue={g:deque() for g in GROUPS};all_specs={};completed=[]
    tasks=[];decisions=[];population=[];seq=0;serial=0;cursor=0;peak=0;stopped=False
    from .dynamic_b8_workload import refill_class
    from .pressure_b8 import PressurePolicy
    replay = offers is not None
    if replay or plateau:
        assert not finite and targets==dict(protected=8,ordinary=120) and assembly>0
        assert not (replay and plateau)
    future=deque(offers or [])
    if replay:
        assert future and all(0<=q['arrival']<cutoff for q in future)
        assert list(future)==sorted(future,key=lambda q:q['arrival'])
    policy=PressurePolicy() if method=='pressure' else OnlineReliefPolicy(method)
    latest_measure=None
    prefill_budget={g:batch for g in GROUPS}
    # Memory-only headroom for one batch of the other enabled class. Identical
    # across policies; no SM/time reservation or inference priority guarantee.
    group_limit=capacity-batch*(len(enabled)-1)
    def make(g):
        nonlocal serial,cursor
        source=sources[cursor%len(sources)];cursor+=1;serial+=1
        key=f'{g}-{serial:07d}'
        spec=dict(id=key,source_id=source['id'],group=g,arrival=now(),input_tokens=source['input_tokens'],cap=source['cap'])
        all_specs[key]=spec;queue[g].append(key)
    for g in GROUPS:
        if not replay:
            for _ in range(targets[g]):make(g)
    def counts():
        return {g:len(queue[g])+sum(r.spec['group']==g for r in live.values())+
                sum(t.group==g and t.phase=='prepare' for t in pending.values()) for g in GROUPS}
    def release(key):
        r=live.pop(key);output=workers.backends[key].output();ended=now()
        assert len(output)-r.spec['input_tokens']==r.generated
        completed.append(dict(**r.spec,admitted=r.admitted,finished=ended,response_seconds=ended-r.spec['arrival'],
            ttft_seconds=r.chunks[0]['time']-r.spec['arrival'],queue_seconds=r.admitted-r.spec['arrival'],
            committed_tokens=r.generated,chunks=r.chunks,verified_blocks=r.blocks,output=output))
        workers.release(key)
        if not finite and not stopped and not replay:
            make(refill_class(counts()['protected'],max(0.,ended-warm_seconds),plateau)
                 if plateau else r.spec['group'])
    try:
        while future or pending or live or any(queue.values()) or (replay and not stopped):
            if now()>timeout:raise TimeoutError('Full-batch run exceeded deadline')
            if not finite and not stopped and now()>=cutoff:
                stopped=True;latest_measure=now()
                # All offered requests drain; no future replacements.
            for f in [f for f in pending if f.done()]:
                task=pending.pop(f);result=f.result();ended=now()
                rec=dict(id=task.id,group=task.group,phase=task.phase,mode=task.mode,requests=list(task.requests),
                         spec=getattr(task,'spec',None),started=task.started,finished=ended,result=result,
                         ordinary_mode_at_dispatch=task.ordinary_mode_at_dispatch,measurement=task.started<cutoff and ended>warm_seconds)
                tasks.append(rec);policy.observe(rec)
                if task.phase=='prepare':
                    key=task.requests[0];n=result['initial_useful'];assert n>0
                    live[key]=S(spec=task.spec,admitted=task.started,mode=XP,phase='propose',ready=ended,
                                generated=n,blocks=0,chunks=[dict(time=ended,tokens=n)])
                    prefill_budget[task.group]=max(0,prefill_budget[task.group]-1)
                    if workers.backends[key].done:release(key)
                elif task.phase=='propose':
                    for key in task.requests:live[key].phase='verify';live[key].ready=ended
                else:
                    prefill_budget[task.group]=batch
                    assert set(result['progress'])==set(task.requests)
                    for key,n in result['progress'].items():
                        assert type(n)is int and n>=0
                        r=live[key];r.generated+=n;r.blocks+=1;r.phase='propose';r.ready=ended
                        if n:r.chunks.append(dict(time=ended,tokens=n))
                    for key in result['terminal']:release(key)
            if replay:
                slots=128-sum(counts().values())
                while slots and future and future[0]['arrival']<=now():
                    spec=future.popleft()
                    assert spec['id'] not in all_specs
                    all_specs[spec['id']]=spec
                    queue[spec['group']].append(spec['id'])
                    slots-=1
            c=counts()
            if plateau and not stopped:assert sum(c.values())==128
            elif not finite and not stopped and not replay:assert c==targets,(c,targets)
            population.append(dict(time=now(),counts=c,measurement=not stopped and now()>=warm_seconds))
            for g in enabled:
                if any(t.group==g for t in pending.values()):continue
                ready=sorted((k for k,r in live.items() if r.spec['group']==g),key=lambda k:(live[k].ready,k))
                verifying=[k for k in ready if live[k].phase=='verify']
                occupied=len(live)+sum(t.phase=='prepare' for t in pending.values())
                own=sum(r.spec['group']==g for r in live.values())
                if verifying:
                    selected=verifying;mode=live[selected[0]].mode;phase='verify'
                    assert len(selected)<=batch and all(live[k].mode==mode for k in selected)
                elif queue[g] and not (replay and ready and now()-live[ready[0]].ready>=assembly) and occupied<capacity and own<group_limit and (len(ready)<batch or prefill_budget[g]>0):
                    key=queue[g].popleft();selected=[key];mode=XP;phase='prepare'
                elif len(ready)>=batch or (replay and ready and now()-live[ready[0]].ready>=assembly) or ((finite or stopped) and ready and not queue[g]):
                    selected=ready[:batch];phase='propose'
                    pressure=bool(counts()['protected'])
                    if method=='pressure':
                        policy.busy=bool(queue['protected']) or counts()['protected']>=batch
                    mode,reason=(XP,dict(kind='protected_xp',reason='protected_xp')) if g=='protected' else policy.choose(pressure)
                    for key in selected:
                        decisions.append(dict(id=key,task=seq+1,time=now(),source=live[key].mode,destination=mode,
                            changed=live[key].mode!=mode,blocks=live[key].blocks,**reason))
                        live[key].mode=mode
                else:continue
                seq+=1
                t=S(id=seq,group=g,phase=phase,mode=mode,requests=tuple(selected),started=now(),
                    ordinary_mode_at_dispatch=mode if g=='ordinary' and phase!='prepare' else policy.mode)
                if phase=='prepare':t.spec=all_specs[selected[0]]
                pending[workers.submit(t)]=t
                peak=max(peak,len(live)+sum(t.phase=='prepare' for t in pending.values()));assert peak<=capacity
            if pending:wait(pending,timeout=.001,return_when=FIRST_COMPLETED)
            elif replay and (not stopped or future or live or any(queue.values())):time.sleep(.001)
            elif live or any(queue.values()):raise RuntimeError('Full batch readiness deadlock')
        assert len(completed)==len(all_specs)
        return dict(requests=completed,specs=list(all_specs.values()),tasks=tasks,decisions=decisions,population=population,
            elapsed_seconds=now(),peak_resident_requests=peak,capacity=capacity,batch_limit=batch,targets=targets,
            warm_seconds=warm_seconds,measure_seconds=measure_seconds,finite=finite,
            replacement_cutoff=latest_measure,scope='Timed partial batches' if replay else 'Full proposal batches until finite/drain tail; native DS ragged Target groups retained',
            cross_channel_phase_barriers=False,quiescent_admission=False,policy_kind='pressure_v3' if method=='pressure' else 'online_relief_v2',
            replay=replay,plateau=plateau,assembly=assembly,
            workload='arrivals' if replay else 'turnover' if plateau else 'original')
    finally:
        if pending:wait(pending)


class SourceInputs:
    """Map generated request IDs to immutable CPU tensors without GPU preloading."""
    def __init__(self, inputs):self.inputs=inputs;self.source_by_key={}
    def __getitem__(self,key):return self.inputs[self.source_by_key[key]]


class SourceWorkers:
    def __init__(self,worker,inputs):
        self.worker=worker;self.inputs=SourceInputs(inputs);worker.inputs=self.inputs
        self.backends=worker.backends
    def submit(self,task):
        if task.phase=='prepare':self.inputs.source_by_key[task.requests[0]]=task.spec['source_id']
        return self.worker.submit(task)
    def release(self,key):
        self.worker.release(key);self.inputs.source_by_key.pop(key,None)
