from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as S
import threading
from sllm_psd.async_native_serving import execute_async_serving,BacklogPolicy,XP,DS


class FakeWorkers:
    def __init__(self,hook=None):
        self.backends={};self.hook=hook
        self.pools={g:ThreadPoolExecutor(1) for g in ('protected','ordinary')}
    def submit(self,t):return self.pools[t.group].submit(self._run,t)
    def _run(self,t):
        if self.hook:self.hook(t)
        if t.phase=='prepare':
            class Backend:
                def __init__(self):self.ids=[5,6];self.done=False;self.left=3
                def output(self):return self.ids.copy()
            self.backends[t.requests[0]]=Backend()
            return {'initial_useful':1,'initial_output':[5,6]}
        result=dict(progress={},terminal=[])
        if t.phase=='verify':
            for key in t.requests:
                b=self.backends[key];b.ids.append(7);b.left-=1
                b.done=b.left==0;result['progress'][key]=1
                if b.done:result['terminal'].append(key)
        return result
    def release(self,key):self.backends.pop(key)
    def close(self):
        for pool in self.pools.values():pool.shutdown(wait=True)


def test_ordinary_prefill_cannot_block_protected_decode_or_live_refill():
    high_progress=threading.Event()
    ordinary_preparing=threading.Event()
    verifies=[]
    def hook(t):
        if t.phase=='prepare' and t.group=='ordinary':
            ordinary_preparing.set()
            assert high_progress.wait(3), 'Protected decode was stopped for another class admission'
        elif t.phase=='verify' and t.group=='protected':
            verifies.append(t.id)
            if len(verifies)>=2:high_progress.set()
    w=FakeWorkers(hook)
    specs=[dict(id=k,group=g,arrival=0.,input_tokens=1,cap=4) for k,g in
           (('h0','protected'),('h1','protected'),('o0','ordinary'),('o1','ordinary'))]
    try:
        r=execute_async_serving(specs,w,method='xp',capacity=4,batch_limit=2,timeout=5)
        assert ordinary_preparing.is_set() and len(r['requests'])==4 and not w.backends
        assert not r['quiescent_admission'] and not r['cross_channel_phase_barriers']
        assert all(q['committed_tokens']==4 and q['ttft_seconds']<=q['response_seconds'] for q in r['requests'])
        assert r['peak_resident_requests']<=4
    finally:w.close()


def test_backlog_policy_switches_at_commits_and_recovers_with_hysteresis():
    p=BacklogPolicy('adaptive')
    pressure=dict(protected_backlog=8,protected_active=4)
    recovery=dict(protected_backlog=0,protected_active=0)
    assert p.choose(pressure)[0]==XP
    for _ in range(2):p.observe(S(group='ordinary',phase='verify'))
    assert p.choose(pressure)[0]==DS
    assert p.choose(recovery)[0]==DS
    for _ in range(2):p.observe(S(group='ordinary',phase='verify'))
    assert p.choose(recovery)[0]==XP


def test_fixed_ds_does_not_silently_turn_into_adaptive_policy():
    p=BacklogPolicy('ds')
    assert p.choose(dict(protected_backlog=0,protected_active=0))[0]==DS
    p.observe(S(group='ordinary',phase='verify'))
    assert p.choose(dict(protected_backlog=100,protected_active=16))[0]==DS
