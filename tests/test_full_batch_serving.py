from collections import Counter
from types import SimpleNamespace as S
import time
import copy
import pytest
from test_async_native_serving import FakeWorkers
from sllm_psd.full_batch_serving import execute_full_batches,OnlineReliefPolicy,SourceInputs
from sllm_psd.async_native_serving import XP,DS
from sllm_psd.full_batch_evidence import audit_result,window_summary


def sources(n=128):return [dict(id=f's{i}',input_tokens=1,cap=4) for i in range(n)]


@pytest.mark.parametrize('high',[64,32,16,8])
def test_fixed_population_refills_and_only_full_batches_before_drain(high):
    w=FakeWorkers(lambda t:time.sleep(.0002))
    try:
        r=execute_full_batches(sources(),w,method='xp',targets=dict(protected=high,ordinary=128-high),
            capacity=24,batch=8,warm_seconds=0.,measure_seconds=.06,timeout=8)
        assert r['peak_resident_requests']<=24
        assert all(p['counts']==dict(protected=high,ordinary=128-high) for p in r['population'] if p['measurement'])
        assert len(r['requests'])>=128 and len(r['requests'])==len(r['specs'])
        assert len({q['id'] for q in r['requests']})==len(r['requests'])
        main=[t for t in r['tasks'] if t['phase']=='propose' and t['started']<r['replacement_cutoff']]
        assert main and all(len(t['requests'])==8 for t in main)
        assert all(q['committed_tokens']==4 for q in r['requests'])
        assert not r['cross_channel_phase_barriers']
        assert audit_result(r,'xp')['passed']
    finally:w.close()


def test_profile_finite_source_coverage_and_tail_are_explicit():
    w=FakeWorkers()
    try:
        r=execute_full_batches(sources(),w,method='ds',targets=dict(protected=0,ordinary=128),
            capacity=8,batch=8,finite=True,timeout=8)
        assert len(r['requests'])==128 and len({s['source_id'] for s in r['specs']})==128
        assert all(t['mode']==DS for t in r['tasks'] if t['phase']=='propose')
        assert all(len(t['requests'])==8 for t in r['tasks'] if t['phase']=='propose')
        assert audit_result(r,'ds')['passed']
        assert window_summary(r)['classes']['ordinary']['window_completed_requests']==128
    finally:w.close()


def test_arbitrary_seventeen_uses_rotation_not_permanent_singleton():
    w=FakeWorkers(lambda t:time.sleep(.0001))
    try:
        r=execute_full_batches(sources(),w,method='xp',targets=dict(protected=17,ordinary=111),
            capacity=32,batch=8,warm_seconds=0.,measure_seconds=.08,timeout=8)
        assert all(p['counts']==dict(protected=17,ordinary=111) for p in r['population'] if p['measurement'])
        assert all(len(t['requests'])==8 for t in r['tasks'] if t['phase']=='propose' and t['started']<r['replacement_cutoff'])
    finally:w.close()


def observation(group,mode,seconds,tokens,tag):
    return dict(group=group,phase='verify',requests=list(range(8)),started=0.,finished=seconds,
        result=dict(progress={i:tokens for i in range(8)}),ordinary_mode_at_dispatch=tag,mode=mode)


def test_online_policy_uses_observed_relief_and_rejects_no_benefit():
    p=OnlineReliefPolicy('adaptive')
    assert p.choose(True)[0]==XP
    for _ in range(8):p.observe(observation('ordinary',XP,.1,1,XP))
    assert p.choose(True)[0]==DS # explicit bounded exploration, not invented cost
    for _ in range(4):
        p.observe(observation('ordinary',DS,.2,1,DS))
        p.observe(observation('protected',XP,.08,1,DS))
        p.observe(observation('protected',XP,.1,1,XP))
    assert p.choose(True)[0]==DS
    assert p.estimates()['protected_relief']>0
    for _ in range(4):p.observe(observation('ordinary',DS,.2,1,DS))
    assert p.choose(False)[0]==XP
    q=OnlineReliefPolicy('adaptive')
    for _ in range(8):
        for m in (XP,DS):
            q.observe(observation('ordinary',m,.1,1,m))
            q.observe(observation('protected',XP,.1 if m==XP else .2,1,m))
    q.last_probe=q.rounds
    assert q.choose(True)[0]==XP


def test_late_completion_keeps_dispatch_mode_label_and_input_alias_is_explicit():
    p=OnlineReliefPolicy('adaptive');p.mode=DS
    p.observe(observation('protected',XP,.1,1,XP))
    assert len(p.hist['protected',XP,(8,0)])==1
    x=SourceInputs({'source':'cpu tensor'});x.source_by_key['request']='source'
    assert x['request']=='cpu tensor'


def test_worker_failure_is_propagated_and_capacity_contract_checked():
    def fail(t):
        if t.phase=='verify':raise RuntimeError('paid operation failed')
    w=FakeWorkers(fail)
    try:
        with pytest.raises(RuntimeError,match='paid operation failed'):
            execute_full_batches(sources(16),w,method='xp',targets=dict(protected=8,ordinary=8),capacity=16,batch=8)
        with pytest.raises(ValueError,match='room'):
            execute_full_batches(sources(),w,method='xp',targets=dict(protected=8,ordinary=120),capacity=8,batch=8)
    finally:w.close()


def test_independent_ledger_audit_rejects_token_and_population_tampering():
    w=FakeWorkers()
    try:
        r=execute_full_batches(sources(16),w,method='xp',targets=dict(protected=8,ordinary=8),capacity=16,
            batch=8,warm_seconds=0.,measure_seconds=.015,timeout=8)
        assert audit_result(r,'xp')['passed']
        broken=copy.deepcopy(r);broken['requests'][0]['committed_tokens']+=1
        with pytest.raises(AssertionError):audit_result(broken,'xp')
        broken=copy.deepcopy(r)
        next(p for p in broken['population'] if p['measurement'])['counts']['protected']=7
        with pytest.raises(AssertionError):audit_result(broken,'xp')
    finally:w.close()
