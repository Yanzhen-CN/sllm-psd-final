"""CPU-only independent ledger audit and class/window summaries."""
from collections import Counter
from statistics import mean


def audit_result(r,method):
    specs={s['id']:s for s in r['specs']};done={q['id']:q for q in r['requests']}
    assert len(specs)==len(r['specs'])==len(done)==len(r['requests']) and specs.keys()==done.keys()
    assert r['peak_resident_requests']<=r['capacity'] and not r['cross_channel_phase_barriers']
    tasks={t['id']:t for t in r['tasks']};assert len(tasks)==len(r['tasks'])
    prior={};ledger=Counter();initial=Counter();mode={};proposals=Counter();vshapes=Counter();timeline=[];released={}
    for key,q in done.items():
        assert all(q[k]==specs[key][k] for k in specs[key])
        assert q['response_seconds']==q['finished']-q['arrival'] and q['queue_seconds']==q['admitted']-q['arrival']
        assert q['ttft_seconds']==q['chunks'][0]['time']-q['arrival']
        assert sum(c['tokens'] for c in q['chunks'])==q['committed_tokens']==len(q['output'])-q['input_tokens']<=q['cap']
        released[key]=q['finished']
    lastgroup={}
    for task in sorted(tasks.values(),key=lambda t:t['id']):
        phase=task['phase'];keys=task['requests'];g=task['group'];n=len(keys)
        assert len(set(keys))==n and task['finished']>=task['started']
        assert all(specs[k]['group']==g for k in keys)
        if g in lastgroup:assert lastgroup[g]['finished']<=task['started']
        lastgroup[g]=task
        if phase=='prepare':
            assert n==1 and keys[0] not in prior
            initial[keys[0]]=task['result']['initial_useful'];mode[keys[0]]='xpress_r4'
            timeline.append((task['started'],1,keys[0]));timeline.append((released[keys[0]],-1,keys[0]))
        else:
            assert 0<n<=r['batch_limit']
            for k in keys:
                assert k in prior and prior[k]['finished']<=task['started']
                assert phase==('verify' if prior[k]['phase']=='propose' else 'propose')
            if phase=='propose':
                # Finite source exhaustion/drain is explicitly outside strict fullB8.
                if not r['finite'] and not r.get('replay') and task['started']<r['replacement_cutoff']:assert n==r['batch_limit']
                meta=task['result'].get('batched_draft')
                if meta:assert meta['backbone_tensor_batch']==meta['refiner_tensor_batch']==n
                proposals[g,n]+=1
                if g=='protected' or method=='xp':assert task['mode']=='xpress_r4'
                elif method=='ds':assert task['mode']=='dspark_b7'
                for k in keys:mode[k]=task['mode']
            else:
                assert set(task['result']['progress'])==set(keys)
                assert all(mode[k]==task['mode'] for k in keys)
                for k,v in task['result']['progress'].items():assert type(v)is int and v>=0;ledger[k]+=v
                for event in task['result'].get('events',[]):
                    proof=event.get('block',{}).get('greedy_target_audit')
                    if proof:assert proof['passed']
                meta=task['result'].get('verification')
                if meta:
                    for sub in meta.get('groups',[meta]):vshapes[g,sub['batch']]+=1
        for k in keys:prior[k]=task
    occ=peak=0
    for _,delta,_ in sorted(timeline):occ+=delta;peak=max(peak,occ);assert 0<=occ<=r['capacity']
    assert occ==0 and peak==r['peak_resident_requests']
    assert all(initial[k]+ledger[k]==q['committed_tokens'] for k,q in done.items())
    for d in r['decisions']:
        t=tasks[d['task']];assert d['id'] in t['requests'] and t['phase']=='propose' and d['destination']==t['mode']
        assert d['changed']==(d['source']!=d['destination'])
        events=t['result'].get('events',[])
        if events:
            e=next(e for e in events if e['id']==d['id']);assert (e['src'],e['dst'])==(d['source'],d['destination'])
    if r.get('replay'):
        assert all(sum(p['counts'].values())<=128 for p in r['population'])
        assert all(q['arrival']<=q['admitted']<=q['finished'] for q in done.values())
    elif r.get('plateau'):
        assert all(sum(p['counts'].values())==128 for p in r['population'] if p['measurement'])
    elif not r['finite']:
        assert all(p['counts']==r['targets'] for p in r['population'] if p['measurement'])
        assert sum(r['targets'].values())==128 or sum(r['targets'].values())==16 # native gate
    return dict(passed=True,requests=len(done),unique_sources=len({s['source_id'] for s in specs.values()}),
        peak_resident=peak,proposal_batches={str(k):v for k,v in proposals.items()},
        target_subbatches={str(k):v for k,v in vshapes.items()},transitions=sum(d['changed'] for d in r['decisions']))


def window_summary(r):
    start,end=(0.,r['elapsed_seconds']) if r['finite'] else (r['warm_seconds'],r['warm_seconds']+r['measure_seconds'])
    result={}
    for g in ('protected','ordinary'):
        qs=[q for q in r['requests'] if q['group']==g]
        if not qs:continue
        completions=[q for q in qs if start<=q['finished']<end]
        tokens=sum(c['tokens'] for q in qs for c in q['chunks'] if start<=c['time']<end)
        intervals=[b['time']-a['time'] for q in qs for a,b in zip(q['chunks'],q['chunks'][1:]) if start<=b['time']<end]
        response=sorted(q['response_seconds'] for q in completions)
        groups=[t for t in r['tasks'] if t['group']==g and t['phase']=='verify' and start<=t['finished']<end]
        result[g]=dict(window_useful_tokens=tokens,window_tokens_per_second=tokens/(end-start),
            window_completed_requests=len(completions),mean_response_completed_window=mean(response) if response else None,
            p95_response_completed_window=response[min(len(response)-1,int(.95*(len(response)-1)))] if response else None,
            mean_chunk_gap_seconds=mean(intervals) if intervals else None,
            mean_ttft_completed_window=mean(q['ttft_seconds'] for q in completions) if completions else None,
            mean_admitted_service_completed_window=mean(q['finished']-q['admitted'] for q in completions) if completions else None,
            verified_batches_in_window=len(groups),all_offered_requests=len(qs),
            all_offered_mean_response=mean(q['response_seconds'] for q in qs),
            all_offered_useful_tokens=sum(q['committed_tokens'] for q in qs),
            transitions=sum(d['changed'] for d in r['decisions'] if d['id'] in {q['id'] for q in qs}))
    return dict(start=start,end=end,classes=result,
        limitation='Window completion latency is censored: also report all-offered latency including drain; prefill tokens included in useful throughput')
