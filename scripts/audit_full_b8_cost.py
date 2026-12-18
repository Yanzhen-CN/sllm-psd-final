"""Audit prefix-only supported arithmetic against its exact clean task ledger."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def audit(root,timing):
    from audit_full_b8 import audit as timing_audit
    proof=timing_audit(timing);root,timing=Path(root),Path(timing)
    s=json.loads((root/'status.json').read_bytes());raw=(root/'calls.jsonl').read_bytes()
    assert s['passed'] and s['subset_only'] and not s['full_run_total'] and not s['serial_timing_claim']
    assert s['timing_sha256']==proof['journal_sha256'] and hashlib.sha256(raw).hexdigest()==s['journal_sha256']
    rows=list(map(json.loads,raw.splitlines()));refs={(r['dataset'],r['method']):r for r in
        map(json.loads,(timing/'calls.jsonl').read_bytes().splitlines()) if r['kind']=='clean' and r['repeat']==0}
    assert len(rows)==s['records']==len(refs) and Counter((r['dataset'],r['method']) for r in rows)==Counter(refs.keys())
    summaries=[];matrices=0
    for row in rows:
        assert row['subset_only'] and not row['full_run_total'] and row['actions_match']
        ref=refs[row['dataset'],row['method']];tasks=[t for t in sorted(ref['result']['tasks'],key=lambda t:t['id']) if t['id']<=row['prefix_last_task']]
        assert [a['id'] for a in row['actions']]==[t['id'] for t in tasks]
        costs=defaultdict(Counter);tokens=Counter();sources=set();verified=Counter()
        for action,task in zip(row['actions'],tasks):
            g,mode,phase=task['group'],task['mode'],task['phase']
            assert (action['group'],action['mode'],action['phase'])==(g,mode,phase)
            operators=Counter()
            for op in action['operator_ledger']:
                assert op['scope']==f"native_cost/{g}/{mode}/{phase}/{task['id']}"
                v=op['supported_flops'];assert type(v)is int and v>0
                if op['operator'] in ('aten::mm','aten::addmm','aten::bmm'):
                    left,right=op['input_shapes'][1:3] if op['operator']=='aten::addmm' else op['input_shapes'][:2]
                    if op['operator']=='aten::bmm':b,m,k=left;b2,k2,n=right;assert b==b2
                    else:m,k=left;k2,n=right;b=1
                    assert k==k2 and v==2*b*m*k*n;matrices+=1
                operators[op['operator']]+=v
            assert dict(operators)==action['by_operator'] and sum(operators.values())==action['supported_flops']>0
            costs[g][phase]+=action['supported_flops']
            if phase=='prepare':tokens[g]+=task['result']['initial_useful'];sources.add(task['spec']['source_id'])
            elif phase=='verify':tokens[g]+=sum(task['result']['progress'].values());verified[g]+=1
        assert row['unique_sources']==len(sources) and all(verified[g]>=2 for g in costs)
        for g,c in costs.items():
            expected=dict(supported_flops=sum(c.values()),by_phase=dict(c),useful_tokens=tokens[g],
                supported_flops_per_useful_token=sum(c.values())/tokens[g])
            assert row['summary'][g]==expected
            summaries.append(dict(dataset=row['dataset'],method=row['method'],group=g,**expected))
    return dict(passed=True,subset_only=True,full_run_total=False,records=len(rows),matrix_events_checked=matrices,
        summary=summaries,journal_sha256=hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('root',type=Path);p.add_argument('--timing',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.root,a.timing)
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'audit.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='summary'}))
