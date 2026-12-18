"""Independent CPU audit of full-B8 task/population ledgers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from sllm_psd.full_batch_evidence import audit_result,window_summary


def audit(root):
    root=Path(root);s=json.loads((root/'status.json').read_bytes());raw=(root/'calls.jsonl').read_bytes()
    assert s['passed'] and s['phase']=='completed' and s['gate_audit']['passed']
    assert not s['arithmetic_profile_in_timing'] and hashlib.sha256(raw).hexdigest()==s['journal_sha256']
    rows=[json.loads(l) for l in raw.splitlines()];assert len(rows)==s['records']
    main=[r for r in rows if r['kind'] in ('clean','gate')]
    expected=(Counter((m,0) for m in ('xp','ds','adaptive')) if s['kind']=='gate' else
        Counter((m,i) for m in (('xp','ds') if s['kind']=='profile' else ('xp','ds','adaptive')) for i in range(3)))
    dynamic=s['kind'] in ('arrivals','turnover')
    if dynamic:
        from sllm_psd.dynamic_b8_workload import arrival_trace,refill_class
        repeats=5 if s['kind']=='arrivals' else 1
        expected=Counter((m,i) for m in ('xp','ds','adaptive','pressure') for i in range(repeats))
        assert len(s['configs'])==repeats
        assert s['stream_priorities']=={'protected':-1,'ordinary':0}
    assert Counter((r['method'],r['repeat']) for r in main)==expected
    summary=[];reference=None
    for row in rows:
        assert row['dataset']==s['dataset'] and row['audit']==audit_result(row['result'],row['method'])
        assert row['summary']==window_summary(row['result'])
        if row['kind']=='clean':
            assert len(row['sources'])==128 and len({q['id'] for q in row['sources']})==128
            if reference is None:reference=row['sources']
            assert row['sources']==reference
            r=row['result']
            if s['kind']=='profile':assert r['finite'] and r['capacity']==8 and len(r['requests'])==128
            elif dynamic:
                assert r['workload']==s['kind'] and r['capacity']==32 and r['batch_limit']==8
                cfg=s['configs'][row['repeat']]
                if s['kind']=='arrivals':
                    assert r['replay'] and r['specs']==arrival_trace(reference,cfg['phases'],cfg['seed'])
                    assert r['measure_seconds']==sum(p[0] for p in cfg['phases'])
                else:
                    assert r['plateau']==cfg['plateau'] and r['measure_seconds']==7*r['plateau']
                    h=8
                    assert [q['group'] for q in r['specs'][:128]]==['protected']*8+['ordinary']*120
                    for old,new in zip(r['requests'],r['specs'][128:]):
                        h-=int(old['group']=='protected')
                        assert new['group']==refill_class(h,max(0.,old['finished']-8),r['plateau'])
                        h+=int(new['group']=='protected')
                assert len(r['decisions'])==sum(len(t['requests']) for t in r['tasks'] if t['phase']=='propose')
                assert all(d['kind']=='pressure_v3' for d in r['decisions'] if row['method']=='pressure' and d['id'].startswith('ordinary-'))
            else:
                assert not r['finite'] and r['capacity']==32
                assert r['targets']==dict(protected=s['high'],ordinary=128-s['high'])
                assert r['warm_seconds']==8. and r['measure_seconds']==20.
            summary.append(dict(method=row['method'],repeat=row['repeat'],summary=row['summary'],audit=row['audit'],peak_allocated=row['peak_allocated']))
    return dict(passed=True,dataset=s['dataset'],kind=s['kind'],high=s['high'],records=len(rows),
        journal_sha256=hashlib.sha256(raw).hexdigest(),summary=summary,
        scope='Dynamic B8 with admission and drain' if dynamic else 'Closed-loop request ratio and full proposal batches; Target subgroups reported; not physical SM proof')


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.root);a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='summary'}))
