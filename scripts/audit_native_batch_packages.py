"""Audit checkpoint batch gates; does not infer a serving-speed result."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def audit(run):
    status=json.loads((run/'status.json').read_bytes());raw=(run/'calls.jsonl').read_bytes()
    assert status['passed'] and status['phase']=='completed' and hashlib.sha256(raw).hexdigest()==status['journal_sha256']
    rows=list(map(json.loads,raw.splitlines()));assert len(rows)==status['records']==22
    native=[r for r in rows if r['kind']=='B1native'];batch=[r for r in rows if r['kind']=='batch']
    assert len(native)==16 and Counter(r['mode'] for r in native)=={'xpress_r4':8,'dspark_b7':8}
    assert len({r['source_id'] for r in native})==8
    for r in native:
        assert r['passed'] and r['rounds']
        for step in r['rounds']:
            assert step['old_proposal']==step['new_proposal'] and step['old_output']==step['new_output'] and step['old_progress']==step['new_progress']
    assert Counter((r['batch'],r['case']) for r in batch)==Counter((b,c) for b in (4,8) for c in ('xp','ds','roundtrip'))
    committed=0;transitions=0;physical=[]
    for case in batch:
        assert case['passed'] and len(case['rounds'])==3
        previous={}
        for i,step in enumerate(case['rounds']):
            mode='dspark_b7' if case['case']=='ds' or (case['case']=='roundtrip' and i==1) else 'xpress_r4'
            assert step['mode']==mode and set(step['requests'])==set(step['outputs'])
            meta=step['draft']['batched_draft'];assert meta['backbone_calls']==1
            assert meta['backbone_tensor_batch']==meta['refiner_tensor_batch']==len(step['requests'])<=case['batch']
            assert meta['query_width']==(16 if mode=='xpress_r4' else 7)
            verification=step['verify']['verification'];groups=verification.get('groups',[verification])
            assert sum(g['batch'] for g in groups)==len(step['requests']);physical.extend(g['batch'] for g in groups)
            for e in step['draft']['events']:
                assert e['dst']==mode;transitions+=e['src']!=e['dst']
            for e in step['verify']['events']:
                b=e['block'];assert b['greedy_target_audit']['passed']
                output=step['outputs'][e['id']];assert len(output)==b['visible_tokens']
                assert step['verify']['progress'][e['id']]==b['progress'];committed+=b['progress']
                if e['id'] in previous:
                    old=previous[e['id']];assert output[:len(old)]==old and len(output)-len(old)==b['progress']
                previous[e['id']]=output
    sharing=status['projection_reuse'];assert sharing['passed'] and sharing['avoided_duplicate_bytes']==2489319424
    return dict(passed=True,journal_sha256=status['journal_sha256'],B1cases=16,batch_cases=6,unique_development_inputs=8,
        batched_committed_tokens=committed,request_mode_transitions=transitions,actual_target_batches=dict(Counter(physical)),
        avoided_duplicate_weight_bytes=sharing['avoided_duplicate_bytes'],peak_allocated=status['peak_allocated'],peak_reserved=status['peak_reserved'],
        scope='GPU correctness and originalweight resident-capacity only; no latency/speedup/N128/fullDSglobalallocator claim. XP4/DS7confidence0.8,greedy.')


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    proof=audit(a.run);a.output.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))


if __name__=='__main__':main()
