"""Per-dataset128 prompt audit and bootstrap; repeats are not independent N."""
from collections import Counter,defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import tempfile
from audit_native_package_costs import audit as audit_small_resources,POLICIES


def audit(root,bootstrap=10000):
    root=Path(root);status=json.loads((root/'status.json').read_bytes());raw=(root/'calls.jsonl').read_bytes()
    assert status['passed'] and status['stage']=='completed' and not status['clean_profile_hooks']
    assert status['repeats']==3 and len(status['source_ids'])==len(set(status['source_ids']))
    tasks=tuple(status['dataset_counts']);assert tasks and set(tasks).issubset({'gsm8k','mbpp'})
    assert all(v==128 for v in status['dataset_counts'].values())
    n=128*len(tasks);assert len(status['source_ids'])==n
    assert hashlib.sha256(raw).hexdigest()==status['journal_sha256']
    rows=[json.loads(line) for line in raw.splitlines()];assert len(rows)==status['records']==n*9+72
    references={};clean=defaultdict(list);seen=set();by_task=defaultdict(set)
    for row in rows:
        key=row['policy'],row['source_id'];assert row['policy'] in POLICIES
        fullkey=(*key,row['kind'],row.get('repeat'));assert fullkey not in seen;seen.add(fullkey)
        assert row['source_id'] in status['source_ids'] and row['dataset'] in ('gsm8k','mbpp')
        assert row['source_id'].startswith(row['dataset']+'/')
        assert len(row['output_ids'])==row['input_tokens']+row['new_tokens'] and 0<row['new_tokens']<=status['cap']
        tail=row['output_ids'][row['input_tokens']:]
        assert 151645 not in tail or tail.index(151645)==len(tail)-1
        if key in references:assert references[key]==row['output_ids']
        references[key]=row['output_ids']
        if row['kind']=='clean':
            assert 'supported_flops' not in row and 'events' not in row and row['seconds']>0
            clean[row['dataset'],row['policy']].append(row);by_task[row['dataset']].add(row['source_id'])
        else:assert row['kind'] in ('stages','flops','memory') and row['matched']
    assert all(len(by_task[t])==128 for t in tasks)
    assert len(clean)==3*len(tasks) and all(len(v)==384 for v in clean.values())
    for values in clean.values():
        assert all(sorted(r['repeat'] for r in values if r['source_id']==id)==[0,1,2] for id in {r['source_id'] for r in values})
    resource_ids={r['source_id'] for r in rows if r['kind']!='clean'};assert len(resource_ids)==8
    assert all(sum(id.startswith(t+'/') for id in resource_ids)==(8//len(tasks)) for t in tasks)
    subset=[r for r in rows if r['source_id'] in resource_ids]
    # Reuse the independently tested complete native diagnostic validator.
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp);payload=('\n'.join(map(json.dumps,subset))+'\n').encode()
        small=dict(status,source_ids=sorted(resource_ids),records=len(subset),journal_sha256=hashlib.sha256(payload).hexdigest())
        (d/'status.json').write_text(json.dumps(small));(d/'calls.jsonl').write_bytes(payload)
        resource_audit=audit_small_resources(d)
    import numpy as np
    result={};rng=np.random.default_rng(0)
    for (task,policy),values in clean.items():
        ids=sorted({r['source_id'] for r in values})
        times=np.array([statistics.mean(r['seconds'] for r in values if r['source_id']==id) for id in ids])
        tokens=np.array([statistics.mean(r['new_tokens'] for r in values if r['source_id']==id) for id in ids])
        indices=rng.integers(0,128,size=(bootstrap,128));means=times[indices].mean(axis=1)
        throughput=tokens[indices].sum(axis=1)/times[indices].sum(axis=1)
        flops=[r for r in rows if r['dataset']==task and r['policy']==policy and r['kind']=='flops']
        result[task+'|'+policy]=dict(unique_requests=128,repeats=3,mean_request_seconds=float(times.mean()),
            mean_request_seconds_CI95=np.quantile(means,[.025,.975]).tolist(),
            pooled_tokens_per_second=float(tokens.sum()/times.sum()),
            pooled_tokens_per_second_CI95=np.quantile(throughput,[.025,.975]).tolist(),
            mean_output_tokens=float(tokens.mean()),resource_subset_N=8//len(tasks),
            supported_flops_per_useful_token=sum(r['supported_flops'] for r in flops)/sum(r['new_tokens'] for r in flops))
    return dict(passed=True,records=len(rows),journal_sha256=status['journal_sha256'],cohort_sha256=status['cohort_sha256'],
                device=status['device'],results=result,resource_audit=resource_audit,
                limitations=['Native B1, not batch32 serving','Supported operators only, fused SDPA omitted',
                    'Both packages resident','No new heldout generalization','Prompt bootstrap, repeats averaged within prompt; not serving-trace uncertainty'])


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.root);a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,records=result['records'])))
