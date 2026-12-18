"""Frozen per-dataset128-input expansion, excluding reserved/development prompts."""
import hashlib
import json
from pathlib import Path
from sllm_psd.data import load_prepared


NAME='experiments/serving-cohort-256-20261206.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def development_sha(p):
    """Pin the original Windows CRLF serialization across Git LF checkouts.

    Only physical line endings normalize; JSON content and prompt hashes remain
    authoritative. The frozen submitted releases retain their original bytes.
    """
    raw=Path(p).read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    return hashlib.sha256(raw).hexdigest()
def prompt_sha(r):return hashlib.sha256(r['prompt'].encode()).hexdigest()


def excluded(root):
    plan=json.loads((root/'experiments/expanded-profile-selection.json').read_bytes())
    forbidden={r['prompt_sha256'] for k,rows in plan['groups'].items() if k!='main' for r in rows}
    development=json.loads((root/'experiments/gcp-scheduler-cohort-20261119.json').read_bytes())['main']
    forbidden.update(prompt_sha(r) for r in development)
    return plan,forbidden


def build(root,data_root):
    root,data_root=Path(root),Path(data_root);plan,forbidden=excluded(root);cache={};candidates={}
    def load(source,task,split):
        key=(source,task,split)
        if key not in cache:
            d=data_root/plan['datasets'][source]['directory']
            assert sha(d/'manifest.json') in plan['datasets'][source]['accepted_manifest_sha256']
            rows,_=load_prepared(d,task,split,-1);cache[key]={r['id']:r for r in rows}
        return cache[key]
    # Prefer historical main inputs; additional nonreserved MBPP inputs are
    # explicitly promoted from immutable existing snapshots, never future384.
    for entry in plan['groups']['main']:
        row=load(entry['dataset_source'],entry['task'],entry['split'])[entry['id']]
        assert prompt_sha(row)==entry['prompt_sha256']
        if prompt_sha(row) not in forbidden:
            candidates[entry['id']]=dict(entry,historical_main=True)
    extras=[]
    for split in ('train','validation_unused'):
        for r in load('full','mbpp',split).values():
            if prompt_sha(r) not in forbidden and r['id'] not in candidates:
                extras.append(dict(id=r['id'],task='mbpp',dataset_source='full',split=split,
                                   prompt_sha256=prompt_sha(r),historical_main=False,stratum='expanded_nonreserved'))
    selected=[]
    for task in ('gsm8k','mbpp'):
        rows=sorted([r for r in candidates.values() if r['task']==task],key=lambda r:r['prompt_sha256'])[:128]
        used={r['id'] for r in rows};hashes={r['prompt_sha256'] for r in rows}
        for r in sorted(extras,key=lambda r:(r['split']!='train',r['prompt_sha256'])):
            if len(rows)>=128 or task!='mbpp':break
            if r['id'] not in used and r['prompt_sha256'] not in hashes:
                rows.append(r);used.add(r['id']);hashes.add(r['prompt_sha256'])
        if len(rows)!=128:raise ValueError('Insufficient nonreserved unique '+task+' inputs')
        selected.extend(rows)
    return dict(schema_version=1,scope='Existing development/main snapshots, not a new heldout test. No reserved future384 or engineering prompts.',
        source_selection_sha256=sha(root/'experiments/expanded-profile-selection.json'),
        development_cohort_sha256=development_sha(root/'experiments/gcp-scheduler-cohort-20261119.json'),
        unique_requests_per_dataset=128,dataset_counts=dict(gsm8k=128,mbpp=128),requests=selected)


def load_inputs(root,data_root):
    root,data_root=Path(root),Path(data_root)
    # Explicit, independently validated portable input artifact. Historical
    # prepared-snapshot path below is unchanged and retains its manifest checks.
    from public_final_inputs import NAME as PORTABLE_NAME, materialize
    if (data_root/PORTABLE_NAME).is_file():
        rows,_,_,digest=materialize(root,data_root)
        return rows,digest
    path=root/NAME;cohort=json.loads(path.read_bytes());plan,forbidden=excluded(root)
    assert cohort['source_selection_sha256']==sha(root/'experiments/expanded-profile-selection.json')
    assert cohort['development_cohort_sha256']==development_sha(root/'experiments/gcp-scheduler-cohort-20261119.json')
    assert len(cohort['requests'])==256 and len({r['id'] for r in cohort['requests']})==256
    assert len({r['prompt_sha256'] for r in cohort['requests']})==256
    cache={};rows=[]
    for e in cohort['requests']:
        assert e['prompt_sha256'] not in forbidden
        key=e['dataset_source'],e['task'],e['split']
        if key not in cache:
            d=data_root/plan['datasets'][key[0]]['directory'];assert sha(d/'manifest.json') in plan['datasets'][key[0]]['accepted_manifest_sha256']
            rr,_=load_prepared(d,key[1],key[2],-1);cache[key]={r['id']:r for r in rr}
        r=cache[key][e['id']];assert prompt_sha(r)==e['prompt_sha256'];rows.append(dict(e,prompt=r['prompt']))
    assert all(sum(r['task']==task for r in rows)==128 for task in ('gsm8k','mbpp'))
    return rows,sha(path)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--data-root',type=Path,default=Path('.'));a=p.parse_args()
    result=build(a.root,a.data_root);out=a.root/NAME
    with out.open('x',newline='\n') as f:f.write(json.dumps(result,indent=2)+'\n')
    rows,digest=load_inputs(a.root,a.data_root)
    print(json.dumps(dict(requests=len(rows),sha256=digest,new_nonreserved_inputs=sum(not r['historical_main'] for r in rows))))
