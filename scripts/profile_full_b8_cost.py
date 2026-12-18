"""Separate bounded operator replay: preparation through two verify batches/class.

This is a labelled prefix diagnostic, NEVER an extrapolated full-run total.
Replay the recorded action sequence, not the online policy. No timing claims.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as S


def main():
    p=argparse.ArgumentParser(__doc__)
    for n in ('root','assets','data-root','timing','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--expected-gpu',required=True);a=p.parse_args()
    from audit_full_b8 import audit
    timing=audit(a.timing)
    refs=[r for r in map(json.loads,(a.timing/'calls.jsonl').read_text().splitlines()) if r['kind']=='clean' and r['repeat']==0]
    a.output.mkdir(parents=True,exist_ok=False)
    status=dict(passed=False,phase='loading',records=0,scope=__doc__,timing_sha256=timing['journal_sha256'],
        subset_only=True,full_run_total=False,serial_timing_claim=False)
    def save():(a.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save();worker=None
    try:
        import torch
        from serving_cohort_256 import load_inputs
        from sllm_psd.async_native_serving import AsyncNativeWorkers,XP,DS
        from sllm_psd.full_batch_serving import SourceWorkers
        from sllm_psd.async_serving_evidence import action_signature
        from sllm_psd.independent_cost_replay import summarize_flop_events
        from sllm_psd.scheduler_package import load_package
        torch.set_num_threads(2);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        xp=load_package(a.root,XP,a.assets,expected_gpu=a.expected_gpu)
        ds=load_package(a.root,DS,a.assets,shared_target=xp.target,shared_tokenizer=xp.tokenizer,
            expected_gpu=a.expected_gpu,dspark_confidence_threshold=.8,reuse_target_projections=True)
        rows,_=load_inputs(a.root,a.data_root);inputs={}
        for row in rows:
            text=xp.tokenizer.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=False,
                add_generation_prompt=True,enable_thinking=False)
            inputs[row['id']]=xp.tokenizer.encode(text,return_tensors='pt')
        streams={g:torch.cuda.Stream(priority=-1 if g=='protected' else 0) for g in ('protected','ordinary')}
        with (a.output/'calls.jsonl').open('x') as journal:
            for ref in refs:
                worker=AsyncNativeWorkers(torch,{XP:xp,DS:ds},{},streams,audit_target=True);wrapped=SourceWorkers(worker,inputs)
                required={g for g,n in ref['result']['targets'].items() if n};verified=Counter();counts={g:Counter() for g in required}
                useful=Counter();actions=[];prefix=[];seen=set()
                for recorded in sorted(ref['result']['tasks'],key=lambda t:t['id']):
                    prefix.append(recorded)
                    if recorded['phase']=='verify':verified[recorded['group']]+=1
                    if all(verified[g]>=2 for g in required):break
                assert all(verified[g]>=2 for g in required),'No two-batch resource diagnostic available'
                for recorded in prefix:
                    task=S(**{k:recorded[k] for k in ('id','group','phase','mode','requests','spec')})
                    if task.phase=='prepare':wrapped.inputs.source_by_key[task.requests[0]]=task.spec['source_id'];seen.add(task.spec['source_id'])
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True,with_flops=True) as prof:
                        with torch.profiler.record_function(f'native_cost/{task.group}/{task.mode}/{task.phase}/{task.id}'):
                            result=worker._run(task)
                    counted=summarize_flop_events(prof.events())
                    assert counted['unscoped_flops']==0 and set(counted['by_group'])=={task.group}
                    assert action_signature(recorded,result)==action_signature(recorded,recorded['result'])
                    value=counted['supported_flops'];counts[task.group][task.phase]+=value
                    if task.phase=='prepare':useful[task.group]+=result['initial_useful']
                    elif task.phase=='verify':
                        useful[task.group]+=sum(result['progress'].values())
                        assert all(e['block']['greedy_target_audit']['passed'] for e in result['events'])
                    actions.append(dict(id=task.id,group=task.group,mode=task.mode,phase=task.phase,
                        supported_flops=value,by_operator=counted['by_operator'],operator_ledger=counted['operator_ledger']))
                    terminal=([task.requests[0]] if task.phase=='prepare' and worker.backends[task.requests[0]].done else
                        result.get('terminal',()) if task.phase=='verify' else ())
                    for key in terminal:wrapped.release(key)
                summary={g:dict(supported_flops=sum(counts[g].values()),by_phase=dict(counts[g]),useful_tokens=useful[g],
                    supported_flops_per_useful_token=sum(counts[g].values())/useful[g]) for g in required}
                journal.write(json.dumps(dict(dataset=ref['dataset'],method=ref['method'],reference_repeat=0,
                    subset_only=True,full_run_total=False,actions_match=True,unique_sources=len(seen),
                    prefix_last_task=prefix[-1]['id'],summary=summary,actions=actions))+'\n')
                journal.flush();status['records']+=1;save();worker.close();worker=None;torch.cuda.empty_cache()
            status.update(passed=True,phase='completed')
    except BaseException as e:status.update(phase='failed',error=repr(e));raise
    finally:
        if worker:worker.close()
        path=a.output/'calls.jsonl'
        if path.exists():status['journal_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        save()


if __name__=='__main__':main()
