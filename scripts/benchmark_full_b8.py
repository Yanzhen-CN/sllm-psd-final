"""Matched-entry B8 profiling and full-proposal closed-loop serving sweep.

Uses the same frozen XP/DS packages and private native bootstrap as serving.
This is NOT a replacement for native B1 generator latency. Preparation includes
both compatibility templates; warmed D/F/V and preparation are reported apart.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time


def main(dynamic=None):
    p=argparse.ArgumentParser(__doc__)
    for name in ('root','assets','data-root','output','gate'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expected-gpu',required=True)
    p.add_argument('--dataset',choices=('gsm8k','mbpp'),required=True)
    p.add_argument('--kind',choices=('gate','profile','sweep'),required=True)
    p.add_argument('--high',type=int,choices=(8,16,32,64),default=64)
    if dynamic:p.add_argument('--workload',choices=('turnover','arrivals'),required=True)
    a=p.parse_args()
    from audit_independent_native_gate import audit
    proof=audit(a.gate);gs=json.loads((a.gate/'status.json').read_bytes())
    assert gs['batch_per_channel']==8 and gs['device']==a.expected_gpu
    assert gs['assets_receipt_sha256']==hashlib.sha256(a.assets.read_bytes()).hexdigest()
    a.output.mkdir(parents=True,exist_ok=False)
    status=dict(passed=False,phase='loading',records=0,kind=a.kind,dataset=a.dataset,high=a.high,
        batch_limit=8,gate_audit=proof,scope=__doc__,arithmetic_profile_in_timing=False)
    def save():(a.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save();worker=None
    try:
        import torch
        from serving_cohort_256 import load_inputs
        from sllm_psd.scheduler_package import load_package
        from sllm_psd.async_native_serving import AsyncNativeWorkers,XP,DS
        from sllm_psd.full_batch_serving import execute_full_batches,SourceWorkers
        from sllm_psd.full_batch_evidence import audit_result,window_summary
        torch.set_num_threads(2);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        xp=load_package(a.root,XP,a.assets,expected_gpu=a.expected_gpu)
        ds=load_package(a.root,DS,a.assets,shared_target=xp.target,shared_tokenizer=xp.tokenizer,
            expected_gpu=a.expected_gpu,dspark_confidence_threshold=.8,reuse_target_projections=True)
        streams={g:torch.cuda.Stream(priority=-1 if g=='protected' else 0) for g in ('protected','ordinary')}
        worker=AsyncNativeWorkers(torch,{XP:xp,DS:ds},{},streams,audit_target=a.kind=='gate')
        rows,digest=load_inputs(a.root,a.data_root);rows=[r for r in rows if r['task']==a.dataset];assert len(rows)==128
        def encode(row):
            text=xp.tokenizer.apply_chat_template([dict(role='user',content=row['prompt'])],tokenize=False,
                add_generation_prompt=True,enable_thinking=False)
            return xp.tokenizer.encode(text,return_tensors='pt')
        inputs={r['id']:encode(r) for r in rows}
        sources=[dict(id=r['id'],input_tokens=inputs[r['id']].shape[1],cap=64 if i%3==0 else 192) for i,r in enumerate(rows)]
        if a.kind=='gate':sources=[dict(s,cap=96) for s in sources[:16]]
        wrapped=SourceWorkers(worker,inputs)
        status.update(device=torch.cuda.get_device_name(),cohort_sha256=digest,source_count=len(sources),
            stream_priorities={g:s.priority for g,s in streams.items()},policy='online_relief_v2',
            replacement_order='deterministic cycling; unique sources and repeated executions distinguished')
        with (a.output/'calls.jsonl').open('x') as journal:
            def run(kind,method,repeat,ss,**config):
                assert not worker.backends
                torch.cuda.reset_peak_memory_stats();wall=time.time()
                r=execute_full_batches(ss,wrapped,method=method,timeout=650,**config)
                checked=audit_result(r,method)
                row=dict(kind=kind,dataset=a.dataset,method=method,repeat=repeat,sources=ss,result=r,
                    summary=window_summary(r),audit=checked,wall_start_unix=wall,wall_end_unix=time.time(),
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
                journal.write(json.dumps(row)+'\n');journal.flush();status['records']+=1;save()
                gc.collect();torch.cuda.empty_cache()
            # Warm both trained paths on the actual persistent ordinary worker.
            dev=json.loads((a.root/'experiments/gcp-scheduler-cohort-20261119.json').read_bytes())['main']
            dev=[r for r in dev if r['task']==a.dataset][:4]
            warm=[]
            for i in range(8):
                key=f'warm-{i}';inputs[key]=encode(dev[i%len(dev)])
                warm.append(dict(id=key,input_tokens=inputs[key].shape[1],cap=48))
            status['phase']='warmup';save()
            for m in ('xp','ds'):run('warmup',m,-1,warm,targets=dict(protected=0,ordinary=8),capacity=8,finite=True)
            status['phase']='clean';save()
            if dynamic:
                dynamic(a,status,sources,run,save)
            elif a.kind=='gate':
                for m in ('xp','ds'):
                    run('gate',m,0,sources,targets=dict(protected=8,ordinary=8),capacity=16,finite=True)
                run('gate','adaptive',0,sources,targets=dict(protected=8,ordinary=8),capacity=16,
                    warm_seconds=0.,measure_seconds=2.)
            else:
                methods=('xp','ds') if a.kind=='profile' else ('xp','ds','adaptive')
                for repeat in range(3):
                    for method in methods[repeat%len(methods):]+methods[:repeat%len(methods)]:
                        status.update(method=method,repeat=repeat);save()
                        config=(dict(targets=dict(protected=0,ordinary=128),capacity=8,finite=True) if a.kind=='profile'
                            else dict(targets=dict(protected=a.high,ordinary=128-a.high),capacity=32,
                                      warm_seconds=8.,measure_seconds=20.))
                        run('clean',method,repeat,sources,**config)
            status.update(passed=True,phase='completed')
    except BaseException as e:status.update(failed_phase=status['phase'],phase='failed',error=repr(e));raise
    finally:
        if worker:worker.close()
        path=a.output/'calls.jsonl'
        if path.exists():status['journal_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        save()


if __name__=='__main__':main()
