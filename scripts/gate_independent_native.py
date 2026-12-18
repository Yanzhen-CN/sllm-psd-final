"""Real-model independent XP/DS repair gate. Correctness only; no speed claim.

Run only after local checks. Uses native confidence-selected prefixes, never
the failed query-padding adapter. Every paid native commit is audited. Session
construction is serial outside worker execution; there is no live refill here.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as S


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ('root','assets','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--expected-gpu',required=True)
    parser.add_argument('--batch',type=int,choices=(4,8,16),default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    status=dict(passed=False,phase='loading',records=0,scope=__doc__,
                cross_channel_phase_barriers=False,performance_claim=False,batch_per_channel=args.batch)
    def save():
        (args.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    worker=None
    try:
        import torch
        from sllm_psd.scheduler_package import load_package
        from sllm_psd.native_request_backend import NativeRequestBackend
        from sllm_psd.batched_native_phases import BatchedNativePhaseBackend,BatchedClassWorkers
        from sllm_psd.eager_concurrent_target import EagerConcurrentTarget
        from sllm_psd.independent_native_workers import ChannelPlan,execute_independent_native,XP,DS
        from sllm_psd.independent_runtime_identity import implementation_identity
        status['implementation_sha256']=implementation_identity(args.root)
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        xp=load_package(args.root,XP,args.assets,expected_gpu=args.expected_gpu)
        ds=load_package(args.root,DS,args.assets,shared_target=xp.target,shared_tokenizer=xp.tokenizer,
                        expected_gpu=args.expected_gpu,dspark_confidence_threshold=.8,reuse_target_projections=True)
        packages={XP:xp,DS:ds}
        streams={g:torch.cuda.Stream(priority=-1 if g=='protected' else 0) for g in ('protected','ordinary')}
        status.update(device=torch.cuda.get_device_name(),stream_priorities={g:s.priority for g,s in streams.items()})
        source=args.root/'experiments/gcp-scheduler-cohort-20261119.json'
        candidates=json.loads(source.read_bytes())['main']
        status['input_manifest_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        status['assets_receipt_sha256']=hashlib.sha256(args.assets.read_bytes()).hexdigest()
        worker=BatchedClassWorkers(torch,xp.target,{},streams,packages=packages)
        concurrent_target=EagerConcurrentTarget(xp.target)
        status['target_compatibility']=concurrent_target.certification

        def prepare(inputs):
            # Native constructors temporarily patch forwards: never overlap them
            # with either group's execution. Later native verification is routed
            # through per-request paid results without mutating shared forwards.
            bank={}
            for group in streams:
                for i,ids in enumerate(inputs):
                    base=NativeRequestBackend(torch,packages,ids,256,stream=streams[group])
                    bank[f'{group}-{i}']=BatchedNativePhaseBackend(base,audit_target=True)
            torch.cuda.synchronize()
            worker.backends=bank
            return bank

        def plans_for(case):
            return dict(protected=ChannelPlan(tuple(f'protected-{i}' for i in range(args.batch)),max_blocks=4),
                        ordinary=ChannelPlan(tuple(f'ordinary-{i}' for i in range(args.batch)),
                            initial_mode=DS if case=='xp_ds' else XP,max_blocks=4,
                            switch_after_blocks=2 if case=='once' else None))

        def serial(plans,bank):
            channels={}
            for group,plan in plans.items():
                rows=[]
                for block in range(plan.max_blocks):
                    active=tuple(k for k in plan.requests if not bank[k].done)
                    if not active:break
                    for phase in ('propose','verify'):
                        task=S(id=block,group=group,phase=phase,mode=plan.mode_at(block),requests=active)
                        rows.append(dict(phase=phase,mode=task.mode,requests=list(active),result=worker._run(task)))
                channels[group]=rows
            return dict(channels=channels)

        def check(rows):
            n=0
            for entries in rows['channels'].values():
                assert len(entries)==8,'Repair diagnostic needs four complete blocks per channel'
                for i,entry in enumerate(entries):
                    assert entry['phase']==('propose' if i%2==0 else 'verify')
                    if entry['phase']=='verify':
                        for event in entry['result']['events']:
                            assert event['block']['greedy_target_audit']['passed']
                            n+=1
            assert n>0
            return n

        with (args.output/'calls.jsonl').open('x') as journal:
            for dataset in ('gsm8k','mbpp'):
                rows=[r for r in candidates if r['task']==dataset][:4]
                assert len(rows)==4
                inputs=[]
                for row in rows:
                    text=xp.tokenizer.apply_chat_template([dict(role='user',content=row['prompt'])],
                        tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    inputs.append(xp.tokenizer.encode(text,return_tensors='pt').to('cuda'))
                from sllm_psd.concurrent_target_regression import check_concurrent_target
                status.update(phase='target_tensor_regression',dataset=dataset)
                save()
                target_checks=check_concurrent_target(torch,xp.target,concurrent_target,inputs,streams)
                status.setdefault('target_tensor_regression',{})[dataset]=target_checks
                save()
                for case in ('xp_xp','xp_ds','once'):
                    status.update(phase='native_comparison',dataset=dataset,case=case)
                    save()
                    plans=plans_for(case)
                    expanded=[inputs[i%4] for i in range(args.batch)]
                    bank=prepare(expanded)
                    # Baseline uses the identical shapes/packages, serial host
                    # execution, and the existing locked native target adapter.
                    reference=serial(plans,bank)
                    reference_checks=check(reference)
                    reference_outputs={k:b.output() for k,b in bank.items()}
                    worker.backends={}
                    bank.clear()
                    gc.collect()
                    bank=prepare(expanded)
                    worker.target=concurrent_target
                    result=execute_independent_native(worker,plans,timeout=240)
                    checks=check(result)
                    outputs={k:b.output() for k,b in bank.items()}
                    row=dict(dataset=dataset,case=case,reference_checks=reference_checks,
                             concurrent_checks=checks,reference_outputs=reference_outputs,
                             outputs=outputs,output_parity=outputs==reference_outputs,
                             execution=result)
                    journal.write(json.dumps(row)+'\n')
                    journal.flush()
                    status['records']+=1
                    save()
                    assert row['output_parity'],'Serial/concurrent native output mismatch; preserve gate failure'
                    assert checks==reference_checks
                    # Restore the locked control for the next serial reference.
                    from sllm_psd.native_class_workers import HostLaunchTarget
                    worker.target=HostLaunchTarget(xp.target)
                    worker.backends={}
                    bank.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
            status.update(passed=True,phase='completed')
    except BaseException as error:
        status.update(failed_phase=status['phase'],phase='failed',error=repr(error))
        raise
    finally:
        # Drain workers before caller can unload models or mutate forwards.
        if worker:worker.close()
        journal=args.output/'calls.jsonl'
        if journal.exists():status['journal_sha256']=hashlib.sha256(journal.read_bytes()).hexdigest()
        save()


if __name__=='__main__':main()
