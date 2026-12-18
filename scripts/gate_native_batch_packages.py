"""Real-checkpoint native/batched/round-trip correctness only; no speed claim."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('root','assets','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expected-gpu',default='NVIDIA L4');a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True);status=dict(passed=False,phase='loading',records=0,scope=__doc__,xpress_K=4,ds_confidence_threshold=.8)
    def save():(a.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    try:
        import torch
        from sllm_psd.scheduler_package import load_package
        from sllm_psd.native_request_backend import NativeRequestBackend
        from sllm_psd.native_phase_backend import NativePhaseBackend
        from sllm_psd.native_class_workers import NativeClassWorkers
        from sllm_psd.batched_native_phases import BatchedNativePhaseBackend,BatchedClassWorkers
        torch.set_num_threads(2);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        xp=load_package(a.root,'xpress_r4',a.assets,expected_gpu=a.expected_gpu)
        ds=load_package(a.root,'dspark_b7',a.assets,expected_gpu=a.expected_gpu,shared_target=xp.target,shared_tokenizer=xp.tokenizer,dspark_confidence_threshold=.8,reuse_target_projections=True)
        status['projection_reuse']=ds.projection_reuse;save()
        packages=dict(xpress_r4=xp,dspark_b7=ds)
        candidates=json.loads((a.root/'experiments/gcp-scheduler-cohort-20261119.json').read_bytes())['main']
        development=[r for task in ('gsm8k','mbpp') for r in [q for q in candidates if q['task']==task][:4]]
        assert len(development)==len({r['id'] for r in development})==8
        ids=[]
        for r in development:
            text=xp.tokenizer.apply_chat_template([dict(role='user',content=r['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids.append(xp.tokenizer.encode(text,return_tensors='pt').to('cuda'))
        streams={g:torch.cuda.Stream(priority=-1 if g=='protected' else 0) for g in ('protected','ordinary')}
        def prepare(index,id,batched=True):
            base=NativeRequestBackend(torch,packages,ids[index],64,stream=streams['ordinary'])
            return (BatchedNativePhaseBackend if batched else NativePhaseBackend)(base,audit_target=True)
        with torch.inference_mode(),(a.output/'calls.jsonl').open('x') as journal:
            def record(row):journal.write(json.dumps(row)+'\n');journal.flush();status['records']+=1;save()
            status['phase']='B1native';save()
            for mode in packages:
                for i in range(8):
                    old,new=prepare(i,'r',False),prepare(i,'r');assert old.output()==new.output()
                    wo=NativeClassWorkers(torch,xp.target,{'r':old},streams)
                    wn=BatchedClassWorkers(torch,xp.target,{'r':new},streams,packages=packages);rounds=[]
                    try:
                        for step in range(3):
                            if old.done or new.done:break
                            task=SimpleNamespace(id=step,group='ordinary',phase='propose',mode=mode,requests=('r',))
                            wo._run(task);wn._run(task)
                            a_ids=old.verification_inputs().input_ids.tolist();b_ids=new.verification_inputs().input_ids.tolist()
                            if a_ids!=b_ids:
                                record(dict(kind='mismatch',source_id=development[i]['id'],mode=mode,step=step,old_proposal=a_ids,new_proposal=b_ids))
                            assert a_ids==b_ids,'B1 proposal mismatch'
                            task.phase='verify';vo=wo._run(task);vn=wn._run(task)
                            if old.output()!=new.output() or vo['progress']!=vn['progress'] or old.done!=new.done:
                                record(dict(kind='mismatch',source_id=development[i]['id'],mode=mode,step=step,old_output=old.output(),new_output=new.output(),old_verify=vo,new_verify=vn))
                            assert old.output()==new.output() and vo['progress']==vn['progress'] and old.done==new.done
                            rounds.append(dict(old_proposal=a_ids,new_proposal=b_ids,old_output=old.output(),new_output=new.output(),old_progress=vo['progress'],new_progress=vn['progress']))
                    finally:wo.close();wn.close()
                    assert rounds,'No nonterminal regression round'
                    record(dict(kind='B1native',source_id=development[i]['id'],mode=mode,passed=True,rounds=rounds))
                    del old,new,wo,wn;gc.collect();torch.cuda.empty_cache()
            for batch in (4,8):
                for case in ('xp','ds','roundtrip'):
                    status.update(phase='batch',batch=batch,case=case);save()
                    bank={str(i):prepare(i,str(i)) for i in range(batch)}
                    worker=BatchedClassWorkers(torch,xp.target,bank,streams,packages=packages);rounds=[]
                    try:
                        for step in range(3):
                            mode='dspark_b7' if case=='ds' or (case=='roundtrip' and step==1) else 'xpress_r4'
                            active=tuple(id for id,b in bank.items() if not b.done)
                            if not active:break
                            task=SimpleNamespace(id=step,group='ordinary',phase='propose',mode=mode,requests=active)
                            draft=worker._run(task);assert draft['batched_draft']['backbone_tensor_batch']==draft['batched_draft']['refiner_tensor_batch']==len(active)
                            task.phase='verify';verified=worker._run(task)
                            assert all(e['block']['greedy_target_audit']['passed'] for e in verified['events'])
                            rounds.append(dict(mode=mode,requests=active,draft=draft,verify=verified,outputs={id:bank[id].output() for id in active}))
                    finally:worker.close()
                    assert rounds
                    record(dict(kind='batch',batch=batch,case=case,passed=True,rounds=rounds))
                    del bank,worker;gc.collect();torch.cuda.empty_cache()
            status.update(passed=True,phase='completed',device=torch.cuda.get_device_name(),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    except BaseException as e:status.update(failed_phase=status['phase'],phase='failed',error=repr(e));raise
    finally:
        if (a.output/'calls.jsonl').exists():status['journal_sha256']=hashlib.sha256((a.output/'calls.jsonl').read_bytes()).hexdigest()
        save()


if __name__=='__main__':main()
