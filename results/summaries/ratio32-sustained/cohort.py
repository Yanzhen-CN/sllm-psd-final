"""Concurrent continuous batches, fresh GSM8K admissions. See README.md."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('root','assets','output','gate'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expected-gpu',required=True)
    p.add_argument('--data-root',type=Path,help='Prepared historical data root or portable final-inputs directory')
    a=p.parse_args()
    from audit_independent_native_gate import audit
    gate_audit=audit(a.gate)
    gate=json.loads((a.gate/'status.json').read_bytes())
    if gate['device']!=a.expected_gpu:raise ValueError('Gate GPU differs')
    if hashlib.sha256(a.assets.read_bytes()).hexdigest()!=gate['assets_receipt_sha256']:
        raise ValueError('Gate assets differ')
    a.output.mkdir(parents=True,exist_ok=False)
    status=dict(passed=False,phase='loading',records=0,scope=__doc__,repeats=3,
        warm=8,seconds=30,mixed_rows=32,ordinary_widths=[16,24,28,30],gate_audit=gate_audit,cross_channel_phase_barriers=False,
        continuous_refill=True,hardware_saturation_established=False)
    def save():
        (a.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    worker=None
    try:
        import torch
        from sllm_psd.scheduler_package import load_package
        from sllm_psd.native_request_backend import NativeRequestBackend
        from sllm_psd.batched_native_phases import BatchedNativePhaseBackend
        from sllm_psd.eager_concurrent_target import EagerConcurrentTarget
        from sllm_psd.independent_native_workers import (ChannelPlan,execute_independent_native,XP,DS,
                                                       IndependentBatchedClassWorkers)
        from sllm_psd.independent_runtime_identity import implementation_identity
        identity=implementation_identity(a.root)
        if identity!=gate['implementation_sha256']:raise ValueError('GPU-gated implementation bytes differ')
        status['implementation_sha256']=identity
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        xp=load_package(a.root,XP,a.assets,expected_gpu=a.expected_gpu)
        ds=load_package(a.root,DS,a.assets,shared_target=xp.target,shared_tokenizer=xp.tokenizer,
            expected_gpu=a.expected_gpu,dspark_confidence_threshold=.8,reuse_target_projections=True)
        packages={XP:xp,DS:ds}
        streams={g:torch.cuda.Stream(priority=-1 if g=='protected' else 0) for g in ('protected','ordinary')}
        status.update(device=torch.cuda.get_device_name(),stream_priorities={g:s.priority for g,s in streams.items()})
        if status['stream_priorities']!=gate['stream_priorities']:raise ValueError('Gate priority contract differs')
        worker=IndependentBatchedClassWorkers(torch,xp.target,{},streams,packages=packages)
        worker.target=EagerConcurrentTarget(xp.target)
        status['target_compatibility']=worker.target.certification
        source=a.root/'experiments/gcp-scheduler-cohort-20261119.json'
        if hashlib.sha256(source.read_bytes()).hexdigest()!=gate['input_manifest_sha256']:
            raise ValueError('Gate diagnostic inputs differ')
        candidates=json.loads(source.read_bytes())['main']

        from types import SimpleNamespace
        from sllm_psd.native_class_workers import HostLaunchTarget
        from analyze_trace import analyze
        from tempfile import TemporaryDirectory
        import gzip, shutil
        assert gate["batch_per_channel"] == 8
        H,O="protected","ordinary"
        prompts=[r for r in candidates if r["task"]=="gsm8k"][:4]
        assert len(prompts)==4
        inputs=[]
        for row in prompts:
            text=xp.tokenizer.apply_chat_template([dict(role="user",content=row["prompt"])],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs.append(xp.tokenizer.encode(text,return_tensors="pt").to("cuda"))
        concurrent=worker.target
        locked=HostLaunchTarget(xp.target)

        import time, threading
        from sustain import loop, validate
        from sllm_psd.isolated_native_bootstrap import IsolatedNativeRequestBackend
        from serving_cohort_256 import load_inputs
        source_rows,digest=load_inputs(a.root,a.data_root if a.data_root is not None else a.root.parents[2])
        source_rows=[r for r in source_rows if r['task']=='gsm8k']
        assert len(source_rows)==128
        status.update(cohort_sha256=digest,sources=[r['id'] for r in source_rows])
        encoded=[]
        for row in source_rows:
            text=xp.tokenizer.apply_chat_template([dict(role="user",content=row["prompt"])],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            encoded.append(xp.tokenizer.encode(text,return_tensors="pt").to("cuda"))
        torch.cuda.synchronize()

        def fresh(ids,g,audited=False,cap=256):
            with torch.inference_mode(),torch.cuda.stream(streams[g]):
                b=IsolatedNativeRequestBackend(torch,packages,ids,cap,stream=streams[g])
                return BatchedNativePhaseBackend(b,audit_target=audited)

        class ReturnPlan(ChannelPlan):
            def mode_at(self,i):
                return DS if i in (1,2) else XP

        def cell(n,case,kind,repeat=-1):
            h=32-n
            assert h in (16,8,4,2)
            status.update(phase=kind,protected=h,width=n,case=case,repeat=repeat)
            save()
            serial=kind=="serial"
            trace=kind=="trace"
            audit=kind in ("serial","gate")
            worker.trace_annotations=trace
            worker.target=locked if serial else concurrent
            bank={}
            plans={}
            torch.cuda.reset_peak_memory_stats()
            for g,size in [(H,h),(O,0 if case=="solo" else n)]:
                if not size:continue
                keys=tuple(f"{g}-{i}" for i in range(size))
                for i,key in enumerate(keys):
                    idx=(i if g==H else h+i)%4
                    if serial:
                        base=NativeRequestBackend(torch,packages,inputs[idx],256,stream=streams[g])
                        bank[key]=BatchedNativePhaseBackend(base,audit_target=audit)
                    else:
                        bank[key]=fresh(inputs[idx],g,audit)
                cls=ReturnPlan if g==O and case=="switch" else ChannelPlan
                plans[g]=cls(keys,initial_mode=DS if g==O and case=="ds" else XP,max_blocks=4)
            worker.backends=bank
            initial={k:b.output() for k,b in bank.items()}
            torch.cuda.synchronize()
            scope=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],experimental_config=torch._C._profiler._ExperimentalConfig(
                profile_all_threads=True)) if trace else nullcontext()
            with scope as profiler:
                if serial:
                    channels={}
                    for g,p in plans.items():
                        channels[g]=[]
                        for i in range(4):
                            for phase in ("propose","verify"):
                                task=SimpleNamespace(id=i,group=g,phase=phase,mode=p.mode_at(i),requests=p.requests)
                                channels[g].append(dict(phase=phase,requests=p.requests,mode=task.mode,result=worker._run(task)))
                    result=dict(channels=channels)
                else:
                    result=execute_independent_native(worker,plans,timeout=240)
            outputs={k:b.output() for k,b in bank.items()}
            row=dict(kind=kind,case=case,protected=h,ordinary=0 if case=="solo" else n,width=n,repeat=repeat,
                initial=initial,outputs=outputs,execution=result,peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())
            for g,entries in result["channels"].items():
                assert len(entries)==8
                for i,e in enumerate(entries):
                    assert tuple(e["requests"])==plans[g].requests and e["mode"]==plans[g].mode_at(i//2)
                    assert e["phase"]==("propose","verify")[i%2]
                    if i%2:
                        v=e["result"]["verification"]
                        assert v["batch"]==len(plans[g].requests)
                        assert set(e["result"]["progress"])==set(plans[g].requests)
                        if audit:
                            events=e["result"]["events"]
                            assert len(events)==v["batch"]
                            assert all(t["block"]["greedy_target_audit"]["passed"] for t in events)
            if trace:
                with TemporaryDirectory(dir="/tmp") as tmp:
                    path=Path(tmp)/f"{n}-{case}.json"
                    profiler.export_chrome_trace(str(path))
                    info=analyze(path)
                    info["path"]=path.name+".gz"
                    with path.open("rb") as source,gzip.open(a.output/info["path"],"wb",compresslevel=1) as dest:
                        shutil.copyfileobj(source,dest)
                    row["trace"]=info
            journal.write(json.dumps(row)+"\n")
            journal.flush()
            status["records"]+=1
            save()
            worker.backends={}
            return outputs

        def continuous(n,case,rep,trace=False):
            h=32-n
            status.update(phase="trace" if trace else "clean",case=case,width=n,protected=h,repeat=rep)
            save()
            worker.target=concurrent
            worker.trace_annotations=trace
            worker.backends={}
            torch.cuda.reset_peak_memory_stats()
            from itertools import cycle
            # Same 32 initial prompts for every ratio. Same order across arms.
            order=[(i+37*rep)%128 for i in range(128)]
            supply={H:cycle(order[:h]+order[32:80]),O:cycle(order[h:32]+order[80:])}
            keys={H:tuple(range(h)),O:tuple(range(h,32))}
            current={}
            def insert(g,k,clock):
                entries=[]
                if k in worker.backends:
                    del worker.backends[k]
                    del current[k]
                for _ in range(128):
                    src=next(supply[g])
                    if src in current.values():continue
                    t=clock()
                    b=fresh(encoded[src],g,cap=64 if src%3==0 else 192)
                    entries.append(dict(key=k,src=src,start=t,end=clock(),tokens=b.backend.initial_useful,terminal=b.done))
                    if not b.done:
                        current[k]=src
                        worker.backends[k]=b
                        return entries
                raise ValueError("No live prompt")
            for g in keys:
                for k in keys[g]:insert(g,k,time.perf_counter)
            initial=dict(current)
            assert len(set(initial.values()))==32
            torch.cuda.synchronize()
            start=threading.Barrier(2,action=lambda:origin.append(time.perf_counter()),timeout=30)
            origin=[]
            def clock():return time.perf_counter()-origin[0]
            def channel(g):
                start.wait()
                if trace:
                    return loop(g,keys[g],case,worker._run,lambda k:insert(g,k,clock),clock,0,.65)
                return loop(g,keys[g],case,worker._run,lambda k:insert(g,k,clock),clock)
            scope=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                 torch.profiler.ProfilerActivity.CUDA],experimental_config=torch._C._profiler._ExperimentalConfig(
                 profile_all_threads=True)) if trace else nullcontext()
            with scope as profiler:
                jobs={g:worker.pools[g].submit(channel,g) for g in keys}
                ch={g:f.result(timeout=180) for g,f in jobs.items()}
            row=dict(kind="trace" if trace else "clean",ordinary=n,protected=h,case=case,repeat=rep,
                     initial=initial,channels=ch,peak_allocated=torch.cuda.max_memory_allocated(),
                     peak_reserved=torch.cuda.max_memory_reserved())
            journal.write(json.dumps(row)+"\n")
            journal.flush()
            status["records"]+=1
            save()
            if trace:
                with TemporaryDirectory(dir="/tmp") as tmp:
                    path=Path(tmp)/f"{n}-{case}.json"
                    profiler.export_chrome_trace(str(path))
                    info=analyze(path)
                    info["path"]=path.name+".gz"
                    with path.open("rb") as src,gzip.open(a.output/info["path"],"wb",compresslevel=1) as dst:
                        shutil.copyfileobj(src,dst)
                    (a.output/f"{n}-{case}-trace.json").write_text(json.dumps(info))
            else:
                summary=validate(ch,h,case)
                (a.output/f"{n}-{case}-{rep}.json").write_text(json.dumps(summary))
            worker.backends={}
            worker.trace_annotations=False
            gc.collect()
            torch.cuda.empty_cache()

        with (a.output/"calls.jsonl").open("x") as journal:
            cases=["xp","ds","switch"]
            valid=[]
            for n in status["ordinary_widths"]:
                for case in cases:
                    expected=cell(n,case,"serial")
                    assert expected==cell(n,case,"gate"),"Concurrent output mismatch"
                for rep in range(3):
                    for case in cases[rep:]+cases[:rep]:
                        continuous(n,case,rep)
                valid.append(n)
                status["valid_clean_widths"]=valid.copy()
                save()
            for n in valid:
                for case in cases:
                    continuous(n,case,0,trace=True)
            status.update(passed=True,phase="completed")
    except BaseException as error:
        status.update(failed_phase=status["phase"],phase="failed",error=repr(error))
        raise
    finally:
        if worker:worker.close()
        path=a.output/"calls.jsonl"
        if path.exists():status["journal_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        save()

if __name__=="__main__":main()
