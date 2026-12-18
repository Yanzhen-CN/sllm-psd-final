"""Original native D/F and real merged verification, owned by class workers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import threading
import time
from .native_verification_batch import merged_target_forward


class HostLaunchTarget:
    """Protect shared Python output hooks only while enqueuing model operations.

No stream/device synchronize is added by this guard. GPU kernel overlap is a
separate measurement, not inferred from the existence of worker threads.
"""
    def __init__(self,target):self.target=target;self.lock=threading.RLock()
    def __call__(self,*args,**kwargs):
        with self.lock:return self.target(*args,**kwargs)
    def __getattr__(self,name):return getattr(self.target,name)


class NativeClassWorkers:
    def __init__(self,torch,target,backends,streams,*,context=None,verification_scheduler=None):
        self.torch=torch;self.target=HostLaunchTarget(target);self.backends=backends;self.streams=streams;self.context=context
        self.pools={group:ThreadPoolExecutor(max_workers=1) for group in ('protected','ordinary')}
        self.closed=False
        self.verification_scheduler=verification_scheduler

    def submit(self,task):
        if self.closed:raise ValueError('Worker pools are closed')
        return self.pools[task.group].submit(self._run,task)

    def _run(self,task):
        started=time.perf_counter();torch=self.torch;stream=self.streams[task.group]
        context=nullcontext() if self.context is None else self.context(task.group)
        with context,torch.inference_mode(),torch.cuda.stream(stream):
            events=[];outputs={};progress={};terminal=[];group_meta=None
            if task.phase=='propose':
                for id in task.requests:
                    backend=self.backends[id];backend.stream=stream;backend.backend.stream=stream
                    backend.select_mode(task.mode);src=backend.session.mode
                    event=backend.run_phase('propose');events.append(dict(id=id,src=src,dst=task.mode,**event))
            elif task.phase=='verify':
                budget=None
                if self.verification_scheduler is not None and task.group=='ordinary' and task.mode=='dspark_b7':
                    budget=self.verification_scheduler.allocate([self.backends[id] for id in task.requests])
                inputs=[self.backends[id].verification_inputs() for id in task.requests]
                input_contexts=[int(r.cache.get_seq_length()) for r in inputs] if self.verification_scheduler is None and task.group=='ordinary' and task.mode=='dspark_b7' else None
                if budget is None and task.group=='ordinary' and task.mode=='dspark_b7' and any(r.width<8 for r in inputs):
                    budget=dict(source='released_dspark_proposal',reason='native_confidence_prefix',lengths=[r.width-1 for r in inputs])
                group_started=time.perf_counter()
                if budget is None:
                    paid,group_meta=merged_target_forward(torch,self.target,inputs)
                else:
                    groups={}
                    for i,request in enumerate(inputs):groups.setdefault(request.width,[]).append(i)
                    paid=[None]*len(inputs);subgroups=[]
                    for width,indices in sorted(groups.items()):
                        group_outputs,meta=merged_target_forward(torch,self.target,[inputs[i] for i in indices],allowed_widths=tuple(range(1,9)))
                        subgroups.append(meta)
                        for i,output in zip(indices,group_outputs):paid[i]=output
                    group_meta=dict(batch=len(inputs),query_widths=[r.width for r in inputs],
                                    target_calls=len(subgroups),groups=subgroups,budget=budget)
                    if input_contexts is not None:group_meta['context_lengths']=input_contexts
                stream.synchronize()
                forwarded=time.perf_counter()
                group_meta.update(started=group_started,forwarded=forwarded,packing_forward_split_seconds=forwarded-group_started)
                for id,expected,output in zip(task.requests,inputs,paid):
                    backend=self.backends[id]
                    event=backend.run_phase('verify',verification=(expected,output));events.append(dict(id=id,**event))
                    progress[id]=event['block']['progress']
                    if backend.done:terminal.append(id);outputs[id]=backend.output()
                group_meta['completed']=time.perf_counter()
            else:raise ValueError('Unknown native phase')
            stream.synchronize()
        return dict(progress=progress,terminal=terminal,outputs=outputs,events=events,verification=group_meta,
                    service_seconds=time.perf_counter()-started,execution_stream=getattr(stream,'cuda_stream',None))

    def close(self):
        if self.closed:return
        for pool in self.pools.values():pool.shutdown(wait=True,cancel_futures=True)
        self.closed=True
