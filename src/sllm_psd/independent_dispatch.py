"""Independent channel loops; no cross-channel block or phase barrier.

The caller owns model safety, CUDA streams, and persistent single-worker pools.
This dispatcher does not remove model hooks/locks or establish GPU overlap.
"""
from concurrent.futures import wait, FIRST_EXCEPTION
import threading
import time


def run_independent_channels(channels, invoke, *, executors, timeout=600):
    """Run each channel's task iterator on its own persistent worker.

    An iterator may inspect its previous task's committed result when resumed.
    This allows local propose/verify cycles and mode choice at commit boundaries.
    Results are joined only at experiment end, never between phases or blocks.
    On error, stop new tasks and drain already executing calls before returning.
    A timeout is an error, not a valid partial performance sample. It cannot
    preempt an in-flight CUDA call; safe draining can exceed the timeout.
    """
    if not channels or timeout <= 0:
        raise ValueError('Nonempty channels and positive timeout required')
    if any(g not in executors for g in channels) or len({id(executors[g]) for g in channels}) != len(channels):
        raise ValueError('Distinct persistent executor per channel required')
    stop = threading.Event()
    started = time.perf_counter()

    def run(group, tasks):
        rows = []
        try:
            for task in tasks:
                if stop.is_set():
                    break
                if task.group != group:
                    raise ValueError('Task belongs to another channel')
                at = time.perf_counter()
                result = invoke(task)
                rows.append(dict(start=at, end=time.perf_counter(), result=result,
                                 phase=task.phase, mode=task.mode,
                                 requests=list(task.requests),
                                 thread_native_id=threading.get_native_id()))
        except BaseException:
            stop.set()
            raise
        return rows

    futures = {}
    try:
        for group, tasks in channels.items():
            futures[group] = executors[group].submit(run, group, tasks)
        done, pending = wait(futures.values(), timeout=timeout, return_when=FIRST_EXCEPTION)
        for future in done:
            if future.exception() is not None:
                raise future.exception()
        if pending:
            raise TimeoutError('Independent channel experiment timed out')
        return dict(channels={g:f.result() for g,f in futures.items()},
                    wall_seconds=time.perf_counter()-started,
                    cross_channel_phase_barriers=False, overlap_claim=False)
    finally:
        stop.set()
        for future in futures.values():
            future.cancel()
        # A failed channel must not let caller cleanup replace the backend bank,
        # unload a model, or mutate hooks while another native call still runs.
        wait(futures.values())
