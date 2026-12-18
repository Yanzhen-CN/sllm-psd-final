"""Native D/F/V channel loops with an optional one-time ordinary XP -> DS switch.

Only same-channel stream completion is used by the existing native phase worker.
The experiment joins channels at the end; never at intermediate phase boundaries.
This is a fixed-cohort repair gate, not a continuous admission serving engine.
"""
from dataclasses import dataclass
from types import SimpleNamespace as S
from .independent_dispatch import run_independent_channels
from .batched_native_phases import BatchedClassWorkers

XP = 'xpress_r4'
DS = 'dspark_b7'


class IndependentBatchedClassWorkers(BatchedClassWorkers):
    """Existing native paid operations, optionally labelled in trace-only runs."""
    trace_annotations = False

    def _run(self, task):
        if not self.trace_annotations:
            return super()._run(task)
        with self.torch.profiler.record_function(f'independent/{task.group}/{task.mode}/{task.phase}'):
            return super()._run(task)


@dataclass(frozen=True)
class ChannelPlan:
    requests: tuple
    initial_mode: str = XP
    max_blocks: int = 8
    switch_after_blocks: int | None = None

    def mode_at(self, committed_blocks):
        if self.switch_after_blocks is not None and committed_blocks >= self.switch_after_blocks:
            return DS
        return self.initial_mode


def execute_independent_native(workers, plans, *, timeout=600):
    """Choose only at own committed boundaries; keep each group's batch private.

    All session construction/temporary native patching MUST finish before entry.
    Exceptions propagate; caller must close workers/drain streams before touching
    model forwards, hooks, packages or caches. No device synchronization is added.
    """
    if not plans or not set(plans) <= {'protected', 'ordinary'}:
        raise ValueError('Supported nonempty execution channels required')
    seen = set()
    for group, plan in plans.items():
        if not plan.requests or len(set(plan.requests)) != len(plan.requests) or seen.intersection(plan.requests):
            raise ValueError('Each request belongs to exactly one nonempty channel')
        seen.update(plan.requests)
        if plan.initial_mode not in (XP, DS) or type(plan.max_blocks) is not int or plan.max_blocks < 1:
            raise ValueError('Supported mode and positive block limit required')
        if plan.switch_after_blocks is not None and (plan.initial_mode != XP or
                type(plan.switch_after_blocks) is not int or not 0 < plan.switch_after_blocks < plan.max_blocks):
            raise ValueError('One-time switch needs an interior XP committed boundary')
        if group == 'protected' and (plan.initial_mode != XP or plan.switch_after_blocks is not None):
            raise ValueError('Protected channel always uses XP')
        for key in plan.requests:
            if key not in workers.backends or workers.backends[key].ready_phase != 'propose':
                raise ValueError('Every request must start at a ready committed boundary')
    # Distinct keys are not enough: guard accidentally shared request/KV owners.
    if len({id(workers.backends[key].session) for key in seen}) != len(seen):
        raise ValueError('Channels must own distinct request sessions')
    if len({id(workers.backends[key].session.state['past_key_values_target']) for key in seen}) != len(seen):
        raise ValueError('Channels must own distinct target KV caches')

    def tasks(group, plan):
        for block in range(plan.max_blocks):
            active = tuple(key for key in plan.requests if not workers.backends[key].done)
            if not active:
                return
            mode = plan.mode_at(block)
            yield S(id=block, group=group, phase='propose', mode=mode, requests=active)
            yield S(id=block, group=group, phase='verify', mode=mode, requests=active)

    result = run_independent_channels(
        {group: tasks(group, plan) for group, plan in plans.items()},
        workers._run, executors=workers.pools, timeout=timeout)
    result['scope'] = 'independent fixed-cohort native repair gate; not continuous serving'
    return result
