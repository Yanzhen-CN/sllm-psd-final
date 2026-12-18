"""Count-only serial replay of the SAME native channel operations.

Run apart from clean timing. CPU-side operator FLOP accounting is attributed on
the calling thread, avoiding missing worker-thread events in the profiler.
This is supported-operator arithmetic, not complete GPU work, SM use or energy.
"""
from collections import Counter
from types import SimpleNamespace as S


def native_trajectory_signature(row):
    """Match actual block advancement/shapes, not merely final greedy tokens."""
    channels=row['execution']
    if 'channels' in channels:channels=channels['channels']
    def stable(value):
        if isinstance(value,dict):
            return {k:stable(v) for k,v in value.items() if k not in
                    ('started','forwarded','completed','packing_forward_split_seconds')}
        if isinstance(value,list):return [stable(v) for v in value]
        return value
    signature={}
    for group,entries in channels.items():
        cells=[]
        for entry in entries:
            result=entry['result']
            cell=dict(phase=entry['phase'],mode=entry['mode'],requests=entry['requests'])
            if entry['phase']=='propose':
                cell['batched_draft']=result['batched_draft']
            else:
                cell['verification']=stable(result['verification'])
                cell['progress']=result['progress']
                cell['commits']=[dict(id=e['id'],**{k:v for k,v in e['block'].items() if k not in
                               ('service_seconds','greedy_target_audit')}) for e in result['events']]
            cells.append(cell)
        signature[group]=cells
    return dict(initial=row['initial'],outputs=row['outputs'],channels=signature)


def summarize_flop_events(events):
    groups={}
    operators=Counter()
    ledger=[]
    unscoped=0
    for event in events:
        value=int(event.flops or 0)
        if value<0:raise ValueError('Negative operator FLOPs')
        if not value:continue
        operators[event.name]+=value
        parent=event.cpu_parent
        while parent is not None and not parent.name.startswith('native_cost/'):
            parent=parent.cpu_parent
        ledger.append(dict(operator=event.name,supported_flops=value,
                           input_shapes=getattr(event,'input_shapes',[]),
                           scope=None if parent is None else parent.name))
        if parent is None:
            unscoped+=value
            continue
        _,group,mode,phase,block=parent.name.split('/')
        if group not in ('protected','ordinary') or phase not in ('prepare','propose','verify'):
            raise ValueError('Unsupported cost attribution scope')
        row=groups.setdefault(group,dict(supported_flops=0,by_mode_phase={},by_block={}))
        row['supported_flops']+=value
        key=mode+'/'+phase
        row['by_mode_phase'][key]=row['by_mode_phase'].get(key,0)+value
        cell=row['by_block'].setdefault(block,dict(propose=0,verify=0))
        cell.setdefault(phase,0)
        cell[phase]+=value
    total=sum(operators.values())
    assert total==sum(g['supported_flops'] for g in groups.values())+unscoped
    for group in groups.values():
        blocks=[sum(v.values()) for v in group['by_block'].values()]
        group['max_block_supported_flops']=max(blocks)
        group['mean_block_supported_flops']=sum(blocks)/len(blocks)
    return dict(supported_flops=total,by_group=groups,by_operator=dict(operators),operator_ledger=ledger,unscoped_flops=unscoped,
        scope='Supported CPU operator FLOPs from serial count-only replay; fused SDPA and other unsupported arithmetic omitted',
        peak_scope='Maximum arithmetic per committed channel block; NOT instantaneous GPU peak TFLOP/s')


def replay_native_cost(torch,workers,plans):
    """Keep native D/F/V, shapes and commits; serialize only for FLOP accounting.

    Never use these durations as asynchronous latency. No forward calls are
    skipped or replaced with estimates. All setup must precede profiler entry.
    """
    execution={}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True,with_flops=True) as profiler:
        for group,plan in plans.items():
            entries=[]
            for block in range(plan.max_blocks):
                active=tuple(k for k in plan.requests if not workers.backends[k].done)
                if len(active)!=len(plan.requests):
                    raise ValueError('Cost cohort exhausted before the matched block count')
                for phase in ('propose','verify'):
                    mode=plan.mode_at(block)
                    task=S(id=block,group=group,phase=phase,mode=mode,requests=active)
                    with torch.profiler.record_function(f'native_cost/{group}/{mode}/{phase}/{block}'):
                        result=workers._run(task)
                    entries.append(dict(block=block,phase=phase,mode=mode,requests=list(active),result=result))
            execution[group]=entries
    counted=summarize_flop_events(profiler.events())
    if counted['unscoped_flops'] or set(counted['by_group'])!=set(plans):
        raise ValueError('Missing or unassigned group arithmetic')
    return dict(counted=counted,execution=execution,timing_claim=False)
