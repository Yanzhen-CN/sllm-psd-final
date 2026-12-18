"""Frozen strong controls for mechanism versus priority under true verification batches."""
POLICIES=('xp_shared','xp_priority','xp_defer2','xp_defer4','ds_priority','once_priority')
SOURCES=('gsm8k/train/7050','mbpp/train/643','gsm8k/train/5367','mbpp/train/724',
         'gsm8k/train/674','mbpp/train/796','gsm8k/train/1649','mbpp/train/638')


def layout(batch, policy):
    if batch not in (8,32) or policy not in POLICIES:raise ValueError('Unregistered serving cell')
    sources=[i%8 for i in range(batch)]
    classes=[int(i>=batch//2) for i in range(batch)]
    normal='stay_ds' if policy=='ds_priority' else 'once_ds' if policy=='once_priority' else 'stay_xp'
    paths=['stay_xp' if c==0 else normal for c in classes]
    return dict(source_indices=sources,classes=classes,paths=paths,priority=policy!='xp_shared',
                normal_interval=2 if policy=='xp_defer2' else 4 if policy=='xp_defer4' else 1)


def cells():
    base=[dict(batch=b,policy=p) for b in (8,32) for p in POLICIES]
    result=[]
    for rep in (-1,0,1,2):
        shift=(rep+1)%len(base);ordered=base[shift:]+base[:shift]
        if rep%2:ordered=list(reversed(ordered))
        result.extend(dict(**c,repeat=rep) for c in ordered)
    return result
