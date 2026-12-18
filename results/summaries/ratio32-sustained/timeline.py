"""Render actual host phase timing from the sustained job. No GPU occupancy inference."""
from pathlib import Path
import csv, hashlib, json, sys
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from statistics import mean

dest=Path(__file__).resolve().parent
p=Path(sys.argv[1])
raw=(p/'calls.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()==json.loads((p/'status.json').read_bytes())['journal_sha256']
rows={(r['repeat'],r['case']):r['channels'] for r in map(json.loads,raw.splitlines())
      if r['kind']=='clean' and r['protected']==2}
H,O='protected','ordinary'
colors={'XP':'#3974ae','DS':'#de7117','Refill':'#c3cbd5'}
def spans(ts):
    for t in ts:
        yield t['start'],t['end'],'DS' if t['mode']=='dspark_b7' else 'XP'
        for v in t.get('admissions_after',[]):yield v['start'],v['end'],'Refill'
def progress(ts):
    xs=sorted((time,num) for t in ts for time,num in [(t['end'],sum(t['progress'].values()))]+
              [(v['end'],v['tokens']) for v in t.get('admissions_after',[])] if 8<=time<38)
    return xs
def measure(r,lo,hi):
    def clip(a,b):return max(0,min(hi,b)-max(lo,a))
    stats={}
    for g,k in [(H,'H'),(O,'O')]:
        ts=r[g]
        done=[t for t in ts if lo<=t['end']<hi]
        stats[k+'_tokens']=sum(n for t,n in progress(ts) if lo<=t<hi)
        stats[k+'_blocks']=len(done)
        stats[k+'_verify_ms']=1000*mean(t['end']-t['mid'] for t in done)
        stats[k+'_draft_ms']=1000*mean(t['mid']-t['start'] for t in done)
        stats[k+'_calls']=mean(t['calls'] for t in done)
        stats[k+'_queries']=mean(t['queries'] for t in done)
        stats[k+'_refill_s']=sum(clip(a,b) for a,b,m in spans(ts) if m=='Refill')
    stats['both_decode_s']=sum(clip(max(a,c),min(b,d)) for a,b,m in spans(r[H]) if m!='Refill'
                               for c,d,n in spans(r[O]) if n!='Refill')
    return stats

fig=plt.figure(figsize=(12,10))
gs=fig.add_gridspec(3,1,top=.88,bottom=.095,left=.132,right=.935,hspace=.44)
fig.text(.035,.957,'When did protected throughput change?',fontsize=21,weight='bold',color='#152a41')
fig.text(.036,.922,'GSM8K   /   2 protected + 30 ordinary   /   Cumulative protected tokens: switch run minus all-XP control',fontsize=12)
fig.legend(handles=[Patch(color=c,label=k+' decode' if k!='Refill' else 'New prompt / refill') for k,c in colors.items()],
           ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.98,.902),fontsize=10)
out=[]
for i in range(3):
    x,s=rows[i,'xp'],rows[i,'switch']
    assert all(u['progress']==v['progress'] for u,v in zip(x[H],s[H]))
    a=next(t['start'] for t in s[O] if t['mode']=='dspark_b7')
    b=next(t['start'] for t in s[O] if t['start']>a and t['mode']=='xpress_r4')
    edges=[8,a,b,38]
    ds=[]
    for name,lo,hi in zip(['before','during','after'],edges,edges[1:]):
        for policy,r in [('xp',x),('switch',s)]:
            out.append(dict(rep=i+1,policy=policy,period=name,start=lo-8,end=hi-8,**measure(r,lo,hi)))
        ds.append(out[-1]['H_tokens']-out[-2]['H_tokens'])
    print(i+1,ds,[(round(t['both_decode_s'],2),round(t['O_refill_s'],2),round(t['O_verify_ms'],1),round(t['O_calls'],2),round(t['O_queries'],1)) for t in out[-4:-2]])
    sub=gs[i].subgridspec(2,1,height_ratios=[2.1,1.2],hspace=.06)
    ax,bar=[fig.add_subplot(sub[j]) for j in range(2)]
    for aa in [ax,bar]:
        aa.set_xlim(0,30)
        aa.spines[:].set_visible(False)
        aa.tick_params(length=0,labelsize=9)
        aa.axvspan(a-8,b-8,color='#fff2dc',zorder=0)
        for v in [10,20]:aa.axvline(v,color='#697581',ls=':',lw=1,zorder=2)
        for v in [a-8,b-8]:aa.axvline(v,color='#ac5815',lw=1,zorder=3)
    ax.set_xticks([])
    ax.set_title(f'Repeat {i+1}     |     DS from {a-8:.2f} to {b-8:.2f} s',loc='left',fontsize=11,weight='bold',pad=6)
    ax.set_ylim(-460,320)
    ax.set_yticks([-400,-200,0,200])
    ax.set_ylabel('Token gap',fontsize=10)
    ax.axhline(0,color='#7e8a94',lw=1)
    points=sorted(progress(s[H])+[(t,-n) for t,n in progress(x[H])])
    xx,yy=[0],[0]
    for t,n in points:
        xx.append(t-8);yy.append(yy[-1]+n)
    assert yy[-1]==sum(ds)
    ax.step(xx+[30],yy+[yy[-1]],where='post',color='#153f53',lw=1.4)
    ax.text(1.006,(yy[-1]+460)/780,f'{yy[-1]:+}',transform=ax.transAxes,va='center',fontsize=10,weight='bold')
    bar.set_ylim(-.5,3.5)
    for j,(r,g) in enumerate([(s,H),(s,O),(x,H),(x,O)]):
        for k,c in colors.items():
            bars=[(u-8,v-u) for u,v,m in spans(r[g]) if m==k]
            bar.broken_barh(bars,(3-j-.41,.82),facecolors=c)
    bar.set_yticks([3,2,1,0],['Switch · H','Switch · O','All XP · H','All XP · O'])
    bar.set_xticks(range(0,31,5))
bar.set_xlabel('Seconds after warmup')
fig.text(.035,.031,'H = protected, O = ordinary. Dotted lines mark scheduled changes. Solid lines mark actual changes. Bars show host phases, not GPU occupancy.',fontsize=9)
fig.savefig(dest/'timeline-2-30.png',dpi=165)
with (dest/'timeline-2-30.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
