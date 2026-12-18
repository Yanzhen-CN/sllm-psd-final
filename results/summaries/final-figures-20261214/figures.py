from pathlib import Path
from statistics import mean
from collections import defaultdict
import json,csv,hashlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
import numpy as np
d=Path(__file__).resolve().parent
s=d.parent
def read(p):return json.loads(p.read_bytes())
def table(p):return list(csv.DictReader(p.open()))
def export(name,rows):
 with (d/name).open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
navy='#152e47';blue='#336ab1';teal='#007969';orange='#bd5219';muted='#50647a';grey='#75899d'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':muted,'ytick.color':navy,'xtick.color':muted,'font.size':13,'pdf.fonttype':42})
pdf=PdfPages(d/'results.pdf')
def begin(i,tag,title,subtitle):
 global fig
 fig=plt.figure(figsize=(16,9))
 fig.text(.045,.933,f'0{i}    /    {tag.upper()}',color=teal,weight='bold',fontsize=14)
 fig.text(.045,.842,title,weight='bold',fontsize=26)
 fig.text(.045,.785,subtitle,fontsize=16,color=muted)
def end(name,note,foot):
 fig.text(.045,.131,note,fontsize=16,weight='bold')
 fig.text(.045,.065,foot,fontsize=12.4,color=muted)
 fig.canvas.draw()
 for t in fig.texts:
  while t.get_window_extent().x1>fig.bbox.width*.967:t.set_fontsize(t.get_fontsize()-.25)
 fig.savefig(d/(name+'.png'),dpi=150)
 pdf.savefig(fig)
 plt.close(fig)
def axes(rect,title):
 ax=fig.add_axes(rect);ax.set_title(title,loc='left',weight='bold',fontsize=16,pad=14)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6);ax.set_axisbelow(True)
 return ax
def bars(rect,title,labs,vs,colors,fmt,limit,sep=None):
 ax=axes(rect,title);y=np.arange(len(vs));ax.barh(y,vs,.55,color=colors)
 ax.set(yticks=y,yticklabels=labs,xticks=[],xlim=(0,limit),ylim=(len(y)-.45,-.55))
 for j,v in enumerate(vs):ax.text(v+.022*limit,j,fmt.format(v),va='center',fontsize=14,weight='bold')
 if sep:ax.axhline(sep,color='#d7dfe7',lw=1)
 return ax
begin(1,'Mechanism selection   /   B1','xPress generated faster. DSpark used fewer counted FLOPs per token.',
      'Qwen3-8B  •  128 prompts per dataset for speed  •  8 per dataset for separate resource profiling')
speed=[];cost=[]
for task,job in [('gsm8k',14279960),('mbpp',14279961)]:
 a=read(s/f'native-profile-{task}-{job}/audit.json')
 if task=='gsm8k':res=a['resource_audit']['results']
 for m in ('xpress','ds_confidence'):
  r=a['results'][task+'|'+m]
  speed.append(r['pooled_tokens_per_second']);cost.append(r['supported_flops_per_useful_token']/1e9)
lab=['Math    xPress','DSpark','Code    xPress','DSpark']
bars([.15,.265,.325,.39],'Useful tokens / s',lab,speed,[blue,orange]*2,'{:.1f}',275,1.5)
bars([.555,.265,.38,.39],'Counted GFLOPs / useful token',['']*4,cost,[blue,orange]*2,'{:.2f}',53,1.5)
end('01-selection','Can ordinary requests use the cheaper option to help protected requests stay fast?',
    'GSM8K on L40S, MBPP on A6000. Compare within each dataset. DSpark uses a 0.8 confidence threshold. Counts omit fused SDPA.')
p=s.parent/'runs/full-b8-14372449/timing/calls.jsonl'
if p.exists():
 assert hashlib.sha256(p.read_bytes()).hexdigest()==read(s/'final-pre-math-20261213/14372449-timing-audit.json')['journal_sha256']
 groups=defaultdict(list)
 for line in p.open('rb'):
  r=json.loads(line)
  if r['kind']!='clean':continue
  for t in r['result']['tasks']:
   if t['phase']!='verify':continue
   v=t['result']['verification']
   if v['batch']!=8:continue
   for k in [v['target_calls'],'all']:
    groups[r['method'],k].append((sum(p['batch']*p['query_width'] for p in v.get('groups',[v])),v['target_calls'],t['result']['service_seconds']*1e3,v['packing_forward_split_seconds']*1e3,mean(v['context_lengths'])))
 metrics=[]
 for (m,k),vals in groups.items():
  metrics.append(dict(method=m,group=k,blocks=len(vals),**dict(zip(['positions','calls','verify_ms','pack_forward_split_ms','context'],map(mean,zip(*vals))))))
 export('verify-b8.csv',metrics)
else:
 metrics=list(csv.DictReader((d/'verify-b8.csv').open()))
 for m in metrics:
  if m['group']!='all':m['group']=int(m['group'])
  m['positions']=float(m['positions']);m['verify_ms']=float(m['verify_ms'])
begin(2,'Verification   /   single class, B8','Shorter drafts can take longer to verify',
  'GSM8K  •  Eight rows per block  •  Each distinct DSpark query width triggers a separate target call in our implementation.')
sub=[next(r for r in metrics if r['method']==m and r['group']==k) for m,k in [('xp',1),('ds',1),('ds',2),('ds',3),('ds',4)]]
lab=[f"{'XP' if i==0 else 'DS'}   {r['group']} call"+('s' if i>1 else '')+f"   (n={r['blocks']})" for i,r in enumerate(sub)]
for rect,title,key,lim,labs in [([.20,.268,.285,.40],'Query positions / block','positions',160,lab),([.55,.268,.39,.40],'Verify time / block (ms)','verify_ms',310,['']*5)]:
 bars(rect,title,labs,[r[key] for r in sub],[blue]+[orange]*4,'{:.1f}',lim)
end('02-verification','Across all full B8 blocks, DSpark averaged 2.20 calls and 145.67 ms. xPress averaged one call and 77.66 ms.',
    'A6000, 3 runs. n counts blocks. Three 5-call blocks are included in the mean only. Verify includes KV handling, target execution, sync and commit.')
def sweep(tag,tn,rows,methods,labels,rats,names,limits,idx,cols):
 for j,group in enumerate(names):
  ax=axes([.116+j*.476,.25,.34,.39],group)
  ax.set_xlim(*limits[j]);ax.set_ylim(3.57,-.57)
  ax.set_yticks(range(4),rats if j==0 else ['']*4)
  ax.axvline(0,color=navy,lw=1);ax.grid(axis='x',alpha=.17)
  ax.tick_params(axis='x',labelsize=11)
  for i,ratio in enumerate(rats):
   for k,m in enumerate(methods):
    v=rows[ratio,m,idx[j]]
    y=i+(k-(len(methods)-1)/2)*.245
    ax.barh(y,v,.185,color=cols[k])
    ax.text(v+(.018 if v>=0 else -.018)*(limits[j][1]-limits[j][0]),y,f'{v:+.2f}%',va='center',ha='left' if v>=0 else 'right',weight='bold',fontsize=12)
 fig.legend(handles=[Patch(color=c,label=l) for l,c in zip(labels,cols)],loc='center right',bbox_to_anchor=(.95,.726),ncol=len(labels),frameon=False,fontsize=13)
def diffs(metrics,ratio,case,vs,base):
 for k in range(3):
  metrics[ratio,case,k]=100*(mean(sum(v) if k==2 else v[k] for v in vs)/mean(sum(v) if k==2 else v[k] for v in base)-1)
data={};audit=[]
if all((s/f'full-b8-{j}/timing-audit.json').exists() for j in range(14372451,14372459)):
 for job in range(14372451,14372459):
  a=read(s/f'full-b8-{job}/timing-audit.json')
  assert a['passed']
  ratio=f"{a['high']} : {128-a['high']}"
  samples=defaultdict(list)
  for v in a['summary']:
   samples[v['method']].append([v['summary']['classes'][g]['window_tokens_per_second'] for g in ['protected','ordinary']])
  for m in samples:
   assert len(samples[m])==3
   diffs(data,ratio,a['dataset']+m,samples[m],samples['xp'])
   audit.append(dict(job=job,dataset=a['dataset'],ratio=ratio,method=m,H=mean(x[0] for x in samples[m]),O=mean(x[1] for x in samples[m]),**{k:data[ratio,a['dataset']+m,i] for i,k in enumerate(['H_pct','O_pct','total_pct'])}))
 export('online.csv',audit)
else:
 for r in table(d/'online.csv'):
  for i,k in enumerate(['H_pct','O_pct','total_pct']):data[r['ratio'],r['dataset']+r['method'],i]=float(r[k])
begin(3,'Main result   /   online scheduler','Protected throughput improved in three Math mixes and one Code mix',
      'Relative to all-xPress  •  Protected : ordinary counts include waiting requests. Stream priorities stay fixed.')
sweep('','',data,['gsm8kadaptive','mbppadaptive'],['GSM8K · Math','MBPP · Code'],['64 : 64','32 : 96','16 : 112','8 : 120'],['Protected throughput','Ordinary throughput'],[(-11,12),(-52,4)],[0,1],[teal,blue])
end('03-online','Math 64:64   /   Protected +7.33%     Ordinary −5.62%     Combined +0.75%',
    'A6000  •  128 outstanding, up to 32 resident, B8 proposals  •  3 × 20 s per mix  •  All 17 Math 64:64 DS batches were scheduled probes.')
z=s/'ratio32-sustained'
runs=table(z/'clean-14413927.csv')
ratios=[];data={}
for h in (16,8,4,2):
 ratio=f'{h} : {32-h}';ratios.append(ratio)
 def values(m):return [(float(v['H_tps']),float(v['O_tps'])) for v in runs if v['case']==m and int(v['H'])==h]
 for m in ['ds','switch']:diffs(data,ratio,m,values(m),values('xp'))
begin(4,'Controlled experiment   /   two continuous batches','Brief switches reduced the ordinary group’s throughput loss',
      'Relative to all-xPress  •  32 slots, two streams, independent refills. Protected requests always use xPress.')
sweep('','',data,['ds','switch'],['Fixed DSpark','Timed XP → DS → XP'],ratios,['Protected throughput','Ordinary throughput'],[(-5,8),(-47,5)],[0,1],[orange,teal])
end('04-continuous','At 4:28, protected throughput was +5.80%, but already +6.04% before the switch.',
    'GSM8K  •  A6000  •  3 × 30 s after warmup  •  Changes scheduled at 10 and 20 s, applied at ordinary block boundaries. Each panel has its own scale.')
tl=table(z/'timeline-2-30.csv')
def middle(policy,key):return mean(float(t[key]) for t in tl if t['period']=='during' and t['policy']==policy)
begin(5,'Why gains vary   /   2 protected + 30 ordinary','Fewer query positions did not shorten the verification phase',
 'Ordinary group  •  Each comparison uses the same time window in both runs, from actual DS entry to exit.')
for i,(k,title,lim,fmt) in enumerate([('O_queries','Query positions / block',640,'{:.0f}'),('O_calls','Target calls / block',6.6,'{:.2f}'),('O_verify_ms','Verify time / block (ms)',820,'{:.1f}')]):
 bars([.105+i*.303,.45,.246,.193],title,['XP','DS'] if i==0 else ['',''],[middle(m,k) for m in ['xp','switch']],[blue,orange],fmt,lim)
fig.text(.05,.336,'Protected tokens gained or lost during the DS interval',weight='bold',fontsize=16)
for i in range(3):
 vals={r['policy']:int(r['H_tokens']) for r in tl if r['period']=='during' and int(r['rep'])==i+1}
 diff=vals['switch']-vals['xp']
 fig.text(.05+i*.304,.246,f'Repeat {i+1}     {diff:+d}',fontsize=21,weight='bold',color=teal if diff>0 else orange)
end('05-diagnosis','The third repeat drove the loss. The same run lost another 140 protected tokens after returning to xPress.',
    'GSM8K  •  A6000  •  Mean of 3 repeat means, measured on the host. Width grouping is specific to our adapter. These timings do not measure GPU saturation.')
pdf.close()
