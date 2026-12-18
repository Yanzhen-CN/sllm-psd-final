from pathlib import Path
import csv, sys, hashlib, json
from statistics import mean
from sustain import validate
p=Path(sys.argv[1])
s=json.loads((p/'status.json').read_bytes())
b=(p/'calls.jsonl').read_bytes()
assert s['passed'] and hashlib.sha256(b).hexdigest()==s['journal_sha256']
rows=list(map(json.loads,b.splitlines()))
assert len(rows)==s['records']==72
out=[]
for n in (16,24,28,30):
    for rep in range(3):
        for case in ('xp','ds','switch'):
            r,=[v for v in rows if v['kind']=='clean' and v['case']==case and v['repeat']==rep and v['ordinary']==n]
            a=validate(r['channels'],32-n,case)
            item=dict(H=32-n,O=n,rep=rep,case=case)
            if case=='xp':initial=r['initial']
            assert r['initial']==initial
            for g,k in [('protected','H'),('ordinary','O')]:
                w=a[g]['windows']
                item[k+'_tps']=a[g]['tps']
                item[k+'_admissions']=sum(t['admissions'] for t in w)
                assert item[k+'_admissions']>0
                item[k+'_refill_ms']=sum(t['refill_ms'] for t in w)
                for i,t in enumerate(w):
                    item[k+str(i)]=t['tps']
            if case=='switch':
                item['enter'],item['leave']=a['ordinary']['changes']
            else:item.update(enter='',leave='')
            out.append(item)
destination = Path(sys.argv[2]) if len(sys.argv) > 2 else p / 'clean-summary.csv'
with destination.open('x',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=out[0])
    writer.writeheader()
    writer.writerows(out)
for n in (16,24,28,30):
    def avg(c,k):return mean(r[k] for r in out if r['O']==n and r['case']==c)
    print(n,[round(100*(avg('switch',k)/avg('xp',k)-1),2) for k in ['H0','H1','H2','H_tps','O_tps']], [round(avg(c,'H_refill_ms')) for c in ('xp','ds','switch')])
