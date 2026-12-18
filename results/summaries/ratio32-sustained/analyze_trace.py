"""CPU-only summary of a Kineto Chrome trace. Intervals are not SM occupancy."""
import argparse,json
from collections import defaultdict,Counter
from pathlib import Path

def union(intervals):
 out=[]
 for a,b in sorted(intervals):
  if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
  else:out.append((a,b))
 return out
def total(xs):return sum(b-a for a,b in union(xs))
def intersect(a,b):
 a,b=union(a),union(b);i=j=0;value=0
 while i<len(a) and j<len(b):
  value+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
  if a[i][1]<b[j][1]:i+=1
  else:j+=1
 return value
def analyze(path):
 events=json.loads(path.read_bytes())['traceEvents']
 streams=defaultdict(list);kernels=Counter();copies=defaultdict(lambda:dict(count=0,us=0,bytes=0));sync=defaultdict(lambda:dict(count=0,us=0));ranges=defaultdict(list)
 for e in events:
  if e.get('ph')!='X':continue
  name=e.get('name','');cat=e.get('cat','');args=e.get('args',{});dur=e.get('dur',0)
  if cat=='kernel':
   streams[str(args.get('stream'))].append((e['ts'],e['ts']+dur));kernels[name]+=dur
  elif 'gpu_mem' in cat:
   c=copies[name];c['count']+=1;c['us']+=dur;c['bytes']+=args.get('bytes',0)
  elif cat=='cuda_runtime' and any(k in name.lower() for k in ['synchroniz','malloc','free']):
   c=sync[name];c['count']+=1;c['us']+=dur
  if name.startswith(('class/','verify/')):
   ranges[name.split('/task')[0]].append(dur)
 assert len(streams)>=2
 result=dict(path=str(path),kernel_us_by_stream={k:total(v) for k,v in streams.items()},
   kernel_busy_union_us=total([v for s in streams.values() for v in s]),
   pair_kernel_overlap_us={a+'/'+b:intersect(streams[a],streams[b]) for a in streams for b in streams if a<b},
   top_kernel_us=kernels.most_common(20),copies=dict(copies),cpu_runtime_waits=dict(sync),
   cpu_ranges={k:dict(count=len(v),total_us=sum(v),mean_us=sum(v)/len(v)) for k,v in ranges.items()},
   scope='Observed kernel intervals; not achieved FLOPs, SM utilization or DRAM bandwidth saturation')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('output',type=Path)
 a=p.parse_args();a.output.write_text(json.dumps(analyze(a.trace),indent=2))
