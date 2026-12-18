"""Serving result summaries and stable action signatures for cost replay."""
from statistics import mean


def action_signature(task,result):
    excluded={'service_seconds','phase_service_seconds','execution_stream','started','forwarded','completed',
              'packing_forward_split_seconds','greedy_target_audit'}
    def stable(v):
        if isinstance(v,dict):return {k:stable(x) for k,x in v.items() if k not in excluded}
        if isinstance(v,(list,tuple)):return [stable(x) for x in v]
        return v
    return dict(group=task['group'],phase=task['phase'],mode=task['mode'],requests=list(task['requests']),result=stable(result))


def summarize_serving(result):
    def percentile(values,q):
        values=sorted(values);pos=(len(values)-1)*q;i=int(pos)
        return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(pos-i)
    summary={}
    for group in ('protected','ordinary'):
        rows=[r for r in result['requests'] if r['group']==group]
        response=[r['response_seconds'] for r in rows]
        gaps=[b['time']-a['time'] for r in rows for a,b in zip(r['chunks'],r['chunks'][1:])]
        useful=sum(r['committed_tokens'] for r in rows)
        active=max(r['finished'] for r in rows)-min(r['arrival'] for r in rows)
        summary[group]=dict(requests=len(rows),useful_tokens=useful,
            mean_response_seconds=mean(response),p95_response_seconds=percentile(response,.95),
            mean_ttft_seconds=mean(r['ttft_seconds'] for r in rows),
            mean_request_tokens_per_service_second=mean(r['committed_tokens']/(r['finished']-r['admitted']) for r in rows),
            tokens_per_active_second=useful/active,tokens_per_whole_window_second=useful/result['elapsed_seconds'],
            mean_output_chunk_gap_seconds=mean(gaps) if gaps else None,
            transitions=sum(d['changed'] for d in result['decisions'] if d['id'] in {r['id'] for r in rows}))
    return summary
