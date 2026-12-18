"""Strict real-tensor serial/concurrent checks for the eager Target adapter."""
from concurrent.futures import ThreadPoolExecutor


def check_concurrent_target(torch,target,wrapper,inputs,streams):
    """Compare logits, every feature tensor, and every KV layer at equal shapes.

    Uses actual input token prefixes and fresh private caches, not generated future
    features. Serial and concurrent arms use the same per-group CUDA streams.
    This is a correctness gate and all its synchronization is outside timing.
    """
    groups=('protected','ordinary')
    if set(streams)!=set(groups) or len(inputs)<2:
        raise ValueError('Two real input prefixes and distinct execution streams required')
    if len({streams[g].cuda_stream for g in groups})!=2:
        raise ValueError('Independent CUDA streams required')

    def prepare(widths):
        calls={}
        for i,group in enumerate(groups):
            ids=inputs[i]
            width=widths[i]
            n=int(ids.shape[1])-width
            if n<1:raise ValueError('Real prefix too short for target regression')
            with torch.inference_mode(),torch.cuda.stream(streams[group]):
                prefill=target(input_ids=ids[:,:n],use_cache=True,output_hidden_states=True)
                calls[group]=dict(input_ids=ids[:,n:],position_ids=torch.arange(n,n+width,device=ids.device)[None],
                                  past_key_values=prefill.past_key_values,use_cache=True,output_hidden_states=True)
                streams[group].synchronize()
        return calls

    def forward(group,calls,model):
        with torch.inference_mode(),torch.cuda.stream(streams[group]):
            output=model(**calls[group])
            streams[group].synchronize()
            return output

    report=[]
    with ThreadPoolExecutor(1) as h,ThreadPoolExecutor(1) as o:
        pools=dict(protected=h,ordinary=o)
        for widths in ((16,16),(16,8),(16,3)):
            calls=prepare(widths)
            refs={g:pools[g].submit(forward,g,calls,target).result(timeout=120) for g in groups}
            calls=prepare(widths)
            futures={g:pools[g].submit(forward,g,calls,wrapper) for g in groups}
            outputs={g:f.result(timeout=120) for g,f in futures.items()}
            for group in groups:
                ref,out=refs[group],outputs[group]
                assert torch.equal(ref.logits,out.logits),'Concurrent target logits differ'
                assert len(ref.hidden_states)==len(out.hidden_states)>1
                assert all(torch.equal(a,b) for a,b in zip(ref.hidden_states,out.hidden_states)), 'Concurrent feature mismatch'
                assert len(ref.past_key_values.layers)==len(out.past_key_values.layers)
                for a,b in zip(ref.past_key_values.layers,out.past_key_values.layers):
                    assert torch.equal(a.keys,b.keys) and torch.equal(a.values,b.values),'Concurrent KV mismatch'
            report.append(dict(query_widths=list(widths),passed=True,comparison='bitwise logits/features/KV at matched shapes'))
    return report
