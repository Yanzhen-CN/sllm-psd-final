"""Real batched draft backbone/refinement, retaining private per-request caches.

Greedy XP16/K4 and DSpark7 packages only. Variable committed histories are
left-padded and masked; speculative keys never persist. Tensor batching is an
execution adapter and needs real-checkpoint regression before speed claims.
"""
import copy
from types import SimpleNamespace


def merge_draft_forward(torch,model,rows,*,mode,embedding):
    if mode not in ('xpress_r4','dspark_b7') or not rows:raise ValueError('Homogeneous nonempty native draft batch required')
    width=16 if mode=='xpress_r4' else 7
    if any(r.tokens.shape!=(1,width) for r in rows):raise ValueError('Trained proposal width mismatch')
    if len({id(r.cache) for r in rows})!=len(rows):raise ValueError('Draft caches must be private')
    lengths=[int(r.cache.get_seq_length()) for r in rows]
    incoming=[r.features.shape[1] for r in rows]
    if any(r.features.ndim!=3 or r.features.shape[0]!=1 or n+f!=r.start for r,n,f in zip(rows,lengths,incoming)):
        raise ValueError('Real feature history must end exactly at committed start')
    old_max,new_max=max(lengths),max(incoming)
    cache=copy.deepcopy(rows[0].cache)
    layers=len(cache.layers)
    # Mixed empty/nonempty caches can occur after a mechanism switch. Build
    # empty-layer shells from an initialized member, retaining no stale values.
    if old_max:
        reference=next(r.cache for r,n in zip(rows,lengths) if n)
        cache=copy.deepcopy(reference);layers=len(reference.layers)
        if not layers or any(n and len(r.cache.layers)!=layers for r,n in zip(rows,lengths)):
            raise ValueError('Initialized draft caches need matching layer inventories')
        for layer in range(layers):
            for name in ('keys','values'):
                ref=getattr(reference.layers[layer],name)
                tensors=[]
                for r,n in zip(rows,lengths):
                    t=getattr(r.cache.layers[layer],name) if n else ref.new_empty((1,ref.shape[1],0,ref.shape[-1]))
                    if t.shape[-2]!=n:raise ValueError('Draft layer length mismatch')
                    tensors.append(torch.nn.functional.pad(t,(0,0,old_max-n,0)))
                setattr(cache.layers[layer],name,torch.cat(tensors,dim=0))
    tokens=torch.cat([r.tokens for r in rows])
    features=torch.cat([torch.nn.functional.pad(r.features,(0,0,new_max-f,0)) for r,f in zip(rows,incoming)])
    positions=torch.stack([torch.cat((torch.zeros(new_max-f,dtype=torch.long,device=tokens.device),
        torch.arange(n,r.start+width,device=tokens.device))) for r,n,f in zip(rows,lengths,incoming)])
    valid=torch.zeros((len(rows),old_max+new_max+width),dtype=torch.bool,device=tokens.device)
    for i,(n,f) in enumerate(zip(lengths,incoming)):
        valid[i,old_max-n:old_max]=True
        valid[i,old_max+new_max-f:]=True
    mask=valid[:,None,None,:].expand(-1,1,width,-1)
    if len(set(lengths))==len(set(incoming))==1:mask=None
    kwargs=dict(position_ids=positions,attention_mask=mask,noise_embedding=embedding(tokens),past_key_values=cache,
                use_cache=True,is_causal=False)
    if mode=='xpress_r4':hidden=model(target_hidden=features,**kwargs)
    else:hidden=model._forward_backbone(target_hidden_states=features,**kwargs)
    if hidden.shape[:2]!=(len(rows),width):raise ValueError('Unexpected batched draft output')
    if int(cache.get_seq_length())!=old_max+new_max+width:raise ValueError('Draft cache did not include the paid query')
    # Assemble all row copies before touching authoritative request caches.
    copied=[]
    for i,(r,n,f) in enumerate(zip(rows,lengths,incoming)):
        copied.append([(torch.cat((layer.keys[i:i+1,:,old_max-n:old_max],layer.keys[i:i+1,:,old_max+new_max-f:old_max+new_max]),dim=-2).clone(),
                        torch.cat((layer.values[i:i+1,:,old_max-n:old_max],layer.values[i:i+1,:,old_max+new_max-f:old_max+new_max]),dim=-2).clone()) for layer in cache.layers])
    for r,contents in zip(rows,copied):
        private=[copy.copy(layer) for layer in cache.layers]
        for layer,(keys,values) in zip(private,contents):layer.keys,layer.values=keys,values
        # Keep original cache identity because native loop locals refer to it.
        r.cache.layers=private
        if int(r.cache.get_seq_length())!=r.start:raise ValueError('Speculative draft KV leaked into history')
    return hidden,dict(backbone_tensor_batch=len(rows),backbone_calls=1,query_width=width,
        context_lengths=lengths,incoming_feature_lengths=incoming,padded_cached_context=old_max,padded_incoming_features=new_max)


def batched_xpress_refine(torch,head,h,base,anchors,previous,passes=4):
    if h.ndim!=3 or base.shape[:2]!=(h.shape[0],h.shape[1]-1) or passes!=4:
        raise ValueError('Preserve matched XP16/K4 shape')
    batch,width=h.shape[:2]
    if width!=16 or anchors.numel()!=batch or previous.numel()!=batch:raise ValueError('XP batch/anchor mismatch')
    g=h.mean(dim=1,keepdim=True).expand(-1,width,-1)
    full=torch.cat((base[:,:1],base),dim=1)
    cached=head.refine_hidden_cache(h,g)
    block=torch.empty((batch,width),dtype=torch.long,device=h.device)
    block[:,0]=anchors.reshape(-1);block[:,1:]=full[:,1:].argmax(-1)
    for _ in range(passes):
        prev=block.roll(1,dims=1);prev[:,0]=previous.reshape(-1)
        _,logits=head(full,h,g,prev,hcache=cached)
        block[:,1:]=logits[:,1:].argmax(-1)
    return block[:,1:]


def propose_native_batch(torch,packages,sessions,mode):
    package=packages[mode];rows=[]
    width=16 if mode=='xpress_r4' else 7
    for session in sessions:
        state=session.state;start=session.start
        if mode=='xpress_r4':cache,features=state['past_key_values_draft'],state['target_hidden']
        else:cache,features=state['context'].past_key_values_draft,state['context'].target_hidden_states
        tokens=state['output_ids'].new_full((1,width),package.draft.mask_token_id)
        tokens[:,0]=state['output_ids'][:,start]
        rows.append(SimpleNamespace(tokens=tokens,cache=cache,features=features,start=start))
    embedding=package.target.model.embed_tokens if mode=='xpress_r4' else package.draft.embed_tokens
    hidden,meta=merge_draft_forward(torch,package.draft,rows,mode=mode,embedding=embedding)
    anchors=torch.cat([r.tokens[:,:1] for r in rows])
    if mode=='xpress_r4':
        base=package.target.lm_head(hidden[:,1:])
        previous=torch.cat([s.state['output_ids'][:,s.start-1:s.start] for s in sessions])
        tokens=batched_xpress_refine(torch,package.head,hidden,base,anchors,previous)
        return [torch.cat((r.tokens[:,:1],tokens[i:i+1]),dim=1) for i,r in enumerate(rows)],dict(meta,refiner_tensor_batch=len(rows),refiner_calls=4)
    from deepspec.eval.dspark.draft_ops import DSparkDraftProposal,_confident_prefix_length
    from deepspec.utils.sampling import logits_to_probs
    base=package.draft.compute_logits(hidden)
    sampled,logits=package.draft.sample_draft_tokens(base,first_prev_token_ids=anchors.reshape(-1),temperature=0.,hidden_states=hidden)
    prev=torch.cat((anchors,sampled[:,:-1]),dim=1)
    confidence=package.draft.predict_confidence_step(hidden,prev_token_ids=prev)
    if confidence is not None:confidence=confidence.float().reshape(len(rows),width,-1)[:,:,0]
    probabilities=logits_to_probs(logits,0.)
    proposals=[];lengths=[]
    for i,r in enumerate(rows):
        length=width if package.draft.confidence_head is None else (0 if confidence is None else _confident_prefix_length(confidence[i:i+1],block_size=width,threshold=package.evaluator.args.confidence_threshold))
        lengths.append(length)
        proposals.append(DSparkDraftProposal(draft_token_count=length,
            verify_input_ids=torch.cat((r.tokens[:,:1],sampled[i:i+1,:length]),dim=1),
            draft_probs=probabilities[i:i+1,:length] if length else None,
            confidence_logits=confidence[i:i+1,:length] if confidence is not None and length else None))
    return proposals,dict(meta,refiner_tensor_batch=len(rows),native_markov_steps=width,selected_draft_lengths=lengths)
