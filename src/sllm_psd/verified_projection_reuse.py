"""Inference-only deduplication after exact effective-weight byte comparison."""
import hashlib
import torch
from torch import nn


def share_target_projections(draft,target,*,chunk_rows=1024):
    if draft.training or target.training or chunk_rows<1:raise ValueError('Inference-only projection reuse requires eval models')
    pairs=(('embed_tokens',draft.embed_tokens,target.model.embed_tokens,nn.Embedding),('lm_head',draft.lm_head,target.lm_head,nn.Linear))
    proof={}
    # Verify BOTH before changing either authoritative model alias.
    for name,source,destination,kind in pairs:
        if type(source) is not kind or type(destination) is not kind:raise ValueError('Only plain matched embedding/linear modules supported')
        a,b=source.weight,destination.weight
        if a.shape!=b.shape or a.dtype!=b.dtype or not a.is_contiguous() or not b.is_contiguous():raise ValueError('Projection layout/dtype changed')
        if getattr(source,'bias',None) is not None or getattr(destination,'bias',None) is not None:raise ValueError('Bias projection unsupported')
        fingerprint=hashlib.sha256()
        for start in range(0,a.shape[0],chunk_rows):
            x=a[start:start+chunk_rows].detach().cpu().contiguous().view(torch.uint8)
            y=b[start:start+chunk_rows].detach().cpu().contiguous().view(torch.uint8)
            if not torch.equal(x,y):raise ValueError('Projection bytes differ: '+name)
            fingerprint.update(x.numpy().tobytes())
        proof[name]=dict(sha256=fingerprint.hexdigest(),shape=list(a.shape),dtype=str(a.dtype),
            duplicate_bytes=0 if source is destination else a.numel()*a.element_size())
    for name,source,destination,kind in pairs:setattr(draft,name,destination)
    assert draft.embed_tokens is target.model.embed_tokens and draft.lm_head is target.lm_head
    return dict(passed=True,projections=proof,avoided_duplicate_bytes=sum(p['duplicate_bytes'] for p in proof.values()),
        scope='Exact effective frozen projection sharing only. Draft backbones/heads and every request KV/features remain private; inference-only.')
