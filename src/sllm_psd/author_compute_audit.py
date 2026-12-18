"""GQA-aware attention arithmetic for separate author-entry diagnostics.

Torch2.9's default fused-SDPA formula asserts equal query/KV head counts.
Qwen3 uses grouped-query attention. This local formula admits shared KV heads
without changing the model/operator. Dense rectangular attention arithmetic is
reported, as in Torch's formula; causal/flash hardware instructions are not.
"""
from .stage_compute_audit import StageComputeAudit


def gqa_sdpa_flops(query,key,value,*args,**kwargs):
    b,h,q,d=query;bk,hk,k,dk=key;bv,hv,kv,dv=value
    if not (b==bk==bv and hk==hv and h%hk==0 and k==kv and d==dk):
        raise ValueError('Inconsistent grouped-query attention shapes')
    return 2*b*h*q*k*(d+dv)


class AuthorComputeAudit(StageComputeAudit):
    def __init__(self,torch,*,synchronize=True):
        super().__init__(torch,synchronize=synchronize)
        from torch.utils.flop_counter import FlopCounterMode
        names=('_scaled_dot_product_efficient_attention','_scaled_dot_product_flash_attention',
               '_scaled_dot_product_cudnn_attention')
        mapping={getattr(torch.ops.aten,n):gqa_sdpa_flops for n in names}
        self.counter=FlopCounterMode(display=False,custom_mapping=mapping)

    def finish(self):
        result=super().finish()
        result['attention_accounting']='GQA-aware logical dense rectangular QK+AV arithmetic; ignores causal sparsity and hardware instructions'
        return result
