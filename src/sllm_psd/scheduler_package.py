"""Frozen B1 packages for scheduler calibration; no modified verification."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def load_package(root, mode, assets, *, shared_target=None, shared_tokenizer=None,
                 expected_gpu='NVIDIA L4', dspark_confidence_threshold=0., reuse_target_projections=False):
    import torch
    import transformers
    from .deepspec_native_session import bind_evaluator
    root=Path(root)
    if mode not in ('dflash','xpress_r4','dspark_b7'):
        raise ValueError('Unsupported package')
    if reuse_target_projections and (mode!='dspark_b7' or shared_target is None):
        raise ValueError('Projection reuse needs a DSpark package and the shared target')
    if torch.__version__!='2.9.1+cu128' or transformers.__version__!='5.10.2':
        raise ValueError('Uncalibrated runtime')
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!=expected_gpu:
        raise ValueError('Expected exactly one '+expected_gpu)
    sources={}
    for row in json.loads((root/'repos.lock.yaml').read_text())['repositories']:
        if row['name'] not in ('DeepSpec','xPress'): continue
        folder=root/row['local_path']
        actual=subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
        dirty=subprocess.check_output(['git','-C',str(folder),'status','--porcelain'],text=True).strip()
        if actual!=row['commit'] or dirty: raise ValueError('Source mismatch: '+row['name'])
        sources[row['name']]=actual
    ready=json.loads(Path(assets).read_text())
    if not ready['passed']: raise ValueError('Assets not byte verified')
    paths=ready['paths']
    if shared_target is None:
        target,info=transformers.AutoModelForCausalLM.from_pretrained(paths['target_dir'],dtype=torch.bfloat16,
            attn_implementation='sdpa',local_files_only=True,output_loading_info=True)
        if any(info.values()): raise ValueError('Target loading mismatch')
        target=target.to('cuda').eval()
        tokenizer=transformers.AutoTokenizer.from_pretrained(paths['target_dir'],local_files_only=True)
    else:
        target,tokenizer=shared_target,shared_tokenizer
        if tokenizer is None or target.training or target.config._attn_implementation!='sdpa':
            raise ValueError('Shared target/tokenizer binding mismatch')
        if Path(target.config._name_or_path).resolve()!=Path(paths['target_dir']).resolve():
            raise ValueError('Shared target is not the pinned asset')
    if tokenizer.eos_token_id!=151645: raise ValueError('EOS mismatch')
    head,evaluator=None,None
    projection_reuse=None
    if mode=='dspark_b7':
        sys.path.insert(0,str(root/'third_party/DeepSpec'))
        from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator
        draft,info=Qwen3DSparkEvaluator.draft_model_cls.from_pretrained(paths['dspark_b7_dir'],
            dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,output_loading_info=True)
        if any(info.values()): raise ValueError('DSpark loading mismatch')
        if reuse_target_projections:
            from .verified_projection_reuse import share_target_projections
            projection_reuse=share_target_projections(draft.eval(),target)
        draft=draft.to('cuda').eval()
        evaluator=bind_evaluator(Qwen3DSparkEvaluator,target,draft,tokenizer,'cuda','dspark',512,
                                 confidence_threshold=dspark_confidence_threshold)
        def generate(ids, cap=512):
            evaluator.args.max_new_tokens=cap
            return evaluator.generate_one_sample(input_ids=ids,stop_token_ids=[151645])
    else:
        sys.path.insert(0,str(root/'third_party/xPress'))
        from bench_utils import load_draft_model_for_benchmark
        draft=load_draft_model_for_benchmark(paths['dflash_dir'],'sdpa').eval()
        if mode=='xpress_r4':
            from refiners.xpress import _head_kwargs_from_args
            from refiners.xpress_head import XPressRefinerHead
            checkpoint=torch.load(paths['xpress_pt'],map_location='cpu',weights_only=False)
            draft.load_state_dict(checkpoint['draft_state_dict'],strict=True)
            head=XPressRefinerHead(draft.config.vocab_size,draft.config.hidden_size,16,
                                  **_head_kwargs_from_args(checkpoint['args']))
            head.load_state_dict(checkpoint['refiner_state_dict'],strict=True)
            del checkpoint
            head=head.to('cuda').to(torch.bfloat16).eval()
            head.fold_mixer_()
        draft=draft.to('cuda').eval()
        def generate(ids, cap=512):
            return draft.spec_generate(target=target,input_ids=ids,max_new_tokens=cap,block_size=16,
                stop_token_ids=[151645],temperature=0.0,return_dict=True,
                xpress_refine_passes=4,xpress_refiner=head,drafter_only=mode=='dflash')
    return SimpleNamespace(target=target,draft=draft,head=head,evaluator=evaluator,
                           tokenizer=tokenizer,generate=generate,sources=sources,projection_reuse=projection_reuse)
