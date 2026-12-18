"""Released-package B1 reproduction and separate executed-op resource diagnostics.

One model package per process; no transplanted head, new training or DPara pilot.
This closes resource gaps in existing B1 evidence, not full serving reproduction.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

from .paper_baseline_profile import PaperEngine, preflight, dump, CAP, EOS, PASSES
from .static_composition_run import verify_snapshot, json_ready, lf_sha

MODES = ('dflash', 'native', 'dspark_b7', 'xpress_r4', 'dflash_b7')


class IsolatedPaperEngine(PaperEngine):
    """Keep existing generator methods, load only their original required models."""
    def __init__(self, root, paths, contract, output, mode):
        import torch
        import transformers
        from .native_imports import load_inference_leaf
        self.torch, self.output = torch, output
        if (torch.__version__ != contract['torch_version'] or transformers.__version__ != contract['transformers_version']
                or torch.cuda.device_count() != 1 or torch.cuda.get_device_name() not in contract.get('allowed_gpu_names',[contract['gpu_name']])):
            raise ValueError('Pinned HF runtime/GPU mismatch')
        self.bindings, self.inputs, self.heads, self.native_evaluators = {}, {}, {}, {}
        self.args = paths
        self.refine = None
        identity = json.loads((root/'experiments/static-composition-target-identity.json').read_bytes())
        self.bindings['target'] = verify_snapshot(paths.target_dir, identity)
        for source in json.loads((root/'repos.lock.yaml').read_bytes())['repositories']:
            if source['name'] not in ('AngelSlim','xPress','DeepSpec'):
                continue
            folder = root/source['local_path']
            if (subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip() != source['commit']
                    or subprocess.check_output(['git','-C',str(folder),'status','--porcelain'],text=True).strip()):
                raise ValueError('Upstream source identity/cleanliness differs')
        self.target, info = transformers.AutoModelForCausalLM.from_pretrained(paths.target_dir,
            dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
            use_safetensors=True, output_loading_info=True)
        self._check_loading(info)
        self.target.to('cuda').eval()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(paths.target_dir,local_files_only=True)
        if self.tokenizer.eos_token_id != EOS:
            raise ValueError('EOS differs')
        directory = root/'third_party/AngelSlim/angelslim/compressor/speculative/train/models/draft'
        if mode in ('dspark_b7','dflash_b7'):
            from .deepspec_native_session_recovery import load_shared_native
            method = mode.split('_')[0]
            evaluator, binding = load_shared_native(root,method,getattr(paths,mode+'_dir'),
                self.target,self.tokenizer,'cuda',self.bindings['target'])
            self.native_evaluators[mode] = evaluator
            self.bindings[mode] = binding
        elif mode == 'native':
            identities = json.loads((root/'experiments/mechanism-integration-identities.json').read_bytes())['models']
            self.bindings['dflare'] = verify_snapshot(paths.dflare_dir,identities['dflare'])
            self.revision = identities['dflare']['revision']
            leaf = load_inference_leaf(directory,'qwen_dflare','_sllm_resource_dflare')
            self.draft, info = leaf.QwenDFlareDraftModel.from_pretrained(paths.dflare_dir,
                dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,
                use_safetensors=True,output_loading_info=True)
            self._check_loading(info)
            self.draft.to('cuda').eval()
        elif mode == 'dflash':
            identity = json.loads((root/'experiments/integration-dflash-identity.json').read_bytes())
            self.bindings['dflash'] = verify_snapshot(paths.dflash_dir,identity)
            leaf = load_inference_leaf(directory,'qwen_dflash','_sllm_resource_dflash')
            self.dflash,info = leaf.QwenDFlashDraftModel.from_pretrained(paths.dflash_dir,
                dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,
                use_safetensors=True,output_loading_info=True)
            self._check_loading(info)
            self.dflash.to('cuda').eval()
        elif mode == 'xpress_r4':
            sys.path.insert(0,str(root/'third_party/xPress'))
            from bench_utils import load_draft_model_for_benchmark, spec_gen
            from refiners.xpress import _head_kwargs_from_args
            from refiners.xpress_head import XPressRefinerHead
            draft = load_draft_model_for_benchmark(paths.dflash_dir,'sdpa')
            checkpoint = torch.load(paths.xpress_pt,map_location='cpu',weights_only=False)
            draft.load_state_dict(checkpoint['draft_state_dict'],strict=True)
            head = XPressRefinerHead(draft.config.vocab_size,draft.config.hidden_size,16,
                                    **_head_kwargs_from_args(checkpoint['args']))
            head.load_state_dict(checkpoint['refiner_state_dict'],strict=True)
            self.bindings['xpress'] = dict(file=str(paths.xpress_pt),step=checkpoint.get('global_step'),
                                          passes=PASSES,strict_draft_load=True,strict_head_load=True)
            del checkpoint
            self.xpress_draft = draft.to('cuda').eval()
            self.xpress_head = head.to('cuda').to(torch.bfloat16).eval()
            self.xpress_head.fold_mixer_()
            self.xpress_reference = spec_gen
        else:
            raise ValueError('Unsupported intact package')
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        dump(output/'bindings.json',json_ready(self.bindings))
        dump(output/'resident-memory.json',dict(allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),scope='one target plus selected intact package; before input tokenization/KV'))

    @staticmethod
    def _check_loading(info):
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError('Incomplete original weight loading')


def signature(record):
    return (record['tokens'],record.get('native_response'),record.get('acceptance_lengths'))


def select_rows(rows):
    # Four per major source, selected prospectively from the inherited frozen order.
    chosen = []
    for group in ('gsm_expanded','mbpp_full_extension'):
        selected = [r for r in rows if r['stratum'] == group][:4]
        if len(selected) != 4:
            raise ValueError('Insufficient inherited diagnostic cohort')
        chosen.extend(selected)
    return chosen


def run_package(root, assets, output, mode):
    import torch
    import transformers
    from .author_compute_audit import AuthorComputeAudit as StageComputeAudit
    from .stage_compute_audit import attach_stages
    contract, rows, engineering = preflight(root)
    resource_contract = json.loads((root/'experiments/paper-baseline-resources-gqa-contract.json').read_bytes())
    contract = contract | {'allowed_gpu_names': resource_contract['allowed_gpu_names']}
    rows = select_rows(rows)
    paths = json.loads((assets/'ready.json').read_bytes())['paths']
    output.mkdir(parents=True,exist_ok=False)
    status = dict(status='started',mode=mode,phase='loading',future_requests_used=0)
    dump(output/'status.json',status)
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Need matched deterministic cuBLAS workspace')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    dump(output/'runtime.json',dict(torch=torch.__version__,transformers=transformers.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),dtype='bfloat16',attention='sdpa',
        deterministic=True,tf32=False,bf16_reduced_precision=False,cap=CAP,eos=[EOS],
        normal_scope='including prefill; excluding loading/warmup; no compute/stage hooks',
        baseline_scope='released B1 HF package; not complete production serving or DPara reproduction'))
    try:
        started = time.perf_counter()
        engine = IsolatedPaperEngine(root,SimpleNamespace(**paths),contract,output,mode)
        dump(output/'load.json',dict(seconds=time.perf_counter()-started))
        # First gate: existing engineering requests under plain and original detailed paths.
        with (output/'engineering.jsonl').open('x') as journal:
            for row in engineering:
                plain = engine.generate(row,mode,'warm')
                traced = engine.generate(row,mode,'detailed')
                for kind,record in [('plain',plain),('detailed',traced)]:
                    journal.write(json.dumps(record|dict(id=row['id'],kind=kind))+'\n');journal.flush()
                    if record['status'] != 'ok':
                        raise ValueError('Original engineering path failed')
                if signature(plain) != signature(traced):
                    raise ValueError('Original detailed stage hooks changed generation')
        status['phase'] = 'normal_then_diagnostics'
        dump(output/'status.json',status)
        summaries = []
        inherited = json.loads((root/'experiments/paper-baseline-resources-reference.json').read_bytes())
        expected_signatures = {(r['id'],r['mode']):r['signature_sha256'] for r in inherited['references']}
        with (output/'calls.jsonl').open('x') as journal:
            def save(record,row,kind,rep):
                record.update(id=row['id'],source_stratum=row['stratum'],mode=mode,kind=kind,repetition=rep)
                journal.write(json.dumps(record)+'\n');journal.flush()
                if record['status'] != 'ok':
                    raise ValueError('Original generator failed')
                return record
            for row in rows:
                warm_times, times = [], []
                reference = None
                for rep in range(3):
                    record = save(engine.generate(row,mode,'warm'),row,'warm',rep)
                    if reference is None:
                        reference = signature(record)
                        digest = hashlib.sha256(json.dumps(reference,separators=(',',':')).encode()).hexdigest()
                        inherited_match = digest == expected_signatures[row['id'],mode]
                        if not inherited_match and torch.cuda.get_device_name() == contract['gpu_name']:
                            raise ValueError('Same-GPU isolated package disagrees with audited R29 output/acceptance')
                    if signature(record) != reference:
                        raise ValueError('Warmup output/acceptance drift')
                    warm_times.append(record['generate_seconds'])
                # NO profiler, stage wrapper or FLOP mode exists around these samples.
                for rep in range(7):
                    record = save(engine.generate(row,mode,'timed'),row,'timed',rep)
                    if signature(record) != reference:
                        raise ValueError('Normal repeat output/acceptance drift')
                    times.append(record['generate_seconds'])
                detail = save(engine.generate(row,mode,'detailed'),row,'stage_diagnostic',0)
                if signature(detail) != reference:
                    raise ValueError('Stage diagnostic changed work')
                torch.cuda.synchronize()
                began = time.perf_counter()
                with StageComputeAudit(torch) as audit:
                    attach_stages(audit,engine,mode)
                    compute = engine.generate(row,mode,'timed')
                torch.cuda.synchronize()
                audit_seconds = time.perf_counter()-began
                if compute['status'] != 'ok':
                    save(compute,row,'compute_diagnostic_failed',0)
                try:
                    compute['compute'] = audit.finish()
                except Exception as error:
                    dump(output/'failed-compute-spans.json',dict(error=str(error),record=compute,spans=audit.rows))
                    raise
                spans = compute['compute']['spans']
                rounds = len(detail['rounds'])
                if audit.target_calls != rounds+1 or sum(s['stage']=='D.backbone' for s in spans) != rounds:
                    raise ValueError('Compute pass target/backbone work differs from stage trace')
                if mode == 'xpress_r4' and sum(s['stage']=='F.refinement_pass' for s in spans) != PASSES*rounds:
                    raise ValueError('Compute pass refinement count differs')
                if mode == 'dspark_b7' and sum(s['stage']=='V_allocation.confidence' for s in spans) != rounds:
                    raise ValueError('Compute pass confidence count differs')
                compute['compute_work_check'] = dict(rounds=rounds,target_calls=audit.target_calls,passed=True)
                compute['compute_diagnostic_envelope_seconds'] = audit_seconds
                compute['compute_diagnostic_perturbation_ratio'] = audit_seconds/statistics.median(times)
                save(compute,row,'compute_diagnostic',0)
                if signature(compute) != reference:
                    raise ValueError('FLOP diagnostic changed output/acceptance')
                if compute['compute']['total_supported_flops'] <= 0:
                    raise ValueError('No supported executed-operation FLOPs')
                generated = len(record['tokens'])-record['input_tokens']
                summaries.append(dict(id=row['id'],source_stratum=row['stratum'],generated_tokens=generated,
                    inherited_R29_signature_matches=inherited_match,
                    normal_median_seconds=statistics.median(times),normal_min_seconds=min(times),normal_max_seconds=max(times),
                    warmup_seconds=warm_times,warmup_last_two_relative_change=abs(warm_times[-1]/warm_times[-2]-1),
                    supported_flops=compute['compute']['total_supported_flops'],
                    diagnostic_peak_allocated_bytes=compute['peak_torch_allocated_bytes'],
                    diagnostic_perturbation_ratio=compute['compute_diagnostic_perturbation_ratio']))
                dump(output/'summary.json',dict(mode=mode,requests=summaries,complete=False))
        dump(output/'summary.json',dict(mode=mode,requests=summaries,complete=True))
        status.update(status='completed',requests=len(rows),calls=96,
                      journal_sha256=hashlib.sha256((output/'calls.jsonl').read_bytes()).hexdigest())
    except Exception as error:
        status.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        dump(output/'status.json',status)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=MODES)
    parser.add_argument('--preflight-only',action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root/'experiments/paper-baseline-resources-gqa-contract.json').read_bytes())
    for path,expected in contract['inputs_lf_sha256'].items():
        if lf_sha(root/path) != expected:
            raise ValueError('Resource protocol source changed: '+path)
    _,rows,_ = preflight(root)
    selected = select_rows(rows)
    if [r['id'] for r in selected] != contract['requests']:
        raise ValueError('Resource cohort identity differs')
    if args.preflight_only:
        print(json.dumps(dict(requests=len(selected),modes=MODES,normal_per_package=56,diagnostics_per_package=16)))
        return
    if args.mode:
        run_package(root,args.assets,args.output,args.mode)
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        from .pinned_asset_cache import verify_ready
        _,checks = verify_ready(args.assets,root/'experiments/expanded-asset-plan.json')
        dump(args.output/'actual-asset-byte-checks.json',checks)
        for mode in MODES:
            subprocess.run([sys.executable,'-m','sllm_psd.paper_baseline_resources_gqa','--assets',str(args.assets),
                            '--output',str(args.output/mode),'--mode',mode],check=True)
        dump(args.output/'status.json',dict(status='completed',modes=MODES,scope='independent audit required'))


if __name__ == '__main__':
    main()
