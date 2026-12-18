"""Original native build/generate versus shared-target path; no speed claims."""
from contextlib import contextmanager
import gc
import json
from types import SimpleNamespace

from .deepspec_native_session import require_clean_loading
from .static_composition_run import json_ready


@contextmanager
def observed_loaders(classes, journal):
    """Preserve original builder return types while retaining strict load metadata."""
    originals = []
    try:
        for label, cls in classes:
            own = cls.__dict__.get('from_pretrained')
            bound = cls.from_pretrained
            originals.append((cls, own))
            def load(*args, _bound=bound, _label=label, **kwargs):
                kwargs['output_loading_info'] = True
                kwargs['local_files_only'] = True
                kwargs['use_safetensors'] = True
                model, info = _bound(*args, **kwargs)
                journal[_label] = json_ready(info)
                require_clean_loading(info)
                return model
            setattr(cls, 'from_pretrained', staticmethod(load))
        yield
    finally:
        for cls, own in reversed(originals):
            if own is None: delattr(cls, 'from_pretrained')
            else: setattr(cls, 'from_pretrained', own)


def stats(response):
    return {k:getattr(response,k) for k in ('verify_count','acceptance_lengths','proposal_lengths','accepted_draft_lengths')}


def compare_native(records):
    errors=[]
    if len(records)!=4 or any(r['status']!='ok' for r in records): return ['incomplete_or_failed_native_regression']
    reference=records[0]
    for row in records[1:]:
        if row['tokens']!=reference['tokens'] or row['input_tokens']!=reference['input_tokens']:
            errors.append('original_shared_or_diagnostic_tokens_changed')
        if row['native_response']!=reference['native_response']:
            errors.append('original_shared_or_diagnostic_acceptance_changed')
    original, shared=records[1],records[3]
    if original['query_widths']!=shared['query_widths']: errors.append('original_shared_query_changed')
    keys=('prefix_tokens','position','native_progress','clipped_progress','proposed_tokens',
          'accepted_proposals_before_output_trim','effective_proposals_after_eos','terminated_by_stop_token')
    if [[r[k] for k in keys] for r in original['rounds']] != [[r[k] for k in keys] for r in shared['rounds']]:
        errors.append('original_shared_cache_commit_changed')
    return errors


def run_regression(engine, rows, output):
    from transformers import AutoModelForCausalLM, DynamicCache
    from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator
    from deepspec.eval import base_evaluator as base
    from deepspec.data.parser import encode_chat_messages
    from .deepspec_native_trace import DeepSpecNativeTrace
    torch=engine.torch; errors=[]; calls=0; loads={}
    with (output/'native-regression.jsonl').open('x',encoding='utf-8') as journal:
        def save(record, row, mode, variant):
            nonlocal calls
            record.update(id=row['id'],mode=mode,variant=variant,scope='engineering regression, not timing sample')
            journal.write(json.dumps(record)+'\n');journal.flush();calls+=1
        for method in ('dflash','dspark'):
            mode=method+'_b7'
            reference=Qwen3DSparkEvaluator.__new__(Qwen3DSparkEvaluator)
            reference.device='cuda'
            reference.args=SimpleNamespace(target_name_or_path=str(engine.args.target_dir),
                draft_name_or_path=str(getattr(engine.args,method+'_b7_dir')),max_new_tokens=512,
                confidence_threshold=0.0,temperature=0.0)
            reference.confidence_head_recorder=None
            loads[mode]={}
            try:
                with observed_loaders([('target',AutoModelForCausalLM),('draft',Qwen3DSparkEvaluator.draft_model_cls)],loads[mode]):
                    reference.target_model,reference.draft_model,reference.tokenizer=reference.build_models()
            except Exception as error:
                journal.write(json.dumps(dict(stage='original_build',mode=mode,status='failed',
                    error=f'{type(error).__name__}: {error}',loading_info=loads[mode]))+'\n');journal.flush()
                raise
            finally:
                (output/'native-reference-loads.json').write_text(json.dumps(loads,indent=2)+'\n')
            stops=base.resolve_stop_token_ids(reference.target_model,reference.tokenizer)
            if set(stops)!={engine.tokenizer.eos_token_id}: raise ValueError('Native/common stop configuration differs')
            for row in rows:
                inputs=encode_chat_messages(reference.tokenizer,[{'role':'user','content':row['prompt']}],
                    add_generation_prompt=True,enable_thinking=False).to('cuda')
                if not torch.equal(inputs,engine.inputs_for(row)): raise ValueError('Native/common tokenizer input differs')
                records=[]
                for detailed in (False,True):
                    trace=DeepSpecNativeTrace(reference,base,DynamicCache,torch,inputs.shape[1]) if detailed else None
                    try:
                        with torch.inference_mode():
                            if detailed:
                                with trace: response=reference.generate_one_sample(input_ids=inputs,stop_token_ids=stops)
                            else: response=reference.generate_one_sample(input_ids=inputs,stop_token_ids=stops)
                        record=dict(status='ok',input_tokens=inputs.shape[1],tokens=response.output_ids[0].tolist(),native_response=stats(response))
                        if detailed:
                            result=trace.finish(response)
                            record.update(rounds=result['rounds'],query_widths=[r['query_width'] for r in result['prefill']]+[r['actual_query_width'] for r in result['rounds']],native_stage_ledger=result)
                    except Exception as error:
                        record=dict(status='failed',error=f'{type(error).__name__}: {error}',tokens=[])
                    save(record,row,mode,'original_minimal' if detailed else 'original_plain');records.append(record)
                for kind in ('warm','minimal'):
                    try: record=engine.generate(row,mode,kind)
                    except Exception as error: record=dict(status='failed',error=f'{type(error).__name__}: {error}',tokens=[])
                    save(record,row,mode,'shared_'+kind);records.append(record)
                errors.extend(row['id']+':'+mode+':'+e for e in compare_native(records))
            del reference
            gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    result=dict(passed=not errors,errors=errors,calls=calls,expected_calls=16,loading_info=loads,
        scope='Original native builder/generator and shared target; not AR accuracy or performance confirmation')
    (output/'native-regression.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
