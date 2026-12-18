"""Stdlib-only whole-wave preflight, before GPU environment/model setup."""
import copy
import hashlib
import json
from pathlib import Path
import random

from .data import load_prepared

DEFAULT_PLAN={'schema_version':1,'seed':980406,'data_dir':'data/benchmark-v1','groups':{
    group:{task:{'split':'train','offset':offset,'count':count} for task in ('gsm8k','mbpp')}
    for group,offset,count in [('comparison',52,8),('joint',60,4),('confirmation',64,8)]}}


def load_plan(path=None):
    plan=json.loads(Path(path).read_text(encoding='utf-8')) if path else copy.deepcopy(DEFAULT_PLAN)
    if plan['schema_version']!=1 or plan['seed']!=980406:raise ValueError('Unsupported cohort plan/selection seed')
    return plan


def validate(plan,base=None,groups=('comparison','joint','confirmation')):
    result=copy.deepcopy(plan);directory=Path(base) if base else Path(plan['data_dir'])
    manifest_hash=hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()
    accepted=plan.get('accepted_manifest_sha256',[plan.get('manifest_sha256',manifest_hash)])
    if manifest_hash not in accepted:raise ValueError('Prepared manifest changed')
    result['manifest_sha256']=manifest_hash;used={t:set() for t in ('gsm8k','mbpp')};prompts={t:set() for t in used}
    for group in groups:
        for task in ('gsm8k','mbpp'):
            spec=result['groups'][group][task]
            if spec['split'] not in ('train','calibration') or spec['offset']<0 or spec['count']!={'comparison':8,'joint':4,'confirmation':8}[group]:raise ValueError('Invalid non-test cohort selection')
            rows,_=load_prepared(directory,task,spec['split'],-1);random.Random(plan['seed']).shuffle(rows)
            end=spec['offset']+spec['count']
            if end>len(rows):raise ValueError(f"{group}/{task}: {spec['split']} has {len(rows)} rows, needs [{spec['offset']}:{end}]")
            selected=rows[spec['offset']:end];ids=[r['id'] for r in selected]
            hashes=[hashlib.sha256(r['prompt'].encode()).hexdigest() for r in selected]
            if len(set(ids))!=len(ids) or len(set(hashes))!=len(hashes):raise ValueError('Duplicate selected requests')
            if set(ids)&used[task] or set(hashes)&prompts[task]:raise ValueError('Training/confirmation cohorts overlap')
            if set(ids)&set(plan.get('forbidden_ids',{}).get(task,[])):raise ValueError('Previously used request selected')
            if set(hashes)&set(plan.get('forbidden_prompt_sha256',{}).get(task,[])):raise ValueError('Previously used prompt selected')
            if spec.get('expected_ids',ids)!=ids or spec.get('expected_prompt_sha256',hashes)!=hashes:raise ValueError('Frozen cohort selection changed')
            spec.update(expected_ids=ids,expected_prompt_sha256=hashes);used[task].update(ids);prompts[task].update(hashes)
    return result


def selection_arguments(plan,group,task,native=True):
    spec=plan['groups'][group][task]
    return ['--data-split' if native else '--split',spec['split'],'--sample-offset',str(spec['offset']),'--max-samples',str(spec['count'])]


def describe(root,group,legacy):
    path=Path(root)/'cohort-selection.json'
    if not path.exists():return legacy
    plan=json.loads(path.read_text());return '；'.join(f"{t} {s['split']}[{s['offset']}:{s['offset']+s['count']}]" for t,s in plan['groups'][group].items())
