"""Independent terminal/raw audit; never infer completion from self reports alone."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

MODES = ('dflash','native','dspark_b7','xpress_r4','dflash_b7')


def signature(r):
    return (r['tokens'],r.get('native_response'),r.get('acceptance_lengths'))


def audit(raw, terminal):
    if terminal['state'] != 'COMPLETED' or terminal['exit_code'] != '0:0':
        raise ValueError('External terminal is not a clean completion')
    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root/'experiments/paper-baseline-resources-gqa-contract.json').read_bytes())
    report = dict(passed=False,terminal=terminal,methods={},scope=contract['scope'])
    gpus=set()
    for mode in MODES:
        folder=raw/'study'/mode
        runtime=json.loads((folder/'runtime.json').read_bytes())
        gpus.add(runtime['gpu'])
        journal=folder/'calls.jsonl'
        rows=[json.loads(line) for line in journal.read_bytes().splitlines()]
        if len(rows)!=96 or Counter(r['kind'] for r in rows)!=dict(warm=24,timed=56,stage_diagnostic=8,compute_diagnostic=8):
            raise ValueError('Missing/duplicate passes: '+mode)
        for identifier in contract['requests']:
            selected=[r for r in rows if r['id']==identifier]
            expected={(k,n) for k,number in [('warm',3),('timed',7),('stage_diagnostic',1),('compute_diagnostic',1)] for n in range(number)}
            if len(selected)!=12 or {(r['kind'],r['repetition']) for r in selected} != expected:
                raise ValueError('Invalid per-request schedule')
            ref=signature(selected[0])
            for r in selected:
                if r['mode']!=mode or r['status']!='ok' or signature(r)!=ref:
                    raise ValueError('Unstable work/output')
                if not math.isfinite(r['generate_seconds']) or r['generate_seconds']<=0:
                    raise ValueError('Invalid timing')
                if r['kind'] in ('warm','timed') and any(k in r for k in ('compute','rounds','stages')):
                    raise ValueError('Normal timing contains diagnostics')
            detailed=next(r for r in selected if r['kind']=='stage_diagnostic')
            measured=next(r for r in selected if r['kind']=='compute_diagnostic')
            comp=measured['compute']
            spans=comp['spans'];count=len(detailed['rounds'])
            if sum(s['stage']=='D.backbone' for s in spans)!=count:
                raise ValueError('Backbone work mismatch')
            if sum(s['stage']=='V.target_forward' for s in spans)!=count or sum(s['stage']=='startup.target_prefill' for s in spans)!=1:
                raise ValueError('Target work mismatch')
            if mode=='xpress_r4' and sum(s['stage']=='F.refinement_pass' for s in spans)!=4*count:
                raise ValueError('Refinement work mismatch')
            if mode=='dspark_b7' and sum(s['stage']=='V_allocation.confidence' for s in spans)!=count:
                raise ValueError('Confidence work mismatch')
            if any(not s['completed'] or s['exclusive_supported_flops']<0 for s in spans):
                raise ValueError('Incomplete compute spans')
            total=sum(s['exclusive_supported_flops'] for s in spans)+comp['unattributed_supported_flops']
            if total!=comp['total_supported_flops'] or total<=0:
                raise ValueError('Compute partition inconsistent')
        engineering=[json.loads(line) for line in (folder/'engineering.jsonl').read_bytes().splitlines()]
        if len(engineering)!=4 or any(r['status']!='ok' for r in engineering):
            raise ValueError('Engineering regression incomplete')
        for identifier in {r['id'] for r in engineering}:
            pair=[r for r in engineering if r['id']==identifier]
            if len(pair)!=2 or signature(pair[0])!=signature(pair[1]):
                raise ValueError('Engineering diagnostic altered generation')
        report['methods'][mode]=dict(calls=len(rows),engineering=len(engineering),journal_sha256=hashlib.sha256(journal.read_bytes()).hexdigest())
    if len(gpus)!=1 or not gpus.issubset(set(contract['allowed_gpu_names'])):
        raise ValueError('Mixed or undeclared GPU configurations')
    report.update(passed=True,gpu=next(iter(gpus)),main_calls=480,engineering_calls=20,future_requests_used=0)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--terminal',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=audit(args.raw,json.loads(args.terminal.read_bytes()))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
