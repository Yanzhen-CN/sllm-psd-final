"""Replay the fixed-cohort independent native gate's recorded invariants."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def audit(root):
    root=Path(root)
    status=json.loads((root/'status.json').read_bytes())
    batch=status.get('batch_per_channel',4)
    assert batch in (4,8,16)
    raw=(root/'calls.jsonl').read_bytes()
    assert status['passed'] and status['phase']=='completed'
    assert status['cross_channel_phase_barriers'] is False and status['performance_claim'] is False
    assert status['target_compatibility']['target_enqueue_lock'] is False
    assert set(status['target_tensor_regression'])=={'gsm8k','mbpp'}
    for checks in status['target_tensor_regression'].values():
        assert len(checks)==3 and all(c['passed'] for c in checks)
        assert [c['query_widths'] for c in checks]==[[16,16],[16,8],[16,3]]
    assert hashlib.sha256(raw).hexdigest()==status['journal_sha256']
    rows=[json.loads(line) for line in raw.splitlines()]
    assert len(rows)==status['records']==6
    assert Counter((r['dataset'],r['case']) for r in rows)==Counter(
        (d,c) for d in ('gsm8k','mbpp') for c in ('xp_xp','xp_ds','once'))
    commits=0
    for row in rows:
        assert row['output_parity'] and row['outputs']==row['reference_outputs']
        result=row['execution']
        assert not result['cross_channel_phase_barriers'] and not result['overlap_claim']
        assert set(result['channels'])=={'protected','ordinary'}
        thread_ids=[]
        checked=0
        for group,entries in result['channels'].items():
            assert len(entries)==8  # this diagnostic requires four full blocks
            own_threads={entry['thread_native_id'] for entry in entries}
            assert len(own_threads)==1
            thread_ids.extend(own_threads)
            for i,entry in enumerate(entries):
                assert entry['phase']==('propose' if i%2==0 else 'verify')
                mode='xpress_r4'
                if group=='ordinary' and (row['case']=='xp_ds' or row['case']=='once' and i//2>=2):
                    mode='dspark_b7'
                assert entry['mode']==mode
                assert len(entry['requests'])==batch and all(k.startswith(group+'-') for k in entry['requests'])
                assert entry['end']>=entry['start']
                if i:assert entry['start']>=entries[i-1]['end']
                if entry['phase']=='verify':
                    for event in entry['result']['events']:
                        check=event['block']['greedy_target_audit']
                        assert check['passed'] and check['committed_ids']==check['target_ids']
                        checked+=1
        assert len(set(thread_ids))==2
        assert checked==row['reference_checks']==row['concurrent_checks']
        commits+=checked
    return dict(passed=True,records=len(rows),native_commit_checks=commits,
                journal_sha256=hashlib.sha256(raw).hexdigest(),
                scope='Recorded correctness and task order only; not kernel overlap or speed')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.root)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
