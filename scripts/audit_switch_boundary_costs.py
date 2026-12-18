"""Audit warmed boundary costs, explicit early-EOS skips and native output repeats."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


def audit(root):
    root = Path(root)
    status = json.loads((root/'status.json').read_bytes())
    raw = (root/'calls.jsonl').read_bytes()
    assert status['passed'] and status['phase'] == 'completed'
    assert hashlib.sha256(raw).hexdigest() == status['journal_sha256']
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == status['records'] == 8*2*2*5*2
    assert len(set(status['sources'])) == 8 and status['repeats'] == 3
    groups, prefixes, skipped = defaultdict(list), {}, defaultdict(list)
    keys = set()
    for r in rows:
        kind = r.get('requested_kind', r['kind'])
        key = (r['source_id'], r['src'], r['depth'], r['dst'])
        unique = (*key, kind, r['repeat'])
        assert unique not in keys
        keys.add(unique)
        assert r['source_id'] in status['sources'] and r['depth'] in (2, 8)
        assert r['src'] in ('xpress_r4', 'dspark_b7') and r['dst'] in ('xpress_r4', 'dspark_b7')
        if r['kind'] == 'terminal_skip':
            skipped[key].append(r)
            continue
        assert r['matched'] and r['output_ids'][:len(r['prefix_ids'])] == r['prefix_ids']
        pkey = key[:3]
        if pkey in prefixes:
            assert r['prefix_ids'] == prefixes[pkey]
        prefixes[pkey] = r['prefix_ids']
        assert 1 <= len(r['blocks']) <= 3
        assert sum(b['progress'] for b in r['blocks']) == r['useful_tokens'] == len(r['output_ids'])-len(r['prefix_ids'])
        assert math.isclose(sum(b['seconds'] for b in r['blocks']), r['total_block_seconds'])
        assert all(math.isfinite(b['seconds']) and b['seconds'] > 0 and b['progress'] > 0 for b in r['blocks'])
        if r['kind'] == 'split':
            assert r['target_cache_reused'] and r['target_calls_in_switch'] == 0
            assert math.isfinite(r['switch_only_seconds']) and r['switch_only_seconds'] > 0
        groups[key].append(r)
    assert len(keys) == 320
    for key in skipped:
        assert key not in groups and len(skipped[key]) == 5, 'Unstable terminal skip'
    findings = []
    for key, calls in groups.items():
        assert len(calls) == 5 and all(r['output_ids'] == calls[0]['output_ids'] for r in calls)
        clean = [r for r in calls if r['kind'] == 'clean']
        assert sorted(r['repeat'] for r in clean) == [0, 1, 2]
        split = next(r for r in calls if r['kind'] == 'split')
        findings.append(dict(source_id=key[0], src=key[1], depth=key[2], dst=key[3],
            mean_first_block_seconds=statistics.mean(r['blocks'][0]['seconds'] for r in clean),
            mean_three_block_seconds=statistics.mean(r['total_block_seconds'] for r in clean),
            mean_useful_tokens=statistics.mean(r['useful_tokens'] for r in clean),
            split_switch_only_seconds=split['switch_only_seconds'], target_calls_in_switch=0))
    assert findings
    return dict(passed=True, records=len(rows), journal_sha256=status['journal_sha256'], device=status['device'],
                threshold=status['threshold'], findings=findings, skipped_cells=len(skipped),
                scope='Same source-mode prefix per pair. First-block wall includes switch in clean runs; split-only times are separate diagnostics. Destination algorithms differ, so switched-minus-stay is not a pure switch-cost estimate. No serving relief claim.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    proof = audit(a.root)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'audit.json').write_text(json.dumps(proof, indent=2)+'\n')
    lines = ['# Warm boundary switch costs', '', proof['scope'], '',
             '| Source mode | Destination | First block mean(ms) | Three blocks mean(ms) | Separate switch-only median(ms) | Valid cells |',
             '|---|---|---:|---:|---:|---:|']
    for src in ('xpress_r4', 'dspark_b7'):
        for dst in ('xpress_r4', 'dspark_b7'):
            rs = [r for r in proof['findings'] if r['src'] == src and r['dst'] == dst]
            if rs:
                lines.append(f"| {src} | {dst} | {statistics.mean(r['mean_first_block_seconds'] for r in rs)*1000:.3f} | {statistics.mean(r['mean_three_block_seconds'] for r in rs)*1000:.3f} | {statistics.median(r['split_switch_only_seconds'] for r in rs)*1000:.3f} | {len(rs)} |")
    lines += ['', 'Terminal cells skipped: '+str(proof['skipped_cells'])+'. No claim that switching is free; first destination blocks may reconstruct drafter state.']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(passed=True, records=proof['records'], skipped_cells=proof['skipped_cells'])))
