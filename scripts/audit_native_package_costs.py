"""Independently validate matched native-package costs and produce a comparison."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

POLICIES = ('xpress', 'ds_full', 'ds_confidence')


def audit(root):
    root = Path(root)
    status = json.loads((root/'status.json').read_bytes())
    assert status['passed'] and status['stage'] == 'completed'
    assert status['clean_profile_hooks'] is False and status['shared_resident_packages'] is True
    assert status['policies'] == list(POLICIES) and status['confidence_threshold'] == .8
    assert len(status['function_sha256']) == 6 and all(len(v) == 64 for v in status['function_sha256'].values())
    sources = status['source_ids']
    assert len(sources) == len(set(sources)) == 8 and status['repeats'] >= 3
    assert status['block_sizes'] == dict(xpress=16, ds_full=7, ds_confidence=7)
    raw = (root/'calls.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == status['journal_sha256']
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == status['records'] == 8*3*(status['repeats']+3)
    expected, results = set(), {}
    for policy in POLICIES:
        clean, stages, flops, memory = [], [], [], []
        for source in sources:
            calls = [r for r in rows if r['policy'] == policy and r['source_id'] == source]
            timings = [r for r in calls if r['kind'] == 'clean']
            assert sorted(r['repeat'] for r in timings) == list(range(status['repeats']))
            reference = timings[0]
            for row in calls:
                assert row['output_ids'] == reference['output_ids']
                assert row['input_tokens'] == reference['input_tokens']
                assert row['new_tokens'] == reference['new_tokens']
                assert len(row['output_ids']) == row['input_tokens']+row['new_tokens']
                assert 0 < row['new_tokens'] <= status['cap']
                tail = row['output_ids'][row['input_tokens']:]
                if 151645 in tail:
                    assert tail.index(151645) == len(tail)-1
                key = (policy, source, row['kind'], row.get('repeat'))
                assert key not in expected
                expected.add(key)
                if row['kind'] == 'clean':
                    assert math.isfinite(row['seconds']) and row['seconds'] > 0
                    assert 'events' not in row and 'supported_flops' not in row
                    clean.append(row)
                else:
                    assert row['matched'] and 0 < row['baseline_allocated_bytes'] <= row['peak_allocated_bytes'] <= row['peak_reserved_bytes']
                    if row['kind'] == 'stages':
                        events = row['events']
                        assert sum(e['label'] == 'target_prefill' for e in events) == 1
                        verify = [e for e in events if e['label'] == 'target_verify']
                        assert verify
                        width = 16 if policy == 'xpress' else 8
                        assert all(1 <= e['query_tokens'] <= width for e in verify)
                        if policy != 'ds_confidence':
                            assert all(e['query_tokens'] == width for e in verify)
                        assert sum(e['label'] == 'draft_backbone' for e in events) == len(verify)
                        if policy == 'xpress':
                            assert any(e['label'] == 'jacobi_refiner' for e in events)
                        for event in events:
                            assert math.isfinite(event['stream_elapsed_ms']) and event['stream_elapsed_ms'] >= 0
                        stages.append(row)
                    elif row['kind'] == 'flops':
                        assert row['supported_flops'] > 0
                        assert all(isinstance(v, int) and v >= 0 for v in row['supported_flops_by_stage'].values())
                        assert row['supported_flops'] == sum(row['supported_flops_by_stage'].values()) == sum(row['supported_flops_by_operator'].values())
                        flops.append(row)
                    elif row['kind'] == 'memory':
                        assert row['events'] == []
                        memory.append(row)
                    else:
                        raise AssertionError('Unknown diagnostic kind')
            assert len(calls) == status['repeats']+3
        assert len(clean) == 8*status['repeats'] and len(stages) == len(flops) == len(memory) == 8
        stage_labels = {k for r in flops for k in r['supported_flops_by_stage']}
        event_labels = {e['label'] for r in stages for e in r['events']}
        results[policy] = dict(mean_request_seconds=statistics.mean(r['seconds'] for r in clean),
            mean_new_tokens=statistics.mean(r['new_tokens'] for r in clean),
            pooled_new_tokens_per_second=sum(r['new_tokens'] for r in clean)/sum(r['seconds'] for r in clean),
            mean_verify_rounds=statistics.mean(sum(e['label'] == 'target_verify' for e in r['events']) for r in stages),
            mean_query_positions=statistics.mean(sum(e['query_tokens'] for e in r['events'] if e['label'] == 'target_verify') for r in stages),
            shortened_calls=sum(e['query_tokens'] < 8 for r in stages for e in r['events'] if e['label'] == 'target_verify') if policy != 'xpress' else 0,
            mean_supported_flops=statistics.mean(r['supported_flops'] for r in flops),
            supported_flops_per_useful_token=sum(r['supported_flops'] for r in flops)/sum(r['new_tokens'] for r in flops),
            mean_supported_flops_by_stage={k: statistics.mean(r['supported_flops_by_stage'].get(k, 0) for r in flops) for k in sorted(stage_labels)},
            mean_stage_stream_ms={k: statistics.mean(sum(e['stream_elapsed_ms'] for e in r['events'] if e['label'] == k) for r in stages) for k in sorted(event_labels)},
            memory_peak_allocated_gib=max(r['peak_allocated_bytes'] for r in memory)/1024**3,
            memory_max_increment_gib=max(r['peak_allocated_bytes']-r['baseline_allocated_bytes'] for r in memory)/1024**3,
            repeat_mean_seconds=[statistics.mean(r['seconds'] for r in clean if r['repeat'] == i) for i in range(status['repeats'])])
    assert len(expected) == len(rows)
    return dict(passed=True, records=len(rows), journal_sha256=status['journal_sha256'],
                device=status['device'], source_ids=sources, repeats=status['repeats'], cap=status['cap'],
                function_sha256=status['function_sha256'], results=results,
                limitations=['8 development sources, no held-out generalization',
                             'Supported operator FLOPs, not complete hardware FLOPs or energy',
                             'Native B1 costs, not batched serving interference or switching cost',
                             'Both packages resident; memory not package-exclusive',
                             'Stage stream spans omit other work and include launch gaps',
                             'DS fixed confidence0.8 is not complete paper global allocator'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# Matched native package costs', '',
             '| Package | Request(s) | Tokens/s | Rounds | Supported GFLOPs/request | Supported GFLOPs/output token | Peak allocated GiB (both resident) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in result['results'].items():
        lines.append(f"| {name} | {row['mean_request_seconds']:.3f} | {row['pooled_new_tokens_per_second']:.2f} | {row['mean_verify_rounds']:.2f} | {row['mean_supported_flops']/1e9:.2f} | {row['supported_flops_per_useful_token']/1e9:.2f} | {row['memory_peak_allocated_gib']:.3f} |")
    lines += ['', *['* '+s for s in result['limitations']]]
    (args.output/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(passed=True, records=result['records'], device=result['device'])))
