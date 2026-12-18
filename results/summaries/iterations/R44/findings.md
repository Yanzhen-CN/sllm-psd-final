# R44 — Prediction-slot aligned checkpoint integration

GPU13924389 COMPLETED/0:0/1384s; independent audit13924390
COMPLETED/0:0/1s.8seen requests,192calls, no new training.
Complete raw independently audited on server and re-audited locally.

| Variant | Mean request latency (s) | Mean useful tokens / round | Mean verification rounds |
|---|---:|---:|---:|
| DSpark, prior R42 | 3.359 | 5.918 | 66.375 |
| Misaligned R43 overlap, retained history | 11.468 | 1.674 | 230.250 |
| Aligned public checkpoint, serial | 5.936 | 3.411 | 115.125 |
| Aligned public checkpoint, overlap | 5.694 | 3.411 | 115.125 |

The correction approximately halves latency relative to the misaligned integration,
but changes proposal width from7to6. It is not a same-width causal isolation.
Paired overlap latency change versus its identical-work serial variant:-4.062%.
Paired change versus prior DSpark:+70.997%, with important workload caveats below.

Diagnostic round means: precompute9.299ms, target40.680ms, head0.913ms,
overlap2.094ms. Only about22.5% of the precompute event interval overlaps target.
Mean supported logical arithmetic33.189TFLOP/request; peak allocated mean19.915GiB.
Normal timing has no compute/stage profiler. Arithmetic is measured separately on
serial and mapped only to identical-work overlap.

## Interpretation limits and open correctness checks

All8 aligned serial/overlap trajectories and outputs match, including diagnostics.
However none of the8 complete outputs matches prior R42 DSpark. Generated-token
means also differ389.375 versus386.375. Input token prefixes were checked equal.
Per-request first-divergence positions are preserved in analysis/per-request.json.
Different target query widths can change BF16 numerical results, but this cause
has NOT been demonstrated here. Neither an integration error nor numerics has
been excluded. Do not infer that these are exactly the same generated workloads
or that the independent recording audit establishes canonical greedy equivalence.

This is public third-party checkpoint with local eager execution and a disclosed
six-candidate continuation adapter. It does not reproduce author joint CUDA graphs
or establish the paper's performance claim. Proposal progress improves after the
slot fix, but remains well below DSpark and the current overlap hides little of
precompute. No claim of paper-like speedup is supported. Validate the output and
remaining execution differences before drawing a conclusion about DPara itself.
