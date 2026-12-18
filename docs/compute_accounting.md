# GPU-hour accounting

The final paper reports approximately 67–68 GPU-hours. This is an **estimate**, not a complete Slurm accounting export. The [redacted early registry](../results/summaries/compute-registry.csv) preserves job IDs, elapsed times, GPU counts and available states; repeated job references must be deduplicated. CPU-only work and time in the queue are excluded.

| Component | GPU-hours |
| --- | ---: |
| Earlier R00–R44 recorded allocations (47 distinct positive-duration GPU jobs) | 24.119167 |
| Expanded B1 timed measurements | 1.309062 |
| Finite B8 timing (12 trials, 1081.637639 s) | 0.300455 |
| System A (2 × 4 × 3 × 3 × 28 s) | 0.560000 |
| System B (4 × 3 × 3 × 38 s) | 0.380000 |
| Later documented allocation time outside these windows | 2.035000 |
| Recorded/timed subtotal | 28.703684 |
| Estimated unlogged early tests, exploration and debugging (1 × early allocations) | 24.119167 |
| Additional B1 test/development allowance (3–4 × B1) | 3.927186–5.236248 |
| Additional system allowance (10 × batched/system timing, less 2.035 h already counted) | 10.369550 |
| **Estimated total** | **67.119587–68.428649** |

The separately documented later allocation residual uses jobs 14266860, 14350440, 14350501, 14351156, 14372456 and 14413927: (2434 + 237 + 759 + 1800 + 1288 − 252 + 2428 − 1368) / 3600. Already counted timed windows are subtracted. The multipliers are author-directed estimates of work outside recorded allocations and timing windows; actual consumption may differ. Failed allocated jobs count when recorded, but cancelled jobs without GPU execution do not. Replace estimated allowances with a full deduplicated allocation export if available.
