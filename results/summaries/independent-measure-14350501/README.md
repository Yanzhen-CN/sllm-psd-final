# Audited independent continuation and class-separated cost

Job14350501 COMPLETED0:0 in12m39s on RTX A6000/ins089. Local gate, timing and cost
audits exactly match server proofs. All8 cost replays match ALL5 clean block
trajectories and shapes. No curve cells were omitted. Matrix arithmetic from
44868 recorded operator events was independently checked against input shapes.

Scope:4 unique development prompts per dataset, B4 per execution channel,
8 warmed continuation blocks,5 timing repetitions. This is NOT complete request
latency, continuous refill, a learned scheduler, a saturation proof or N128.
All paired arms use protected priority-1/ordinary0; only ordinary mechanism varies.
Session construction, loading and initial native prefix are excluded equally.

| Dataset | Ordinary policy | Protected continuation ms | Change vs ordinary XP | Ordinary tokens/s | Ordinary counted GFLOPs/useful token |
|---|---|---:|---:|---:|---:|
|Math|XP|1014.48|reference|400.22|23.72|
|Math|DS from first measured block|997.73|-1.65%|206.21|19.38|
|Math|XP2blocks then DS6blocks|1003.04|-1.13%|241.76|21.97|
|Code|XP|1140.75|reference|182.31|46.13|
|Code|DS from first measured block|1118.48|-1.95%|61.96|25.90|
|Code|XP2blocks then DS6blocks|1129.26|-1.01%|78.98|34.10|

Protected useful progress is identical across arms:406 tokens/Math and208/Code
per8blocks across4requests. Protected total counted work also matches exactly
across arms,9.629TF/Math and9.595TF/Code. Its shorter completion is not caused by
generating fewer protected tokens. Every paired repeat has the same direction;
five repeats of four sources are NOT broad statistical generalization.

Ordinary one-time switching performs4 real request transitions per repeat;
each request executes2XP then6DSblocks. FixedDS also pays its initial transition
from the common prepared XP prefix. Neither arm repeatedly switches each block.

| Dataset | Ordinary policy | Ordinary counted TFLOPs | Ordinary useful tokens | Counted cost/token change |
|---|---|---:|---:|---:|
|Math|XP|9.629|406|reference|
|Math|DS|4.709|243|-18.29%|
|Math|XP->DS|6.021|274|-7.35%|
|Code|XP|9.595|208|reference|
|Code|DS|3.599|139|-43.86%|
|Code|XP->DS|5.183|152|-26.08%|

The large reduction in total ordinary work partly reflects fewer ordinary output
tokens within the fixed8block experiment. Use cost/token and report its slower
throughput alongside total costs; do not compare totals as equal completed work.
The observed protected improvement is small, about1-2%, and does NOT recover
isolated protected speed(739.77ms Math/874.93ms Code). This supports a small
service/cost tradeoff in this prototype, not general optimality or large speedup.

FLOPs are supported-operator counts; fusedSDPA and other unsupported arithmetic
are omitted. No FLOP profiler is present in clean timing. Serial replay time is
not asynchronous performance. Maximum block arithmetic is NOT instantaneous GPU
peak. Cumulative plots charge counted work at clean phase completion and are NOT
SM utilization, physical TFLOP/s or DRAM traffic. The GPU cause still needs trace
inspection; fewer arithmetic operations alone do not isolate SM versus host or
bandwidth contention.

Files:
- comparison.json:all class means,repeat values,costs and actual transitions.
- cost/class-cost.csv and total-cost.csv:class and all-class accounting.
- figures/class-cost-progress.csv:1120 matched clean phase-completion points.
- figures/gsm8k-class-cost-progress.png/.svg and mbpp counterpart:English plots.
- gate/audit.json,timing/audit.json,cost/audit.json:independent local proofs.

Raw journals/statuses are local under results/runs/independent-measure-14350501.
Eight full CUDA trace JSONs remain preserved on server in its independent/timing
directory; the local evidence archive intentionally excludes those large traces.
Do not claim full trace transfer or physical overlap analysis is already done.
