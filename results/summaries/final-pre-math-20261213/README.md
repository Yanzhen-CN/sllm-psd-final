# Final presentation results in research order

All tables below describe measured results. Runtime and counted arithmetic are
separate measurements. A request is an independent prompt only where explicitly
stated; repeat runs and refilled executions do not increase independent N.

## 1. Four-package screening
Source ../baseline-stage-resources-20261115/report.md.
One L40, Qwen3-8B, B1, 4 Math + 4 Code prompts, 3 warmups, 7 normal repeats.
A separate stage pass and compute pass. The original parent failed later;
only these four completed packages have the scoped audit.

| Package | Request s | Useful tok/round | D+F ms/round | Target ms/round | Counted TFLOPs/request |
|---|---:|---:|---:|---:|---:|
|DFlash b16|3.688|5.21|13.21|40.83|24.1835|
|DFlare b16|3.083|6.62|20.56|40.76|20.1788|
|DSpark b7 full|3.452|5.92|17.88|41.54|10.7862|
|xPress b16 K4|2.718|8.15|17.48|42.68|16.7094|

XP is the fastest aggregate candidate and DS is the lower arithmetic candidate.
DFlare wins the small Code subset, so no universal XP ranking. DS outputs differ
on6/8 sources. Different generated paths and supported-count conventions prevent
a same-output causal interpretation. DPara is not a fifth completed baseline.

## 2. Selected-package B1 validation
128 distinct sources per task, 3 repeats, resources on8 sources per task.
Math uses L40S; Code uses A6000. Compare methods within dataset/GPU.
DSconfidence uses fixed .8 truncation in the measured package, not the entire
paper's global serving allocator. Interval columns below are prompt-bootstrap
95% intervals for request mean, not serving-level trace uncertainty.

| Dataset | Method | Request s | 95% interval | tok/s | Counted GFLOPs/token |
|---|---|---:|---|---:|---:|
|Math|xpress|1.079|1.039-1.120|218.47|31.65|
|Math|ds_full|1.723|1.673-1.771|136.83|25.58|
|Math|ds_confidence|1.797|1.738-1.858|131.41|25.25|
|Code|xpress|2.043|1.948-2.144|116.20|42.59|
|Code|ds_full|2.601|2.501-2.700|91.22|26.50|
|Code|ds_confidence|3.029|2.878-3.183|78.43|24.50|

These resource counters omit fused SDPA and unsupported arithmetic. They do not
measure bandwidth or energy. The screening table uses a different counting
procedure, so do not pool their absolute counted FLOPs.

## 3. Selected-package B8 validation
A6000 for both tasks, 128 distinct sources per method, three repeats. Single
class FIFO refill with only8 resident states. Complete finite cohort duration
includes charged initialization and tail batches. Throughput is all useful
output divided by cohort elapsed, not isolated kernel performance or response.

|Dataset|XP tok/s|DSconfidence tok/s|XP cohort s|DS cohort s|
|---|---:|---:|---:|---:|
|Math|380.84|220.51|48.99|84.52|
|Code|302.31|112.47|61.43|165.60|

DS's smaller proposal does not guarantee higher batched throughput. Ragged
confidence verification is grouped by width; this adapter and its KV copies
are implementation constraints. This B8 cohort has caps64/192, unlike the
original screening cap512; do not claim a direct B1-to-B8 scaling factor.

## 4. Switching feasibility with accounted costs
Source ../independent-measure-14350501/README.md. A6000, B4/class, four
sources/task, 8 continuation blocks, 5 repeats. Protected committed tokens and
counted work match across all arms. Both paths warmed; timing excludes loading,
construction and common prefix. Each ordinary request switches after two XP
blocks; four transitions per repeat. This is not an online serving experiment.

|Task|O mechanism|H continuation ms|O GFLOPs/useful token|
|---|---|---:|---:|
|Math|XP|1014.48|23.72|
|Math|DS|997.73|19.38|
|Math|XP2 then DS6|1003.04|21.97|
|Code|XP|1140.75|46.13|
|Code|DS|1118.48|25.90|
|Code|XP2 then DS6|1129.26|34.10|

This establishes a usable action and a small service/cost trade-off. It does
not isolate switching overhead or prove that context-switch state copying is
free. The independent traces remain separately scoped.


## Warm boundary transition overhead
L40S,8 unique sources (4 per task),source-prefix depths2 and8. Sixteen
source/depth cells per direction. Clean timing and diagnostic switch-only
timing are separate. Median explicit switch-function duration:

| From | To | Switch-only ms | Complete first block mean ms |
|---|---|---:|---:|
|XP|XP|0.011|51.246|
|XP|DS|0.178|52.284|
|DS|XP|0.223|51.535|
|DS|DS|0.011|51.777|

Target calls during switch are zero in all64 cells. This supports small
explicit warmed state-conversion overhead, not zero full-transition cost.
Destination first blocks may rebuild draft state. Comparing different
destination algorithms does not isolate total overhead. Evidence
../switch-completion-14265203/native_confidence/boundary/audit.json.

## Scheduler and Math sweep
H always uses XP. Two private class workers/streams share Target weights.
Both controls and switching arms use H stream priority-1/O0. No hardware
partition. Every next ordinary B8 proposal chooses XP or native confidenceDS.
Switch after committed verification, keep authoritative Target state and
reconstruct destination draft inputs. DS verification subgroups retain
released confidence widths. Runtime/source manifests are frozen.

V2 keeps recent32 verify-time/useful-token observations per mode and context/
batch bucket. Begin8 O rounds XP; DS probes last4 rounds, probe starts at
least40 O rounds apart. Four-round minimum residence. RetainDS if protected
estimated relief>1%,ordinary time/token ratio<=4 and relief>
.02 max(0,ordinary ratio-1), with sufficient matching samples. These heuristic
decisions do not measure instantaneous GPU compute or full request latency.

A6000,Qwen3-8B,BF16,128 outstanding including queues,32 resident max,
B8 proposal per class,8s startup20s score. Three repeats with rotated method
order.128 prompt sources cycle, so refills are not additional unique samples.
Resource profiling is separate. Full-window FLOPs were NOT measured.

| H/O | H XP tok/s | H fixedDS | H adaptive | H change | O change | Combined change |
|---|---:|---:|---:|---:|---:|---:|
|64/64|254.30|283.58|272.95|+7.33%|-5.62%|+0.75%|
|32/96|249.20|276.13|260.65|+4.59%|-23.71%|-10.07%|
|16/112|252.38|261.57|269.10|+6.62%|-37.11%|-15.81%|
|8/120|229.92|212.85|219.65|-4.47%|-10.14%|-7.35%|

## What the figures establish
![Class work and speed](completed-work-and-speed.png)
Math64/64: H completed verification rate347.73->384.00 query tokens/s,
O347.73->321.48; H verified post-initialization output236.50->255.20 tokens/s.
H completed verify batches54.33->60 per20s. These show more completed H
work and useful output; query counts are not FLOPs or SM transfer.
Ordinary output falls5.62%,H rises7.33%,combined output rises0.75%.

![All four Math mixes](math-sweep.png)

## Actual adaptive actions
math-switches.csv distinguishes batch controller changes, per-request
transitions excluding initial assignment, and initial DS assignments.
Math64/64 has17DS/161O batches, all probes, zero positive retention decisions.
Its scored action sequence matches periodic probing, so this gain alone
does not establish learned policy superiority.
Math16/112 has106DS/150O batches,91 positive retention decisions; both groups
beat fixedDS on average, but O output is much lower than allXP.
Math8/120 has20DS/145O batches,all probes. Both groups regress.

## Results still pending and limits
This package deliberately presents the complete Math sweep. Code64/64,
32/96,8/120 are measured;Code16/112 timing recovered on December14: H XP226.42, fixedDS223.22, V2222.02 tok/s. Its independent timing audit passed, but the later cost replay failed on disk quota. See ../full-b8-14372456/README.md. The failed parent is preserved. The Code effects
are weaker, so do not imply that all Math gains generalize. The8/120 regression
is unresolved;CPU/GPU diagnostic14396561 is pending. Matching request context
did not remove its high verify latency. Candidate causes include width
fragmentation,KV packing/copies,host launch/synchronization and time drift.
None has been proven as the root cause.

The final scope ends at the controlled sweep and regression diagnosis.
On December13 the user stopped further dynamic/cross-GPU serving studies.
Six pending dynamic jobs/allocation were cancelled before GPU execution.
Code16/112 timing was recovered; its cost replay and GPU diagnostic14396561 remain incomplete. Earlier L4 results
are preserved as exploratory records; see ../sweep-closeout-20261213/README.md. No claim of guaranteed SLOs,optimal thresholds,or achieved
GPU bandwidth/SM utilization. Existing source outputs can differ across methods;
no answer-quality or sampling-equivalence conclusion is added.

## Reproduce or locate evidence
- Pre-screen stages ../baseline-stage-resources-20261115/report.md.
- B1 extended counts ../native-profile-gsm8k-14279960/audit.json and Code counterpart.
- B8 cohort audits14372449 and14372450 are copied into this folder.
- Controlled switching ../independent-measure-14350501/README.md.
- Boundary switch cost ../switch-completion-14265203/native_confidence/boundary/README.md.
- Math repeat table and copied timing audits are in this folder.
- figure-data.csv records all repeated work and throughput points for the lead plot.
- Math switch timing math-switch-timeline.csv.
