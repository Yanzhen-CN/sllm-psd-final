# Sustained contention, 32 active decode slots

| H:O | H | O control | O fixed | O switch | H and O tokens/s by 10 s | H gain vs XP | refill ms | actual switch times |
|---|---|---|---|---|---|---|---|---|
|16:16|XP|XP|DS|XP DS XP|pending|pending|pending|pending|
|8:24|XP|XP|DS|XP DS XP|pending|pending|pending|pending|
|4:28|XP|XP|DS|XP DS XP|pending|pending|pending|pending|
|2:30|XP|XP|DS|XP DS XP|pending|pending|pending|pending|

One A6000. Each group runs a persistent worker on a separate stream.
Only the start and stop clocks are shared. No phase joins or block limits.
Eight seconds warmup then three consecutive ten-second periods. Switch
at the next ordinary committed boundary, never stop H for that switch.
At a local block boundary replace each terminal row with a different
GSM8K prompt using real prefill and paid common XP bootstrap. Other class
continues independently. Slots are fixed, ready rows can dip during refill.
Each class has a disjoint cyclic prompt list from the frozen 128. No 384
reserved prompts. Log live identities, replacement time and bootstrap tokens.
Report total and decode-only rates separately, same-mix XP denominators,
actual switches, DS exposure, and throughput in each ten-second period.
Three rotated clean repeats and separate short trace replays.
No claim of hardware-only serialization. Local prefill, host overhead,
same-stream synchronization and native DS width splits all cost time.
Generation caps 64/192 by source index as in the original sweep. Separate short traces replay the three mechanisms on new sessions. Only clean runs measure the 10 s switching periods.

## 14413927 completed on ins091, A6000, 2428 seconds

All 36 clean runs had admissions in both groups and progress in each window.
Run python report.py with the timing directory. The CSV includes admissions,
refill wall time and actual ordinary transition times. Throughput includes
newly committed bootstrap tokens during the scoring window.

| H:O | H all XP | H fixed DS | H switch | H switch change | O switch change | H first / middle / last vs matching XP windows |
|---|---:|---:|---:|---:|---:|---|
|16:16|282.20|292.91|295.03|+4.55%|-11.75%|+6.52 / +6.13 / +1.07%|
|8:24|246.26|249.98|253.04|+2.76%|-11.80%|-2.91 / +3.99 / +7.82%|
|4:28|198.40|206.23|209.91|+5.80%|-10.33%|+6.04 / +6.83 / +4.54%|
|2:30|144.59|146.87|141.26|-2.31%|-10.81%|-1.82 / -2.04 / -3.03%|

Three repeats, descriptive means only. Gains at 4:28 and 16:16 were already
present before the scheduled switch. At 8:24 the gap persisted after return.
Refill occupies substantial class worker time, e.g. 14.33 seconds per 30 s
for H in 4:28 switch. These are service rates with real prompt turnover,
not isolated compute transfer or evidence of an online selection advantage.

## Extreme mix comparison

Run python extreme.py results/runs from the repository root using the script
path in this directory. See extreme.csv for per-repeat data. The old 20 s
windows use host task dispatch/completion. New 30 s windows use worker
timestamps. Compare policies within each engine. Phase means use blocks
whose verification completed in the window. Refill totals use clipped time.
O_DS_wall is ordinary DS host phase time in seconds, not GPU occupancy.

| Protected metric, XP to switch | Old 8:120 | Sustained 2:30 |
|---|---:|---:|
| Mean blocks completed |49.67 to 46.67|184.67 to 179.00|
| Useful decode tokens per row per block |10.84 to 11.00|10.93 to 11.00|
| Mean draft plus verify ms |170.63 to 178.73|106.35 to 109.12|
| Mean refill ms per completed admission |382.69 to 399.68|342.44 to 350.56|
| Switch minus XP tokens/s by repeat |+9.10, -3.35, -36.55|-2.73, +6.23, -13.50|

Both means depend on repeat 3, where switch ran first, then XP, then DS.
The first two differences sum positive in both experiments. No repeats were
excluded. The old controller only probed DS here. Fixed DS gave -7.42%
in the old mix and +1.58% in the new one. The new switch gap was already
-1.82% before switching and -2.04% during the nominal middle period.
The data show fewer completed blocks, not a common hardware bottleneck or a
reliable penalty caused by the 1:15 ratio.

## 2:30 timeline aligned to actual ordinary mode changes

![Host timelines and protected token gap](timeline-2-30.png)

Run timeline.py with the timing directory. For each repeat, use the switch
run's actual first DS and first returning XP proposal start times as cuts in
both runs. The two runs have distinct clocks aligned to warmup end. Counts
include new prompt bootstrap completions. Deltas below are incremental H
tokens per interval relative to XP. The line plots cumulative differences.

| Repeat | DS interval (s) | Before | During | After | Total |
|---|---|---:|---:|---:|---:|
|1|10.77 to 20.42|-23|+13|-72|-82|
|2|12.52 to 20.81|+91|+39|+57|+187|
|3|11.25 to 20.78|-19|-246|-140|-405|

Refills happen in a loop on each class worker before its next full proposal.
Other slots in the same group cannot decode during that refill loop. The
other group keeps running. In repeat 2 six O refills occupied 10.35 to
12.52 s. Fixed active slots do not guarantee simultaneous decode.

During the actual DS intervals, means over repeats show ordinary positions
per completed verification 480 to 223.55, target calls 1 to 4.86, verify
333.48 to 606.29 ms, refill 5.97 to 3.59 s, and time with both workers in
decode 2.17 to 3.18 s. Overlap counts host spans including waits. No clean
run GPU counter series is available. H token progress matched block by
block over the common prefix from launch. Loss in repeat 3 continued after
return. These observations do not identify a GPU cause or a ratio threshold.
