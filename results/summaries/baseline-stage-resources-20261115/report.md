# Audited baseline speed and stage resources

Four GSM and four MBPP seen requests; one NVIDIA L40, Qwen3-8B, BF16/SDPA, greedy,512 output cap. Each request/package has3 warmups,7 normal repetitions,1 separate stage pass and1 separate compute pass. The four completed packages passed scoped audit384 main+16 engineering calls. The parent job failed later in auxiliary DFlash7 diagnostics; it is not marked successful.

## Normal speed and memory

| Package | Mean request s | Useful tokens/s | Paired latency vs DFlash | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| DFlash b16 | 3.688 | 109.38 | +0.00% | 17.38 |
| DFlare b16 | 3.083 | 130.85 | -16.73% | 18.06 |
| DSpark b7 full | 3.452 | 111.91 | -6.65% | 19.89 |
| xPress b16 K4 | 2.718 | 148.40 | -27.12% | 17.53 |

Speed uses only normal samples. TPS is total useful output tokens divided by summed per-request median latency. Paired latency is an equal-request mean of ratios, so it need not equal a ratio of aggregate means. Peak is PyTorch allocated memory, not device-wide VRAM or serving capacity.

## Separate stage timing

| Package | D backbone and LM ms/round | F ms/round | D+F entire path ms/round | Target forward ms/round | Useful tokens/round | Feature extraction us/round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash b16 | 12.52 | 0.00 | 13.21 | 40.83 | 5.21 | Not separately traced |
| DFlare b16 | 19.86 | 0.00 | 20.56 | 40.76 | 6.62 | Not separately traced |
| DSpark b7 full | 14.73 | 1.04 | 17.88 | 41.54 | 5.92 | 27.63 |
| xPress b16 K4 | 12.76 | 3.66 | 17.48 | 42.68 | 8.15 | 32.00 |

D and F components use CUDA stream intervals for DFlash/DFlare/xPress and synchronized wall intervals for DSpark. These are perturbed diagnostics, not hardware busy time or normal latency. D+F and target-forward columns use the saved synchronized round boundaries; DSpark has a different recorder and this must remain explicit. Preparation, synchronization and bookkeeping prevent the component columns from forming an exact sum. xPress F includes all4 Jacobi passes and hidden preparation; DSpark F is sequential Markov sampling. A missing fixer is structural absence, not evidence that uncounted work is free.

Feature extraction is only selecting/concatenating already-produced hidden states. Computing those hidden states is inside target forward. Neither this table nor extraction time establishes when features become available during target layers or how much branch overlap is possible.

## Draft path coverage and actual block widths

| Timing entry | Included work |
| --- | --- |
| Entire draft path | Draft embedding entry through the next target-forward entry; preparation, proposal selection, cache handling, dispatch and synchronization inside this boundary. |
| D component | Backbone and draft vocabulary projection; nested attention/MLP are not added again. |
| F component | Matched xPress hidden preparation and4 Jacobi passes, or DSpark dependency sampling. |
| Not individually partitioned | Input/position preparation, selection outside the recorded fixer, cache crop and other host/device bookkeeping. Exact exclusive costs remain unmeasured; buffer preparation before embedding is outside the D+F boundary. |

Entire-path minus component times is not a precise exclusive overhead because clocks and synchronization boundaries differ.

| Package | Actual target query width | Proposed draft tokens |
| --- | ---: | ---: |
| DFlash b16 | 16 | 15 |
| DFlare b16 | 16 | 15 |
| xPress b16 K4 | 16 | 15 |
| DSpark b7 | 8 | 7 |

Checked directly in all8 stage journals. Queries include the carried anchor. Useful committed progress is separate and clipped at EOS/cap. xPress and DFlash use the same block width; higher progress belongs to the complete matched package and does not isolate the refiner's causal contribution. DSpark uses a different block width.

## Supported logical arithmetic

| Package | D TFLOPs/request | F TFLOPs/request | V TFLOPs/request | Prefill TFLOPs/request | Total TFLOPs/request |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash b16 | 4.0196 | 0.0000 | 19.1406 | 1.0233 | 24.1835 |
| DFlare b16 | 3.9344 | 0.0000 | 15.2210 | 1.0233 | 20.1788 |
| DSpark b7 full | 1.5998 | 0.0361 | 8.1257 | 1.0246 | 10.7862 |
| xPress b16 K4 | 2.7093 | 0.2657 | 12.7111 | 1.0233 | 16.7094 |

Compute comes from the separate dispatcher FLOP pass, not from timed samples. D includes backbone and its vocabulary projection; F includes the matched refiner/Markov arithmetic; V includes target decode, LM head and confidence arithmetic; prefill is separate. Nested spans are exclusive before aggregation. Unsupported elementwise, normalization, embedding lookup, selection and cache-copy work is not counted; GQA attention uses logical rectangular QK+AV arithmetic without causal-sparsity or hardware-instruction accounting. Zero supported FLOPs does not mean zero cost.

## Source-specific normal latency

| Package | GSM paired latency change | MBPP paired latency change |
| --- | ---: | ---: |
| DFlash b16 | +0.00% | +0.00% |
| DFlare b16 | -14.09% | -19.36% |
| DSpark b7 full | -9.51% | -3.78% |
| xPress b16 K4 | -35.99% | -18.26% |

xPress is the fastest aggregate configuration here and on GSM; DFlare is slightly faster on this small MBPP subset. This is descriptive evidence, not an independent ranking across workloads. DFlash/DFlare/xPress outputs agree on all8 requests; DSpark agrees with DFlash on2/8, so DSpark cost differences are not a same-output causal comparison. No task-quality evaluation or lossless-sampling claim is added.

DPara has no new R41 measurement: its dependent run was cancelled before allocation. R29 short-adapted eager serial/dual results remain separately scoped; do not invent a fifth resource row or mix hardware absolute times.

![Stage arithmetic](stage-compute.png)

Raw request tables, separate diagnostic perturbation ratios and source hashes are in the adjacent CSV/JSON files.

See [timing boundaries and token accounting](timing-and-token-accounting.md) for the location of each preparation/commit operation and the carried-anchor versus new-candidate convention.
