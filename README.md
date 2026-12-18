# Adaptive Scheduling for Block-Parallel Speculative Decoding on a Shared GPU

**Columbia University · COMS E6998 008 · Scaling LLMs: Systems, Optimization, and Emerging Paradigms · Fall 2026**

This repository contains the implementation, experiment scripts, frozen input identities and archived measurements for a training-free, mechanism-aware speculative decoding scheduler. The private development repository and cluster configuration are not included.

## Team and deliverables

- **Team T02:** Peter Chen (GitHub: @Yanzhen-CN).
- **Contribution:** Peter Chen conducted the independent course project, including the literature review, integration and profiling of speculative decoding methods, design and implementation of the shared-GPU scheduler, experimental evaluation, analysis, presentation, and final report preparation.
- [Final paper (PDF)](deliverables/T02_SLLM_Final_Paper.pdf) · [Final presentation (PDF)](deliverables/T02_SLLM_Final_Presentation.pdf)
- [Presentation source data](presentation/data/)
- [Reproduction guide](docs/final_reproduction.md) · [GPU-hour accounting](docs/compute_accounting.md) · [Release scope and limitations](docs/final_submission_checklist.md)

## Quick start

```bash
git clone https://github.com/Yanzhen-CN/sllm-psd-final.git
cd sllm-psd-final
python3.11 scripts/check_final_results.py
python3.11 scripts/check_public_release.py
```

These CPU-only checks validate the archived results and frozen experiment identities. For GPU experiments, follow the [reproduction guide](docs/final_reproduction.md): install the hash-pinned runtime, run `scripts/bootstrap_upstreams.py --clone-missing`, prepare the datasets and checkpoints using the supplied scripts, and launch the experiment on the specified GPU. The main experiment runners use explicit paths and fixed parameters. A full clean-environment GPU rerun has not been verified.

## 1. Theme and research questions

Speculative decoding amortizes target-model work by proposing several tokens per round. Parallel drafters, refiners and confidence-dependent verification produce different advancement, cost and batching behavior. We ask (Q1) how representative frozen packages trade useful progress for latency and counted compute, and (Q2) whether choosing compatible mechanisms at runtime improves service relative to strong fixed policies after overhead.

**Changes since the proposal.** The initial proposal considered joint control of drafting capacity, refinement, verification and overlap. Profiling and checkpoint compatibility narrowed the implemented serving study to switching intact xPress (XP) and DSpark (DS) packages at committed verification boundaries. DFlash and DFlare remain profiling controls. DPara remains a separately scoped adaptation/overlap exploration, not a validated fifth baseline. The final objective is assessed as a measured speed/service trade-off, not assumed fulfilled by a reduction in counted FLOPs.

## 2. Map of the field

| Category | Problem | Core paper |
|---|---|---|
| Parallel proposal | Draft several tokens in one pass | [DFlash](https://arxiv.org/abs/2602.06036) |
| Drafter capacity | Stronger proposals through deeper drafting and target-feature fusion | [DFlare](https://arxiv.org/abs/2606.02091) |
| Dependency / verification | Sequential Markov correction and confidence-dependent verification | [DSpark](https://arxiv.org/abs/2607.05147) |
| Parallel refinement | Restore intra-block dependency through causal refinement | [xPress](https://arxiv.org/abs/2608.02438) |
| Execution overlap | Precompute branches during target verification | [DPara](https://arxiv.org/abs/2609.27396) |

[Detailed literature comparison](docs/paper_notes.md) and [locked upstream commits](repos.lock.yaml). Published results use different hardware, training, widths, sampling and backends; they are not pooled into our measured speedups.

## 3. Methods and setup

| Method | Role | Implementation |
|---|---|---|
| DFlash b16 | Four-package reference | z-lab/dflash |
| DFlare b16 | Capacity control | Tencent/AngelSlim |
| DSpark b7 full / confidence 0.8 | Dependency/verification and lower-counted-cost candidate | deepseek-ai/DeepSpec |
| xPress b16 K4 | Refinement and fast-package candidate | Supercomputing-System-AI-Lab/xPress |
| All XP | Main serving control with identical priorities | Native XP package |
| H XP / O fixed DS | Fixed-cost serving comparator | Native confidence DS package |
| H XP / O online XP or DS | Our mechanism allocation controller | [Source](src/sllm_psd/full_batch_serving.py) |

- Target: Qwen3-8B, BF16; frozen package and source identities in [native](checkpoints.native.lock.json), [DeepSpec](checkpoints.deepspec.lock.json) and [upstream](repos.lock.yaml) locks. Data revisions in [datasets.lock.json](datasets.lock.json); frozen cohort definitions in [experiments](experiments/).
- Benchmarks: GSM8K and MBPP. Four-package screening: one L40, 4 prompts per task, B1, greedy, 512 output cap, 3 warmups / 7 normal repetitions. Expanded native B1: one L40S for GSM8K and one RTX A6000 for MBPP, 128 prompts per task, 3 timing repeats, 256-token cap; 8 prompts per task for separate resource measurements.
- Main online serving: one RTX A6000, 128 prompt sources per dataset, 128 outstanding requests, at most 32 resident (24 per class), B8 proposal per class, 64/192 generation caps, 8 s warmup and 20 s scoring, three rotated repeats, same stream priorities. H = protected, O = ordinary; H always XP. The seed is 0 in the B8 runner; the source cohorts and replacement order are deterministic. Actual verification batches can fragment by DS query width.
- Metrics: useful tokens/s, request latency, useful tokens/round, peak allocated memory and counted arithmetic; separate diagnostic passes. Serving throughput is group output rate, not a per-request latency guarantee.
- Runtime: PyTorch 2.9.1+cu128, Transformers 5.10.2; the archived Python 3.11 GPU wheel manifest is in [requirements-gpu.txt](requirements-gpu.txt). Estimated overall compute is 67–68 GPU-hours (28.70 recorded/timed plus allowances for unlogged exploration and testing); see [compute accounting](docs/compute_accounting.md).

## 4. Results

### Q1 — controlled four-package screening

| Package | Mean request s | Useful tokens/s | Useful tokens/round | Counted TFLOPs/request |
|---|---:|---:|---:|---:|
| DFlash | 3.688 | 109.38 | 5.21 | 24.18 |
| DFlare | 3.083 | 130.85 | 6.62 | 20.18 |
| DSpark full | 3.452 | 111.91 | 5.92 | 10.79 |
| xPress | 2.718 | 148.40 | 8.15 | 16.71 |

Source: [scoped four-package audit](results/summaries/baseline-stage-resources-20261115/report.md). The parent job failed later in an auxiliary diagnostic; only the four completed packages passed the scoped audit. DFlash/DFlare/XP agree on all eight outputs; DS agrees with DFlash on two. This is a package comparison, not a same-output causal ablation or a benchmark accuracy result.

### Expanded native B1 measurements

| Dataset / GPU | Method | Request s (95% interval) | Useful tok/s | Counted GFLOPs/token |
|---|---|---:|---:|---:|
| GSM8K / L40S | XP | 1.079 (1.039–1.120) | 218.47 | 31.65 |
| GSM8K / L40S | DS full | 1.723 (1.673–1.771) | 136.83 | 25.58 |
| GSM8K / L40S | DS confidence | 1.797 (1.738–1.858) | 131.41 | 25.25 |
| MBPP / A6000 | XP | 2.043 (1.948–2.144) | 116.20 | 42.59 |
| MBPP / A6000 | DS full | 2.601 (2.501–2.700) | 91.22 | 26.50 |
| MBPP / A6000 | DS confidence | 3.029 (2.878–3.183) | 78.43 | 24.50 |

Sources: [Math audit](results/summaries/native-profile-gsm8k-14279960/audit.json), [Code audit](results/summaries/native-profile-mbpp-14279961/audit.json). Intervals are prompt-bootstrap intervals, not serving-level uncertainty. Counted FLOPs omit unsupported operations (including fused SDPA) and are not bandwidth or GPU occupancy. Compare within each GPU/dataset only.

![Mechanism selection](presentation/figures/01-selection.png)

### Q2 — online shared-GPU serving

Online policy relative to matched all-XP control (ratios of three-repeat means):

| Dataset | H:O outstanding | H change | O change | Combined change |
|---|---|---:|---:|---:|
| GSM8K | 64:64 | +7.33% | -5.62% | +0.75% |
| GSM8K | 32:96 | +4.59% | -23.71% | -10.07% |
| GSM8K | 16:112 | +6.62% | -37.11% | -15.81% |
| GSM8K | 8:120 | -4.47% | -10.14% | -7.35% |
| MBPP | 64:64 | -0.12% | -12.93% | -6.48% |
| MBPP | 32:96 | +2.39% | -16.93% | -7.49% |
| MBPP | 16:112 | -1.94% | -2.82% | -2.37% |
| MBPP | 8:120 | -6.61% | -10.49% | -8.67% |

Source: [all policies and absolute rates](presentation/data/online.csv), jobs 14372451–14372458. Code 16:112 timing audit passed before cost replay failed. Three repeats support descriptive comparisons only; the modest combined gain is not an established statistically significant acceleration.

![Online serving results](presentation/figures/03-online.png)

The strongest Math 64:64 result used scheduled probes only (17 DS batches, zero positive retention decisions). The Math 16:112 cell had 91 positive retention decisions but a large ordinary throughput loss. Feedback advantage over periodic probing is unproven. The separate fixed-slot scheduled switch study (job 14413927) is a controlled diagnostic, not an online-policy result.

## 5. Discussion

The faster XP package and the lower-counted-arithmetic DS package motivate service differentiation. Fewer DS query positions do not necessarily mean shorter verification: the current adapter splits ragged widths into sequential target calls. Refill, host overhead, synchronization and actual tensor shapes also matter. Stream priorities are hints, not physical resource partitions. The proposal's goal of robust end-to-end acceleration over the strongest fixed policy is not established. DPara and earlier negative experiments remain separately scoped in the original research archive.

See [final figure explanations](results/summaries/final-figures-20261214/README.md), [serving diagnostic](results/summaries/ratio32-sustained/README.md) and [paper comparison notes](docs/paper_notes.md). For figure order and additional panels, see [presentation/README.md](presentation/README.md).

## 6. Repository layout

| Path | Purpose |
|---|---|
| src/sllm_psd/ | Core package and scheduling implementation |
| scripts/ | Acquisition, launches, correctness gates and audits |
| experiments/ | Configurations, frozen cohorts, contracts and requirements |
| results/summaries/ | Archived evidence, tables, plots and analysis scripts |
| presentation/ | Compact figure data and figures |
| tests/ | CPU/regression and evidence tests |
| docs/ | Reproduction instructions, literature and compute accounting |
| deliverables/ | Course deliverable index |

The original development history and private raw run archives are not part of this repository.

## 7. How to reproduce

From a checkout of this repository, with Python 3.11:

```bash
python scripts/check_final_results.py
python scripts/check_public_release.py
```

This **CPU-only archived-result check** recalculates all eight online percentage comparisons against the stored all-XP means and reads the B1 audit JSON to reproduce the selection table. It is not a new GPU measurement. Compact presentation data are under presentation/data/. The original notebook, browser report and raw journals are not included.

To rerun actual inference, follow [GPU entry points, required assets and audit steps](docs/final_reproduction.md). Portable input and asset preparation plus B1, B8, and fixed-slot serving launchers are provided. The historical four-package screen remains subject to its original frozen contract. No fresh external GPU rerun has been performed. The public CSV/JSON aggregates were independently recalculated: six B1 rows and 24 serving policy rows, 102 numerical comparisons passed. This check does not validate the original raw journals.

## 8. AI tool use

Codex and ChatGPT were used for code generation and debugging, especially for experiment scripts and monitoring experiment runs. These tools were also used to organize the final code repository.

## 9. License and citation

The paper uses Peter Chen as the author display name. Public URL: https://github.com/Yanzhen-CN/sllm-psd-final. Existing upstream licenses and revisions are recorded in repos.lock.yaml; the project code is released under the [MIT License](LICENSE); third-party rights must be respected; the small development prompt subset is attributed in [data attribution](docs/data_attribution.md). No permission to relicense third-party material is implied.
