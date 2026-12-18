# Final evidence and reproduction guide

## Archived-result check (CPU)

Clone the public repository, then run these checks from the checkout root:

```bash
git clone https://github.com/Yanzhen-CN/sllm-psd-final.git
cd sllm-psd-final
python scripts/check_final_results.py
python scripts/check_public_release.py
```

These checks validate the archived aggregates and input identities without running model inference. Figure source is in `results/summaries/final-figures-20261214/figures.py`; compact CSV fallbacks are documented there. Raw GPU journals are not part of this release.

| Experiment | Archived evidence | Executable |
| --- | --- | --- |
| Four-package L40 screening | [Scoped audit](../results/summaries/baseline-stage-resources-20261115/report.md) | `python -m sllm_psd.paper_baseline_resources_gqa` (historical contract) |
| B1 Math/Code | [Math](../results/summaries/native-profile-gsm8k-14279960/audit.json), [Code](../results/summaries/native-profile-mbpp-14279961/audit.json) | `scripts/run_final_native_b1.sh` |
| Finite B8 | [Timing audits](../results/summaries/final-pre-math-20261213/) | `scripts/run_final_b8.sh ... profile` |
| B8 online sweep | [Means](../presentation/data/online.csv), [Math audits](../results/summaries/final-pre-math-20261213/), [Code 16:112 audit](../results/summaries/full-b8-14372456/) | `scripts/run_final_b8.sh ... sweep` |
| Fixed-slot scheduled switch | [Diagnostic](../results/summaries/ratio32-sustained/) | `scripts/run_final_system_b.sh` |
| Boundary costs | [Audit](../results/summaries/switch-completion-14265203/native_confidence/boundary/) | `scripts/benchmark_switch_boundary_costs.py`, `scripts/audit_switch_boundary_costs.py` |

## GPU prerequisites

Use Python 3.11 on Linux x86_64 with a CUDA-compatible GPU and driver. The archived R32 wheel filename/size/hash manifest and [hash-pinned requirements](../requirements-gpu.txt) preserve the known runtime dependencies, including PyTorch 2.9.1+cu128 and Transformers 5.10.2. The exact driver and later GPU environment have not been independently recreated. The matching wheelhouse must be obtained separately; the lock file records its exact versions and SHA-256 hashes, rather than bundling the wheels. With that wheelhouse:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links /path/to/wheelhouse --require-hashes -r requirements-gpu.txt
export PYTHONPATH="$PWD/src:$PWD/scripts"
python scripts/bootstrap_upstreams.py --clone-missing
python scripts/prepare_final_inputs.py --output /path/to/new-prepared-data
python scripts/prepare_final_assets.py --cache /path/to/checkpoint-cache --receipt /path/to/new-assets.json
```

The acquisition scripts use pinned public data revisions and model file hashes; they require network access and approximately 35 GB of checkpoint storage (allow additional room for caches and results). No private credentials or paths are embedded. Input reconstruction checks every selected prompt against the original frozen hashes and rejects substitutions; it does not forge historical prepared-dataset manifests. The checkpoint receipt is created only after byte verification. These portable preparation scripts have not completed a fresh external download/GPU rerun during the release audit.

## Rerun the main experiments

Each output path must be new. Choose the original GPU: L40S for GSM8K B1, RTX A6000 for MBPP B1 and both B8/serving experiments. Run on a GPU allocation in the local scheduler or shell; no cluster-specific SSH/Slurm settings are supplied.

```bash
DATA=/path/to/new-prepared-data
ASSETS=/path/to/new-assets.json
bash scripts/run_final_native_b1.sh "$DATA" "$ASSETS" /path/to/b1-math gsm8k
bash scripts/run_final_native_b1.sh "$DATA" "$ASSETS" /path/to/b1-code mbpp
bash scripts/run_final_b8.sh "$DATA" "$ASSETS" /path/to/b8-math gsm8k 64 profile
bash scripts/run_final_b8.sh "$DATA" "$ASSETS" /path/to/b8-code mbpp 64 profile
for task in gsm8k mbpp; do
  for high in 64 32 16 8; do
    bash scripts/run_final_b8.sh "$DATA" "$ASSETS" "/path/to/online-$task-$high" "$task" "$high" sweep
  done
done
bash scripts/run_final_system_b.sh "$DATA" "$ASSETS" /path/to/system-b
```

Gates and audits run before timing where required. Do not disable the original correctness/asset checks. Keep diagnostic cost profiling separate from clean timing (see `scripts/profile_full_b8_cost.py --help`, `scripts/audit_full_b8_cost.py --help`). The historical four-package screening code retains the strict original source/data/launcher contracts; the private frozen launcher and historical prepared-dataset receipts are not reproduced by the portable inputs. Only the four completed packages of the original failed parent are included in the archived result. The historical diagnostic data and raw journals are not a fresh rerun result.

See [compute accounting](compute_accounting.md) and [data attribution](data_attribution.md). The Code 16:112 timing audit passed before its cost replay failed; the other three Code online cells rely on archived compact means. No claim of full independent GPU reproducibility is made.
