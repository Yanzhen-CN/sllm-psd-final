#!/usr/bin/env bash
# Path-portable entry point for the existing RTX A6000 B8 experiment.
# Requires the exact original pinned runtime, data, cohort and asset receipt.
set -euo pipefail
if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "Usage: bash scripts/run_final_b8.sh DATA_ROOT ASSETS_JSON NEW_OUTPUT_DIR DATASET HIGH_COUNT [sweep|profile]" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="$(realpath "$1")"
ASSETS="$(realpath "$2")"
OUT="$(realpath -m "$3")"
DATASET="$4"
HIGH="$5"
KIND="${6:-sweep}"
case "$KIND" in sweep|profile) ;; *) exit 2;; esac
case "$DATASET" in gsm8k|mbpp) ;; *) echo "Dataset must be gsm8k or mbpp" >&2; exit 2;; esac
case "$HIGH" in 8|16|32|64) ;; *) echo "HIGH_COUNT must be 8, 16, 32 or 64" >&2; exit 2;; esac
[[ -d "$DATA_ROOT" && -f "$ASSETS" ]] || { echo "Missing prepared data or asset receipt" >&2; exit 2; }
[[ -f "$ROOT/experiments/gcp-scheduler-cohort-20261119.json" ]] || { echo "Original frozen development cohort is required; see docs/final_reproduction.md" >&2; exit 2; }
[[ ! -e "$OUT" ]] || { echo "Output directory already exists; preserve prior measurements" >&2; exit 2; }
mkdir -p "$OUT"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 USE_TF=0 USE_FLAX=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
GPU="NVIDIA RTX A6000"
"$PYTHON" "$ROOT/scripts/gate_independent_native.py" --root "$ROOT" --assets "$ASSETS" --output "$OUT/native-gate" --batch 8 --expected-gpu "$GPU"
"$PYTHON" "$ROOT/scripts/audit_independent_native_gate.py" "$OUT/native-gate" --output "$OUT/native-gate-audit"
COMMON=(--root "$ROOT" --data-root "$DATA_ROOT" --assets "$ASSETS" --gate "$OUT/native-gate" --dataset "$DATASET" --expected-gpu "$GPU")
"$PYTHON" "$ROOT/scripts/benchmark_full_b8.py" "${COMMON[@]}" --kind gate --output "$OUT/refill-gate"
"$PYTHON" "$ROOT/scripts/audit_full_b8.py" "$OUT/refill-gate" --output "$OUT/refill-gate-audit"
"$PYTHON" "$ROOT/scripts/benchmark_full_b8.py" "${COMMON[@]}" --kind "$KIND" --high "$HIGH" --output "$OUT/timing"
"$PYTHON" "$ROOT/scripts/audit_full_b8.py" "$OUT/timing" --output "$OUT/timing-audit"
# Optional cost replay is separate, never part of clean timing.
