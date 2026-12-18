#!/usr/bin/env bash
# Expanded B1 profiling; one matching GPU and dataset per invocation.
set -euo pipefail
if [[ $# -ne 4 ]]; then echo "Usage: bash scripts/run_final_native_b1.sh DATA_ROOT ASSETS_JSON NEW_OUTPUT_DIR gsm8k|mbpp" >&2; exit 2; fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="$(realpath "$1")"
ASSETS="$(realpath "$2")"
OUT="$(realpath -m "$3")"
DATASET="$4"
case "$DATASET" in gsm8k) GPU="NVIDIA L40S";; mbpp) GPU="NVIDIA RTX A6000";; *) exit 2;; esac
[[ -d "$DATA_ROOT" && -f "$ASSETS" && ! -e "$OUT" ]] || exit 2
mkdir -p "$OUT"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PYTHON" "$ROOT/scripts/gate_native_batch_packages.py" --root "$ROOT" --assets "$ASSETS" --output "$OUT/native-gate" --expected-gpu "$GPU"
"$PYTHON" "$ROOT/scripts/audit_native_batch_packages.py" "$OUT/native-gate" --output "$OUT/native-gate-audit"
"$PYTHON" "$ROOT/scripts/benchmark_native_profiles_256.py" --root "$ROOT" --data-root "$DATA_ROOT" --assets "$ASSETS" --output "$OUT/timing" --dataset "$DATASET" --expected-gpu "$GPU" --cap 256 --repeats 3
"$PYTHON" "$ROOT/scripts/audit_native_profiles_256.py" "$OUT/timing" --output "$OUT/timing-audit"
