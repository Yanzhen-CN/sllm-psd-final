#!/usr/bin/env bash
# Fixed-slot scheduled switch study (not the adaptive online controller).
set -euo pipefail
if [[ $# -ne 3 ]]; then echo "Usage: bash scripts/run_final_system_b.sh DATA_ROOT ASSETS_JSON NEW_OUTPUT_DIR" >&2; exit 2; fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="$(realpath "$1")"
ASSETS="$(realpath "$2")"
OUT="$(realpath -m "$3")"
[[ -d "$DATA_ROOT" && -f "$ASSETS" && ! -e "$OUT" ]] || exit 2
mkdir -p "$OUT"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
GPU="NVIDIA RTX A6000"
"$PYTHON" "$ROOT/scripts/gate_independent_native.py" --root "$ROOT" --assets "$ASSETS" --output "$OUT/native-gate" --batch 8 --expected-gpu "$GPU"
"$PYTHON" "$ROOT/scripts/audit_independent_native_gate.py" "$OUT/native-gate" --output "$OUT/native-gate-audit"
RUN="$ROOT/results/summaries/ratio32-sustained"
"$PYTHON" "$RUN/cohort.py" --root "$ROOT" --data-root "$DATA_ROOT" --assets "$ASSETS" --gate "$OUT/native-gate" --output "$OUT/timing" --expected-gpu "$GPU"
"$PYTHON" "$RUN/report.py" "$OUT/timing" > "$OUT/report.txt"
