#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "Error: python3 or python is required to run this pipeline." >&2
    exit 1
  fi
fi

abspath() {
  "$PYTHON_BIN" - "$1" <<'PY'
import os
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "."
print(os.path.abspath(os.path.expanduser(path)))
PY
}

usage() {
  cat <<'USAGE'
Usage: run_vector_pipeline.sh [options]

Options:
  --dataset PATH              CSV file used for BOTH train and test (shorthand). Default: issues30k.csv in this directory
  --train_dataset PATH        CSV file for retrieval corpus (train/indexed)
  --test_dataset PATH         CSV file for query/test issues
  --top_ks "1,2,3..."         Comma-separated list of top-k values for general retrieval. (default: 1 to 30)
  --embedding_model NAME      HuggingFace embedding model (default: sentence-transformers/all-MiniLM-L6-v2)
  --results_root PATH         Directory to store outputs (default: results/vector_run_<timestamp>)
  -h, --help                  Show this help message

Environment overrides:
  PYTHON_BIN                  Python executable to use (default: python3)
USAGE
}

DATASET="$SCRIPT_DIR/issues3k.csv"
TRAIN_DATASET=""
TEST_DATASET=""
# Generate a sequence from 1 to 30 joined by commas by default
TOP_KS="$(seq -s, 1 30)"
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"
RESULTS_ROOT="$SCRIPT_DIR/results/vector_run_${RUN_STAMP}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      [[ $# -lt 2 ]] && { echo "Missing value for --dataset" >&2; usage; exit 1; }
      DATASET="$2"
      shift 2
      ;;
    --top_ks)
      [[ $# -lt 2 ]] && { echo "Missing value for --top_ks" >&2; usage; exit 1; }
      TOP_KS="$2"
      shift 2
      ;;
    --train_dataset)
      [[ $# -lt 2 ]] && { echo "Missing value for --train_dataset" >&2; usage; exit 1; }
      TRAIN_DATASET="$2"
      shift 2
      ;;
    --test_dataset)
      [[ $# -lt 2 ]] && { echo "Missing value for --test_dataset" >&2; usage; exit 1; }
      TEST_DATASET="$2"
      shift 2
      ;;
    --embedding_model)
      [[ $# -lt 2 ]] && { echo "Missing value for --embedding_model" >&2; usage; exit 1; }
      EMBED_MODEL="$2"
      shift 2
      ;;
    --results_root)
      [[ $# -lt 2 ]] && { echo "Missing value for --results_root" >&2; usage; exit 1; }
      RESULTS_ROOT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

DATASET="$(abspath "$DATASET")"
RESULTS_ROOT="$(abspath "$RESULTS_ROOT")"
if [[ -n "$TRAIN_DATASET" ]]; then TRAIN_DATASET="$(abspath "$TRAIN_DATASET")"; fi
if [[ -n "$TEST_DATASET"  ]]; then TEST_DATASET="$(abspath "$TEST_DATASET")"; fi

# Resolve train/test (if not provided explicitly, fall back to --dataset for both)
EFFECTIVE_TRAIN="$DATASET"
EFFECTIVE_TEST="$DATASET"
if [[ -n "$TRAIN_DATASET" ]]; then EFFECTIVE_TRAIN="$TRAIN_DATASET"; fi
if [[ -n "$TEST_DATASET"  ]]; then EFFECTIVE_TEST="$TEST_DATASET"; fi

if [[ ! -f "$EFFECTIVE_TRAIN" ]]; then
  echo "Error: train dataset not found at $EFFECTIVE_TRAIN" >&2
  exit 1
fi
if [[ ! -f "$EFFECTIVE_TEST" ]]; then
  echo "Error: test dataset not found at $EFFECTIVE_TEST" >&2
  exit 1
fi

TOP_K_ARRAY=()
for val in $(echo "$TOP_KS" | tr ',' ' '); do
  [[ -n "$val" ]] && TOP_K_ARRAY+=("$val")
done
if [[ ${#TOP_K_ARRAY[@]} -eq 0 ]]; then
  echo "Error: no valid values supplied for --top_ks" >&2
  exit 1
fi

TRAIN_BASENAME="$(basename "$EFFECTIVE_TRAIN")"
TEST_BASENAME="$(basename "$EFFECTIVE_TEST")"
TRAIN_STEM="${TRAIN_BASENAME%.*}"
TEST_STEM="${TEST_BASENAME%.*}"

PLOTS_DIR="$RESULTS_ROOT/plots"
MAJORITY_DIR="$PLOTS_DIR/majority"
VECTOR_DIR="$RESULTS_ROOT/vector_search"

mkdir -p \
  "$RESULTS_ROOT" \
  "$PLOTS_DIR" \
  "$MAJORITY_DIR" \
  "$VECTOR_DIR"

METRICS_DETAILS="$RESULTS_ROOT/pipeline_costs_details.csv"
METRICS_SUMMARY="$RESULTS_ROOT/pipeline_costs.csv"
rm -f "$METRICS_DETAILS" "$METRICS_SUMMARY"

run_with_metrics() {
  local stage="$1"; shift
  local task="$1"; shift
  if [[ $# -eq 0 ]]; then
    echo "run_with_metrics: missing command for stage='$stage' task='$task'" >&2
    exit 1
  fi
  local -a cmd=("$@")
  "$PYTHON_BIN" "$SCRIPT_DIR/measure_command.py" \
    --stage "$stage" \
    --task "$task" \
    --metrics_file "$METRICS_DETAILS" \
    -- "${cmd[@]}"
}

echo "=========================================================="
echo "Train dataset:    $EFFECTIVE_TRAIN"
echo "Test dataset:     $EFFECTIVE_TEST"
echo "Embedding model:  $EMBED_MODEL"
echo "Results root:     $RESULTS_ROOT"
echo "top_k values:     ${TOP_K_ARRAY[*]}"
echo "Mode:             Vector DB Retrieval ONLY"
echo "=========================================================="

PIPELINE_START="$("$PYTHON_BIN" - <<'PY'
import time
print(f"{time.time():.6f}")
PY
)"

echo
echo ">>> Running Vector search and Majority Plotting for K=1 to K=30"
for k in "${TOP_K_ARRAY[@]}"; do
  echo "-- Running FAISS retrieval with top_k=${k}"

  output_file="$VECTOR_DIR/${TEST_STEM}_from_${TRAIN_STEM}_similarity_topk${k}.csv"

  # Step 1: Vector Retrieval
  run_with_metrics "vectordb" "topk${k}_retrieval_generic" \
    "$PYTHON_BIN" "$SCRIPT_DIR/issue_labeler_different_ks.py" \
    --train_file "$EFFECTIVE_TRAIN" \
    --test_file "$EFFECTIVE_TEST" \
    --output_path "$output_file" \
    --embedding_model_name "$EMBED_MODEL" \
    --top_k "$k"

  # Step 2: Majority Plotting
  plot_path="$MAJORITY_DIR/${TEST_STEM}_from_${TRAIN_STEM}_majority_topk${k}.png"
  summary_path="$MAJORITY_DIR/${TEST_STEM}_from_${TRAIN_STEM}_majority_topk${k}.csv"

  run_with_metrics "plotting" "topk${k}_majority_plot" \
    "$PYTHON_BIN" "$SCRIPT_DIR/majority_plot_similarity.py" \
    --input_csv "$output_file" \
    --output_file "$plot_path" \
    --top_k "$k" \
    --summary_csv "$summary_path"
done

PIPELINE_END="$("$PYTHON_BIN" - <<'PY'
import time
print(f"{time.time():.6f}")
PY
)"
PIPELINE_ELAPSED="$("$PYTHON_BIN" - <<'PY' "$PIPELINE_START" "$PIPELINE_END"
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"{end - start:.6f}")
PY
)"

"$PYTHON_BIN" "$SCRIPT_DIR/summarize_metrics.py" \
  --details_file "$METRICS_DETAILS" \
  --summary_file "$METRICS_SUMMARY" \
  --pipeline_time "$PIPELINE_ELAPSED" >/dev/null

echo
echo "Pipeline complete. Key artifacts:"
echo "  Vector search outputs:                $VECTOR_DIR"
echo "  Majority similarity plots & summaries:$MAJORITY_DIR"
echo "  Cost summary CSV:                     $METRICS_SUMMARY"
echo
echo "Done."