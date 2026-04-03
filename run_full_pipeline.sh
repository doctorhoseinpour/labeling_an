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
Usage: run_full_pipeline.sh [options]

Options:
  --dataset PATH              CSV file used for BOTH train and test (shorthand). Default: issues30k.csv in this directory
  --train_dataset PATH        CSV file for retrieval corpus (train/indexed)
  --test_dataset PATH         CSV file for query/test issues
  --top_ks "1,3,9,15"         Comma-separated list of top-k values for general retrieval (default: 1,3,9,15)
  --per_label_top_ks "1,3,5"  Comma-separated list of top-k-per-label values (default: 1,3,5)
  --embedding_model NAME      HuggingFace embedding model (default: sentence-transformers/all-MiniLM-L6-v2)
  --ollama_model NAME         Default Ollama model (used if --llm_models not provided)
  --ollama_host URL           Default Ollama host URL (used by default LLM spec)
  --llm_models SPEC           Comma-separated list of LLM specs (model[@host]); host defaults to --ollama_host
  --llm_log_dir PATH          Directory for per-issue LLM prompt/response logs (default: RESULTS_ROOT/llm_logs)
  --llm_log_chars N           Clip each logged prompt/response to N characters (0 = no limit)
  --no_llm_logs               Disable per-issue LLM logging
  --llm_num_predict N         Override num_predict tokens for Ollama calls (default: 128)
  --results_root PATH         Directory to store outputs (default: results/pipeline_run_<timestamp>)
  --mode MODE                 'retrieval' (default), 'zero_shot', or 'combined'
  --skip_llm                  Run retrieval + plotting only (skip LLM labeling/evaluation)
  -h, --help                  Show this help message

Environment overrides:
  PYTHON_BIN                  Python executable to use (default: python3)
  OLLAMA_MODEL                Overrides default Ollama model
  OLLAMA_HOST                 Overrides default Ollama host
USAGE
}

DATASET="$SCRIPT_DIR/issues30k.csv"
TRAIN_DATASET=""
TEST_DATASET=""
TOP_KS="1,3,9,15"
PER_LABEL_KS="1,3,5"
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL="${OLLAMA_MODEL:-deepseek-r1:8b}"
OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
LLM_MODELS_SPEC=""
PIPELINE_MODE="retrieval"
RESULTS_ROOT="$SCRIPT_DIR/results/pipeline_run_${RUN_STAMP}"
SKIP_LLM=0
LLM_LOG_DIR=""
LLM_LOG_CHARS=0
ENABLE_LLM_LOGS=1
LLM_NUM_PREDICT=512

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
    --per_label_top_ks)
      [[ $# -lt 2 ]] && { echo "Missing value for --per_label_top_ks" >&2; usage; exit 1; }
      PER_LABEL_KS="$2"
      shift 2
      ;;
    --embedding_model)
      [[ $# -lt 2 ]] && { echo "Missing value for --embedding_model" >&2; usage; exit 1; }
      EMBED_MODEL="$2"
      shift 2
      ;;
    --ollama_model)
      [[ $# -lt 2 ]] && { echo "Missing value for --ollama_model" >&2; usage; exit 1; }
      OLLAMA_MODEL="$2"
      shift 2
      ;;
    --ollama_host)
      [[ $# -lt 2 ]] && { echo "Missing value for --ollama_host" >&2; usage; exit 1; }
      OLLAMA_HOST="$2"
      shift 2
      ;;
    --results_root)
      [[ $# -lt 2 ]] && { echo "Missing value for --results_root" >&2; usage; exit 1; }
      RESULTS_ROOT="$2"
      shift 2
      ;;
    --mode)
      [[ $# -lt 2 ]] && { echo "Missing value for --mode" >&2; usage; exit 1; }
      MODE_LOWER="$(echo "$2" | tr '[:upper:]' '[:lower:]')"
      case "$MODE_LOWER" in
        retrieval|zero_shot|combined)
          PIPELINE_MODE="$MODE_LOWER"
          ;;
        *)
          echo "Invalid mode '$2'. Expected 'retrieval', 'zero_shot', or 'combined'." >&2
          usage
          exit 1
          ;;
      esac
      shift 2
      ;;
    --llm_models)
      [[ $# -lt 2 ]] && { echo "Missing value for --llm_models" >&2; usage; exit 1; }
      LLM_MODELS_SPEC="$2"
      shift 2
      ;;
    --llm_log_dir)
      [[ $# -lt 2 ]] && { echo "Missing value for --llm_log_dir" >&2; usage; exit 1; }
      LLM_LOG_DIR="$2"
      shift 2
      ;;
    --llm_log_chars)
      [[ $# -lt 2 ]] && { echo "Missing value for --llm_log_chars" >&2; usage; exit 1; }
      LLM_LOG_CHARS="$2"
      shift 2
      ;;
    --no_llm_logs)
      ENABLE_LLM_LOGS=0
      shift
      ;;
    --llm_num_predict)
      [[ $# -lt 2 ]] && { echo "Missing value for --llm_num_predict" >&2; usage; exit 1; }
      LLM_NUM_PREDICT="$2"
      shift 2
      ;;
    --skip_llm)
      SKIP_LLM=1
      shift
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
if [[ "$ENABLE_LLM_LOGS" -eq 1 ]]; then
  if [[ -z "$LLM_LOG_DIR" ]]; then
    LLM_LOG_DIR="$RESULTS_ROOT/llm_logs"
  fi
  LLM_LOG_DIR="$(abspath "$LLM_LOG_DIR")"
  mkdir -p "$LLM_LOG_DIR"
fi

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

if [[ "$PIPELINE_MODE" != "retrieval" && "$SKIP_LLM" -eq 1 ]]; then
  echo "Error: zero_shot or combined mode requires LLM labeling; remove --skip_llm." >&2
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

PER_LABEL_K_ARRAY=()
for val in $(echo "$PER_LABEL_KS" | tr ',' ' '); do
  [[ -n "$val" ]] && PER_LABEL_K_ARRAY+=("$val")
done
if [[ ${#PER_LABEL_K_ARRAY[@]} -eq 0 ]]; then
  echo "Error: no valid values supplied for --per_label_top_ks" >&2
  exit 1
fi

if [[ -z "$LLM_MODELS_SPEC" ]]; then
  LLM_MODELS_SPEC="${OLLAMA_MODEL}@${OLLAMA_HOST}"
fi

IFS=',' read -ra RAW_LLM_SPECS <<< "$LLM_MODELS_SPEC"
LLM_MODEL_NAMES=()
LLM_MODEL_HOSTS=()
LLM_MODEL_TAGS=()
for idx in "${!RAW_LLM_SPECS[@]}"; do
  spec="${RAW_LLM_SPECS[$idx]}"
  if [[ -z "$spec" ]]; then
    continue
  fi
  model_part="${spec%@*}"
  host_part="${spec#*@}"
  if [[ "$spec" == "$model_part" ]]; then
    host_part="$OLLAMA_HOST"
  fi
  if [[ -z "$model_part" ]]; then
    model_part="$OLLAMA_MODEL"
  fi
  if [[ -z "$host_part" ]]; then
    host_part="$OLLAMA_HOST"
  fi
  model_trim="$(echo "$model_part" | xargs)"
  host_trim="$(echo "$host_part" | xargs)"
  tag_model="$(echo "$model_trim" | tr -c '[:alnum:]' '_' )"
  tag_host="$(echo "$host_trim" | tr -c '[:alnum:]' '_' )"
  tag="${tag_model}_${tag_host}"
  if [[ -z "$tag_model" ]]; then
    tag="model_${idx}"
  fi
  LLM_MODEL_NAMES+=("$model_trim")
  LLM_MODEL_HOSTS+=("$host_trim")
  LLM_MODEL_TAGS+=("$tag")
done

if [[ ${#LLM_MODEL_NAMES[@]} -eq 0 ]]; then
  echo "Error: no valid LLM specs provided." >&2
  exit 1
fi

RUN_ZERO=0
RUN_RETR=0
if [[ "$PIPELINE_MODE" == "zero_shot" || "$PIPELINE_MODE" == "combined" ]]; then
  RUN_ZERO=1
fi
if [[ "$PIPELINE_MODE" == "retrieval" || "$PIPELINE_MODE" == "combined" ]]; then
  RUN_RETR=1
fi

TRAIN_BASENAME="$(basename "$EFFECTIVE_TRAIN")"
TEST_BASENAME="$(basename "$EFFECTIVE_TEST")"
TRAIN_STEM="${TRAIN_BASENAME%.*}"
TEST_STEM="${TEST_BASENAME%.*}"

PLOTS_DIR="$RESULTS_ROOT/plots"
MAJORITY_DIR="$PLOTS_DIR/majority"
VECTOR_DIR="$RESULTS_ROOT/vector_search"
VECTOR_PER_LABEL_DIR="$RESULTS_ROOT/vector_search_per_label"
PRED_DIR="$RESULTS_ROOT/predictions"
PRED_PER_LABEL_DIR="$RESULTS_ROOT/predictions_per_label"
EVAL_DIR="$RESULTS_ROOT/evaluations"
EVAL_PER_LABEL_DIR="$RESULTS_ROOT/evaluations_per_label"
ZERO_PRED_DIR="$RESULTS_ROOT/predictions_zero_shot"
ZERO_EVAL_DIR="$RESULTS_ROOT/evaluations_zero_shot"

mkdir -p \
  "$RESULTS_ROOT" \
  "$PLOTS_DIR" \
  "$MAJORITY_DIR" \
  "$VECTOR_DIR" \
  "$VECTOR_PER_LABEL_DIR" \
  "$PRED_DIR" \
  "$PRED_PER_LABEL_DIR" \
  "$EVAL_DIR" \
  "$EVAL_PER_LABEL_DIR"

for tag in "${LLM_MODEL_TAGS[@]}"; do
  mkdir -p \
    "$PRED_DIR/$tag" \
    "$PRED_PER_LABEL_DIR/$tag" \
    "$EVAL_DIR/$tag" \
    "$EVAL_PER_LABEL_DIR/$tag"
done

if [[ "$PIPELINE_MODE" != "retrieval" ]]; then
  mkdir -p "$ZERO_PRED_DIR" "$ZERO_EVAL_DIR"
  for tag in "${LLM_MODEL_TAGS[@]}"; do
    mkdir -p "$ZERO_PRED_DIR/$tag" "$ZERO_EVAL_DIR/$tag"
  done
fi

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
echo "per-label Ks:     ${PER_LABEL_K_ARRAY[*]}"
echo "Skip LLM steps:   ${SKIP_LLM}"
echo "Pipeline mode:    $PIPELINE_MODE"
if [[ "$ENABLE_LLM_LOGS" -eq 1 ]]; then
  echo "LLM logging:      enabled -> $LLM_LOG_DIR (max chars per entry: ${LLM_LOG_CHARS:-0})"
else
  echo "LLM logging:      disabled"
fi
echo "LLM num_predict:  $LLM_NUM_PREDICT"
echo "LLM configs:"
for i in "${!LLM_MODEL_NAMES[@]}"; do
  echo "  - ${LLM_MODEL_TAGS[$i]} (model=${LLM_MODEL_NAMES[$i]} | host=${LLM_MODEL_HOSTS[$i]})"
done
echo "=========================================================="

PIPELINE_START="$("$PYTHON_BIN" - <<'PY'
import time
print(f"{time.time():.6f}")
PY
)"

if [[ "$RUN_ZERO" -eq 1 ]]; then
  echo
  echo ">>> Zero-shot LLM labeling (no vector search)"
  for i in "${!LLM_MODEL_NAMES[@]}"; do
    model_name="${LLM_MODEL_NAMES[$i]}"
    model_host="${LLM_MODEL_HOSTS[$i]}"
    model_tag="${LLM_MODEL_TAGS[$i]}"
    pred_dir_model="$ZERO_PRED_DIR/$model_tag"
    pred_file="$pred_dir_model/${TEST_STEM}_zero_shot_llm_predictions.csv"
    log_args=()
    if [[ "$ENABLE_LLM_LOGS" -eq 1 ]]; then
      log_file="$LLM_LOG_DIR/zero_shot_${model_tag}.log"
      log_args+=(--log_file "$log_file" --log_model_name "$model_tag" --verbose)
      if [[ "${LLM_LOG_CHARS:-0}" -gt 0 ]]; then
        log_args+=(--max_print_chars "$LLM_LOG_CHARS")
      fi
    fi
    log_args+=(--num_predict "$LLM_NUM_PREDICT")
    run_with_metrics "llm_prediction" "zero_shot_llm_${model_tag}" \
      "$PYTHON_BIN" "$SCRIPT_DIR/zero_shot_llm_labeler.py" \
      --input_csv "$EFFECTIVE_TEST" \
      --output_csv "$pred_file" \
      --model "$model_name" \
      --host "$model_host" \
      "${log_args[@]}"
  done

  echo
  echo ">>> Evaluating zero-shot predictions"
  for i in "${!LLM_MODEL_NAMES[@]}"; do
    model_tag="${LLM_MODEL_TAGS[$i]}"
    pred_dir_model="$ZERO_PRED_DIR/$model_tag"
    eval_dir_model="$ZERO_EVAL_DIR/$model_tag"
    plots_dir_model="$eval_dir_model/plots"
    pred_file="$pred_dir_model/${TEST_STEM}_zero_shot_llm_predictions.csv"
    if [[ ! -f "$pred_file" ]]; then
      echo "Warning: zero-shot predictions missing for ${model_tag} at ${pred_file}" >&2
      continue
    fi
    run_with_metrics "evaluation" "zero_shot_eval_${model_tag}" \
      "$PYTHON_BIN" "$SCRIPT_DIR/evaluate_llm_results_zero_shot.py" \
      --gt_file "$EFFECTIVE_TEST" \
      --preds_file "$pred_file" \
      --plots_dir "$plots_dir_model" \
      --out_csv "$eval_dir_model/llm_eval_summary_zero_shot.csv"
  done
fi

if [[ "$RUN_RETR" -eq 1 ]]; then
  echo
  echo ">>> Stage 1: Vector search for generic top_k values"
  for k in "${TOP_K_ARRAY[@]}"; do
    echo "-- Running FAISS retrieval with top_k=${k}"
    output_file="$VECTOR_DIR/${TEST_STEM}_from_${TRAIN_STEM}_similarity_topk${k}.csv"
    run_with_metrics "vectordb" "topk${k}_retrieval_generic" \
      "$PYTHON_BIN" "$SCRIPT_DIR/issue_labeler_different_ks.py" \
      --train_file "$EFFECTIVE_TRAIN" \
      --test_file "$EFFECTIVE_TEST" \
      --output_path "$output_file" \
      --embedding_model_name "$EMBED_MODEL" \
      --top_k "$k"

    plot_path="$MAJORITY_DIR/${TEST_STEM}_from_${TRAIN_STEM}_majority_topk${k}.png"
    summary_path="$MAJORITY_DIR/${TEST_STEM}_from_${TRAIN_STEM}_majority_topk${k}.csv"
    run_with_metrics "plotting" "topk${k}_majority_plot" \
      "$PYTHON_BIN" "$SCRIPT_DIR/majority_plot_similarity.py" \
      --input_csv "$output_file" \
      --output_file "$plot_path" \
      --top_k "$k" \
      --summary_csv "$summary_path"

    if [[ "$SKIP_LLM" -eq 0 ]]; then
      for i in "${!LLM_MODEL_NAMES[@]}"; do
        model_name="${LLM_MODEL_NAMES[$i]}"
        model_host="${LLM_MODEL_HOSTS[$i]}"
        model_tag="${LLM_MODEL_TAGS[$i]}"
        pred_dir_model="$PRED_DIR/$model_tag"
        pred_file="$pred_dir_model/${TEST_STEM}_from_${TRAIN_STEM}_llm_predictions_topk${k}.csv"
        log_args=()
        if [[ "$ENABLE_LLM_LOGS" -eq 1 ]]; then
          log_file="$LLM_LOG_DIR/topk${k}_${model_tag}.log"
          log_args+=(--log_file "$log_file" --log_model_name "$model_tag" --verbose)
          if [[ "${LLM_LOG_CHARS:-0}" -gt 0 ]]; then
            log_args+=(--max_print_chars "$LLM_LOG_CHARS")
          fi
        fi
        log_args+=(--num_predict "$LLM_NUM_PREDICT")
        run_with_metrics "llm_prediction" "topk${k}_llm_generic_${model_tag}" \
          "$PYTHON_BIN" "$SCRIPT_DIR/different_Ks_llm_labeler.py" \
          --top_k "$k" \
          --combined_file "$output_file" \
          --output_csv "$pred_file" \
          --model "$model_name" \
          --host "$model_host" \
          "${log_args[@]}"
      done
    else
      echo "   Skipping LLM labeling for top_k=${k}"
    fi
  done

  if [[ "$SKIP_LLM" -eq 0 ]]; then
    echo
    echo ">>> Stage 3: Evaluating LLM predictions for generic top_k values"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      model_tag="${LLM_MODEL_TAGS[$i]}"
      pred_dir_model="$PRED_DIR/$model_tag"
      eval_dir_model="$EVAL_DIR/$model_tag"
      plots_dir_root="$eval_dir_model/by_k"
      missing=0
      for k in "${TOP_K_ARRAY[@]}"; do
        pred_file="$pred_dir_model/${TEST_STEM}_from_${TRAIN_STEM}_llm_predictions_topk${k}.csv"
        if [[ ! -f "$pred_file" ]]; then
          echo "Warning: predictions missing for top_k=${k} (${model_tag}) at ${pred_file}" >&2
          missing=1
        fi
      done
      if [[ "$missing" -eq 0 ]]; then
        run_with_metrics "evaluation" "generic_llm_eval_${model_tag}" \
          "$PYTHON_BIN" "$SCRIPT_DIR/evaluate_llm_results_different_Ks_final_version.py" \
          --gt_file "$EFFECTIVE_TEST" \
          --top_ks "$(IFS=','; echo "${TOP_K_ARRAY[*]}")" \
          --preds_pattern "$pred_dir_model/${TEST_STEM}_from_${TRAIN_STEM}_llm_predictions_topk{K}.csv" \
          --plots_dir_root "$plots_dir_root" \
          --out_csv "$eval_dir_model/llm_eval_summary.csv" \
          --out_csv_by_k "$eval_dir_model/llm_eval_summary_by_k.csv"
      else
        echo "Skipping generic evaluation for ${model_tag} because some predictions are missing."
      fi
    done
  else
    echo
    echo "LLM labeling and evaluation were skipped. You can re-run this script without --skip_llm to complete those stages."
  fi
fi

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
if [[ "$RUN_ZERO" -eq 1 && "$RUN_RETR" -eq 0 ]]; then
  echo "  Zero-shot predictions:"
  for i in "${!LLM_MODEL_NAMES[@]}"; do
    echo "    - ${LLM_MODEL_TAGS[$i]}: $ZERO_PRED_DIR/${LLM_MODEL_TAGS[$i]}"
  done
  echo "  Zero-shot evaluation summaries:"
  for i in "${!LLM_MODEL_NAMES[@]}"; do
    echo "    - ${LLM_MODEL_TAGS[$i]}: $ZERO_EVAL_DIR/${LLM_MODEL_TAGS[$i]}"
  done
elif [[ "$RUN_ZERO" -eq 1 && "$RUN_RETR" -eq 1 ]]; then
  echo "  Zero-shot predictions:"
  for i in "${!LLM_MODEL_NAMES[@]}"; do
    echo "    - ${LLM_MODEL_TAGS[$i]}: $ZERO_PRED_DIR/${LLM_MODEL_TAGS[$i]}"
  done
  echo "  Zero-shot evaluation summaries:"
  for i in "${!LLM_MODEL_NAMES[@]}"; do
    echo "    - ${LLM_MODEL_TAGS[$i]}: $ZERO_EVAL_DIR/${LLM_MODEL_TAGS[$i]}"
  done
  echo "  Vector search outputs:                $VECTOR_DIR"
  echo "  Per-label vector search outputs:      $VECTOR_PER_LABEL_DIR"
  echo "  Majority similarity plots & summaries:$MAJORITY_DIR"
  if [[ "$SKIP_LLM" -eq 0 ]]; then
    echo "  LLM predictions (generic):"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      echo "    - ${LLM_MODEL_TAGS[$i]}: $PRED_DIR/${LLM_MODEL_TAGS[$i]}"
    done
    echo "  LLM predictions (per-label):"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      echo "    - ${LLM_MODEL_TAGS[$i]}: $PRED_PER_LABEL_DIR/${LLM_MODEL_TAGS[$i]}"
    done
    echo "  Evaluation summaries:"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      echo "    - ${LLM_MODEL_TAGS[$i]}: $EVAL_DIR/${LLM_MODEL_TAGS[$i]}"
    done
    echo "  Per-label evaluation summaries:"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      echo "    - ${LLM_MODEL_TAGS[$i]}: $EVAL_PER_LABEL_DIR/${LLM_MODEL_TAGS[$i]}"
    done
  else
    echo "  (LLM outputs were skipped for retrieval portion)"
  fi
else
  echo "  Vector search outputs:                $VECTOR_DIR"
  echo "  Per-label vector search outputs:      $VECTOR_PER_LABEL_DIR"
  echo "  Majority similarity plots & summaries:$MAJORITY_DIR"
  if [[ "$SKIP_LLM" -eq 0 ]]; then
    echo "  LLM predictions (generic):"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      echo "    - ${LLM_MODEL_TAGS[$i]}: $PRED_DIR/${LLM_MODEL_TAGS[$i]}"
    done
    echo "  LLM predictions (per-label):"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      echo "    - ${LLM_MODEL_TAGS[$i]}: $PRED_PER_LABEL_DIR/${LLM_MODEL_TAGS[$i]}"
    done
    echo "  Evaluation summaries:"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      echo "    - ${LLM_MODEL_TAGS[$i]}: $EVAL_DIR/${LLM_MODEL_TAGS[$i]}"
    done
    echo "  Per-label evaluation summaries:"
    for i in "${!LLM_MODEL_NAMES[@]}"; do
      echo "    - ${LLM_MODEL_TAGS[$i]}: $EVAL_PER_LABEL_DIR/${LLM_MODEL_TAGS[$i]}"
    done
  else
    echo "  (LLM outputs were skipped for this run)"
  fi
fi
echo "  Cost summary CSV:                     $METRICS_SUMMARY"
echo
echo "Done."
