#!/bin/bash
set -euo pipefail
echo "Starting Issue Similarity process..."

# allow optional --top_k or --top_ks "1,3,5,10"
TOP_KS_DEFAULT="10"
TOP_KS="$TOP_KS_DEFAULT"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --top_k)  TOP_KS="$2"; shift 2 ;;
    --top_ks) TOP_KS="$2"; shift 2 ;;
    *) shift ;;
  esac
done
IFS=',' read -ra TOPK_LIST <<< "$TOP_KS"

# --- Dynamically set paths based on script location ---
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")

# --- Configuration ---
TRAIN_DIR="$SCRIPT_DIR/issues_train"
TEST_DIR="$SCRIPT_DIR/issues_test"
OUTPUT_DIR="$SCRIPT_DIR/results"

# Optional combined dataset
COMBINED_FILE="$SCRIPT_DIR/merged_fewshot_issues.csv"

mkdir -p "$OUTPUT_DIR"

# --- Embedding Model ---
EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"

echo "Output Directory: $OUTPUT_DIR"
echo "Embedding Model: $EMBEDDING_MODEL"
echo "top_k values: ${TOPK_LIST[*]}"

# --- Combined mode (self-excluded) ---
if [ -f "$COMBINED_FILE" ]; then
  echo "--------------------------------------------------"
  echo "Detected combined dataset: $COMBINED_FILE"
  echo "Running single-pass similarity on all issues (self-excluded)..."
  for K in "${TOPK_LIST[@]}"; do
    output_file="$OUTPUT_DIR/all_issues_similarity_results_topk${K}.csv"
    echo "  -> top_k=${K}  =>  $output_file"
    python "$SCRIPT_DIR/issue_labeler_equal_labels.py" \
        --train_file "$COMBINED_FILE" \
        --test_file  "$COMBINED_FILE" \
        --output_path "$output_file" \
        --embedding_model_name "$EMBEDDING_MODEL" \
        --top_k "$K"
  done
  echo "Finished combined run."
  echo "--------------------------------------------------"
  echo "All done."
  exit 0
fi

# --- Legacy per-project mode ---
echo "Combined dataset not found; falling back to per-project mode."
echo "Train Directory: $TRAIN_DIR"
echo "Test Directory:  $TEST_DIR"

for train_file in "$TRAIN_DIR"/*.csv; do
  project_name=$(basename "$train_file" .csv)
  test_file="$TEST_DIR/$project_name.csv"

  if [ -f "$test_file" ]; then
    for K in "${TOPK_LIST[@]}"; do
      output_file="$OUTPUT_DIR/${project_name}_similarity_results_topk${K}.csv"
      echo "--------------------------------------------------"
      echo "Processing project: $project_name  (top_k=${K})"
      echo "Train file: $train_file"
      echo "Test file:  $test_file"
      echo "Output file: $output_file"

      python "$SCRIPT_DIR/issue_labeler_equal_labels.py" \
          --train_file "$train_file" \
          --test_file "$test_file" \
          --output_path "$output_file" \
          --embedding_model_name "$EMBEDDING_MODEL" \
          --top_k "$K"

      echo "Finished $project_name (top_k=${K})."
    done
  else
    echo "--------------------------------------------------"
    echo "Warning: Test file not found for $project_name. Skipping."
    echo "Searched for: $test_file"
  fi
done

echo "--------------------------------------------------"
echo "All projects processed."
echo "Results saved in $OUTPUT_DIR"
