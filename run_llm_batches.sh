#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  ./run_llm_batches.sh per-model   # run 12 commands (4 LLMs × 3 dataset setups)
  ./run_llm_batches.sh multi-llm   # run 3 commands (all LLMs combined per setup)
USAGE
}

if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi
#,deepseek-r1:8b@http://localhost:11434
MODE="$1"
BASE_CMD="./run_full_pipeline.sh"
COMMON_HOST="http://localhost:11434"
MULTI_LLM_SPEC="llama3.2:3b, llama3.1:8b"

declare -a COMMANDS=()

case "$MODE" in
  per-model)
    COMMANDS=(
      "$BASE_CMD --dataset issues3k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"deepseek-r1:8b@http://localhost:11434\""
      "$BASE_CMD --dataset issues3k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"llama3.1:8b@http://localhost:11434\""
      "$BASE_CMD --dataset issues3k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"kimi-k2-thinking:cloud\""
      "$BASE_CMD --dataset issues3k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"gpt-oss:120b-cloud\""

      "$BASE_CMD --dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"deepseek-r1:8b@http://localhost:11434\""
      "$BASE_CMD --dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"llama3.1:8b@http://localhost:11434\""
      "$BASE_CMD --dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"kimi-k2-thinking:cloud\""
      "$BASE_CMD --dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"gpt-oss:120b-cloud\""

      "$BASE_CMD --train_dataset issues.csv --test_dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"deepseek-r1:8b@http://localhost:11434\""
      "$BASE_CMD --train_dataset issues.csv --test_dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"llama3.1:8b@http://localhost:11434\""
      "$BASE_CMD --train_dataset issues.csv --test_dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"kimi-k2-thinking:cloud\""
      "$BASE_CMD --train_dataset issues.csv --test_dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"gpt-oss:120b-cloud\""
    )
    ;;
  multi-llm)
    COMMANDS=(
      "$BASE_CMD --dataset issues3k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"$MULTI_LLM_SPEC\""
      "$BASE_CMD --dataset issues30k.csv --mode combined --ollama_host $COMMON_HOST --llm_models \"$MULTI_LLM_SPEC\""
    )
    ;;
  *)
    usage
    exit 1
    ;;
esac

TOTAL=${#COMMANDS[@]}
COUNT=0

for cmd in "${COMMANDS[@]}"; do
  COUNT=$((COUNT + 1))
  echo
  echo "[$COUNT/$TOTAL] Running: $cmd"
  eval "$cmd"
done

echo
echo "All $TOTAL command(s) completed successfully."
