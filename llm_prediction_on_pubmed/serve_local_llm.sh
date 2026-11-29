#!/usr/bin/env bash
# Serve a local Hugging Face model for get_llm_predictions.py through vLLM's OpenAI-compatible API.
#
#   bash llm_prediction_on_pubmed/serve_local_llm.sh                         # Qwen3.8-27B on GPUs 0,1
#   GPUS=0,1,2,3,4,5,6,7 DP=4 bash llm_prediction_on_pubmed/serve_local_llm.sh   # 4 copies x 2 GPUs
#
# MODEL (Qwen/Qwen3.8-27B)  REVISION (pin a Hub commit for a reproducible release)
# GPUS (0,1)  TP: tensor-parallel GPUs per copy (2; a 27B model in bf16 needs two 48 GB cards)
# PP: pipeline-parallel GPUs per copy (1; PP=2 TP=1 syncs the GPUs far less, which helps on busy shared GPUs)
# DP: copies (1)
# PORT (8000)  MAX_MODEL_LEN (32768)
# MODEL_ARGS: model-specific flags, by default the Qwen3.x text-only and reasoning-parser flags.
# Extra arguments are passed to `vllm serve` unchanged.
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"
MODEL_ARGS="${MODEL_ARGS---language-model-only --reasoning-parser qwen3}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0,1}"
# shellcheck disable=SC2086
exec vllm serve "$MODEL" \
    --tensor-parallel-size "${TP:-2}" --pipeline-parallel-size "${PP:-1}" --data-parallel-size "${DP:-1}" \
    --port "${PORT:-8000}" --max-model-len "${MAX_MODEL_LEN:-32768}" --seed 0 \
    ${REVISION:+--revision "$REVISION"} $MODEL_ARGS "$@"
