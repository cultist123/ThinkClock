#!/bin/bash
# 起 vLLM：bash scripts/serve.sh [模型] [端口]
# 学生要开 LoRA 热加载；教师不用 LoRA 也没关系
MODEL=${1:-Qwen/Qwen3-1.7B}
PORT=${2:-8000}
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
vllm serve $MODEL --port $PORT \
  --gpu-memory-utilization 0.45 --max-model-len 8192 \
  --enable-prefix-caching \
  --enable-lora --max-lora-rank 16 --max-loras 3
