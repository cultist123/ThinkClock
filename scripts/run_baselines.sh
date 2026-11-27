#!/bin/bash
# 第 1 周：三个基线（先 bash scripts/serve.sh 起好 vLLM）
# 0 = 从不想，1024 = 始终想，256 = 固定档位；learn = 未训练的模型自己选
for GAME in snake freeway; do
  for B in 0 256 1024 learn; do
    python -m src.eval.evaluate --game $GAME --budget $B --tag budget_$B --concurrency 16
  done
done
