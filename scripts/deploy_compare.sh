#!/bin/bash
# 第 4 周：高负载下真实时间评测，token 时钟训练的 vs 查表时钟训练的
# 需要先各训一版：--clock token --out checkpoints/grpo_token；--clock table --out checkpoints/grpo_table
M=checkpoints/sft_merged
for LOAD in 0 16 64; do
  if [ $LOAD -gt 0 ]; then python -m src.serving.load_gen --model $M --concurrency $LOAD & PID=$!; sleep 10; fi
  python -m src.eval.evaluate --model $M --clock wall --lora checkpoints/grpo_token/round_29 --tag token_load$LOAD
  python -m src.eval.evaluate --model $M --clock wall --lora checkpoints/grpo_table/round_29 --tag table_load$LOAD
  if [ $LOAD -gt 0 ]; then kill $PID; fi
done
