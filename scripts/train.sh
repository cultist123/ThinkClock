#!/bin/bash
# 第 2-3 周：教师数据 -> SFT -> GRPO
# 1) 另开一个终端起教师：bash scripts/serve.sh Qwen/Qwen3-8B 8001
python -m src.train.collect_teacher --game snake --min_score 3 --out data/teacher/snake.jsonl
python -m src.train.collect_teacher --game freeway --min_score 0.01 --out data/teacher/freeway.jsonl
# 2) 关掉教师，SFT
python -m src.train.sft --data data/teacher/snake.jsonl data/teacher/freeway.jsonl
# 3) 用 SFT 模型起学生：bash scripts/serve.sh checkpoints/sft_merged 8000
#    同步版（对照）和异步版各跑一次
python -m src.rollout.sync_rollout  --model checkpoints/sft_merged --game snake --clock table --out checkpoints/grpo_sync
python -m src.rollout.async_rollout --model checkpoints/sft_merged --game snake --clock table --out checkpoints/grpo_async
