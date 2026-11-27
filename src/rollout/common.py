"""同步 / 异步 rollout 共用的参数和小工具。"""
import argparse
import json
import random

from ..envs.clocks import make_clock
from ..envs.realtime_env import RealtimeEnv


def base_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B", help="HF 路径，也是 vLLM 里的模型名")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--game", default="snake", choices=["freeway", "snake"])
    p.add_argument("--clock", default="token", choices=["token", "wall", "table"])
    p.add_argument("--tpot_ms", type=float, default=12.0)
    p.add_argument("--table", default="data/profiles/table.json")
    p.add_argument("--step_ms", type=int, default=4000)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--groups", type=int, default=4, help="每轮几个种子")
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=32, help="同时在跑的局数，1 = 一局一局跑")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--steps_per_ep", type=int, default=16)
    p.add_argument("--out", default="checkpoints/grpo")
    return p


def env_factory(args):
    return lambda: RealtimeEnv(args.game, make_clock(args.clock, args.tpot_ms, args.table), args.step_ms)


def train_seed():
    return random.randint(0, 899)  # 900-999 留给评测


def log(path, row):
    print(json.dumps(row))
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
