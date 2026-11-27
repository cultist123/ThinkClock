"""教师（Qwen3-8B）玩游戏，留下分数够高的局，存成 SFT 数据。

教师用学生的时钟玩（--tpot_ms 填学生的速度），这样它选的档位对学生也合理。
先单独起一个教师的 vLLM：bash scripts/serve.sh Qwen/Qwen3-8B 8001

python -m src.train.collect_teacher --game snake --episodes 200 --min_score 3
"""
import argparse
import asyncio
import json

from transformers import AutoTokenizer

from ..agents.agent import run_episode, summarize
from ..envs.clocks import make_clock
from ..envs.realtime_env import RealtimeEnv
from ..rollout.vllm_client import VLLMClient


async def main(args):
    tok = AutoTokenizer.from_pretrained(args.teacher)
    client = VLLMClient(args.port)
    sem = asyncio.Semaphore(args.concurrency)

    async def one(seed):
        async with sem:
            env = RealtimeEnv(args.game, make_clock("token", args.tpot_ms), args.step_ms)
            return await run_episode(client, tok, args.teacher, env, seed, "learn", 0.7)

    trajs = await asyncio.gather(*[one(i % 900) for i in range(args.episodes)])
    kept = [t for t in trajs if t["score"] >= args.min_score]
    print("all :", summarize(trajs))
    print("kept:", summarize(kept))
    with open(args.out, "w") as f:
        for t in kept:
            for s in t["steps"]:
                if s["action"]:  # 格式不对的步不要
                    f.write(json.dumps({"prompt": s["prompt"], "response": s["text"]}) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="Qwen/Qwen3-8B")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--game", default="snake")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--min_score", type=float, default=3, help="snake 填吃到几个；freeway 填 0.01（到终点即可）")
    p.add_argument("--tpot_ms", type=float, default=12.0)
    p.add_argument("--step_ms", type=int, default=4000)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--out", default="data/teacher/snake.jsonl")
    asyncio.run(main(p.parse_args()))
