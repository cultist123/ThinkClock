"""评测：在固定种子上跑 N 局，输出平均分、平均生成 token、超时率、档位分布。

--budget learn 是模型自己选档；填 0 / 256 / 1024 就是固定档位的基线
（0 = 从不想，1024 = 始终想）。
--lora 填 GRPO 存下的目录，会先热加载到 vLLM。

python -m src.eval.evaluate --game snake --budget 0 --tag never
python -m src.eval.evaluate --game snake --lora checkpoints/grpo/round_29 --tag grpo
"""
import argparse
import asyncio
import json
import os

from transformers import AutoTokenizer

from ..agents.agent import run_episode, summarize
from ..envs.clocks import make_clock
from ..envs.realtime_env import RealtimeEnv
from ..rollout.vllm_client import VLLMClient


async def main(args):
    os.makedirs("results/tables", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    client = VLLMClient(args.port)
    model = args.model
    if args.lora:
        model = "eval_" + args.tag
        await client.load_lora(model, os.path.abspath(args.lora))
    sem = asyncio.Semaphore(args.concurrency)

    async def one(seed):
        async with sem:
            env = RealtimeEnv(args.game, make_clock(args.clock, args.tpot_ms, args.table), args.step_ms)
            return await run_episode(client, tok, model, env, seed, args.budget, args.temperature)

    trajs = await asyncio.gather(*[one(900 + i) for i in range(args.episodes)])
    res = {"tag": args.tag, "game": args.game, "clock": args.clock, "budget": args.budget, **summarize(trajs)}
    print(json.dumps(res))
    name = f"results/tables/{args.game}_{args.clock}_{args.tag}"
    json.dump(res, open(name + ".json", "w"), indent=2)
    with open(name + "_trajs.jsonl", "w") as f:  # 给 make_gif 用
        for t in trajs:
            f.write(json.dumps({"seed": t["seed"], "score": t["score"], "executed": t["executed"],
                                "budgets": [s["budget"] for s in t["steps"]],
                                "missed": [s["missed"] for s in t["steps"]]}) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--lora", default=None)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--game", default="snake", choices=["freeway", "snake"])
    p.add_argument("--budget", default="learn")
    p.add_argument("--clock", default="token", choices=["token", "wall", "table"])
    p.add_argument("--tpot_ms", type=float, default=12.0)
    p.add_argument("--table", default="data/profiles/table.json")
    p.add_argument("--step_ms", type=int, default=4000)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--concurrency", type=int, default=1, help="wall 时钟评测要用 1，否则自己给自己加负载")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--tag", default="base")
    asyncio.run(main(p.parse_args()))
