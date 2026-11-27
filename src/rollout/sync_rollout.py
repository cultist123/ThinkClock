"""同步训练循环：所有局跑完 → 训练 → 换权重，记录每轮各环节耗时。

python -m src.rollout.sync_rollout --game snake --clock token
--concurrency 1 就是一局一局跑（最慢的对照）。
"""
import asyncio
import os
import time

from transformers import AutoTokenizer

from .common import base_args, env_factory, train_seed, log
from .vllm_client import VLLMClient
from ..agents.agent import run_group, summarize
from ..train.grpo import GRPOTrainer


async def main(args):
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    client = VLLMClient(args.port)
    trainer = GRPOTrainer(args.model, args.lr, args.beta, args.steps_per_ep)
    make_env = env_factory(args)
    sem = asyncio.Semaphore(args.concurrency)
    model_name = args.model

    for r in range(args.rounds):
        t0 = time.time()
        groups = await asyncio.gather(*[
            run_group(client, tok, model_name, make_env, train_seed(), args.group_size, sem)
            for _ in range(args.groups)])
        t1 = time.time()
        stats = trainer.step(groups)
        t2 = time.time()
        path = os.path.abspath(f"{args.out}/round_{r}")
        trainer.save(path)
        await client.load_lora(f"r{r}", path)
        if r > 0:
            await client.unload_lora(f"r{r - 1}")
        model_name = f"r{r}"
        t3 = time.time()

        trajs = [t for g in groups for t in g]
        log(f"{args.out}/log.jsonl", {
            "round": r, **summarize(trajs), **stats,
            "rollout_s": t1 - t0, "train_s": t2 - t1, "reload_s": t3 - t2,
            "rollout_frac": (t1 - t0) / (t3 - t0),
            "episodes_per_h": len(trajs) / (t3 - t0) * 3600,
        })


if __name__ == "__main__":
    asyncio.run(main(base_args().parse_args()))
