"""异步训练循环：rollout 一直在后台跑，凑够一轮的组就训练。

- 每个 worker 不停地跑「一组」（同种子 group_size 局），跑完放进队列，不用等别的组
- 训练放到线程里，训练期间 rollout 照常进行
- 每组记下是用哪个版本的权重采的，落后超过 --max_stale 个版本就丢掉

python -m src.rollout.async_rollout --game snake --clock token
"""
import asyncio
import os
import time

from transformers import AutoTokenizer

from .common import base_args, env_factory, train_seed, log
from .vllm_client import VLLMClient
from ..agents.agent import run_group, summarize
from ..train.grpo import GRPOTrainer


async def worker(state, queue, client, tok, make_env, sem, args):
    while True:
        version, model = state["version"], state["model"]
        try:
            group = await run_group(client, tok, model, make_env, train_seed(), args.group_size, sem)
        except Exception as e:  # 旧 LoRA 被卸载时，在跑的请求会报错，丢掉这组重来
            print("worker error:", e)
            continue
        await queue.put((version, group))


async def main(args):
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    client = VLLMClient(args.port)
    trainer = GRPOTrainer(args.model, args.lr, args.beta, args.steps_per_ep)
    make_env = env_factory(args)
    sem = asyncio.Semaphore(args.concurrency)
    state = {"version": 0, "model": args.model}
    queue = asyncio.Queue()
    workers = [asyncio.create_task(worker(state, queue, client, tok, make_env, sem, args))
               for _ in range(args.workers)]

    t_last = time.time()
    for r in range(args.rounds):
        t0 = time.time()
        groups, dropped = [], 0
        while len(groups) < args.groups:
            version, g = await queue.get()
            if state["version"] - version > args.max_stale:
                dropped += 1
                continue
            groups.append(g)
        t1 = time.time()
        stats = await asyncio.to_thread(trainer.step, groups)  # 训练时 worker 继续采样
        t2 = time.time()
        path = os.path.abspath(f"{args.out}/round_{r}")
        trainer.save(path)
        await client.load_lora(f"r{r}", path)
        if r > 1:
            await client.unload_lora(f"r{r - 2}")  # 落后 1 个版本的还可能在用
        state["version"], state["model"] = r + 1, f"r{r}"
        t3 = time.time()

        trajs = [t for g in groups for t in g]
        log(f"{args.out}/log.jsonl", {
            "round": r, **summarize(trajs), **stats, "dropped_groups": dropped,
            "wait_s": t1 - t0, "train_s": t2 - t1, "reload_s": t3 - t2,
            "episodes_per_h": len(trajs) / (t3 - t_last) * 3600,
        })
        t_last = t3

    for w in workers:
        w.cancel()


if __name__ == "__main__":
    p = base_args()
    p.add_argument("--workers", type=int, default=8, help="同时在跑的组数")
    p.add_argument("--max_stale", type=int, default=1)
    asyncio.run(main(p.parse_args()))
