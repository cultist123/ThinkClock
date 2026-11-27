"""后台负载：保持 --concurrency 个请求一直在跑，用来模拟「服务很忙」。

和评测同时开：
python -m src.serving.load_gen --concurrency 32 &
python -m src.eval.evaluate --clock wall ...
"""
import argparse
import asyncio
import random

from openai import AsyncOpenAI


async def worker(client, model):
    while True:
        await client.completions.create(
            model=model, prompt=f"Write a long story. {random.random()}",
            max_tokens=random.choice([128, 256, 512]), extra_body={"ignore_eos": True})


async def main(args):
    client = AsyncOpenAI(base_url=f"http://localhost:{args.port}/v1", api_key="none", timeout=600)
    print(f"load: {args.concurrency} concurrent requests")
    await asyncio.gather(*[worker(client, args.model) for _ in range(args.concurrency)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--concurrency", type=int, default=32)
    asyncio.run(main(p.parse_args()))
