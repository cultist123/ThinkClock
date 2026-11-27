"""压测 vLLM：不同并发 x 不同生成长度，记录每个请求的 TTFT、总耗时、token 数，存成 csv。

prompt 用真实的游戏 prompt。--no_cache 会在 prompt 前加随机串，让前缀缓存命中不了。

python -m src.serving.profile_vllm --out data/profiles/cache_on.csv
python -m src.serving.profile_vllm --no_cache --out data/profiles/cache_off.csv
"""
import argparse
import asyncio
import csv
import random
import time

from openai import AsyncOpenAI

from ..envs.clocks import TokenClock
from ..envs.realtime_env import RealtimeEnv


async def one_request(client, model, prompt, n):
    t0 = time.time()
    ttft, usage = None, None
    stream = await client.completions.create(
        model=model, prompt=prompt, max_tokens=n, temperature=1.0, stream=True,
        stream_options={"include_usage": True}, extra_body={"ignore_eos": True})
    async for chunk in stream:
        if ttft is None and chunk.choices and chunk.choices[0].text:
            ttft = time.time() - t0
        if chunk.usage:
            usage = chunk.usage
    total = time.time() - t0
    return {"ttft_ms": (ttft or total) * 1000, "total_ms": total * 1000,
            "n_tokens": usage.completion_tokens, "prompt_tokens": usage.prompt_tokens}


async def main(args):
    client = AsyncOpenAI(base_url=f"http://localhost:{args.port}/v1", api_key="none", timeout=600)
    env = RealtimeEnv("snake", TokenClock(12.0))
    base_prompt = env.reset(0)
    rows = []
    for c in args.concurrency:
        for n in args.gen_len:
            async def worker():
                out = []
                for _ in range(args.reps):
                    prompt = (f"[{random.random()}]\n" if args.no_cache else "") + base_prompt
                    out.append(await one_request(client, args.model, prompt, n))
                return out
            results = await asyncio.gather(*[worker() for _ in range(c)])
            for r in sum(results, []):
                rows.append({"concurrency": c, "gen_len": n, **r})
            last = rows[-1]
            print(f"c={c} n={n} ttft={last['ttft_ms']:.0f}ms total={last['total_ms']:.0f}ms")
    with open(args.out, "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("saved", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--gen_len", type=int, nargs="+", default=[16, 256, 1024])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--out", default="data/profiles/cache_on.csv")
    asyncio.run(main(p.parse_args()))
