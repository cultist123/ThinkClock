"""一步怎么生成，一局怎么玩。

一步分三段生成（都在同一串 token 上接着写）：
  1. 选档位：生成到 </budget>（budget 固定时直接把 <budget>N</budget> 拼进去）
  2. 在档位内想 + 出动作：最多 N + 10 个 token，生成到 </action>
  3. 超出档位还没出动作：补上 </think><action>，再生成几个 token
拼进去的 token 不是模型生成的，mask = 0，不参与训练。
"""
import asyncio

from .parse import parse_budget, parse_action, force_suffix
from ..envs.freeway import ACTIONS as FREEWAY_ACTIONS
from ..envs.snake import ACTIONS as SNAKE_ACTIONS


async def act(client, tok, model, prompt, budget_mode="learn", temperature=1.0):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(text, add_special_tokens=False)
    prompt_len = len(ids)
    resp = {"ids": [], "logp": [], "mask": [], "text": "", "n_tokens": 0, "n_calls": 0, "wall_ms": 0.0}

    def add_generated(out):
        ids.extend(out["ids"])
        resp["ids"] += out["ids"]
        resp["logp"] += out["logp"]
        resp["mask"] += [1] * len(out["ids"])
        resp["text"] += out["text"]
        resp["n_tokens"] += len(out["ids"])
        resp["n_calls"] += 1
        resp["wall_ms"] += out["wall_ms"]

    def add_forced(s):
        f = tok.encode(s, add_special_tokens=False)
        ids.extend(f)
        resp["ids"] += f
        resp["logp"] += [0.0] * len(f)
        resp["mask"] += [0] * len(f)
        resp["text"] += s

    if budget_mode == "learn":
        add_generated(await client.generate(model, ids, 8, ["</budget>"], temperature))
        budget = parse_budget(resp["text"])
    else:
        budget = int(budget_mode)
        add_forced(f"<budget>{budget}</budget>")

    add_generated(await client.generate(model, ids, budget + 10, ["</action>"], temperature))
    if "</action>" not in resp["text"]:
        add_forced(force_suffix(resp["text"]))
        add_generated(await client.generate(model, ids, 4, ["</action>"], temperature))

    resp.update(prompt_ids=ids[:prompt_len], budget=budget, prompt=prompt)
    return resp


async def run_episode(client, tok, model, env, seed, budget_mode="learn", temperature=1.0):
    actions = FREEWAY_ACTIONS if env.name == "freeway" else SNAKE_ACTIONS
    prompt = env.reset(seed)
    steps = []
    while not env.done():
        r = await act(client, tok, model, prompt, budget_mode, temperature)
        r["action"] = parse_action(r["text"], actions)
        r.update(env.step(r["action"], r["n_tokens"], r["n_calls"], r["wall_ms"]))
        steps.append(r)
        if not env.done():
            prompt = env.prompt()
    return {"seed": seed, "score": env.score(), "steps": steps, "executed": env.executed}


async def run_group(client, tok, model, make_env, seed, group_size, sem, budget_mode="learn", temperature=1.0):
    """同一个种子跑 group_size 局，GRPO 在组内比较。sem 限制同时在跑的局数。"""
    async def one():
        async with sem:
            return await run_episode(client, tok, model, make_env(), seed, budget_mode, temperature)
    return await asyncio.gather(*[one() for _ in range(group_size)])


def summarize(trajs):
    steps = [s for t in trajs for s in t["steps"]]
    n = max(len(steps), 1)
    tiers = {}
    for s in steps:
        tiers[s["budget"]] = tiers.get(s["budget"], 0) + 1
    return {
        "episodes": len(trajs),
        "score": sum(t["score"] for t in trajs) / max(len(trajs), 1),
        "think_tokens": sum(s["n_tokens"] for s in steps) / n,
        "timeout_rate": sum(s["missed"] > 0 for s in steps) / n,
        "tiers": {k: round(v / n, 3) for k, v in sorted(tiers.items())},
    }
