"""调 vLLM 的 OpenAI 接口：输入 token id，返回生成的 token id、logprob、耗时；LoRA 热加载。

vLLM 启动方式见 scripts/serve.sh（要开 --enable-lora 和 VLLM_ALLOW_RUNTIME_LORA_UPDATING）。
"""
import time

import httpx
from openai import AsyncOpenAI


class VLLMClient:
    def __init__(self, port=8000):
        self.url = f"http://localhost:{port}/v1"
        self.client = AsyncOpenAI(base_url=self.url, api_key="none", timeout=600)

    async def generate(self, model, prompt_ids, max_tokens, stop, temperature=1.0):
        t0 = time.time()
        r = await self.client.completions.create(
            model=model, prompt=prompt_ids, max_tokens=max_tokens,
            temperature=temperature, stop=stop, logprobs=1,
            extra_body={"return_tokens_as_token_ids": True,
                        "include_stop_str_in_output": True,
                        "skip_special_tokens": False},
        )
        c = r.choices[0]
        ids = [int(t.split(":")[1]) for t in c.logprobs.tokens]  # 形如 "token_id:123"
        return {"text": c.text, "ids": ids, "logp": c.logprobs.token_logprobs,
                "wall_ms": (time.time() - t0) * 1000}

    async def load_lora(self, name, path):
        async with httpx.AsyncClient(timeout=600) as h:
            r = await h.post(f"{self.url}/load_lora_adapter", json={"lora_name": name, "lora_path": path})
            print("load lora", name, r.status_code, r.text[:200])

    async def unload_lora(self, name):
        async with httpx.AsyncClient(timeout=600) as h:
            await h.post(f"{self.url}/unload_lora_adapter", json={"lora_name": name})
