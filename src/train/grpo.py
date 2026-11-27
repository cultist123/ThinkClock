"""GRPO：同种子分组、减均值算优势、加 KL、更新 LoRA。

- 优势 A = R - 组均值（Dr. GRPO：不除标准差）
- 一局里每一步的回答都用这局的 A
- 参考模型 = 关掉 LoRA 的底座（如果先做了 SFT，底座就是合并后的 SFT 模型）
- old logp 用 vLLM 采样时返回的，异步时数据落后几个版本也能用重要性比修正

loss = -min(ρA, clip(ρ, 1-0.2, 1+0.28) A) + β * KL(k3)，按 token 平均
"""
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM


class GRPOTrainer:
    def __init__(self, model_path, lr=5e-6, beta=0.04, steps_per_ep=16,
                 clip_low=0.2, clip_high=0.28, lora_r=16):
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda()
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        self.model = get_peft_model(model, cfg)
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        self.beta, self.steps_per_ep = beta, steps_per_ep
        self.clip_low, self.clip_high = clip_low, clip_high

    def token_logp(self, ids, n_resp):
        logits = self.model(torch.tensor([ids], device="cuda")).logits[0, -n_resp - 1:-1].float()
        target = torch.tensor(ids[-n_resp:], device="cuda")
        return torch.log_softmax(logits, -1).gather(1, target[:, None])[:, 0]

    def make_samples(self, groups):
        samples = []
        for g in groups:
            mean = sum(t["score"] for t in g) / len(g)
            for t in g:
                adv = t["score"] - mean
                if adv == 0 or not t["steps"]:
                    continue
                steps = t["steps"]
                if self.steps_per_ep and len(steps) > self.steps_per_ep:  # 均匀取
                    idx = [int(i * len(steps) / self.steps_per_ep) for i in range(self.steps_per_ep)]
                    steps = [steps[i] for i in idx]
                samples += [(s, adv) for s in steps]
        random.shuffle(samples)
        return samples

    def step(self, groups):
        samples = self.make_samples(groups)
        if not samples:
            return {"n_samples": 0}
        n_tok = sum(sum(s["mask"]) for s, _ in samples)
        kl_sum, clip_sum = 0.0, 0.0
        self.model.train()
        for s, adv in samples:
            ids = s["prompt_ids"] + s["ids"]
            n = len(s["ids"])
            mask = torch.tensor(s["mask"], device="cuda", dtype=torch.float)
            old = torch.tensor(s["logp"], device="cuda")
            new = self.token_logp(ids, n)
            with torch.no_grad(), self.model.disable_adapter():
                ref = self.token_logp(ids, n)
            ratio = torch.exp(new - old)
            clipped = torch.clamp(ratio, 1 - self.clip_low, 1 + self.clip_high)
            pg = -torch.min(ratio * adv, clipped * adv)
            kl = torch.exp(ref - new) - (ref - new) - 1
            loss = ((pg + self.beta * kl) * mask).sum() / n_tok
            loss.backward()
            kl_sum += (kl * mask).sum().item()
            clip_sum += ((ratio != clipped).float() * mask).sum().item()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad()
        return {"n_samples": len(samples), "kl": kl_sum / n_tok, "clip_frac": clip_sum / n_tok}

    def save(self, path):
        self.model.save_pretrained(path)
