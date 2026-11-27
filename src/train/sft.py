"""LoRA SFT 冷启动，只对回答部分算 loss；训完把 LoRA 合并进底座保存，GRPO 直接拿它当底座。

python -m src.train.sft --data data/teacher/snake.jsonl data/teacher/freeway.jsonl
"""
import argparse
import json
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def encode(tok, prompt, response):
    p = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    p_ids = tok.encode(p, add_special_tokens=False)
    r_ids = tok.encode(response + "<|im_end|>", add_special_tokens=False)
    return p_ids + r_ids, [-100] * len(p_ids) + r_ids


def main(args):
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    data = [json.loads(l) for path in args.data for l in open(path)]
    print("samples:", len(data))
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(data)
        for i, d in enumerate(data):
            ids, labels = encode(tok, d["prompt"], d["response"])
            out = model(input_ids=torch.tensor([ids]).cuda(), labels=torch.tensor([labels]).cuda())
            (out.loss / args.accum).backward()
            if (i + 1) % args.accum == 0:
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    print(f"epoch {epoch} step {step} loss {out.loss.item():.4f}")

    model = model.merge_and_unload()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", default="checkpoints/sft_merged")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lora_r", type=int, default=16)
    main(p.parse_args())
