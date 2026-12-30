"""Compare the base model and the DPO model on held-out HH-RLHF prompts.

For each prompt both models write a reply (greedy decoding). An independent
reward model - OpenAssistant/reward-model-deberta-v3-large-v2, trained on
human preference data and never seen by our training - scores each reply.

Reported: mean reward, DPO win-rate vs base (ties = half), and mean reply
length (DPO is known to make replies longer; a win that only comes from
length is worth knowing about).

python evaluate_dpo.py --adapter results/dpo/adapter --n 200
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

RM_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=200, batch_size=8):
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), batch_size):
        texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]


def flatten(prompt):
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in prompt)


class RewardModel:
    def __init__(self, name=RM_NAME, device="cpu"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()

    @torch.no_grad()
    def __call__(self, prompts, replies, batch_size=16):
        scores = []
        for i in range(0, len(prompts), batch_size):
            enc = self.tok([flatten(p) for p in prompts[i:i + batch_size]], replies[i:i + batch_size],
                           return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.model.device)
            scores += self.model(**enc).logits[:, 0].float().cpu().tolist()
        return np.array(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--adapter", default="results/dpo/adapter")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--out", default="results/eval")
    a = p.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dpo.data import load_hh

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts = list(load_hh("test", limit=a.n, seed=123)["prompt"])

    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(dev).eval()
    base_replies = generate(base, tok, prompts)
    dpo = PeftModel.from_pretrained(base, a.adapter).merge_and_unload().eval()
    dpo_replies = generate(dpo, tok, prompts)
    del base, dpo
    if dev == "cuda":
        torch.cuda.empty_cache()

    rm = RewardModel(device=dev)
    rb, rd = rm(prompts, base_replies), rm(prompts, dpo_replies)
    win = float(np.mean((rd > rb) + 0.5 * (rd == rb)) * 100)
    lb = float(np.mean([len(r.split()) for r in base_replies]))
    ld = float(np.mean([len(r.split()) for r in dpo_replies]))
    # bootstrap 95% CI for the win rate
    rng = np.random.default_rng(0)
    w = (rd > rb) + 0.5 * (rd == rb)
    boots = [w[rng.integers(0, len(w), len(w))].mean() * 100 for _ in range(2000)]
    summary = {"n_prompts": len(prompts), "reward_model": RM_NAME, "base_mean_reward": float(rb.mean()),
               "dpo_mean_reward": float(rd.mean()), "dpo_win_rate": win,
               "win_rate_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               "base_mean_words": lb, "dpo_mean_words": ld}
    os.makedirs(a.out, exist_ok=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    with open(os.path.join(a.out, "samples.jsonl"), "w") as f:
        for pr, b, d, sb, sd in zip(prompts, base_replies, dpo_replies, rb, rd):
            f.write(json.dumps({"prompt": pr, "base": b, "dpo": d, "base_reward": float(sb), "dpo_reward": float(sd)},
                               ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
