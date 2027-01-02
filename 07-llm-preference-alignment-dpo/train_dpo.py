"""DPO fine-tuning with LoRA (Rafailov et al., 2023).

DPO skips the separate reward model and RL loop of RLHF. For a prompt x with
preferred reply y_w and rejected reply y_l it minimises

    -log sigmoid( beta * [ (log pi(y_w|x) - log pi_ref(y_w|x)) - (log pi(y_l|x) - log pi_ref(y_l|x)) ] )

where pi_ref is the frozen starting model. With LoRA, pi_ref is simply the
same network with the adapters switched off, so only one copy is in memory.

python train_dpo.py --model Qwen/Qwen2.5-0.5B-Instruct --train-limit 12000 --out results/dpo
"""
from __future__ import annotations

import argparse
import json
import os
import time

# TRL's DPOTrainer refuses nn.DataParallel, which Trainer switches on when a process
# sees several GPUs (e.g. Kaggle "GPU T4 x2"). LoRA on a 0.5B model fits one T4, so
# use a single GPU unless the caller chose devices explicitly.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch  # noqa: E402  (must come after CUDA_VISIBLE_DEVICES is set)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", default="results/dpo")
    p.add_argument("--train-limit", type=int, default=12000)
    p.add_argument("--eval-limit", type=int, default=500)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-6 * 10, help="LoRA tolerates ~10x the full-FT DPO LR")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="tiny random model, offline (tests)")
    a = p.parse_args()

    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    if a.smoke:
        from tests.tiny import tiny_model_and_tokenizer, tiny_preferences
        model, tok = tiny_model_and_tokenizer()
        train, test = tiny_preferences(32), tiny_preferences(8)
        targets = ["q_proj", "v_proj"]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from dpo.data import load_hh
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
        train = load_hh("train", limit=a.train_limit)
        test = load_hh("test", limit=a.eval_limit)
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"train pairs {len(train):,} | eval pairs {len(test):,}", flush=True)

    cuda = torch.cuda.is_available()
    cfg = DPOConfig(
        output_dir=os.path.join(a.out, "trainer"), beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.accum, max_length=a.max_length, truncation_mode="keep_end",
        lr_scheduler_type="cosine", warmup_steps=0.05, logging_steps=10, eval_strategy="steps",
        eval_steps=max(10, int(len(train) * a.epochs / (a.batch_size * a.accum) / 4)),
        save_strategy="no", report_to="none", fp16=cuda, bf16=False, gradient_checkpointing=cuda,
        max_steps=4 if a.smoke else -1, seed=0)
    lora = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=test, processing_class=tok,
                         peft_config=lora)
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    metrics = trainer.evaluate()
    os.makedirs(a.out, exist_ok=True)
    trainer.model.save_pretrained(os.path.join(a.out, "adapter"))
    tok.save_pretrained(os.path.join(a.out, "adapter"))
    hist = [h for h in trainer.state.log_history]
    json.dump(hist, open(os.path.join(a.out, "log_history.json"), "w"), indent=2)
    summary = {"model": a.model, "beta": a.beta, "lr": a.lr, "train_pairs": len(train), "train_minutes": minutes,
               **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
