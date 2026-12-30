"""Answer generation with a small instruction-tuned LLM (default Qwen2.5-1.5B-Instruct)."""
from __future__ import annotations

import torch

SYSTEM = ("You answer questions using ONLY the numbered context passages. "
          "Cite the passages you used like [1] or [2]. If the context does not contain the answer, "
          "reply exactly: I don't know based on the provided documents. Keep answers short.")


def build_messages(question: str, passages: list[str] | None) -> list[dict]:
    if passages is None:                                   # closed-book baseline
        return [{"role": "system", "content": "Answer the question briefly."},
                {"role": "user", "content": question}]
    ctx = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]


class Generator:
    def __init__(self, name: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, batch_messages: list[list[dict]], max_new_tokens: int = 128) -> list[str]:
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return [t.strip() for t in self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
