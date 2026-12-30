"""Pre-trained NLLB-200 baseline (Costa-jussa et al., 2022) and helpers.

``facebook/nllb-200-distilled-600M`` covers 200 languages including Sinhala
(``sin_Sinh``). Model weights are CC-BY-NC-4.0: fine for research and
portfolio use, not for commercial deployment.
"""
from __future__ import annotations

import torch

CODES = {"en": "eng_Latn", "si": "sin_Sinh"}
DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"


def load(model_name: str = DEFAULT_MODEL, lora_dir: str | None = None, device=None, dtype=None):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype)
    if lora_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_dir).merge_and_unload()
    return model.to(device).eval(), tok


@torch.no_grad()
def translate(model, tok, texts, src: str, tgt: str, beam: int = 4, batch_size: int = 16, max_new_tokens: int = 200):
    tok.src_lang = CODES[src]
    bos = tok.convert_tokens_to_ids(CODES[tgt])
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                  max_length=256).to(model.device)
        gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=beam, max_new_tokens=max_new_tokens)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out
