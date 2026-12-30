"""Corpus-level translation metrics via sacreBLEU.

* chrF++ (character n-gram F-score with word bigrams) is the primary metric:
  it works well for morphologically rich languages such as Sinhala.
* spBLEU uses the FLORES-200 SentencePiece tokenizer so BLEU is comparable
  across languages; if that tokenizer cannot be downloaded we fall back to
  character-level BLEU and say so in the output.
"""
from __future__ import annotations

import sacrebleu


def score(hyps: list[str], refs: list[str]) -> dict:
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    try:
        bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="flores200").score
        bleu_name = "spBLEU"
    except Exception:  # noqa: BLE001
        bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="char").score
        bleu_name = "charBLEU"
    return {"chrF++": round(chrf, 2), bleu_name: round(bleu, 2), "n": len(hyps)}
