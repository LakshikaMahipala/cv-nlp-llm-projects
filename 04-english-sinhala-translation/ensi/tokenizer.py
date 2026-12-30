"""Joint English+Sinhala SentencePiece tokenizer with language tags.

One shared vocabulary lets the encoder and decoder share embeddings and lets
one model translate in both directions: the source sentence is prefixed with
the *target* language tag (<2si> or <2en>), the approach used by Google's
multilingual NMT (Johnson et al., 2017).
"""
from __future__ import annotations

import io

import sentencepiece as spm

PAD, UNK, BOS, EOS = 0, 1, 2, 3
LANG_TAGS = ["<2en>", "<2si>"]


def train_spm(sentences, model_prefix: str, vocab_size: int = 16000, model_type: str = "unigram"):
    """Train on an iterable of strings and write <prefix>.model / .vocab."""
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences), model_prefix=model_prefix, vocab_size=vocab_size,
        model_type=model_type, character_coverage=1.0,  # keep every Sinhala character
        # Text is already NFC-normalised by ensi.text.normalize; "identity" stops
        # SentencePiece from re-normalising (NFKC rules may touch ZWJ sequences).
        normalization_rule_name="identity",
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS, user_defined_symbols=LANG_TAGS,
        input_sentence_size=2_000_000, shuffle_input_sentence=True, num_threads=4,
        hard_vocab_limit=False, minloglevel=2)
    return Tokenizer(model_prefix + ".model")


class Tokenizer:
    def __init__(self, path: str):
        self.sp = spm.SentencePieceProcessor(model_file=path)
        self.path = path
        self.tag_id = {t: self.sp.piece_to_id(t) for t in LANG_TAGS}

    def __len__(self):
        return self.sp.get_piece_size()

    def encode_src(self, text: str, tgt_lang: str, max_len: int = 256) -> list[int]:
        return [self.tag_id[f"<2{tgt_lang}>"]] + self.sp.encode(text)[: max_len - 2] + [EOS]

    def encode_tgt(self, text: str, max_len: int = 256) -> list[int]:
        return [BOS] + self.sp.encode(text)[: max_len - 2] + [EOS]

    def decode(self, ids) -> str:
        ids = [i for i in ids if i not in (PAD, BOS, EOS)]
        if EOS in ids:
            ids = ids[: ids.index(EOS)]
        return self.sp.decode(ids)
