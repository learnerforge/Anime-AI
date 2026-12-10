"""CLIP byte-level BPE, implemented directly from vocab.json + merges.txt.

Why not use transformers: the installed version's file-based CLIPTokenizer
registers only the two special tokens (len(tok) == 2), so every prompt encoded
to "<|startoftext|><|endoftext|>" and the text encoder produced identical
embeddings for every prompt. That failure is silent, and it made the whole
sampler look broken.

This is the reference algorithm: normalise, split with CLIP's regex, byte-level
BPE with end-of-word markers, ranked by merges.txt order. `decode()` round-trips
so correctness is checkable, not assumed.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata

__all__ = ["CLIPBPE", "bytes_to_unicode"]

PAT = re.compile(
    r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d"""
    r"""|[^\W\d_]+|\d|[^\s\w]|_""",
    re.IGNORECASE,
)


def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2/CLIP byte <-> printable-character map."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _pairs(word: tuple[str, ...]):
    prev = word[0]
    for ch in word[1:]:
        yield (prev, ch)
        prev = ch


class CLIPBPE:
    def __init__(self, vocab_path: str, merges_path: str, max_len: int = 77):
        with open(vocab_path, encoding="utf-8") as f:
            self.encoder: dict[str, int] = json.load(f)
        with open(merges_path, encoding="utf-8") as f:
            lines = f.read().split("\n")
        if lines and lines[0].startswith("#version"):
            lines = lines[1:]
        merges = [tuple(ln.split()) for ln in lines if ln and not ln.startswith("#")]
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.byte_encoder = bytes_to_unicode()
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bos = self.encoder["<|startoftext|>"]
        self.eos = self.encoder["<|endoftext|>"]
        self.max_len = max_len
        self.cache: dict[str, str] = {}
        unknown = [w for w in ("sunset", "girl", "anime") if f"{w}</w>" not in self.encoder]
        if unknown:
            raise ValueError(f"vocab does not look like CLIP: {unknown}")

    # ------------------------------------------------------------------ bpe
    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = set(_pairs(word))
        while True:
            ranked = [(self.ranks[p], p) for p in pairs if p in self.ranks]
            if not ranked:
                break
            _, bigram = min(ranked)
            first, second = bigram
            new: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new.extend(word[i:])
                    break
                new.extend(word[i:j])
                i = j
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new.append(first + second)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = tuple(new)
            if len(word) == 1:
                break
            pairs = set(_pairs(word))
        out = " ".join(word)
        self.cache[token] = out
        return out

    # --------------------------------------------------------------- encode
    def _normalise(self, text: str) -> str:
        text = html.unescape(text)
        text = unicodedata.normalize("NFKC", text)
        return re.sub(r"\s+", " ", text.lower()).strip()

    def encode_token(self, token: str) -> list[int]:
        bs = token.encode("utf-8")
        mapped = "".join(self.byte_encoder[b] for b in bs)
        return [self.encoder[piece] for piece in self.bpe(mapped).split(" ")
                if piece in self.encoder]

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        n = max_len or self.max_len
        ids = [self.bos]
        for tok in PAT.findall(self._normalise(text)):
            ids.extend(self.encode_token(tok))
            if len(ids) >= n - 1:
                break
        ids = ids[: n - 1]
        ids.append(self.eos)
        ids.extend([self.eos] * (n - len(ids)))
        return ids

    # --------------------------------------------------------------- decode
    def decode(self, ids: list[int]) -> str:
        """Inverse of encode(), for verification. Skips the special tokens."""
        keep = [int(i) for i in ids if int(i) not in (self.bos, self.eos)]
        text = "".join(self.decoder.get(i, "") for i in keep)
        text = text.replace("</w>", " ")
        rev = {v: k for k, v in self.byte_encoder.items()}
        out = bytearray()
        for ch in text:
            b = rev.get(ch)
            if b is not None:
                out.append(b)
            else:
                out.extend(ch.encode("utf-8"))
        return out.decode("utf-8", "replace").strip()
