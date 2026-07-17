"""Hybrid retrieval over the MedlinePlus knowledge base.

Design notes
------------
Dense-only retrieval is the reflex choice and it is wrong here. Dermatology queries
carry rare, high-signal tokens -- "molluscum", "Auspitz", "Nikolsky", a drug name --
where exact lexical match beats semantic similarity, and an embedding model that
never saw those tokens in training will happily retrieve a plausible neighbour
instead. BM25 catches those. Conversely, a user typing "itchy red patches behind my
knees" shares almost no vocabulary with the eczema page but is semantically adjacent,
which is where dense wins. So: run both and fuse.

Fusion is Reciprocal Rank Fusion, which combines rankings without needing the two
scorers' scales to be comparable -- BM25 scores are unbounded and cosine scores are
in [-1, 1], so score-level fusion would need calibration that RRF makes unnecessary.

Every result carries its title and URL. The assistant may only assert what appears
in a retrieved chunk, so retrieval provenance is the audit trail for the whole
answer, not a nice-to-have.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Passage:
    text: str
    title: str
    url: str
    classes: list[str]
    score: float = 0.0

    def cite(self) -> str:
        return f"{self.title} ({self.url})"


def _tokenise(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Minimal BM25 Okapi. The corpus is ~260 chunks; a library would be overkill."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = docs
        self.n = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.n, 1)
        self.tf = [Counter(d) for d in docs]
        df = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {
            t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in query:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                )
            out[i] = s
        return out


class Retriever:
    def __init__(self, kb_path: Path, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.chunks = [json.loads(line) for line in open(kb_path)]
        self.texts = [c["text"] for c in self.chunks]
        self.bm25 = BM25([_tokenise(t) for t in self.texts])

        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        self.encoder = SentenceTransformer(model_name)
        # Titles are prepended so the topic name is part of the embedded signal --
        # chunks deep inside a page often never repeat the condition's name.
        self.emb = self.encoder.encode(
            [f"{c['title']}. {c['text']}" for c in self.chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def search(
        self, query: str, k: int = 5, class_filter: str | None = None, rrf_k: int = 60
    ) -> list[Passage]:
        idx = np.arange(len(self.chunks))
        if class_filter:
            # Soft prior, not a hard gate: the classifier may be wrong, and the user's
            # text may be about something else entirely. We restrict only when the
            # class actually has coverage in the KB.
            mask = np.array([class_filter in c["classes"] for c in self.chunks])
            if mask.sum() >= k:
                idx = idx[mask]

        q_dense = self.encoder.encode([query], normalize_embeddings=True)[0]
        dense = self.emb[idx] @ q_dense
        lexical = self.bm25.scores(_tokenise(query))[idx]

        # RRF: rank-based, so the two scales never have to be reconciled.
        dense_rank = np.argsort(np.argsort(-dense))
        lex_rank = np.argsort(np.argsort(-lexical))
        fused = 1.0 / (rrf_k + dense_rank + 1) + 1.0 / (rrf_k + lex_rank + 1)

        order = np.argsort(-fused)[:k]
        out = []
        for o in order:
            c = self.chunks[idx[o]]
            out.append(
                Passage(
                    text=c["text"],
                    title=c["title"],
                    url=c["url"],
                    classes=c["classes"],
                    score=float(fused[o]),
                )
            )
        return out
