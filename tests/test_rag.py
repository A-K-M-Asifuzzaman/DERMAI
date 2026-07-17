"""Tests for knowledge-base construction and retrieval.

The relevance filter and the chunker are the two places where a silent bug degrades
every downstream answer without ever raising: a noisy corpus retrieves confidently
wrong passages, and a chunk split mid-qualifier turns "see a doctor if it bleeds"
into "see a doctor" plus an orphan.
"""

from __future__ import annotations

from dermai.rag.build_kb import chunk_text
from dermai.rag.retriever import BM25, _tokenise
from dermai.rag.sources import CLASS_QUERIES, URGENCY_GUIDANCE, WIKI_GAPS
from dermai.data.taxonomy import URGENCY, merged_labels


class TestSources:
    def test_every_class_has_at_least_one_source_query(self):
        """A class with no query retrieves nothing and the advisor has to improvise."""
        covered = set(CLASS_QUERIES) | set(WIKI_GAPS)
        expected = set(merged_labels()) | {"Healthy"}
        assert expected <= covered, f"no KB source for: {expected - covered}"

    def test_every_urgency_tier_has_guidance_text(self):
        tiers = set(URGENCY.values())
        assert tiers <= set(URGENCY_GUIDANCE), f"no guidance for: {tiers - set(URGENCY_GUIDANCE)}"

    def test_urgent_guidance_tells_the_user_to_see_a_doctor(self):
        # The safety floor is static text, not model output, precisely so it can be
        # asserted. If this ever fails, the malignant path has lost its safety net.
        for tier in ("urgent", "see-clinician"):
            assert "doctor" in URGENCY_GUIDANCE[tier].lower()

    def test_wiki_gap_classes_are_real_classes(self):
        assert set(WIKI_GAPS) <= set(merged_labels())


class TestChunking:
    def test_short_text_stays_one_chunk(self):
        assert len(chunk_text("A short paragraph.")) == 1

    def test_long_text_is_split(self):
        text = "\n\n".join([f"Paragraph {i}. " + "word " * 60 for i in range(8)])
        chunks = chunk_text(text, target=500)
        assert len(chunks) > 1

    def test_chunks_respect_the_target_size_loosely(self):
        text = "\n\n".join(["x " * 100 for _ in range(10)])
        for c in chunk_text(text, target=400, overlap=0):
            # A single oversized paragraph is never split mid-sentence, so the bound
            # is soft -- but nothing should run away to many multiples of target.
            assert len(c) < 400 * 3

    def test_no_content_is_dropped(self):
        paras = [f"unique-token-{i} " + "filler " * 30 for i in range(6)]
        chunks = chunk_text("\n\n".join(paras), target=300, overlap=0)
        joined = " ".join(chunks)
        for i in range(6):
            assert f"unique-token-{i}" in joined

    def test_empty_input(self):
        assert chunk_text("") == []


class TestBM25:
    def _corpus(self):
        docs = [
            "molluscum contagiosum is a viral skin infection causing small firm bumps",
            "pubic lice are tiny insects that live in coarse body hair",
            "melanoma is the most serious type of skin cancer and can spread",
            "eczema causes dry itchy inflamed skin often behind the knees",
        ]
        return BM25([_tokenise(d) for d in docs]), docs

    def test_exact_rare_term_ranks_its_own_document_first(self):
        """The reason BM25 is in the hybrid at all.

        A dense-only retriever put 'molluscum contagiosum' next to Pubic Lice; rare
        clinical tokens are exactly where lexical match beats embeddings.
        """
        bm25, docs = self._corpus()
        scores = bm25.scores(_tokenise("molluscum contagiosum"))
        assert scores.argmax() == 0

    def test_unseen_term_scores_zero_everywhere(self):
        bm25, _ = self._corpus()
        assert bm25.scores(_tokenise("xyzzy")).sum() == 0.0

    def test_common_word_does_not_dominate(self):
        # "skin" appears in 3 of 4 docs, so IDF should keep it from deciding the rank.
        bm25, _ = self._corpus()
        common = bm25.scores(_tokenise("skin")).max()
        rare = bm25.scores(_tokenise("molluscum")).max()
        assert rare > common

    def test_tokeniser_lowercases_and_strips_punctuation(self):
        assert _tokenise("Molluscum, Contagiosum!") == ["molluscum", "contagiosum"]
