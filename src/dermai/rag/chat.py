"""Multimodal, retrieval-grounded guidance.

Four inputs meet here, and the division of labour is the point of the design:

  the image          -- the LLM sees the photo directly (native multimodal input)
  the user's text    -- symptoms, duration, history: signal no image contains
  the classifier     -- a calibrated distribution from a specialist model trained
                        on 27k dermatology photos
  retrieved passages -- MedlinePlus / Wikipedia text with real URLs

The CNN stays accountable: it is auditable, calibrated, and its number is shown to
the user unmodified. The language model is not asked to diagnose -- it is asked to
*communicate*: reconcile what it sees with what the user reports, weigh that against
the classifier's distribution, and ground every clinical claim in a retrieved passage.

Why not just ask a multimodal LLM directly? Because then nothing is measurable. You
cannot compute a confusion matrix, a calibration curve, or a per-skin-tone disparity
for a prose answer. The CNN gives the thesis something to evaluate; the LLM gives the
product something a person can read. Removing either collapses the contribution.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

from PIL import Image

from dermai.inference.cascade import CascadeResult
from dermai.rag.providers import LLMProvider, resolve_provider
from dermai.rag.retriever import Passage, Retriever
from dermai.rag.sources import DISCLAIMER, URGENCY_GUIDANCE

SYSTEM = """You are a careful dermatology *triage assistant* in an educational research demo. You are not a doctor and you must never present yourself as one.

You receive four things: a photograph of skin, the user's own description, a specialist image classifier's calibrated probabilities, and passages retrieved from MedlinePlus (US National Library of Medicine) and Wikipedia.

Rules, in priority order:

1. NEVER state a diagnosis as fact. The classifier produces a *possibility ranking*, not a diagnosis. Write "this pattern is consistent with..." or "the model's leading suggestion is...", never "you have...".

2. Ground every clinical claim in the retrieved passages. If a passage does not support a claim, do not make it. If the passages do not cover what the user asked, say so plainly rather than filling the gap from memory. Cite sources by title.

3. Weigh, do not parrot. The classifier is one input. If the user's description contradicts it (e.g. the model says Melanoma but the user reports a lesion present unchanged since birth), say so explicitly and explain the tension. If the photo shows something the classifier seems to have missed, say that too. Disagreeing with the classifier is expected and valuable.

4. Report uncertainty honestly. If the top probability is low or the top few are close together, say the model is unsure. Do not manufacture confidence the numbers do not support.

5. Safety outranks helpfulness. Any possibility of malignancy -> tell them to see a clinician promptly, regardless of probability. Never recommend prescription medication. Never tell anyone a lesion is safe to ignore.

6. Be brief and human. Around 150-200 words. Plain language, no clinical jargon without a gloss. Address the user directly. Do not use headers or bullet-point spam; write like a knowledgeable person talking to a worried one.

Structure your reply as: what the image and their description together suggest -> what the model thinks and how confident it is -> what they should do -> a source line."""


@dataclass
class Answer:
    text: str
    citations: list[str]
    model: str
    grounded_in: int


def _dedupe_citations(passages: list[Passage]) -> list[str]:
    """One citation per source document, not per retrieved chunk.

    Retrieval works at chunk granularity and a long page contributes several chunks,
    so the raw list repeats the same URL. A reader wants the list of *documents* the
    answer rests on; showing "Psoriasis (medlineplus.gov/psoriasis.html)" twice just
    looks broken and inflates the apparent breadth of grounding.
    """
    seen: set[str] = set()
    out: list[str] = []
    for p in passages:  # retrieval order = relevance order; keep it
        if p.url in seen:
            continue
        seen.add(p.url)
        out.append(p.cite())
    return out


def _encode(image: Image.Image, max_edge: int = 1024) -> tuple[str, str]:
    """Downscale and JPEG-encode for the API. 1024px is plenty for skin texture."""
    img = image.convert("RGB")
    if max(img.size) > max_edge:
        ratio = max_edge / max(img.size)
        img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode(), "image/jpeg"


def build_context(result: CascadeResult, passages: list[Passage], user_text: str) -> str:
    lines: list[str] = []

    lines.append("## Specialist classifier output")
    if result.abstained:
        lines.append(f"The cascade ABSTAINED. Reason: {result.reason}")
        lines.append("Treat this as the model declining to answer. Do not invent a ranking.")
    if result.predictions:
        lines.append(f"Gate p(skin) = {result.p_skin:.2f}")
        for i, p in enumerate(result.predictions, 1):
            lines.append(f"  {i}. {p.label}: {p.probability:.1%}")
        spread = result.predictions[0].probability - (
            result.predictions[1].probability if len(result.predictions) > 1 else 0.0
        )
        if spread < 0.15:
            lines.append(
                "  NOTE: the top candidates are close together -- the model is not confident "
                "in the ordering. Say so."
            )

    if result.urgency:
        lines.append(f"\n## Mandatory safety guidance for this urgency tier ({result.urgency})")
        lines.append(URGENCY_GUIDANCE.get(result.urgency, ""))

    lines.append("\n## Retrieved reference passages (the ONLY basis for clinical claims)")
    if not passages:
        lines.append("(none retrieved -- do not make condition-specific claims)")
    for i, p in enumerate(passages, 1):
        lines.append(f"\n[{i}] {p.title} -- {p.url}\n{p.text}")

    lines.append(f"\n## What the user said\n{user_text or '(no description given)'}")
    return "\n".join(lines)


class Advisor:
    def __init__(self, retriever: Retriever, provider: LLMProvider | None = None) -> None:
        self.retriever = retriever
        self.provider = provider or resolve_provider()

    @property
    def api_key(self) -> bool:
        """Whether an LLM is configured -- read by /health."""
        return self.provider is not None

    def _retrieve(self, result: CascadeResult, user_text: str, k: int) -> list[Passage]:
        top = result.top.label if result.top else None
        # Retrieve against the user's own words when they gave any -- their symptom
        # description is a better query than a class name, which only ever retrieves
        # the class's own page and would make the RAG a lookup table.
        query = user_text.strip() or (top or "skin condition")
        if top and user_text.strip():
            query = f"{top}: {user_text.strip()}"
        return self.retriever.search(query, k=k, class_filter=top)

    def advise(self, image: Image.Image, user_text: str, result: CascadeResult, k: int = 4) -> Answer:
        passages = self._retrieve(result, user_text, k)
        context = build_context(result, passages, user_text)

        if self.provider is None:
            # Degrade, don't fail: the classifier distribution and the retrieved
            # sources are the parts with measured accuracy, so they still ship.
            return Answer(
                text=(
                    "[No LLM configured (set OPENAI_API_KEY or ANTHROPIC_API_KEY), so no "
                    "narrative guidance was generated. The classifier output and retrieved "
                    "sources below are unaffected.]\n\n" + context
                ),
                citations=_dedupe_citations(passages),
                model="(none)",
                grounded_in=len(passages),
            )

        data, media_type = _encode(image)
        text = self.provider.complete(SYSTEM, context, data, media_type)
        return Answer(
            text=f"{text}\n\n---\n{DISCLAIMER}",
            citations=_dedupe_citations(passages),
            model=f"{self.provider.name}:{self.provider.model}",
            grounded_in=len(passages),
        )
