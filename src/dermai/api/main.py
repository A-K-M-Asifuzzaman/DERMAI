"""FastAPI service exposing the cascade + retrieval-grounded guidance."""

from __future__ import annotations

import io
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from dermai.api.observability import METRICS, log_event, request_id, setup_logging, timed
from dermai.config import DATA_ROOT
from dermai.inference.cascade import Cascade
from dermai.rag.chat import Advisor
from dermai.rag.retriever import Retriever
from dermai.rag.sources import DISCLAIMER

logger = setup_logging()

MAX_UPLOAD_BYTES = 12 * 1024 * 1024

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not per request: the checkpoints are ~50MB and the
    # sentence-transformer encoder is slow to initialise.
    t0 = time.perf_counter()
    try:
        STATE["cascade"] = Cascade()
        log_event(logger, "cascade loaded", secs=round(time.perf_counter() - t0, 2))
    except FileNotFoundError as exc:
        # Serve anyway: /health must be able to report *why* it is unhealthy.
        STATE["cascade"] = None
        STATE["cascade_error"] = str(exc)
        log_event(logger, "cascade unavailable", error=str(exc))

    try:
        retriever = Retriever(DATA_ROOT / "kb" / "medlineplus.jsonl")
        STATE["advisor"] = Advisor(retriever)
        STATE["kb_chunks"] = len(retriever.chunks)
        log_event(logger, "retriever loaded", chunks=len(retriever.chunks))
    except Exception as exc:  # noqa: BLE001
        STATE["advisor"] = None
        STATE["retriever_error"] = str(exc)
        log_event(logger, "retriever unavailable", error=str(exc))

    yield
    STATE.clear()


app = FastAPI(
    title="DermAI Triage API",
    description="Cascaded skin-condition triage with retrieval-grounded guidance. "
    "Educational research demo -- not a medical device.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionOut(BaseModel):
    label: str
    probability: float


class AnalyseOut(BaseModel):
    request_id: str
    is_skin: bool
    p_skin: float
    abstained: bool
    reason: str | None = None
    urgency: str | None = None
    predictions: list[PredictionOut]
    guidance: str | None = None
    citations: list[str] = []
    disclaimer: str = DISCLAIMER
    timings_ms: dict[str, float] = {}


def _read_image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"image exceeds {MAX_UPLOAD_BYTES // 1024 // 1024}MB")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()  # force decode now so a corrupt file fails here, not mid-inference
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, f"could not decode image: {exc}") from exc


@app.get("/health")
def health() -> dict:
    """Liveness + readiness. Reports *which* component is down, not just a bool."""
    ready = STATE.get("cascade") is not None
    return {
        "status": "ok" if ready else "degraded",
        "cascade": "ready" if ready else STATE.get("cascade_error", "not loaded"),
        "retriever": (
            f"ready ({STATE.get('kb_chunks')} chunks)"
            if STATE.get("advisor")
            else STATE.get("retriever_error", "not loaded")
        ),
        "llm": "configured" if (STATE.get("advisor") and STATE["advisor"].api_key) else "no api key",
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics_prometheus() -> str:
    return METRICS.prometheus()


@app.get("/metrics.json")
def metrics_json() -> dict:
    return METRICS.snapshot()


class ExplainOut(BaseModel):
    request_id: str
    label: str
    overlay: str  # data: URI, Grad-CAM overlay on the model's view
    note: str


@app.post("/explain", response_model=ExplainOut)
async def explain(image: UploadFile = File(...), label: str = Form("")) -> ExplainOut:
    """Grad-CAM saliency overlay for a prediction. Shows what the classifier attended to.

    Separate from /analyse because it needs a backward pass (heavier) and the UI
    fetches it only when the user wants the explanation, not on every request.
    """
    import base64 as _b64
    import io as _io

    rid = request_id()
    cascade: Cascade | None = STATE.get("cascade")
    if cascade is None:
        raise HTTPException(503, f"model unavailable: {STATE.get('cascade_error')}")

    raw = await image.read()
    img = _read_image(raw)

    # Only explain skin images; the gate handles the rest.
    result = cascade.predict(img)
    if not result.is_skin:
        raise HTTPException(400, "gate rejected this image as non-skin; nothing to explain")

    target = label or (result.top.label if result.top else None)
    try:
        with timed("explain"):
            overlay = cascade.explain(img, target)
    except Exception as exc:  # noqa: BLE001
        METRICS.inc("explain_errors")
        log_event(logger, "explain failed", request_id=rid, error=str(exc))
        raise HTTPException(500, f"could not generate explanation: {exc}") from exc

    buf = _io.BytesIO()
    overlay.save(buf, format="JPEG", quality=88)
    data_uri = "data:image/jpeg;base64," + _b64.standard_b64encode(buf.getvalue()).decode()

    return ExplainOut(
        request_id=rid,
        label=target or "prediction",
        overlay=data_uri,
        note=(
            "Warmer regions are where the classifier attended when scoring this class. "
            "Attention on the lesion is reassuring; attention on a ruler, watermark or "
            "background would indicate a shortcut. Saliency shows where, not why."
        ),
    )


@app.post("/analyse", response_model=AnalyseOut)
async def analyse(
    image: UploadFile = File(...),
    symptoms: str = Form(""),
    explain: bool = Form(True),
) -> AnalyseOut:
    rid = request_id()
    METRICS.inc("requests_total")
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    cascade: Cascade | None = STATE.get("cascade")
    if cascade is None:
        METRICS.inc("errors")
        raise HTTPException(503, f"model unavailable: {STATE.get('cascade_error')}")

    raw = await image.read()
    img = _read_image(raw)

    t0 = time.perf_counter()
    with timed("cascade"):
        result = cascade.predict(img)
    timings["cascade"] = round((time.perf_counter() - t0) * 1000, 1)

    if not result.is_skin:
        METRICS.inc("gate_rejected")
    if result.abstained:
        METRICS.inc("abstained")
    if result.top:
        METRICS.record_prediction(result.top.label, result.top.probability, result.urgency)

    guidance, citations = None, []
    advisor: Advisor | None = STATE.get("advisor")
    # Skip the LLM entirely on a gate reject: there is nothing to reason about, and
    # calling it would burn a request to say "that's not skin" in more words.
    if explain and advisor and result.is_skin:
        t0 = time.perf_counter()
        try:
            with timed("advise"):
                answer = advisor.advise(img, symptoms, result)
            guidance, citations = answer.text, answer.citations
        except Exception as exc:  # noqa: BLE001
            # A downed LLM must not take the classifier with it -- the CNN result is
            # the part with measured accuracy, so it ships regardless.
            METRICS.inc("advise_errors")
            log_event(logger, "advisor failed", request_id=rid, error=str(exc))
            guidance = None
        timings["advise"] = round((time.perf_counter() - t0) * 1000, 1)

    timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)
    log_event(
        logger,
        "analysed",
        request_id=rid,
        is_skin=result.is_skin,
        p_skin=round(result.p_skin, 3),
        top=result.top.label if result.top else None,
        prob=round(result.top.probability, 3) if result.top else None,
        abstained=result.abstained,
        urgency=result.urgency,
        symptoms_len=len(symptoms),
        **{f"ms_{k}": v for k, v in timings.items()},
    )

    return AnalyseOut(
        request_id=rid,
        is_skin=result.is_skin,
        p_skin=result.p_skin,
        abstained=result.abstained,
        reason=result.reason,
        urgency=result.urgency,
        predictions=[PredictionOut(label=p.label, probability=p.probability) for p in result.predictions],
        guidance=guidance,
        citations=citations,
        timings_ms=timings,
    )
