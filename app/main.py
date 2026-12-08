import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.database import (
    create_inaccurate_translation_report,
    get_recent_translations,
    init_db,
    log_translation,
    update_feedback,
)
from app.model_service import translator_service

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

SUPPORTED_SOURCE_LANGS = {"bcl-south", "bcl_south", "bcl"}
SUPPORTED_TARGET_LANGS = {"tgl_latn", "tgl", "tl"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    translator_service.load()
    yield


app = FastAPI(
    title="Southern Catanduanes Bikol-to-Tagalog NMT System",
    version="1.0.0",
    lifespan=lifespan,
)


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    num_beams: int = Field(default=4, ge=1, le=8)


class TranslateV1Request(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=1000)
    source_lang: str = Field(default="bcl-south", min_length=2, max_length=32)
    target_lang: str = Field(default="tgl_Latn", min_length=2, max_length=32)


class FeedbackRequest(BaseModel):
    translation_id: int = Field(..., ge=1)
    rating: int = Field(..., ge=1, le=5)
    feedback_note: Optional[str] = Field(default=None, max_length=300)


class InaccurateTranslationReportRequest(BaseModel):
    translation_id: int = Field(..., ge=1)
    problem_description: str = Field(..., min_length=1, max_length=1000)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "health": translator_service.health_info(),
        },
    )


@app.get("/api/health")
async def health():
    return translator_service.health_info()


@app.post("/api/v1/translate")
async def translate_v1(payload: TranslateV1Request):
    clean_text = payload.source_text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="source_text cannot be empty or whitespace only.")

    src_norm = payload.source_lang.strip().lower()
    tgt_norm = payload.target_lang.strip().lower()
    if src_norm not in SUPPORTED_SOURCE_LANGS or tgt_norm not in SUPPORTED_TARGET_LANGS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported language direction: {payload.source_lang} -> {payload.target_lang}. "
                "Supported direction is bcl-south -> tgl_Latn."
            ),
        )

    try:
        result = translator_service.translate(clean_text, num_beams=4)
        record_id = log_translation(
            source_text=result["source_text"],
            translated_text=result["translated_text"],
            num_beams=result["num_beams"],
            latency_ms=result["latency_ms"],
            peak_vram_mb=result["peak_vram_mb"],
        )
        return {
            "status": "success",
            "id": record_id,
            "source_text": result["source_text"],
            "translated_text": result["translated_text"],
            "confidence_score": result["confidence_score"],
            "inference_latency_ms": result["latency_ms"],
        }
    except Exception as exc:
        logger.exception("Unexpected error in /api/v1/translate")
        raise HTTPException(status_code=500, detail="Translation failed.") from exc


@app.post("/api/translate")
async def translate_text(payload: TranslateRequest):
    clean_text = payload.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    try:
        result = translator_service.translate(clean_text, num_beams=payload.num_beams)
        record_id = log_translation(
            source_text=result["source_text"],
            translated_text=result["translated_text"],
            num_beams=result["num_beams"],
            latency_ms=result["latency_ms"],
            peak_vram_mb=result["peak_vram_mb"],
        )
        return {"id": record_id, **result}
    except Exception as exc:
        logger.exception("Unexpected error in /api/translate")
        raise HTTPException(status_code=500, detail="Translation failed.") from exc


@app.get("/api/history")
async def history(limit: int = 15):
    safe_limit = max(1, min(limit, 50))
    return {"items": get_recent_translations(limit=safe_limit)}


@app.post("/api/feedback")
async def submit_feedback(payload: FeedbackRequest):
    updated = update_feedback(
        translation_id=payload.translation_id,
        rating=payload.rating,
        feedback_note=payload.feedback_note.strip() if payload.feedback_note else None,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Translation record not found.")
    return {"status": "saved", "translation_id": payload.translation_id, "rating": payload.rating}


@app.post("/api/reports/inaccurate", status_code=201)
async def report_inaccurate_translation(payload: InaccurateTranslationReportRequest):
    problem_description = payload.problem_description.strip()
    if not problem_description:
        raise HTTPException(
            status_code=400,
            detail="problem_description cannot be empty or whitespace only.",
        )

    report = create_inaccurate_translation_report(
        translation_id=payload.translation_id,
        problem_description=problem_description,
    )
    if report is None:
        raise HTTPException(status_code=404, detail="Translation record not found.")
    return {
        "status": "reported",
        "report_id": report["id"],
        "translation_id": report["translation_id"],
        "created_at": report["created_at"],
    }
