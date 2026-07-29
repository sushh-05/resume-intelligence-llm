"""FastAPI service for structured resume parsing."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, model_validator

from .config import settings
from .utils import clean_text, extract_json_from_text

logger = logging.getLogger(__name__)
logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))


class ResumeRecord(BaseModel):
    """Standardized parsed resume payload."""

    candidate_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    total_experience_years: float | None = None
    skills: list[str] = Field(default_factory=list)
    education: list[dict[str, Any]] = Field(default_factory=list)
    work_experience: list[dict[str, Any]] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    summary: str = ""


class ParseResumeRequest(BaseModel):
    """Request payload for parsing plain-text resume content."""

    raw_text: str | None = None
    pdf_text: str | None = None
    use_local_inference: bool = False

    @model_validator(mode="after")
    def ensure_source_is_provided(self) -> "ParseResumeRequest":
        if not (self.raw_text or self.pdf_text):
            raise ValueError("Either raw_text or pdf_text must be provided.")
        return self


class ParseResumeResponse(BaseModel):
    """Response payload for parse-resume endpoint."""

    status: str
    engine: str
    parsed_resume: ResumeRecord


class LocalInferenceEngine:
    """Lazy-loading local inference wrapper for quantized Qwen models."""

    def __init__(self) -> None:
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return

        if not settings.enable_local_inference:
            raise RuntimeError("Local inference is disabled via configuration.")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            quantization_config = None
            if settings.quantization == "4bit":
                quantization_config = BitsAndBytesConfig(load_in_4bit=True)
            elif settings.quantization == "8bit":
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)

            model_ref = settings.model_path or settings.model_id
            self._tokenizer = AutoTokenizer.from_pretrained(model_ref)
            self._model = AutoModelForCausalLM.from_pretrained(
                model_ref,
                quantization_config=quantization_config,
                device_map="auto",
            )
            self._loaded = True
        except Exception as exc:  # pragma: no cover - depends on runtime hardware.
            raise RuntimeError(f"Failed to load local model: {exc}") from exc

    def parse(self, resume_text: str) -> dict[str, Any]:
        self._load()

        prompt = (
            "You are a resume parser. Return strict JSON with keys: "
            "candidate_name, email, phone, location, total_experience_years, skills, "
            "education, work_experience, certifications, summary. "
            f"Resume:\n{resume_text}\nJSON:"
        )

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
            top_p=settings.top_p,
            do_sample=False,
        )
        generated = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        return extract_json_from_text(generated)


def _mock_parse_resume(resume_text: str) -> dict[str, Any]:
    """Fallback deterministic parser for environments without local LLM inference."""
    normalized = clean_text(resume_text)

    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", normalized)
    phone_match = re.search(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)?\d{3}[\s-]?\d{4}", normalized)

    known_skills = [
        "python",
        "java",
        "sql",
        "fastapi",
        "docker",
        "kubernetes",
        "pytorch",
        "transformers",
        "aws",
    ]
    lowered = normalized.lower()
    extracted_skills = [skill for skill in known_skills if skill in lowered]

    first_line = resume_text.strip().splitlines()[0] if resume_text.strip() else ""
    candidate_name = first_line if len(first_line.split()) <= 5 else ""

    return {
        "candidate_name": candidate_name,
        "email": email_match.group(0) if email_match else "",
        "phone": phone_match.group(0) if phone_match else "",
        "location": "",
        "total_experience_years": None,
        "skills": extracted_skills,
        "education": [],
        "work_experience": [],
        "certifications": [],
        "summary": normalized[:400],
    }


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
)

engine = LocalInferenceEngine()


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check() -> dict[str, str]:
    """Simple health endpoint for orchestration checks."""
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
    }


@app.post(
    "/parse-resume",
    response_model=ParseResumeResponse,
    status_code=status.HTTP_200_OK,
)
def parse_resume(payload: ParseResumeRequest) -> ParseResumeResponse:
    """Parse resume text into a strict JSON structure."""
    source_text = payload.raw_text or payload.pdf_text or ""
    source_text = source_text.strip()

    if not source_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Resume text is empty after normalization.",
        )

    selected_engine = "mock"
    try:
        if payload.use_local_inference and settings.enable_local_inference:
            parsed = engine.parse(source_text)
            selected_engine = "local-quantized-llm"
        else:
            parsed = _mock_parse_resume(source_text)
    except Exception as exc:
        logger.exception("Local inference failed; falling back to deterministic parser.")
        parsed = _mock_parse_resume(source_text)
        selected_engine = f"mock-fallback ({type(exc).__name__})"

    try:
        resume_record = ResumeRecord.model_validate(parsed)
    except Exception as exc:
        logger.exception("Failed to validate parsed resume output.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Parsed output schema validation failed: {exc}",
        ) from exc

    logger.info("Resume parsed successfully with engine=%s", selected_engine)
    return ParseResumeResponse(
        status="success",
        engine=selected_engine,
        parsed_resume=resume_record,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
