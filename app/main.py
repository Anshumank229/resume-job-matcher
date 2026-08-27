"""FastAPI application for the Resume & Job Matcher."""
import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.matcher import extract_skills, load_jobs, rank_jobs_for_resume

try:
    from PyPDF2 import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

app = FastAPI(
    title="Resume & Job Matcher",
    description="Explainable resume-to-job matching using TF-IDF similarity and skill coverage.",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
JOBS = load_jobs()


class ResumeTextInput(BaseModel):
    resume_text: str = Field(min_length=20)
    top_n: int = Field(default=5, ge=1, le=20)


class SkillExtractionInput(BaseModel):
    text: str = Field(min_length=1)


def _validate_top_n(top_n: int) -> int:
    if not 1 <= top_n <= 20:
        raise HTTPException(status_code=400, detail="top_n must be between 1 and 20")
    return top_n


def _match(text: str, top_n: int):
    return {"extracted_skills": extract_skills(text), "recommendations": rank_jobs_for_resume(text, JOBS, _validate_top_n(top_n))}


@app.get("/")
def root():
    return {"message": "Resume & Job Matcher API is running.", "docs": "/docs", "jobs_loaded": len(JOBS)}


@app.get("/health")
def health():
    return {"status": "healthy", "jobs_loaded": len(JOBS), "model": "TF-IDF + skill coverage"}


@app.get("/model-info")
def model_info():
    return {
        "version": "2.0.0",
        "text_weight": 0.60,
        "skill_weight": 0.40,
        "vectorizer": "TF-IDF with unigram + bigram features",
        "skill_matching": "normalized rule-based taxonomy",
        "note": "Scores are ranking signals, not hiring probabilities.",
    }


@app.get("/jobs")
def list_jobs():
    return JOBS


@app.post("/match-resume-text")
def match_resume_text(payload: ResumeTextInput):
    return _match(payload.resume_text, payload.top_n)


@app.post("/match-resume")
async def match_resume(file: UploadFile = File(...), top_n: int = 5):
    _validate_top_n(top_n)
    filename = (file.filename or "").lower()
    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Resume file must be smaller than 5 MB.")
    if filename.endswith(".pdf"):
        if PdfReader is None:
            raise HTTPException(status_code=500, detail="PDF support is not installed.")
        try:
            reader = PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc
    elif filename.endswith(".txt"):
        text = content.decode("utf-8", errors="ignore")
    else:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")
    if not text.strip():
        raise HTTPException(status_code=400, detail="No extractable text found in the uploaded file.")
    return _match(text, top_n)


@app.post("/extract-skills")
def extract_skills_endpoint(payload: SkillExtractionInput):
    return {"skills": extract_skills(payload.text)}
