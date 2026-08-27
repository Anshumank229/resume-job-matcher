"""Core matching logic for the Resume & Job Matcher.

The system deliberately keeps the scoring interpretable:
- 60% TF-IDF cosine similarity for overall resume/job text overlap.
- 40% required-skill coverage for an explicit skills signal.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
JOBS_PATH = BASE_DIR / "data" / "job_descriptions.json"

SKILL_ALIASES = {
    "postgres": "postgresql", "postgresql": "postgresql",
    "node": "node.js", "nodejs": "node.js", "node.js": "node.js",
    "reactjs": "react", "react.js": "react", "react": "react",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "scikit-learn": "scikit-learn",
    "tfidf": "tf-idf", "tf-idf": "tf-idf",
    "rest": "rest api", "restful api": "rest api", "rest api": "rest api",
    "ml": "machine learning", "machine learning": "machine learning",
    "dl": "deep learning", "deep learning": "deep learning",
    "powerbi": "power bi", "power bi": "power bi",
    "ci cd": "ci/cd", "ci/cd": "ci/cd",
    "c plus plus": "c++", "c++": "c++", "c sharp": "c#", "c#": "c#",
}

SKILL_VOCAB = sorted(set(SKILL_ALIASES.values()) | {
    "python", "java", "javascript", "typescript", "sql", "r", "fastapi", "flask", "django",
    "spring boot", "express", "angular", "vue", "html", "css", "redux", "tailwind css",
    "mysql", "mongodb", "sqlite", "redis", "pandas", "numpy", "tensorflow", "pytorch", "keras",
    "nlp", "computer vision", "statistics", "probability", "a/b testing", "predictive modeling",
    "spacy", "nltk", "text processing", "docker", "kubernetes", "aws", "azure", "gcp", "terraform",
    "git", "github", "microservices", "kafka", "tableau", "excel", "flutter", "dart", "firebase",
    "ui/ux", "data cleaning", "data visualization", "feature engineering", "model evaluation",
    "data structures and algorithms", "dsa", "linux", "jenkins", "airflow", "spark", "pyspark",
    "power bi", "generative ai", "llm", "langchain", "mongodb", "graphql", "rest api", "c++", "c#",
})


def load_jobs() -> list[dict[str, Any]]:
    with JOBS_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def normalize_skill(skill: str) -> str:
    key = re.sub(r"\s+", " ", skill.strip().lower())
    return SKILL_ALIASES.get(key, key)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s+#./-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _skill_pattern(skill: str) -> str:
    escaped = re.escape(skill.lower())
    return rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"


def extract_skills(text: str) -> list[str]:
    normalized_text = clean_text(text)
    found: set[str] = set()
    # Check longer phrases first to avoid relying on tokenization for multi-word skills.
    for skill in sorted(SKILL_VOCAB, key=len, reverse=True):
        if re.search(_skill_pattern(skill), normalized_text):
            found.add(normalize_skill(skill))
    # Also recognize common aliases such as "Postgres" and "React.js".
    for alias, canonical in SKILL_ALIASES.items():
        if re.search(_skill_pattern(alias), normalized_text):
            found.add(canonical)
    return sorted(found)


def _skill_coverage(resume_skills: set[str], required_skills: list[str]) -> tuple[float, list[str], list[str]]:
    required = {normalize_skill(s) for s in required_skills}
    matched = sorted(required & resume_skills)
    missing = sorted(required - resume_skills)
    coverage = len(matched) / len(required) if required else 0.0
    return coverage, matched, missing


def rank_jobs_for_resume(resume_text: str, jobs: list[dict[str, Any]] | None = None, top_n: int = 5) -> list[dict[str, Any]]:
    jobs = jobs or load_jobs()
    top_n = max(1, min(top_n, len(jobs)))
    documents = [clean_text(resume_text)] + [clean_text(job["description"] + " " + " ".join(job["required_skills"])) for job in jobs]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    matrix = vectorizer.fit_transform(documents)
    text_scores = cosine_similarity(matrix[0:1], matrix[1:])[0]
    resume_skills = set(extract_skills(resume_text))

    results = []
    for job, text_score in zip(jobs, text_scores):
        coverage, matched, missing = _skill_coverage(resume_skills, job["required_skills"])
        final_score = 0.60 * float(text_score) + 0.40 * coverage
        results.append({
            "job_id": job["job_id"],
            "title": job["title"],
            "company": job["company"],
            "location": job.get("location", "Not specified"),
            "work_mode": job.get("work_mode", "Not specified"),
            "match_percent": round(final_score * 100, 1),
            "text_similarity_percent": round(float(text_score) * 100, 1),
            "skill_match_percent": round(coverage * 100, 1),
            "matched_skills": matched,
            "missing_skills": missing,
            "recommendation": _recommendation(coverage, missing),
        })
    return sorted(results, key=lambda x: x["match_percent"], reverse=True)[:top_n]


def _recommendation(coverage: float, missing: list[str]) -> str:
    if coverage >= 0.8:
        return "Strong match. Prioritize this role and tailor your resume to the job wording."
    if coverage >= 0.5:
        focus = ", ".join(missing[:3]) if missing else "the remaining requirements"
        return f"Good potential match. Highlight relevant experience and close gaps such as {focus}."
    return "Partial match. Consider this role after strengthening the listed missing skills."
