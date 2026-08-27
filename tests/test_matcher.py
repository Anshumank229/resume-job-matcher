from app.matcher import extract_skills, rank_jobs_for_resume

def test_skill_aliases():
    skills = extract_skills("Python developer using Postgres, React.js and scikit learn")
    assert {"python", "postgresql", "react", "scikit-learn"}.issubset(skills)

def test_ranked_results_are_sorted():
    resume = "Python FastAPI PostgreSQL REST API Docker Git developer"
    results = rank_jobs_for_resume(resume, top_n=5)
    assert len(results) == 5
    scores = [r["match_percent"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0]["job_id"] == "J001"
