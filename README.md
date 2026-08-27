# Resume & Job Matcher

An explainable NLP application that ranks local job postings against a resume and shows **why** each role matched. The project uses TF-IDF text similarity plus normalized skill coverage and exposes the matcher through FastAPI and a simple browser UI.

## Why I built this

A resume often contains the right experience but applicants still spend time manually comparing it with job descriptions. I wanted to build a small system that turns that comparison into a repeatable workflow: extract resume text, identify skills, rank jobs, and show the gaps that deserve attention.

## What makes the score explainable

The final match score is deliberately simple:

`Final score = 60% text similarity + 40% required-skill coverage`

- **Text similarity:** TF-IDF with unigrams and bigrams followed by cosine similarity.
- **Skill coverage:** matched required skills / total required skills after normalization.
- **Skill aliases:** examples include `Postgres → PostgreSQL`, `React.js → React`, and `scikit learn → scikit-learn`.

The score is a **ranking signal**, not a probability that someone will be hired.

## Architecture

```text
Resume PDF/TXT or pasted text
            |
            v
      Text extraction
            |
            v
      Text normalization
            |
       +----+----+
       |         |
       v         v
     TF-IDF   Skill extraction
       |         |
       v         v
 Cosine score  Skill coverage
       |         |
       +----+----+
            |
            v
   Weighted match score
            |
            v
 Ranked jobs + matched/missing skills
            |
            v
        FastAPI + UI
```

## Project structure

```text
resume-job-matcher/
├── app/
│   ├── main.py
│   ├── matcher.py
│   └── static/index.html
├── data/
│   ├── job_descriptions.json
│   └── README.md
├── reports/
├── notebooks/
├── tests/
│   ├── test_api.py
│   └── test_matcher.py
├── requirements.txt
├── sample_request.json
└── README.md
```

## Run locally

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app.main:app --reload
```

Open:

- UI: `http://127.0.0.1:8000/static/index.html`
- Swagger: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API summary |
| GET | `/health` | Health check |
| GET | `/model-info` | Matching configuration |
| GET | `/jobs` | Local job catalog |
| POST | `/match-resume-text` | Match pasted resume text |
| POST | `/match-resume` | Match PDF/TXT upload |
| POST | `/extract-skills` | Extract normalized skills |

## Example

```json
{
  "resume_text": "Python developer with FastAPI, PostgreSQL, Docker, Git and machine learning experience.",
  "top_n": 5
}
```

The response includes:

- overall match percentage
- text similarity percentage
- skill coverage percentage
- matched skills
- missing skills
- a short recommendation explaining the result

## Testing

Run:

```powershell
python -m pytest -q
```

The tests cover skill normalization, ranking order, the health endpoint, and the resume matching endpoint.

## Limitations

1. The included job catalog is a portfolio/demo dataset, not live vacancies.
2. Rule-based skill extraction can miss skills written in unfamiliar language.
3. TF-IDF is sensitive to vocabulary overlap and does not understand meaning as well as transformer embeddings.
4. Match percentages should not be interpreted as hiring probabilities.
5. PDF extraction quality depends on whether the PDF contains selectable text.

## Future improvements

- Add Sentence-BERT embeddings and compare them with the TF-IDF baseline.
- Add a larger licensed/public job dataset and an offline benchmark set.
- Learn the weighting between text and skills from labeled relevance data.
- Add resume section detection and stronger entity/skill taxonomy coverage.
- Add authentication, rate limiting and persistent job storage for production deployment.

## Interview questions I should be able to answer

- Why TF-IDF instead of raw word counts?
- Why cosine similarity for document comparison?
- What does IDF actually do?
- Why use bigrams as well as unigrams?
- Why combine text similarity with skill coverage?
- How are `Postgres` and `PostgreSQL` treated as the same skill?
- What are the weaknesses of rule-based skill extraction?
- Why isn't the match score a probability?
- What would Sentence-BERT improve, and what would it cost?
- How would you evaluate the system if you had human-labeled resume/job relevance pairs?
