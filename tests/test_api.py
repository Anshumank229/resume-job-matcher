from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'healthy'

def test_match_text():
    r = client.post('/match-resume-text', json={'resume_text':'Python developer with FastAPI, PostgreSQL, Docker and Git experience','top_n':3})
    assert r.status_code == 200
    data = r.json()
    assert 'extracted_skills' in data
    assert len(data['recommendations']) == 3
