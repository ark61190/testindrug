from fastapi.testclient import TestClient
from drug_agent.api.app import app

def test_health():
    assert TestClient(app).get('/health').json()['status']=='UP'
