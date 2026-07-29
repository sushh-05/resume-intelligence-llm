"""API tests for FastAPI endpoints."""

from fastapi.testclient import TestClient

from src.app import app


client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "service" in body


def test_parse_resume_with_raw_text() -> None:
    payload = {
        "raw_text": (
            "Avery Johnson\n"
            "Email: avery.johnson@example.com\n"
            "Phone: +1 415-555-1288\n"
            "Skills: Python, FastAPI, SQL, Docker\n"
            "Experience: 5 years"
        )
    }
    response = client.post("/parse-resume", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "success"
    assert data["parsed_resume"]["email"] == "avery.johnson@example.com"
    assert "python" in [skill.lower() for skill in data["parsed_resume"]["skills"]]


def test_parse_resume_requires_input_text() -> None:
    response = client.post("/parse-resume", json={})
    assert response.status_code == 422
