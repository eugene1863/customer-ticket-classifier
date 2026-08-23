from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def test_health_reports_training_state() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "categories": 5, "training_samples": 25}


def test_predict_returns_category_and_confidence() -> None:
    response = client.post("/predict", json={"text": "My payment was declined"})

    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "billing"
    assert 0 <= body["confidence"] <= 1


def test_predict_rejects_blank_text() -> None:
    response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 422
