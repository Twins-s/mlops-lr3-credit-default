"""Группа «HTTP-интерфейс».

Сервер не запускается: TestClient вызывает приложение напрямую.

Тесты, которым нужна обученная модель, пропускаются, если её нет (чистая
машина без dvc pull), — так задание checks в CI остаётся зелёным без данных.
Проверка входа (422) модели не требует и выполняется всегда.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import MODEL_FILE, app

needs_model = pytest.mark.skipif(
    not MODEL_FILE.exists(), reason="модель не обучена: сначала dvc pull / dvc repro"
)
client = TestClient(app)

RECORD = {
    "LIMIT_BAL": 50_000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 30,
    **{f"PAY_{k}": 0 for k in range(1, 7)},
    **{f"BILL_AMT{k}": 20_000 for k in range(1, 7)},
    **{f"PAY_AMT{k}": 2_000 for k in range(1, 7)},
}
RISKY = {**RECORD, **{f"PAY_{k}": 3 for k in range(1, 7)}, "BILL_AMT1": 49_000}


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_invalid_pay_status_is_rejected() -> None:
    response = client.post("/predict", json={"records": [{**RECORD, "PAY_1": 42}]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "PAY_1"


def test_missing_field_and_empty_batch_are_rejected() -> None:
    incomplete = {k: v for k, v in RECORD.items() if k != "AGE"}
    assert client.post("/predict", json={"records": [incomplete]}).status_code == 422
    assert client.post("/predict", json={"records": []}).status_code == 422


@needs_model
def test_predict_returns_one_probability_per_record() -> None:
    response = client.post("/predict", json={"records": [RECORD, RISKY]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["probabilities"]) == len(body["predictions"]) == 2
    assert all(0.0 <= p <= 1.0 for p in body["probabilities"])


@needs_model
def test_overdue_history_raises_default_probability() -> None:
    body = client.post("/predict", json={"records": [RECORD, RISKY]}).json()
    calm, risky = body["probabilities"]
    assert risky > calm + 0.2
