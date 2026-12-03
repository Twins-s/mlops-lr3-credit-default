"""HTTP-интерфейс к модели: минимальный сервис на FastAPI.

Запуск локально или в Colab:
  uvicorn src.api:app --port 8000

В лабораторной работе сервис не разворачивается в интернете: его поведение
проверяется тестами через TestClient, которому отдельный сервер не нужен.
Границы значений заданы в типе запроса, поэтому некорректный вход отклоняется
с кодом 422 ещё до обращения к модели.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import MODEL_FILE, load_local, predict_frame
from src.utils import load_params

app = FastAPI(title="Credit default — вероятность дефолта по карте", version="1.0")

# Статус платежа: -2 — не пользовался, -1 — оплачено, k — просрочка k месяцев
PayStatus = Annotated[int, Field(ge=-2, le=9)]
Amount = Annotated[int, Field(ge=-1_000_000, le=10_000_000)]  # счёт, NT$
Payment = Annotated[int, Field(ge=0, le=10_000_000)]  # платёж, NT$


class Client(BaseModel):
    """Один клиент в том виде, в каком приходят исходные данные."""

    LIMIT_BAL: int = Field(ge=1_000, le=10_000_000)
    SEX: int = Field(ge=1, le=2)
    EDUCATION: int = Field(ge=0, le=6)
    MARRIAGE: int = Field(ge=0, le=3)
    AGE: int = Field(ge=18, le=100)
    PAY_1: PayStatus
    PAY_2: PayStatus
    PAY_3: PayStatus
    PAY_4: PayStatus
    PAY_5: PayStatus
    PAY_6: PayStatus
    BILL_AMT1: Amount
    BILL_AMT2: Amount
    BILL_AMT3: Amount
    BILL_AMT4: Amount
    BILL_AMT5: Amount
    BILL_AMT6: Amount
    PAY_AMT1: Payment
    PAY_AMT2: Payment
    PAY_AMT3: Payment
    PAY_AMT4: Payment
    PAY_AMT5: Payment
    PAY_AMT6: Payment


class PredictRequest(BaseModel):
    records: list[Client] = Field(min_length=1, max_length=10_000)


class PredictResponse(BaseModel):
    probabilities: list[float]
    predictions: list[int]
    model_version: str


@lru_cache(maxsize=1)
def get_model():
    return load_local(MODEL_FILE)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    params = load_params()
    model, features = get_model()
    frame = pd.DataFrame([r.model_dump() for r in request.records])
    out = predict_frame(model, features, frame, params)
    return PredictResponse(
        probabilities=[float(p) for p in out["default_proba"]],
        predictions=[int(p) for p in out["default_pred"]],
        model_version=MODEL_FILE.as_posix(),
    )
