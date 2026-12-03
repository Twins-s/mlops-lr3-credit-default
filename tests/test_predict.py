"""Группа «Предсказание»: состав и порядок признаков совпадают с моделью."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.predict import predict_frame, prepare_features

FEATURES = ["PAY_MAX_DELAY", "LIMIT_BAL", "EDUCATION", "AGE", "UTILIZATION"]


class RecordingModel:
    """Заглушка модели: запоминает вход, возвращает вероятность из AGE."""

    def __init__(self) -> None:
        self.seen: pd.DataFrame | None = None

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self.seen = frame
        proba = (frame["AGE"].to_numpy() - 20) / 10
        return np.column_stack([1 - proba, proba])


def test_columns_match_model_order(raw, params) -> None:
    prepared = prepare_features(raw, params, FEATURES)
    assert list(prepared.columns) == FEATURES


def test_target_and_id_never_reach_the_model(raw, params) -> None:
    prepared = prepare_features(raw, params, [*FEATURES, "default", "ID"])
    assert prepared["default"].isna().all()
    assert prepared["ID"].isna().all()


def test_missing_feature_becomes_empty_column(raw, params) -> None:
    prepared = prepare_features(raw, params, [*FEATURES, "NEW_FEATURE"])
    assert prepared["NEW_FEATURE"].isna().all()


def test_shuffled_input_columns_give_same_prediction(raw, params) -> None:
    model = RecordingModel()
    straight = predict_frame(model, FEATURES, raw, params)
    shuffled = raw[list(reversed(raw.columns))]
    again = predict_frame(model, FEATURES, shuffled, params)
    assert list(model.seen.columns) == FEATURES
    pd.testing.assert_frame_equal(straight, again)


def test_threshold_from_params_is_applied(raw, params) -> None:
    out = predict_frame(RecordingModel(), FEATURES, raw, params)
    # AGE 25..28 -> вероятность 0.5..0.8, порог 0.5 -> все в классе 1
    assert list(out["default_proba"]) == [0.5, 0.6, 0.7, 0.8]
    assert out["default_pred"].tolist() == [0, 1, 1, 1]  # НАМЕРЕННО СЛОМАНО
    assert out["ID"].tolist() == raw["ID"].tolist()
