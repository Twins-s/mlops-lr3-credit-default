"""Группа «Признаки»: утечки, очистка категорий, агрегаты, разбиение."""

from __future__ import annotations

import pandas as pd

from src.featurize import build, build_from_params
from src.prepare import split
from tests.conftest import raw_rows


def test_id_is_dropped_and_target_is_last(raw, params) -> None:
    built = build_from_params(raw, params)
    assert "ID" not in built.columns
    assert built.columns[-1] == "default"


def test_undocumented_categories_are_merged(raw, params) -> None:
    built = build_from_params(raw, params)
    assert set(built["EDUCATION"]) <= {1, 2, 3, 4}
    assert set(built["MARRIAGE"]) <= {1, 2, 3}
    # EDUCATION = 0 (4-я строка) и MARRIAGE = 0 (3-я строка) стали «прочее»
    assert built.loc[3, "EDUCATION"] == 4
    assert built.loc[2, "MARRIAGE"] == 3


def test_delay_aggregates_match_history(raw, params) -> None:
    built = build_from_params(raw, params)
    pay = raw[[f"PAY_{k}" for k in range(1, 7)]]
    assert (built["PAY_MAX_DELAY"] == pay.max(axis=1)).all()
    assert (built["PAY_N_DELAYS"] == (pay > 0).sum(axis=1)).all()
    assert built[["UTILIZATION", "PAY_TO_BILL"]].notna().all().all()


def test_zero_limit_does_not_produce_inf() -> None:
    frame = raw_rows(2)
    frame["LIMIT_BAL"] = 0
    built = build(frame, target="default", drop=["ID"])
    assert built.replace([float("inf"), float("-inf")], pd.NA).notna().all().all()


def test_stratified_split_keeps_default_share() -> None:
    frame = raw_rows(80)
    frame["default"] = [1] * 20 + [0] * 60
    train, test = split(frame, 0.25, "stratified", seed=42, target="default")
    assert len(test) == 20
    assert test["default"].mean() == train["default"].mean() == 0.25
    assert set(train["ID"]).isdisjoint(test["ID"])


def test_ordered_split_puts_latest_clients_into_test() -> None:
    frame = raw_rows(20).sample(frac=1.0, random_state=0)
    train, test = split(frame, 0.25, "ordered", seed=42, target="default")
    assert train["ID"].max() < test["ID"].min()
