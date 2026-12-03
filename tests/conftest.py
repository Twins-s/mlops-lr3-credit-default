"""Общие данные для тестов: маленькие таблицы в формате исходного набора."""

from __future__ import annotations

import pandas as pd
import pytest

PARAMS = {
    "data": {"target": "default", "drop": ["ID"]},
    "featurize": {"clean_categories": True, "aggregates": True},
    "evaluate": {"threshold": 0.5},
}


def raw_rows(n: int = 4) -> pd.DataFrame:
    """n корректных клиентов; значения взяты из диапазонов набора UCI."""
    rows = []
    for i in range(n):
        rows.append(
            {
                "ID": i + 1,
                "LIMIT_BAL": 20_000 * (i + 1),
                "SEX": 1 + i % 2,
                "EDUCATION": [1, 2, 3, 0][i % 4],
                "MARRIAGE": [1, 2, 0, 3][i % 4],
                "AGE": 25 + i,
                **{f"PAY_{k}": [-1, 0, 2, -2][(i + k) % 4] for k in range(1, 7)},
                **{f"BILL_AMT{k}": 1_000 * (i + 1) * k for k in range(1, 7)},
                **{f"PAY_AMT{k}": 500 * (i + 1) for k in range(1, 7)},
                "default": i % 2,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def raw() -> pd.DataFrame:
    return raw_rows()


@pytest.fixture
def params() -> dict:
    return PARAMS
