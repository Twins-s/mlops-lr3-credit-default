"""Группа «Схема»: корректные данные проходят, испорченные — отклоняются."""

from __future__ import annotations

import pytest
from pandera.errors import SchemaErrors

from src.schema import validate_raw


def test_valid_frame_passes(raw) -> None:
    assert len(validate_raw(raw)) == len(raw)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("SEX", 3),  # пол кодируется 1/2
        ("AGE", 7),  # кредитная карта у ребёнка — ошибка выгрузки
        ("PAY_3", 12),  # статус платежа от -2 до 9
        ("PAY_AMT2", -100),  # платёж не бывает отрицательным
        ("default", 2),  # целевая переменная бинарная
    ],
)
def test_out_of_range_value_is_rejected(raw, column, value) -> None:
    raw.loc[1, column] = value
    with pytest.raises(SchemaErrors):
        validate_raw(raw)


def test_missing_value_is_rejected(raw) -> None:
    raw["LIMIT_BAL"] = raw["LIMIT_BAL"].astype(float)
    raw.loc[0, "LIMIT_BAL"] = float("nan")
    with pytest.raises(SchemaErrors):
        validate_raw(raw)


def test_duplicate_id_is_rejected(raw) -> None:
    raw.loc[1, "ID"] = raw.loc[0, "ID"]
    with pytest.raises(SchemaErrors):
        validate_raw(raw)


def test_lazy_validation_reports_every_violation(raw) -> None:
    raw.loc[0, "AGE"] = 150
    raw.loc[2, "SEX"] = 0
    with pytest.raises(SchemaErrors) as error:
        validate_raw(raw)
    failures = error.value.failure_cases
    assert {"AGE", "SEX"} <= set(failures["column"])
    assert len(failures) == 2


def test_missing_column_is_rejected(raw) -> None:
    with pytest.raises(SchemaErrors):
        validate_raw(raw.drop(columns=["PAY_1"]))
