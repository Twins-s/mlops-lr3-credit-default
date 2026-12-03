"""Пакетное предсказание для новой порции данных.

    python -m src.predict --input data/raw/credit.csv --output reports/predictions.csv
    python -m src.predict --input ... --from-registry champion

Источник модели: локальный файл models/model.joblib (по умолчанию) или версия
из реестра MLflow по алиасу. Признаки строятся тем же кодом, что и в пайплайне
(src.featurize.build_from_params), и упорядочиваются так, как их видела модель.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.featurize import build_from_params
from src.utils import get_logger, load_params, write_csv

log = get_logger("predict")

MODEL_FILE = Path("models/model.joblib")


def load_local(path: Path = MODEL_FILE) -> tuple:
    bundle = joblib.load(path)
    return bundle["model"], bundle["features"]


def load_from_registry(model_name: str, alias: str) -> tuple:
    import mlflow

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    return model, list(model.feature_names_in_)


def prepare_features(
    frame: pd.DataFrame, params: dict, features: list[str]
) -> pd.DataFrame:
    """Признаки в том составе и порядке, в каком их видела модель.

    Целевая колонка, если она есть во входе, отбрасывается; недостающий
    признак становится пустой колонкой, лишние — удаляются.
    """
    target = params["data"]["target"]
    # Цель и служебные колонки не должны попасть в модель, даже если они
    # оказались во входном файле и (по ошибке) в списке признаков.
    inputs = frame.drop(columns=[target], errors="ignore")
    built = build_from_params(inputs, params)
    built = built.drop(columns=list(params["data"]["drop"]), errors="ignore")
    return built.reindex(columns=features)


def predict_frame(
    model, features: list[str], frame: pd.DataFrame, params: dict
) -> pd.DataFrame:
    x_new = prepare_features(frame, params, features)
    threshold = float(params["evaluate"]["threshold"])
    proba = model.predict_proba(x_new)[:, 1]
    out = pd.DataFrame(index=frame.index)
    if "ID" in frame.columns:
        out["ID"] = frame["ID"]
    out["default_proba"] = proba.round(4)
    out["default_pred"] = (proba >= threshold).astype(int)
    return out


def main() -> None:
    params = load_params()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.add_argument("--from-registry", default=None, help="алиас модели в реестре")
    args = parser.parse_args()

    if args.from_registry:
        model, features = load_from_registry(
            params["mlflow"]["model_name"], args.from_registry
        )
        source = f"реестр, алиас {args.from_registry}"
    else:
        model, features = load_local()
        source = str(MODEL_FILE)

    frame = pd.read_csv(args.input)
    out = predict_frame(model, features, frame, params)
    write_csv(out, args.output)
    log.info(
        "модель: %s; предсказано %d строк, доля дефолтов %.3f -> %s",
        source,
        len(out),
        out["default_pred"].mean(),
        args.output,
    )


if __name__ == "__main__":
    main()
