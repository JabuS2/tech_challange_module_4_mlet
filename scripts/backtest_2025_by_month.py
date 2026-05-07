"""Backtest walk-forward de PETR4.SA em 2025 usando a API local."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TICKER = "PETR4.SA"
START_DATE = "2025-01-01"
END_DATE = "2025-12-31"
LOOK_BACK = 30
API_URL = "http://localhost:8000/predict"
OUTPUT_DIR = Path("scripts/output")


def fetch_data() -> pd.DataFrame:
    data = yf.download(TICKER, start=START_DATE, end=END_DATE, auto_adjust=True)
    if data.empty:
        raise RuntimeError("Nenhum dado de 2025 retornado pelo yfinance.")

    if isinstance(data.columns, pd.MultiIndex):
        if TICKER in data.columns.get_level_values(-1):
            data = data.xs(TICKER, axis=1, level=-1)
        else:
            data.columns = data.columns.get_level_values(0)

    data = data.reset_index()
    data = data[["Date", "Close", "Volume"]].dropna()
    data["Date"] = pd.to_datetime(data["Date"])
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce")
    data = data.dropna(subset=["Date", "Close", "Volume"])
    data = data[(data["Close"] > 0) & (data["Volume"] > 0)]
    data = data.sort_values("Date").reset_index(drop=True)

    if len(data) <= LOOK_BACK:
        raise RuntimeError(f"Pelo menos {LOOK_BACK + 1} pregoes sao obrigatorios.")

    return data


def build_payload(window: pd.DataFrame) -> dict[str, Any]:
    return {
        "history": [
            {"Close": float(row.Close), "Volume": float(row.Volume)}
            for row in window.itertuples(index=False)
        ]
    }


def call_api(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.post(API_URL, json=payload, timeout=30)
    except requests.ConnectionError as exc:
        raise RuntimeError(
            "A API nao esta rodando em http://localhost:8000\n"
            "Inicie com: uvicorn api.main:app --reload"
        ) from exc

    if response.status_code >= 400:
        raise RuntimeError(f"A API retornou {response.status_code}: {response.text}")

    return response.json()


def direction_label(next_close: float, last_close: float) -> str:
    if next_close > last_close:
        return "UP"
    if next_close < last_close:
        return "DOWN"
    return "FLAT"


def prediction_row(data: pd.DataFrame, index: int) -> dict[str, Any]:
    window = data.iloc[index - LOOK_BACK : index]
    truth = data.iloc[index]
    api_result = call_api(build_payload(window))

    last_known_close = float(window["Close"].iloc[-1])
    real_close = float(truth["Close"])
    predicted_close = float(api_result["predicted_close"])
    baseline_close = last_known_close

    lstm_absolute_error = abs(real_close - predicted_close)
    baseline_absolute_error = abs(real_close - baseline_close)
    predicted_direction = direction_label(predicted_close, last_known_close)
    real_direction = direction_label(real_close, last_known_close)

    return {
        "date": pd.Timestamp(truth["Date"]).date().isoformat(),
        "real_close": real_close,
        "predicted_close": predicted_close,
        "baseline_close": baseline_close,
        "lstm_absolute_error": lstm_absolute_error,
        "lstm_percentage_error": lstm_absolute_error / real_close * 100,
        "baseline_absolute_error": baseline_absolute_error,
        "baseline_percentage_error": baseline_absolute_error / real_close * 100,
        "last_known_close": last_known_close,
        "predicted_direction": predicted_direction,
        "real_direction": real_direction,
        "directional_hit": predicted_direction == real_direction,
        "month": pd.Timestamp(truth["Date"]).strftime("%Y-%m"),
    }


def aggregate_metrics(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "total_predictions": int(len(df)),
        "lstm_mae": float(df["lstm_absolute_error"].mean()),
        "lstm_rmse": float(np.sqrt(np.mean(df["lstm_absolute_error"] ** 2))),
        "lstm_mape": float(df["lstm_percentage_error"].mean()),
        "baseline_mae": float(df["baseline_absolute_error"].mean()),
        "baseline_rmse": float(np.sqrt(np.mean(df["baseline_absolute_error"] ** 2))),
        "baseline_mape": float(df["baseline_percentage_error"].mean()),
        "directional_accuracy": float(df["directional_hit"].mean() * 100),
    }


def monthly_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for month, group in predictions.groupby("month", sort=True):
        metrics = aggregate_metrics(group)
        metrics["month"] = month
        metrics["lstm_vs_baseline_mape_diff"] = (
            metrics["lstm_mape"] - metrics["baseline_mape"]
        )
        rows.append(metrics)
    return pd.DataFrame(rows)[
        [
            "month",
            "total_predictions",
            "lstm_mae",
            "lstm_rmse",
            "lstm_mape",
            "baseline_mae",
            "baseline_rmse",
            "baseline_mape",
            "directional_accuracy",
            "lstm_vs_baseline_mape_diff",
        ]
    ]


def main() -> None:
    data = fetch_data()
    rows = [prediction_row(data, index) for index in range(LOOK_BACK, len(data))]
    predictions = pd.DataFrame(rows)
    monthly = monthly_metrics(predictions)
    summary = {
        "ticker": TICKER,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "look_back": LOOK_BACK,
        **aggregate_metrics(predictions),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUTPUT_DIR / "backtest_2025_predictions.csv", index=False)
    monthly.to_csv(OUTPUT_DIR / "backtest_2025_monthly_metrics.csv", index=False)
    with open(OUTPUT_DIR / "backtest_2025_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 64)
    print("PETR4.SA - BACKTEST WALK-FORWARD 2025")
    print("=" * 64)
    print(json.dumps(summary, indent=2))
    print("-" * 64)
    print(monthly.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("=" * 64)
    print(f"Arquivos salvos em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
