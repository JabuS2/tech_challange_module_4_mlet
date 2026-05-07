"""Demo: compara a previsao da API com um fechamento real de PETR4.SA em 2025."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf

TICKER = "PETR4.SA"
START_DATE = "2025-01-01"
END_DATE = "2025-12-31"
API_URL = "http://localhost:8000/predict"
OUTPUT_PATH = Path("scripts/output/demo_real_2025_result.json")


def fetch_2025_data() -> pd.DataFrame:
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

    if len(data) < 31:
        raise RuntimeError(f"Pelo menos 31 pregoes sao obrigatorios; encontrados {len(data)}.")

    return data


def build_payload(window: pd.DataFrame) -> dict[str, Any]:
    return {
        "history": [
            {
                "Close": float(row.Close),
                "Volume": float(row.Volume),
            }
            for row in window.itertuples(index=False)
        ]
    }


def call_api(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.post(API_URL, json=payload, timeout=30)
    except requests.ConnectionError as exc:
        raise RuntimeError(f"A API nao esta rodando em {API_URL.rsplit('/predict', 1)[0]}") from exc

    if response.status_code >= 400:
        raise RuntimeError(f"A API retornou {response.status_code}: {response.text}")

    return response.json()


def direction_label(next_close: float, last_close: float) -> str:
    if next_close > last_close:
        return "UP"
    if next_close < last_close:
        return "DOWN"
    return "FLAT"


def main() -> None:
    data = fetch_2025_data()
    sample = data.tail(31).reset_index(drop=True)
    window = sample.iloc[:30]
    truth = sample.iloc[30]

    payload = build_payload(window)
    api_result = call_api(payload)

    last_known_close = float(window["Close"].iloc[-1])
    real_next_close = float(truth["Close"])
    predicted_close = float(api_result["predicted_close"])
    baseline_close = last_known_close

    lstm_abs_error = abs(real_next_close - predicted_close)
    lstm_pct_error = lstm_abs_error / real_next_close * 100
    baseline_abs_error = abs(real_next_close - baseline_close)
    baseline_pct_error = baseline_abs_error / real_next_close * 100

    predicted_direction = direction_label(predicted_close, last_known_close)
    real_direction = direction_label(real_next_close, last_known_close)
    directional_hit = predicted_direction == real_direction

    result = {
        "ticker": TICKER,
        "prediction_date": pd.Timestamp(truth["Date"]).date().isoformat(),
        "last_known_close": last_known_close,
        "real_next_close": real_next_close,
        "lstm_predicted_close": predicted_close,
        "random_walk_baseline": baseline_close,
        "lstm_absolute_error": lstm_abs_error,
        "lstm_percentage_error": lstm_pct_error,
        "baseline_absolute_error": baseline_abs_error,
        "baseline_percentage_error": baseline_pct_error,
        "predicted_direction": predicted_direction,
        "real_direction": real_direction,
        "directional_hit": directional_hit,
        "api_response": api_result,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("=" * 40)
    print("PETR4.SA - TESTE REAL 2025")
    print("=" * 40)
    print(f"Data prevista: {result['prediction_date']}")
    print()
    print("Ultimo Close conhecido:")
    print(f"R$ {last_known_close:.2f}")
    print()
    print("Proximo Close real:")
    print(f"R$ {real_next_close:.2f}")
    print()
    print("Close previsto pela LSTM:")
    print(f"R$ {predicted_close:.2f}")
    print()
    print("Baseline Random Walk:")
    print(f"R$ {baseline_close:.2f}")
    print()
    print("-" * 40)
    print(f"Erro absoluto da LSTM: R$ {lstm_abs_error:.2f}")
    print(f"Erro percentual da LSTM: {lstm_pct_error:.2f}%")
    print()
    print(f"Erro absoluto do baseline: R$ {baseline_abs_error:.2f}")
    print(f"Erro percentual do baseline: {baseline_pct_error:.2f}%")
    print()
    print(f"Direcao prevista: {predicted_direction}")
    print(f"Direcao real: {real_direction}")
    print()
    print(f"Acerto direcional: {'SIM' if directional_hit else 'NAO'}")
    print("=" * 40)
    print(f"Resultado salvo em: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
