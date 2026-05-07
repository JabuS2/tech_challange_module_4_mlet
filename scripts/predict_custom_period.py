"""Preve um pregao real customizado usando os 30 Close/Volume anteriores."""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf

LOOK_BACK = 30
DEFAULT_TICKER = "PETR4.SA"
DEFAULT_API_URL = "http://localhost:8000/predict"
OUTPUT_PATH = Path("scripts/output/custom_period_prediction.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preve um pregao customizado.")
    parser.add_argument("--start", required=True, help="Data inicial, ex.: 2025-03-01")
    parser.add_argument("--end", required=True, help="Data alvo/final, ex.: 2025-04-15")
    parser.add_argument("--ticker", default=DEFAULT_TICKER)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    return parser.parse_args()


def fetch_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    end_inclusive = (pd.Timestamp(end) + timedelta(days=1)).date().isoformat()
    data = yf.download(ticker, start=start, end=end_inclusive, auto_adjust=True)
    if data.empty:
        raise RuntimeError("Nenhum dado retornado pelo yfinance para o periodo selecionado.")

    if isinstance(data.columns, pd.MultiIndex):
        if ticker in data.columns.get_level_values(-1):
            data = data.xs(ticker, axis=1, level=-1)
        else:
            data.columns = data.columns.get_level_values(0)

    data = data.reset_index()
    data = data[["Date", "Close", "Volume"]].dropna()
    data["Date"] = pd.to_datetime(data["Date"])
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce")
    data = data.dropna(subset=["Date", "Close", "Volume"])
    data = data[(data["Close"] > 0) & (data["Volume"] > 0)]
    return data.sort_values("Date").reset_index(drop=True)


def build_payload(window: pd.DataFrame) -> dict[str, Any]:
    return {
        "history": [
            {"Close": float(row.Close), "Volume": float(row.Volume)}
            for row in window.itertuples(index=False)
        ]
    }


def call_api(api_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.post(api_url, json=payload, timeout=30)
    except requests.ConnectionError as exc:
        base_url = api_url.rsplit("/predict", 1)[0]
        raise RuntimeError(
            f"A API nao esta rodando em {base_url}\n"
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


def main() -> None:
    args = parse_args()
    end_ts = pd.Timestamp(args.end)
    data = fetch_data(args.ticker, args.start, args.end)
    data = data[data["Date"] <= end_ts].reset_index(drop=True)

    if data.empty:
        raise RuntimeError("Nenhum pregao disponivel ate a data final selecionada.")

    truth = data.iloc[-1]
    truth_date = pd.Timestamp(truth["Date"])
    if truth_date.date() != end_ts.date():
        print(
            f"A data final solicitada {end_ts.date()} nao e um pregao; "
            f"usando {truth_date.date()}."
        )

    if len(data) < LOOK_BACK + 1:
        raise RuntimeError(
            f"Pelo menos {LOOK_BACK} pregoes anteriores sao obrigatorios antes de "
            f"{truth_date.date()}. Use um --start mais antigo."
        )

    window = data.iloc[-(LOOK_BACK + 1) : -1]
    api_result = call_api(args.api_url, build_payload(window))

    last_known_close = float(window["Close"].iloc[-1])
    real_close = float(truth["Close"])
    predicted_close = float(api_result["predicted_close"])
    baseline_close = last_known_close

    lstm_abs_error = abs(real_close - predicted_close)
    baseline_abs_error = abs(real_close - baseline_close)
    predicted_direction = direction_label(predicted_close, last_known_close)
    real_direction = direction_label(real_close, last_known_close)

    result = {
        "ticker": args.ticker,
        "requested_end": args.end,
        "prediction_date": truth_date.date().isoformat(),
        "last_known_close": last_known_close,
        "real_close": real_close,
        "predicted_close": predicted_close,
        "baseline_close": baseline_close,
        "lstm_absolute_error": lstm_abs_error,
        "lstm_percentage_error": lstm_abs_error / real_close * 100,
        "baseline_absolute_error": baseline_abs_error,
        "baseline_percentage_error": baseline_abs_error / real_close * 100,
        "predicted_direction": predicted_direction,
        "real_direction": real_direction,
        "directional_hit": predicted_direction == real_direction,
        "api_response": api_result,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("=" * 40)
    print(f"{args.ticker} - TESTE DE PERIODO CUSTOMIZADO")
    print("=" * 40)
    print(f"Data prevista: {result['prediction_date']}")
    print(f"Ultimo Close conhecido: R$ {last_known_close:.2f}")
    print(f"Close real: R$ {real_close:.2f}")
    print(f"Close previsto pela LSTM: R$ {predicted_close:.2f}")
    print(f"Baseline Random Walk: R$ {baseline_close:.2f}")
    print("-" * 40)
    print(f"Erro absoluto da LSTM: R$ {result['lstm_absolute_error']:.2f}")
    print(f"Erro percentual da LSTM: {result['lstm_percentage_error']:.2f}%")
    print(f"Erro absoluto do baseline: R$ {result['baseline_absolute_error']:.2f}")
    print(f"Erro percentual do baseline: {result['baseline_percentage_error']:.2f}%")
    print(f"Direcao prevista: {predicted_direction}")
    print(f"Direcao real: {real_direction}")
    print(f"Acerto direcional: {'SIM' if result['directional_hit'] else 'NAO'}")
    print("=" * 40)
    print(f"Resultado salvo em: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
