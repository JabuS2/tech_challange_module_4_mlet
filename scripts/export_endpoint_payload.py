"""Exporta um payload JSON compativel com o endpoint /predict."""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

DEFAULT_TICKER = "PETR4.SA"
DEFAULT_OUTPUT = Path("scripts/output/predict_payload.json")
DEFAULT_METADATA_OUTPUT = Path("scripts/output/predict_payload_metadata.json")
DEFAULT_LAST = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exporta um payload de historico Close/Volume para a API de previsao."
    )
    parser.add_argument("--start", required=True, help="Data inicial, ex.: 2025-01-01")
    parser.add_argument("--end", required=True, help="Data final, ex.: 2025-04-15")
    parser.add_argument("--ticker", default=DEFAULT_TICKER)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--last", type=int, default=DEFAULT_LAST)
    parser.add_argument(
        "--target-date",
        help="Data opcional a prever. O payload usara apenas os pregoes anteriores.",
    )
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


def build_payload(selected: pd.DataFrame) -> dict[str, Any]:
    return {
        "history": [
            {"Close": float(row.Close), "Volume": float(row.Volume)}
            for row in selected.itertuples(index=False)
        ]
    }


def build_latest_window(
    data: pd.DataFrame, last: int
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    if last <= 0:
        raise ValueError("--last deve ser maior que zero.")

    if len(data) < last:
        raise RuntimeError(
            f"Pelo menos {last} pregoes sao obrigatorios; encontrados {len(data)}. "
            "Use um --start mais antigo ou um --end mais recente."
        )

    selected = data.tail(last).reset_index(drop=True)
    payload = build_payload(selected)
    metadata = {
        "mode": "latest_window",
        "target_date": None,
        "prediction_date": None,
        "real_close": None,
        "last_known_close": float(selected["Close"].iloc[-1]),
    }
    return payload, selected, metadata


def build_target_date_window(
    data: pd.DataFrame, target_date: str, last: int
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    if last <= 0:
        raise ValueError("--last deve ser maior que zero.")

    target = pd.Timestamp(target_date).normalize()
    eligible = data[data["Date"] <= target]

    if eligible.empty:
        raise RuntimeError(
            f"Nenhum pregao encontrado em ou antes de {target.date()} no periodo selecionado."
        )

    truth_index = int(eligible.index[-1])

    if truth_index < last:
        raise RuntimeError(
            f"Pelo menos {last} pregoes anteriores sao obrigatorios antes de {target.date()}. "
            "Use um --start mais antigo."
        )

    truth = data.loc[truth_index]
    selected = data.iloc[truth_index - last : truth_index].reset_index(drop=True)
    payload = build_payload(selected)
    metadata = {
        "mode": "target_date",
        "target_date": target.date().isoformat(),
        "prediction_date": pd.Timestamp(truth["Date"]).date().isoformat(),
        "real_close": float(truth["Close"]),
        "last_known_close": float(selected["Close"].iloc[-1]),
    }
    return payload, selected, metadata


def build_metadata(
    args: argparse.Namespace,
    selected: pd.DataFrame,
    mode_metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "ticker": args.ticker,
        "requested_start": args.start,
        "requested_end": args.end,
        "target_date": mode_metadata["target_date"],
        "prediction_date": mode_metadata["prediction_date"],
        "real_close": mode_metadata["real_close"],
        "last_known_close": mode_metadata["last_known_close"],
        "first_exported_date": selected["Date"].iloc[0].date().isoformat(),
        "last_exported_date": selected["Date"].iloc[-1].date().isoformat(),
        "exported_records": len(selected),
        "mode": mode_metadata["mode"],
    }


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    metadata_path = DEFAULT_METADATA_OUTPUT

    try:
        data = fetch_data(args.ticker, args.start, args.end)
        if args.target_date:
            payload, selected, mode_metadata = build_target_date_window(
                data, args.target_date, args.last
            )
        else:
            payload, selected, mode_metadata = build_latest_window(data, args.last)
    except Exception as exc:
        raise SystemExit(f"Erro: {exc}") from None

    metadata = build_metadata(args, selected, mode_metadata)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    formatted_payload = json.dumps(payload, indent=2)
    print("=" * 60)
    print("EXPORTACAO DE PAYLOAD PARA /predict")
    print("=" * 60)
    print(f"Ticker: {args.ticker}")
    print(f"Periodo solicitado: {args.start} ate {args.end}")
    print(f"Pregoes encontrados: {len(data)}")
    print(f"Pregoes exportados: {len(selected)}")
    print(f"Modo: {metadata['mode']}")
    if args.target_date:
        print(f"Data alvo solicitada: {metadata['target_date']}")
        print(f"Data real usada para previsao: {metadata['prediction_date']}")
        print(f"Close real na data prevista: {metadata['real_close']:.2f}")
    else:
        print(
            "A API ira prever o proximo pregao apos a ultima data exportada."
        )
    print(f"Ultimo Close conhecido: {metadata['last_known_close']:.2f}")
    print(f"Primeira data exportada: {selected['Date'].iloc[0].date()}")
    print(f"Ultima data exportada: {selected['Date'].iloc[-1].date()}")
    print(f"JSON salvo em: {output_path}")
    print(f"Metadados salvos em: {metadata_path}")
    print("-" * 60)
    print(formatted_payload)
    print("=" * 60)


if __name__ == "__main__":
    main()
