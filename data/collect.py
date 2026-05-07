"""Coleta dados brutos de mercado com yfinance."""

from pathlib import Path

import pandas as pd
import yfinance as yf

TICKER = "PETR4.SA"
START_DATE = "2010-01-01"
END_DATE = "2024-12-31"


def _ticker_slug(ticker: str) -> str:
    return ticker.replace(".", "")


def collect(
    ticker: str,
    start_date: str,
    end_date: str,
    output_dir: str | Path,
) -> pd.DataFrame:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)
    if df.empty:
        raise ValueError(f"Nenhum dado retornado para o ticker {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        else:
            df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    df = df[columns].dropna()

    raw_csv_path = output_path / f"raw_{_ticker_slug(ticker)}.csv"
    df.to_csv(raw_csv_path, index=False)

    print(f"Ticker: {ticker}")
    print(f"Periodo: {start_date} ate {end_date}")
    print(f"Linhas coletadas: {len(df)}")
    print(f"CSV bruto salvo em: {raw_csv_path}")

    return df
