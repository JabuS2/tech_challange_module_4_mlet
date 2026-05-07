"""Limpa e preprocessa dados de mercado coletados."""

from pathlib import Path

import pandas as pd


def _ticker_slug(ticker: str) -> str:
    return ticker.replace(".", "")


def load_and_clean(raw_csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(raw_csv_path)
    rows_initial = len(df)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    numeric_columns = ["Open", "High", "Low", "Close", "Volume"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Date", *numeric_columns])
    rows_after_dropna = len(df)

    df = df.drop_duplicates(subset=["Date"])
    df = df.sort_values("Date", ascending=True).reset_index(drop=True)
    rows_after_dedup = len(df)

    valid_price_volume = (
        (df["Open"] > 0)
        & (df["High"] > 0)
        & (df["Low"] > 0)
        & (df["Close"] > 0)
        & (df["Volume"] > 0)
    )
    df = df.loc[valid_price_volume].reset_index(drop=True)
    rows_after_price_volume = len(df)

    valid_ohlc = (
        (df["High"] >= df["Low"])
        & (df["High"] >= df["Open"])
        & (df["High"] >= df["Close"])
        & (df["Low"] <= df["Open"])
        & (df["Low"] <= df["Close"])
    )
    df = df.loc[valid_ohlc].reset_index(drop=True)
    rows_after_ohlc = len(df)

    # Filtro de anomalia, nao suavizacao: movimentos validos ate 30% sao mantidos.
    df["daily_return"] = df["Close"].pct_change()
    valid_return = df["daily_return"].isna() | (df["daily_return"].abs() <= 0.30)
    df = df.loc[valid_return].drop(columns=["daily_return"]).reset_index(drop=True)
    rows_after_extreme_returns = len(df)

    df["Close"] = df["Close"].astype("float64")

    cleaning_summary = {
        "rows_initial": int(rows_initial),
        "rows_after_dropna": int(rows_after_dropna),
        "rows_after_dedup": int(rows_after_dedup),
        "rows_after_price_volume": int(rows_after_price_volume),
        "rows_after_ohlc": int(rows_after_ohlc),
        "rows_after_extreme_returns": int(rows_after_extreme_returns),
        "rows_removed_total": int(rows_initial - rows_after_extreme_returns),
    }
    df.attrs["cleaning_summary"] = cleaning_summary
    df.attrs["preprocessing_rules"] = [
        "Date parsed with pd.to_datetime(errors='coerce')",
        "Open, High, Low, Close and Volume converted with pd.to_numeric(errors='coerce')",
        "Rows with null Date or OHLCV values removed",
        "Duplicate Date rows removed",
        "Rows with Open, High, Low or Close <= 0 removed",
        "Rows with Volume <= 0 removed",
        "Rows with inconsistent OHLC candles removed",
        "Rows with abs(Close.pct_change()) > 0.30 removed; first row preserved",
    ]

    print("Resumo da limpeza de preprocessamento")
    print(f"Linhas iniciais: {rows_initial}")
    print(f"Apos dropna: {rows_after_dropna}")
    print(f"Apos remocao de duplicatas: {rows_after_dedup}")
    print(f"Apos filtro de preco/volume: {rows_after_price_volume}")
    print(f"Apos filtro de OHLC inconsistente: {rows_after_ohlc}")
    print(f"Apos filtro de retornos extremos: {rows_after_extreme_returns}")
    print(f"Total de linhas removidas: {rows_initial - rows_after_extreme_returns}")

    return df


def save_processed(df_clean: pd.DataFrame, output_dir: str | Path, ticker: str) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    processed_csv_path = output_path / f"processed_{_ticker_slug(ticker)}.csv"
    df_clean.to_csv(processed_csv_path, index=False)
    return processed_csv_path
