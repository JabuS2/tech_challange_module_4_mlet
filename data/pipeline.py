"""Executa o pipeline de coleta e preprocessamento de dados."""

import json
from datetime import datetime, timezone
from pathlib import Path

try:
    from data import collect, preprocess
except ModuleNotFoundError:
    import collect
    import preprocess


def _ticker_slug(ticker: str) -> str:
    return ticker.replace(".", "")


def run_pipeline(
    ticker: str,
    start_date: str,
    end_date: str,
    output_dir: str | Path,
) -> dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    collect.collect(ticker, start_date, end_date, output_path)
    raw_csv_path = output_path / f"raw_{_ticker_slug(ticker)}.csv"

    df_clean = preprocess.load_and_clean(raw_csv_path)
    cleaning_summary = df_clean.attrs.get("cleaning_summary", {})
    preprocessing_rules = df_clean.attrs.get("preprocessing_rules", [])
    preprocess.save_processed(df_clean, output_path, ticker)

    dataset_info = {
        "ticker": ticker,
        "start_date": start_date,
        "end_date": end_date,
        "preprocessing_rules": preprocessing_rules,
        "rows_before_cleaning": cleaning_summary.get("rows_initial"),
        "rows_after_cleaning": cleaning_summary.get("rows_after_extreme_returns"),
        "rows_removed_cleaning": cleaning_summary.get("rows_removed_total"),
        "cleaning_summary": cleaning_summary,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(output_path / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=2)

    processed_csv_path = output_path / f"processed_{_ticker_slug(ticker)}.csv"
    metadata_path = output_path / "dataset_info.json"

    print("Pipeline concluido com sucesso.")
    print(f"Linhas processadas: {len(df_clean)}")
    print(f"CSV processado salvo em: {processed_csv_path}")
    print(f"Metadados salvos em: {metadata_path}")

    return dataset_info


if __name__ == "__main__":
    run_pipeline(
        ticker=collect.TICKER,
        start_date=collect.START_DATE,
        end_date=collect.END_DATE,
        output_dir="data/output",
    )
