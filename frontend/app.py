"""Dashboard Streamlit para apresentacao dos resultados do Tech Challenge."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "scripts" / "output"
SUMMARY_PATH = OUTPUT_DIR / "backtest_2025_summary.json"
MONTHLY_PATH = OUTPUT_DIR / "backtest_2025_monthly_metrics.csv"
CUSTOM_PATH = OUTPUT_DIR / "custom_period_prediction.json"
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
API_METRICS_URL = f"{API_BASE_URL}/metrics"


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def fetch_api_metrics() -> dict[str, Any] | None:
    try:
        response = requests.get(API_METRICS_URL, timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def brl(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"R$ {float(value):.2f}"


def pct(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{float(value):.2f}%"


def show_model_section() -> None:
    st.header("Modelo")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Ticker", "PETR4.SA")
    col2.metric("Modelo", "LSTM")
    col3.metric("Features", "Close + Volume")
    col4.metric("Look back", "30 pregoes")
    col5.metric("Previsao", "Proximo pregao")


def show_production_monitoring() -> None:
    st.header("Monitoramento em Producao")

    col_refresh, col_auto = st.columns([1, 3])
    refresh_clicked = col_refresh.button("Atualizar monitoramento")
    auto_refresh = col_auto.checkbox("Atualizar automaticamente")

    if refresh_clicked:
        st.cache_data.clear()

    metrics = fetch_api_metrics()
    if metrics is None:
        st.warning(
            "Monitoramento da API indisponivel. Inicie a API com "
            "docker compose up --build ou uvicorn api.main:app --reload."
        )
        return

    runtime = metrics.get("runtime", {})
    system = metrics.get("system", {})

    row1 = st.columns(4)
    row1[0].metric("Total de requests", int(runtime.get("total_requests", 0)))
    row1[1].metric("Previsoes com sucesso", int(runtime.get("successful_predictions", 0)))
    row1[2].metric("Previsoes com falha", int(runtime.get("failed_predictions", 0)))
    row1[3].metric(
        "Tempo medio de inferencia (ms)",
        f"{float(runtime.get('avg_inference_time_ms', 0.0)):.2f}",
    )

    row2 = st.columns(3)
    row2[0].metric(
        "Ultima inferencia (ms)",
        f"{float(runtime.get('last_inference_time_ms', 0.0)):.2f}",
    )
    row2[1].metric("Uso de CPU %", f"{float(system.get('cpu_percent', 0.0)):.2f}%")
    row2[2].metric(
        "Uso de memoria %", f"{float(system.get('memory_percent', 0.0)):.2f}%"
    )

    if auto_refresh:
        time.sleep(5)
        st.rerun()


def show_backtest_summary(summary: dict[str, Any] | None) -> None:
    st.header("Resumo do Backtest 2025")
    if summary is None:
        st.warning("Execute primeiro python scripts/backtest_2025_by_month.py")
        return

    row1 = st.columns(3)
    row1[0].metric("Total de previsoes", int(summary["total_predictions"]))
    row1[1].metric("MAPE LSTM", pct(summary["lstm_mape"]))
    row1[2].metric("MAPE Random Walk", pct(summary["baseline_mape"]))

    row2 = st.columns(3)
    row2[0].metric("MAE LSTM", brl(summary["lstm_mae"]))
    row2[1].metric("MAE Random Walk", brl(summary["baseline_mae"]))
    row2[2].metric("Directional Accuracy", pct(summary["directional_accuracy"]))


def show_monthly_comparison(monthly: pd.DataFrame | None) -> None:
    st.header("Comparacao Mensal")
    if monthly is None:
        st.warning("Execute primeiro python scripts/backtest_2025_by_month.py")
        return

    columns = [
        "month",
        "total_predictions",
        "lstm_mape",
        "baseline_mape",
        "directional_accuracy",
        "lstm_vs_baseline_mape_diff",
    ]
    table = monthly[columns].copy()
    st.dataframe(table, use_container_width=True, hide_index=True)

    chart_data = table.set_index("month")[["lstm_mape", "baseline_mape"]]
    st.subheader("MAPE por mes")
    st.line_chart(chart_data)


def show_custom_test(custom: dict[str, Any] | None) -> None:
    st.header("Teste Customizado")
    if custom is None:
        st.warning(
            "Execute primeiro python scripts/predict_custom_period.py "
            "--start 2025-03-01 --end 2025-04-15"
        )
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Data prevista", custom["prediction_date"])
    col2.metric("Ultimo Close conhecido", brl(custom["last_known_close"]))
    col3.metric("Close real", brl(custom["real_close"]))

    col4, col5, col6 = st.columns(3)
    col4.metric("Previsao LSTM", brl(custom["predicted_close"]))
    col5.metric("Random Walk", brl(custom["baseline_close"]))
    col6.metric("Direcao", custom["predicted_direction"])

    col7, col8 = st.columns(2)
    col7.metric("Erro % LSTM", pct(custom["lstm_percentage_error"]))
    col8.metric("Erro % Random Walk", pct(custom["baseline_percentage_error"]))

    st.write(f"Direcao prevista: **{custom['predicted_direction']}**")
    st.write(f"Direcao real: **{custom['real_direction']}**")
    if custom["directional_hit"]:
        st.success("A LSTM acertou a direcao")
    else:
        st.error("A LSTM errou a direcao")


def show_interpretation() -> None:
    st.header("Interpretacao")
    st.write(
        "- O Random Walk e um baseline forte em series financeiras porque precos diarios tendem a ser persistentes."
    )
    st.write(
        "- O objetivo do projeto e demonstrar um pipeline completo com coleta, preprocessamento, LSTM, API e avaliacao."
    )
    st.write(
        "- A LSTM nao garante lucro financeiro e nao deve ser interpretada como recomendacao de investimento."
    )
    st.write("- A previsao e sempre D+1 e usa dados reais dos ultimos 30 pregoes.")


def main() -> None:
    st.set_page_config(
        page_title="Tech Challenge - Previsao de Acoes com LSTM",
        layout="wide",
    )
    st.title("Tech Challenge - Previsao de Acoes com LSTM")

    summary = load_json(SUMMARY_PATH)
    monthly = load_csv(MONTHLY_PATH)
    custom = load_json(CUSTOM_PATH)

    show_model_section()
    show_production_monitoring()
    show_backtest_summary(summary)
    show_monthly_comparison(monthly)
    show_custom_test(custom)
    show_interpretation()


if __name__ == "__main__":
    main()
