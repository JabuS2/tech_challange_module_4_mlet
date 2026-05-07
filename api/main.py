"""Configuracao FastAPI para a API de previsao com LSTM."""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException, Response, status

from .monitoring import MetricsMiddleware
from .predictor import Predictor
from .schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    RootResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "model"))
predictor: Predictor | None = None
startup_error: str | None = None
API_STATS: dict[str, int | float] = {
    "total_requests": 0,
    "successful_predictions": 0,
    "failed_predictions": 0,
    "avg_inference_time_ms": 0.0,
    "last_inference_time_ms": 0.0,
}


def _load_model_info() -> dict[str, Any]:
    path = MODEL_PATH / "model_info.json"
    if not path.exists():
        raise FileNotFoundError(f"Metadados do modelo nao encontrados em {path}.")

    with open(path, encoding="utf-8") as f:
        return json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, startup_error

    logger.info("Iniciando API com MODEL_PATH=%s", MODEL_PATH)
    API_STATS.update(
        {
            "total_requests": 0,
            "successful_predictions": 0,
            "failed_predictions": 0,
            "avg_inference_time_ms": 0.0,
            "last_inference_time_ms": 0.0,
        }
    )
    try:
        predictor = Predictor(MODEL_PATH)
        startup_error = None
        logger.info(
            "Inicializacao concluida; modelo carregado. ticker=%s look_back=%s features=%s",
            predictor.ticker,
            predictor.look_back,
            predictor.features,
        )
    except Exception as exc:
        predictor = None
        startup_error = str(exc)
        logger.exception("API iniciada sem modelo carregado.")

    yield


app = FastAPI(
    title="Tech Challenge - API de Previsao de Acoes com LSTM",
    description=(
        "Servico FastAPI para previsao D+1 do preco de fechamento de acoes usando "
        "um modelo LSTM em TensorFlow/Keras. O modelo final preve o fechamento da "
        "PETR4.SA em BRL a partir dos ultimos 30 pregoes reais usando apenas "
        "Close e Volume. A API nao faz previsao multi-step iterativa."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(MetricsMiddleware)


@app.get("/", response_model=RootResponse, summary="Visao geral da API")
def root():
    return RootResponse(
        project="Tech Challenge - API de Previsao de Acoes com LSTM",
        status="online",
        docs="/docs",
        health="/health",
        predict="/predict",
    )


@app.get("/health", response_model=HealthResponse, summary="Verificar status da API e do modelo")
def health(response: Response):
    if predictor is None:
        logger.warning("Health check falhou: modelo indisponivel (%s)", startup_error)
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            ticker="",
            look_back=0,
            features=[],
            model_type=None,
            model_mape=None,
        )

    return HealthResponse(
        status="ok",
        model_loaded=True,
        ticker=predictor.ticker,
        look_back=predictor.look_back,
        features=predictor.features,
        model_type="LSTM",
        model_mape=predictor.model_mape,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Prever o proximo preco de fechamento",
    description=(
        "Preve o Close D+1 da PETR4.SA a partir de pelo menos os ultimos 30 "
        "pregoes reais. Cada item de history deve conter valores positivos de "
        "Close e Volume. O endpoint nao faz previsao multi-step iterativa."
    ),
)
def predict(request: PredictRequest):
    API_STATS["total_requests"] += 1

    if predictor is None:
        API_STATS["failed_predictions"] += 1
        logger.error("Previsao rejeitada: modelo indisponivel (%s)", startup_error)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Modelo nao carregado: {startup_error or 'erro desconhecido'}",
        )

    try:
        logger.info("Endpoint /predict recebeu %d registros de historico", len(request.history))
        history = [record.model_dump() for record in request.history]
        predicted_close, inference_time_ms = predictor.predict_next_close(history)
    except ValueError as exc:
        API_STATS["failed_predictions"] += 1
        logger.warning("Erro de validacao na previsao: %s", exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        API_STATS["failed_predictions"] += 1
        logger.exception("Erro inesperado na previsao")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erro inesperado de inferencia.",
        ) from exc

    successful_predictions = int(API_STATS["successful_predictions"]) + 1
    previous_avg = float(API_STATS["avg_inference_time_ms"])
    API_STATS["successful_predictions"] = successful_predictions
    API_STATS["last_inference_time_ms"] = inference_time_ms
    API_STATS["avg_inference_time_ms"] = (
        (previous_avg * (successful_predictions - 1)) + inference_time_ms
    ) / successful_predictions
    logger.info("Inferencia concluida em %.2f ms", inference_time_ms)

    return PredictResponse(
        ticker=predictor.ticker,
        predicted_close=round(predicted_close, 4),
        currency="BRL",
        days_ahead=1,
        look_back=predictor.look_back,
        features_used=predictor.features,
        model_type="LSTM",
        model_mape=predictor.model_mape,
        directional_accuracy=predictor.directional_accuracy,
        inference_time_ms=round(inference_time_ms, 2),
    )


@app.get("/metrics", response_model=dict[str, Any], summary="Metricas operacionais da API")
def metrics():
    model_metrics = {
        "ticker": predictor.ticker if predictor else None,
        "model_type": "LSTM" if predictor else None,
        "mape": predictor.model_mape if predictor else None,
        "directional_accuracy": predictor.directional_accuracy if predictor else None,
    }
    runtime_metrics = {
        "total_requests": int(API_STATS["total_requests"]),
        "successful_predictions": int(API_STATS["successful_predictions"]),
        "failed_predictions": int(API_STATS["failed_predictions"]),
        "avg_inference_time_ms": round(float(API_STATS["avg_inference_time_ms"]), 2),
        "last_inference_time_ms": round(float(API_STATS["last_inference_time_ms"]), 2),
    }
    system_metrics = {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "memory_percent": psutil.virtual_memory().percent,
    }
    return {
        "model": model_metrics,
        "runtime": runtime_metrics,
        "system": system_metrics,
    }


@app.get("/model-info", response_model=dict[str, Any])
def model_info():
    try:
        return _load_model_info()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
