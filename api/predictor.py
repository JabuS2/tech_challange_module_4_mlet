"""Servico de previsao para o modelo LSTM final com Close/Volume."""

import json
import logging
from pathlib import Path
from time import perf_counter

from .data_fetcher import REQUIRED_FEATURES, build_model_window

logger = logging.getLogger(__name__)


class Predictor:
    def __init__(self, model_dir: str | Path):
        import joblib
        from tensorflow.keras.models import load_model

        self.model_dir = Path(model_dir)
        self.model = load_model(self.model_dir / "lstm_model.keras")
        self.feature_scaler = joblib.load(self.model_dir / "feature_scaler.pkl")
        self.target_scaler = joblib.load(self.model_dir / "target_scaler.pkl")

        with open(self.model_dir / "model_info.json", encoding="utf-8") as f:
            self.model_info = json.load(f)

        metrics_path = self.model_dir / "metrics.json"
        self.metrics = {}
        if metrics_path.exists():
            with open(metrics_path, encoding="utf-8") as f:
                self.metrics = json.load(f)

        self.ticker = self.model_info.get("ticker", "PETR4.SA")
        self.look_back = int(self.model_info.get("look_back", 30))
        self.features = self.model_info.get("features", REQUIRED_FEATURES)
        self.n_features = int(self.model_info.get("n_features", len(self.features)))

        if self.look_back != 30:
            raise ValueError(f"look_back inesperado={self.look_back}; esperado 30.")
        if self.features != REQUIRED_FEATURES:
            raise ValueError(
                f"Features do modelo inesperadas {self.features}; esperado {REQUIRED_FEATURES}."
            )
        if self.n_features != 2:
            raise ValueError(f"n_features inesperado={self.n_features}; esperado 2.")

        logger.info(
            "Modelo carregado com sucesso: ticker=%s look_back=%s features=%s",
            self.ticker,
            self.look_back,
            self.features,
        )

    @property
    def model_mape(self) -> float | None:
        value = self.model_info.get("metrics", {}).get("mape")
        if value is None:
            value = self.metrics.get("lstm", {}).get("mape")
        return float(value) if value is not None else None

    @property
    def directional_accuracy(self) -> float | None:
        value = self.model_info.get("metrics", {}).get("directional_accuracy")
        if value is None:
            value = self.metrics.get("lstm", {}).get("directional_accuracy")
        return float(value) if value is not None else None

    def predict_next_close(self, history: list[dict]) -> tuple[float, float]:
        logger.info("Requisicao de previsao recebida com %d registros", len(history))
        start = perf_counter()

        try:
            raw_window = build_model_window(history, self.features, self.look_back)
            scaled_window = self.feature_scaler.transform(
                raw_window.reshape(-1, self.n_features)
            ).reshape(raw_window.shape)

            if scaled_window.shape != (1, self.look_back, self.n_features):
                raise ValueError(
                    f"Shape escalado inesperado {scaled_window.shape}; "
                    f"esperado {(1, self.look_back, self.n_features)}."
                )

            y_scaled = self.model.predict(scaled_window, verbose=0)
            predicted_close = self.target_scaler.inverse_transform(y_scaled)[0, 0]
            inference_time_ms = (perf_counter() - start) * 1000

            logger.info("Inferencia concluida em %.2f ms", inference_time_ms)
            return float(predicted_close), float(inference_time_ms)
        except Exception:
            logger.exception("Falha na inferencia")
            raise
