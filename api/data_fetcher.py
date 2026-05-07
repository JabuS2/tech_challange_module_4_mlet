"""Preprocessamento da requisicao para a LSTM final com Close/Volume."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


REQUIRED_FEATURES = ["Close", "Volume"]


def build_model_window(
    history: list[dict],
    features: list[str],
    look_back: int,
) -> np.ndarray:
    import numpy as np
    import pandas as pd

    if features != REQUIRED_FEATURES:
        raise ValueError(
            f"Features do modelo inesperadas {features}. Esperado {REQUIRED_FEATURES}."
        )

    if len(history) < look_back:
        raise ValueError(f"Pelo menos {look_back} registros historicos sao obrigatorios.")

    df = pd.DataFrame(history)
    missing = [feature for feature in REQUIRED_FEATURES if feature not in df.columns]
    if missing:
        raise ValueError(f"O historico nao contem os campos obrigatorios: {missing}.")

    for feature in REQUIRED_FEATURES:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")

    if df[REQUIRED_FEATURES].isna().any().any():
        raise ValueError("O historico contem valores nao numericos em Close ou Volume.")

    invalid = (df["Close"] <= 0) | (df["Volume"] <= 0)
    if invalid.any():
        raise ValueError("O historico contem valores invalidos: Close e Volume devem ser > 0.")

    values = df[features].tail(look_back).to_numpy(dtype="float32")
    window = values.reshape(1, look_back, len(features))

    if window.shape != (1, look_back, len(features)):
        raise ValueError(
            f"Shape de entrada inesperado {window.shape}; "
            f"esperado {(1, look_back, len(features))}."
        )

    return window
