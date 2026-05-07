"""Schemas Pydantic para a API de previsao."""

from pydantic import BaseModel, ConfigDict, Field


class RootResponse(BaseModel):
    project: str = Field(
        examples=["Tech Challenge - API de Previsao de Acoes com LSTM"],
        description="Nome do projeto.",
    )
    status: str = Field(examples=["online"], description="Status de execucao da API.")
    docs: str = Field(examples=["/docs"], description="Caminho da Swagger UI.")
    health: str = Field(examples=["/health"], description="Caminho do health check.")
    predict: str = Field(examples=["/predict"], description="Caminho do endpoint de previsao.")


class HistoryRecord(BaseModel):
    Close: float = Field(
        gt=0,
        examples=[36.1],
        description="Preco de fechamento ajustado de um pregao real.",
    )
    Volume: float = Field(
        gt=0,
        examples=[42000000],
        description="Volume negociado no mesmo pregao real.",
    )


class PredictRequest(BaseModel):
    history: list[HistoryRecord] = Field(
        description="Lista cronologica com pelo menos os ultimos 30 pregoes reais.",
        examples=[
            [
                {"Close": 36.10, "Volume": 42000000},
                {"Close": 36.25, "Volume": 41500000},
            ]
        ],
    )


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    ticker: str = Field(examples=["PETR4.SA"], description="Ticker previsto pelo modelo.")
    predicted_close: float = Field(examples=[36.42], description="Fechamento D+1 previsto em BRL.")
    currency: str = Field(examples=["BRL"], description="Moeda da previsao.")
    days_ahead: int = Field(examples=[1], description="Horizonte da previsao. Esta API suporta apenas D+1.")
    look_back: int = Field(examples=[30], description="Numero de pregoes reais usados como entrada.")
    features_used: list[str] = Field(examples=[["Close", "Volume"]], description="Features de entrada do modelo.")
    model_type: str = Field(examples=["LSTM"], description="Arquitetura principal do modelo.")
    model_mape: float | None = Field(examples=[2.52], description="MAPE de validacao vindo dos metadados do modelo.")
    directional_accuracy: float | None = Field(
        examples=[53.89],
        description="Directional Accuracy complementar vinda dos metadados do modelo.",
    )
    inference_time_ms: float = Field(examples=[12.4], description="Latencia de inferencia medida em milissegundos.")


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(examples=["ok"], description="Status de saude da API.")
    model_loaded: bool = Field(examples=[True], description="Indica se os artefatos do modelo foram carregados.")
    ticker: str = Field(examples=["PETR4.SA"], description="Ticker do modelo carregado.")
    look_back: int = Field(examples=[30], description="Janela look-back do modelo carregado.")
    features: list[str] = Field(examples=[["Close", "Volume"]], description="Features do modelo carregado.")
    model_type: str | None = Field(examples=["LSTM"], description="Tipo do modelo carregado.")
    model_mape: float | None = Field(examples=[2.52], description="MAPE de validacao do modelo carregado.")


class MetricsResponse(BaseModel):
    total_requests: int
    avg_response_time_ms: float
    p95_response_time_ms: float
    errors: int
    requests_by_endpoint: dict[str, int]
