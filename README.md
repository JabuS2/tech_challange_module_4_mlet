# Tech Challenge - API de Previsao de Acoes com LSTM

## Visao Geral do Projeto

Este projeto preve o proximo preco de fechamento (`Close D+1`) da `PETR4.SA` usando um modelo de regressao LSTM em TensorFlow/Keras. A API final retorna o fechamento previsto em BRL a partir dos ultimos 30 pregoes reais informados pelo usuario.

A solucao foi construida para o Tech Challenge da FIAP e cobre coleta de dados, preprocessamento, treinamento LSTM, avaliacao do modelo, inferencia com FastAPI, empacotamento com Docker, scripts de avaliacao com dados reais de 2025 e dashboard Streamlit.

## Arquitetura

- Pipeline de dados: baixa dados diarios da PETR4.SA no Yahoo Finance com `yfinance`.
- Preprocessamento: remove nulos, datas duplicadas, valores OHLCV invalidos, candles inconsistentes, volume zero e retornos diarios acima de 30%.
- Treinamento: usa um modelo LSTM de regressao para prever `Close D+1`.
- Artefatos do modelo: salvos em `model/` como `.keras`, scalers, metricas e metadados.
- API: FastAPI carrega o modelo uma vez no startup e atende o endpoint `/predict`.
- Docker: Compose sobe a API FastAPI e o dashboard Streamlit como servicos separados.

## Estrutura do Projeto

```text
tech_challenge_4/
+-- api/
+-- data/
+-- frontend/
+-- model/
+-- notebooks/
+-- scripts/
+-- requirements.txt
+-- docker-compose.yml
+-- README.md
```

## Tech Stack

- Python
- TensorFlow / Keras
- FastAPI
- Streamlit
- Docker
- yfinance
- scikit-learn
- Pandas
- NumPy

## Dataset

- Fonte: Yahoo Finance via `yfinance`
- Ticker: `PETR4.SA`
- Periodo de treino: `2010-01-01` ate `2024-12-31`
- Precos: ajustados com `auto_adjust=True`
- Avaliacao fora da amostra: dados reais de 2025

## Modelo Final

- Tipo do modelo: `LSTM`
- Target: `Close D+1`
- Feature set: `Close`, `Volume`
- Look back: 30 pregoes reais
- Horizonte de previsao: um dia a frente
- Sem previsao multi-step iterativa
- Sem download automatico de dados dentro do `/predict`

Artefatos esperados:

```text
model/
+-- lstm_model.keras
+-- best_lstm_model.keras
+-- feature_scaler.pkl
+-- target_scaler.pkl
+-- model_info.json
+-- metrics.json
```

## Metricas

Metricas de validacao da configuracao LSTM selecionada (`Close + Volume`, `LOOK_BACK=30`):

| Metrica | LSTM | Random Walk |
|---|---:|---:|
| MAE | 0.4712 | 0.3022 |
| RMSE | 0.6120 | 0.4200 |
| MAPE | 2.52% | 1.55% |
| Directional Accuracy | 53.89% | N/A |

O Random Walk preve o fechamento de amanha como o fechamento de hoje. Em series financeiras, esse e um baseline dificil de superar porque precos diarios sao persistentes e fortemente autocorrelacionados em horizontes curtos. As metricas direcionais sao complementares; a tarefa principal e regressao de preco.

## Backtest Walk-forward

O backtest walk-forward de 2025 usa dados reais fora da amostra. Para cada previsao, a API recebe os 30 pregoes reais anteriores e preve o proximo fechamento.

Avaliacao walk-forward:

- 30 pregoes anteriores -> prever proximo fechamento
- comparar a previsao com o fechamento real observado
- repetir sequencialmente ao longo de 2025

Resumo 2025:

| Metrica | Valor |
|---|---:|
| Total de previsoes | 220 |
| LSTM MAE | 0.4610 |
| LSTM RMSE | 0.6087 |
| LSTM MAPE | 1.53% |
| Baseline MAE | 0.3138 |
| Baseline RMSE | 0.4453 |
| Baseline MAPE | 1.06% |
| Directional Accuracy | 50.91% |

## Uso da API

Rodar localmente:

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Verificacao de saude:

```bash
curl http://localhost:8000/health
```

Resposta esperada:

```json
{
  "status": "ok",
  "model_loaded": true,
  "ticker": "PETR4.SA",
  "look_back": 30,
  "features": ["Close", "Volume"],
  "model_type": "LSTM",
  "model_mape": 2.5175929069519043
}
```

Request de previsao:

O exemplo abaixo esta abreviado para facilitar a leitura. Em uso real, a API exige os ultimos 30 pregoes reais.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "history": [
      {"Close": 36.10, "Volume": 42000000},
      {"Close": 36.25, "Volume": 41500000},
      {"Close": 36.40, "Volume": 43000000}
    ]
  }'
```

Em uso real, envie os 30 ultimos pregoes reais em ordem cronologica.

Response de previsao:

```json
{
  "ticker": "PETR4.SA",
  "predicted_close": 36.42,
  "currency": "BRL",
  "days_ahead": 1,
  "look_back": 30,
  "features_used": ["Close", "Volume"],
  "model_type": "LSTM",
  "model_mape": 2.5175929069519043,
  "directional_accuracy": 53.888888888888886,
  "inference_time_ms": 12.4
}
```

Exemplo em Python:

```python
import requests

payload = {
    "history": [
        {"Close": 36.10, "Volume": 42000000},
        {"Close": 36.25, "Volume": 41500000},
        {"Close": 36.40, "Volume": 43000000},
    ]
}

response = requests.post("http://localhost:8000/predict", json=payload, timeout=30)
response.raise_for_status()
print(response.json())
```

## Docker

Build:

```bash
docker build -t tech-challenge-lstm .
```

Rodar com o modelo montado:

```bash
docker run -p 8000:8000 -e MODEL_PATH=/app/model -v ./model:/app/model tech-challenge-lstm
```

Docker Compose:

```bash
docker compose up --build
```

O Compose sobe:

- API: `http://localhost:8000`
- Dashboard Streamlit: `http://localhost:8501`

## Swagger

Acesse a documentacao interativa da API:

```text
http://localhost:8000/docs
```

A pagina Swagger documenta `/`, `/health`, `/predict`, `/metrics` e `/model-info`.

## Monitoramento

A API expoe monitoramento operacional simples em memoria para fins academicos e demonstrativos. Ela acompanha requests de previsao, inferencias com sucesso e com falha, latencia media de inferencia, ultima latencia, uso de CPU e uso de memoria.

Consultar metricas em runtime:

```bash
curl http://localhost:8000/metrics
```

Exemplo de resposta:

```json
{
  "model": {
    "ticker": "PETR4.SA",
    "model_type": "LSTM",
    "mape": 2.52,
    "directional_accuracy": 53.89
  },
  "runtime": {
    "total_requests": 12,
    "successful_predictions": 11,
    "failed_predictions": 1,
    "avg_inference_time_ms": 118.4,
    "last_inference_time_ms": 122.5
  },
  "system": {
    "cpu_percent": 15.2,
    "memory_percent": 42.1
  }
}
```

As metricas ficam apenas em memoria e reiniciam quando o processo da API e reiniciado.

## Scripts

Demo com os ultimos 31 pregoes reais de 2025:

```bash
python scripts/demo_real_2025_prediction.py
```

Backtest mensal walk-forward com dados reais de 2025:

```bash
python scripts/backtest_2025_by_month.py
```

Teste de periodo customizado:

```bash
python scripts/predict_custom_period.py --start 2025-03-01 --end 2025-04-15
```

Exportar um payload JSON para Swagger ou testes manuais do `/predict`. Este comando gera uma janela para prever o proximo pregao apos a ultima data exportada:

```bash
python scripts/export_endpoint_payload.py --start 2025-01-01 --end 2025-04-15
```

Exportar um payload que tenta prever uma data real especifica. A data alvo fica fora do payload e e usada apenas como ground truth:

```bash
python scripts/export_endpoint_payload.py --start 2025-01-01 --end 2025-04-15 --target-date 2025-04-15
```

Os outputs dos scripts sao salvos em:

```text
scripts/output/
```

## Dashboard Streamlit

O dashboard Streamlit oferece uma apresentacao visual simples para o video final. Ele le os arquivos gerados pelos scripts de avaliacao de 2025 e mostra metadados do modelo, cards do backtest, metricas mensais, grafico de MAPE, resultado customizado e metricas de monitoramento em producao vindas do endpoint `/metrics`.

Ao rodar localmente fora do Docker, o dashboard usa `API_BASE_URL=http://localhost:8000` por padrao. Com Docker Compose, o servico frontend recebe `API_BASE_URL=http://api:8000` para acessar a API pela rede interna do Compose.

## Visualizacao Previa do Dashboard

Adicione aqui uma captura de tela do dashboard Streamlit antes de publicar o repositorio final ou gravar o video de apresentacao.

Com Docker Compose:

```bash
docker compose up --build
```

Depois acesse:

```text
http://localhost:8501
```

Instalar dependencias:

```bash
pip install -r requirements.txt
```

Rodar o dashboard:

```bash
streamlit run frontend/app.py
```

Se o dashboard mostrar avisos de arquivos ausentes, rode primeiro:

```bash
python scripts/backtest_2025_by_month.py
python scripts/predict_custom_period.py --start 2025-03-01 --end 2025-04-15
```

## Limitacoes

- Mercados financeiros sao ruidosos e nao estacionarios.
- Random Walk continua competitivo para previsao diaria de fechamento.
- O modelo preve apenas `D+1`.
- A API nao faz previsao multi-step iterativa.
- O modelo nao garante decisoes de trading lucrativas.
- A previsao depende do envio correto dos ultimos 30 pregoes reais pelo usuario.
