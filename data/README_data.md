# Pipeline de Dados

Este diretorio contem o pipeline standalone de coleta e preprocessamento dos dados usados no treinamento no Google Colab.

Configuracao padrao atual:

- Ticker: `PETR4.SA`
- Periodo: `2010-01-01` ate `2024-12-31`
- Coleta via `yfinance` com `auto_adjust=True`

## Visao Geral do Pipeline

Fluxo principal:

```text
collect.py -> preprocess.py -> pipeline.py -> data/output/
```

Etapas:

1. Coleta dos dados brutos via Yahoo Finance.
2. Limpeza de registros invalidos ou inconsistentes.
3. Salvamento do CSV processado.
4. Salvamento dos metadados em `dataset_info.json`.

## Instalar dependencias

```bash
pip install -r requirements.txt
```

## Rodar o pipeline

```bash
python data/pipeline.py
```

## Regras de preprocessamento

O preprocessamento remove registros claramente invalidos sem suavizar artificialmente a serie de `Close`.

Regras aplicadas:

- conversao de `Date` com `pd.to_datetime(errors="coerce")`;
- conversao de `Open`, `High`, `Low`, `Close` e `Volume` para numerico com `errors="coerce"`;
- remocao de valores nulos em `Date` ou OHLCV;
- remocao de duplicatas por `Date`;
- remocao de precos invalidos (`Open`, `High`, `Low`, `Close` <= 0);
- remocao de `Volume <= 0`;
- remocao de candles OHLC inconsistentes;
- remocao de retornos diarios extremos com `abs(Close.pct_change()) > 0.30`, preservando a primeira linha.

O limite de 30% reduz registros potencialmente corrompidos ou anomalias extremas que podem destabilizar o treinamento da LSTM. Movimentos abaixo desse limite sao preservados.

O pipeline nao suaviza `Close`, nao altera o target e nao gera dados sinteticos, para preservar a dinamica real da serie financeira.

## Validacao Temporal

O treinamento principal no notebook faz split temporal entre treino e validacao antes do ajuste dos scalers. Isso evita leakage de informacao futura da validacao para o treino.

O CSV processado preserva a ordem temporal dos pregoes. O notebook usa esse CSV para recriar as features finais, montar as janelas, fazer o split temporal e ajustar os scalers apenas com dados de treino.

## Dataset atual

Com a configuracao padrao atual, o ultimo `dataset_info.json` gerado registrou:

- Linhas antes da limpeza: `3724`
- Linhas apos limpeza: conforme `rows_after_cleaning`
- Linhas removidas na limpeza: conforme `rows_removed_cleaning`

As quantidades de sequencias, treino e validacao sao calculadas no notebook principal, pois dependem do feature set e do `LOOK_BACK` escolhido.

## Arquivos gerados

| Arquivo | Descricao |
|---|---|
| `data/output/raw_PETR4SA.csv` | Dados brutos baixados via yfinance com Date, Open, High, Low, Close e Volume. |
| `data/output/processed_PETR4SA.csv` | Dados limpos, ordenados por data e sem duplicatas. |
| `data/output/dataset_info.json` | Metadados do dataset gerado, incluindo regras e resumo de limpeza. |

Os CSVs e metadados gerados em `data/output/` ficam no `.gitignore` e nao devem ser commitados.

## Uso no Colab

Depois de gerar os arquivos localmente, faca upload manual de `processed_PETR4SA.csv` e de `dataset_info.json` para o ambiente do Colab. O notebook principal recria as features financeiras, faz o split temporal antes dos scalers e salva `feature_scaler.pkl` e `target_scaler.pkl` para a API.

O pipeline nao gera mais arquivos `.npy`. O treinamento LSTM principal usa `processed_PETR4SA.csv` e `dataset_info.json`.
