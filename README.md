# BTC-USD Multi-Model Deep Learning Analysis

This project studies a hard but practical question:

Can we predict whether Bitcoin will go up or down tomorrow using only daily market data and technical indicators?

The repository is centered around a single end-to-end notebook, `BTC_USD_Multi_Model_DL_Analysis.ipynb`, that:

- downloads and cleans BTC-USD daily OHLCV data,
- engineers technical features such as RSI, MACD, Bollinger Bands, ATR, returns, and volatility,
- converts the data into rolling 30-day sequences,
- compares classical machine learning and deep learning models,
- evaluates them on a strictly chronological holdout split,
- includes scaffolding for hyperparameter tuning, ensembling, backtesting, and model persistence.

The target is binary classification:

- `1` = the next day closes higher (`up`)
- `0` = the next day closes lower or equal (`down`)

This is a direction-prediction project, not a price-regression project.

## Project highlights

- Time-series aware splitting to reduce lookahead bias
- 7 model families compared in one pipeline
- 24 engineered technical indicators on top of raw OHLCV data
- Chronological train / validation / test evaluation
- Feature importance for tree-based models
- Optuna-based XGBoost tuning scaffold
- Ensemble, backtesting, and model-saving sections included in the notebook

## Repository structure

```text
.
|- BTC_USD_Multi_Model_DL_Analysis.ipynb   # Main notebook
|- fetch_data.py                           # Downloads BTC-USD data and creates tomorrow_status
|- data.csv                                # Saved dataset used by the notebook
|- requirements.txt                        # Minimal dependency list for data fetch helper
|- LICENSE
|- README.md
```

## Dataset

Data is sourced from Yahoo Finance through `yfinance` for the ticker `BTC-USD`.

Important note: `fetch_data.py` requests data starting in 2010, but the saved dataset in this repository begins on `2014-09-17`, which is the first available date in `data.csv`.

### Raw data columns

- `Close`
- `High`
- `Low`
- `Open`
- `Volume`
- `tomorrow_status`

The notebook explicitly handles the multi-row Yahoo Finance CSV header format that appears in `data.csv`.

## Experimental setup

Based on the notebook logic and the committed dataset:

- Raw data range: `2014-09-17` to `2026-03-24`
- First usable row after feature engineering: `2014-10-07`
- Final featured dataset: `4,187` rows
- Total columns after feature engineering: `30`
- Predictive features: `29`
- Sequence length: `30` days
- Total sequences: `4,157`

### Chronological split

- Train: `2,909` sequences (`2014-11-06` to `2022-10-23`)
- Validation: `624` sequences (`2022-10-24` to `2024-07-08`)
- Test: `624` sequences (`2024-07-09` to `2026-03-24`)

### Class balance

- Full dataset: `52.5%` up / `47.5%` down
- Test set: `50.0%` up / `50.0%` down

That balanced test split is useful when reading the metrics: `0.50` accuracy is effectively a coin-flip baseline.

## Features

In addition to raw OHLCV inputs, the notebook creates:

- Returns
- Log returns
- Price range
- Close/open ratio
- SMA 5, 10, 20
- EMA 5, 10, 20
- Volatility 5, 20
- Volume moving average and volume ratio
- Momentum 5, 10
- RSI 14
- MACD, MACD signal, MACD diff
- Bollinger upper, lower, width
- ATR 14

These features are normalized with `MinMaxScaler` before sequence generation.

## Models compared

### Traditional machine learning

- Logistic Regression
- Random Forest
- XGBoost

These models are trained on flattened 30-day windows.

### Deep learning

- MLP
- LSTM
- GRU
- Transformer

These models are trained directly on sequence-shaped inputs.

## Results

The table below summarizes the test metrics stored in the executed notebook.

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5112 | 0.5393 | 0.1538 | 0.2394 | 0.5321 |
| LSTM | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 0.5026 |
| Random Forest | 0.4744 | 0.4437 | 0.2019 | 0.2775 | 0.5023 |
| GRU | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 0.5022 |
| XGBoost | 0.4744 | 0.4706 | 0.4103 | 0.4384 | 0.5016 |
| MLP | 0.4920 | 0.1429 | 0.0032 | 0.0063 | 0.4929 |
| Transformer | 0.4984 | 0.4970 | 0.2628 | 0.3438 | 0.4838 |

## Result analysis

### 1. The problem is genuinely difficult

No model achieved a strong edge on the holdout period. The best single model in the saved notebook run was **Logistic Regression**, with:

- Accuracy: `0.5112`
- AUC-ROC: `0.5321`

That is only slightly better than random on a balanced test set, which tells us the daily next-day direction signal in BTC is weak when using only historical OHLCV and standard technical indicators.

### 2. Simpler beat more complex

This is one of the most interesting takeaways in the project.

Despite using deeper architectures and more flexible learners, the strongest out-of-sample result came from the simplest model. That usually means one or more of the following:

- the signal-to-noise ratio is low,
- the nonlinear models are fitting noise,
- the current features do not contain enough stable predictive structure,
- the evaluation period is hard and regime-dependent.

### 3. Several models showed degenerate behavior

The deep sequence models did not produce convincing directional behavior in the saved run:

- **LSTM** predicted the positive class almost everywhere.
- **GRU** behaved the same way.
- Both therefore reached `0.50` accuracy and `1.00` recall, which looks strong at first glance but is mostly the result of always predicting `up` on a balanced test set.

This is why the high F1 score for LSTM/GRU should not be over-interpreted here.

On the other side:

- **MLP** nearly collapsed toward the negative class, with recall of only `0.0032`.

So the notebook is valuable not just because it compares models, but because it shows how neural architectures can fail in opposite ways on noisy financial classification tasks.

### 4. Tree models appear to overfit

Training and validation accuracy from the notebook point to overfitting:

- Random Forest: train `0.9697`, validation `0.4808`
- XGBoost: train `1.0000`, validation `0.5288`

That gap is large. The models learn the training window extremely well, but the signal does not carry cleanly into later unseen periods.

### 5. Feature importance is sensible, but not enough

The most important features identified by the tree-based models are reasonable market descriptors:

- Random Forest emphasized lagged `Log_Returns`, `Returns`, `Volume_Ratio`, `Price_Range`, and `RSI_14`
- XGBoost emphasized lagged `MACD`, `Close`, `Log_Returns`, `Volatility_20`, `MACD_Signal`, and `Volume_MA_5`

That suggests the models are reacting to momentum, volatility, and micro-trend structure, but those signals are still not strong enough to produce a robust predictive edge on the test period.

## What the results mean

The honest conclusion is:

This notebook demonstrates a solid research pipeline, but it does **not** yet demonstrate a production-grade trading signal.

That is not a failure. In quantitative finance, proving that a sophisticated pipeline only achieves near-random out-of-sample performance is still a meaningful result. It helps rule out weak hypotheses and shows where the modeling bottlenecks really are.

In this project, the bottleneck is not notebook quality or modeling breadth. The bottleneck is likely **predictive signal quality**.

## Hyperparameter tuning

The notebook includes an Optuna search for XGBoost.

From the saved notebook output:

- Best validation AUC during the 10-trial Optuna search: `0.5344`

This is a useful sign that tuning can improve validation performance slightly, but it is still only a marginal edge. The committed notebook does not include persisted final outputs for the later ensemble/backtest sections, so those should be treated as workflow scaffolding unless the notebook is rerun end-to-end.

## Current limitations

- Only one asset is modeled: `BTC-USD`
- Only daily OHLCV and derived technical indicators are used
- No external signals such as macro data, order flow, funding rates, news, or sentiment
- No walk-forward cross-validation across multiple market regimes
- The notebook includes later sections for ensembling, backtesting, and persistence, but their final outputs are not stored in the committed notebook
- `requirements.txt` is minimal and only covers the data-fetch helper; the notebook installs the rest of its stack inline

## Recommended next improvements

If you want to turn this into a stronger research project, the highest-value next steps are:

1. Add richer features.
   Include regime features, realized volatility structure, funding/open interest, macro proxies, and cross-asset context.

2. Replace the single split with walk-forward validation.
   Financial performance is regime-sensitive, so one chronological split is usually not enough.

3. Optimize for trading outcomes, not only classification metrics.
   AUC and accuracy matter, but expected return, turnover, drawdown, and calibration matter more for real trading use.

4. Tune thresholds and probability calibration.
   A model with weak raw accuracy can still be useful if its confidence is calibrated and used selectively.

5. Stress-test model collapse.
   The always-up LSTM/GRU behavior suggests class-threshold, regularization, or loss-function issues that should be diagnosed.

## How to run

### 1. Fetch or refresh the data

```bash
python fetch_data.py
```

This writes `data.csv` with a `tomorrow_status` label.

### 2. Launch the notebook

Open:

```text
BTC_USD_Multi_Model_DL_Analysis.ipynb
```

and run the cells in order.

### 3. Dependencies

`requirements.txt` currently contains only:

```bash
pip install -r requirements.txt
```

That is enough for `fetch_data.py`, but the notebook itself installs additional libraries inline, including:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `tensorflow`
- `xgboost`
- `optuna`

The saved notebook output shows it was executed in an environment using `TensorFlow 2.19.0` with GPU available.

## Why this project is useful

Even though the predictive edge is weak, this repository is still a strong template for:

- learning financial time-series preprocessing,
- comparing ML and DL models on a fair chronological split,
- seeing how technical indicators behave in a classification setup,
- understanding overfitting and degenerate predictions in trading models,
- extending a notebook prototype toward a fuller research workflow.

## License

This project is released under the MIT License. See `LICENSE` for details.

## Disclaimer

This repository is for research and educational purposes only. It is not financial advice, and the current results do not support live trading without substantial additional validation.
