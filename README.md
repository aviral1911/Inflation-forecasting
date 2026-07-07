# Inflation Prediction in Emerging Economies: ML and FX Reserves Integration

A replication and extension of **Mirza et al. (2024)** — *"Inflation prediction in emerging economies: Machine learning and FX reserves integration for enhanced forecasting"* (International Review of Financial Analysis) — applied to India. The project compares traditional econometric models against machine learning models for CPI inflation forecasting, and tests whether explicitly including Foreign Exchange (FX) Reserves as a predictor improves forecast accuracy.

> Course project — ECO723, IIT Kanpur

## Motivation

Central banks such as the RBI depend on accurate inflation forecasts to conduct monetary policy. Classical econometric tools (Multiple Regression, ARIMA) assume linear relationships and often struggle with the non-linear dynamics of emerging-market economies. FX Reserves, despite their theoretical role as a buffer against exchange-rate pass-through and a signal of currency stability, are frequently left out of predictive inflation models. This project tests whether (a) ML models forecast inflation more accurately than traditional models, and (b) adding FX Reserves as a feature improves that accuracy.

## Hypotheses

- **H1:** Machine learning models will demonstrate superior accuracy in predicting inflation compared to traditional econometric models.
- **H2:** The explicit inclusion of Foreign Exchange Reserves will positively influence the predictive accuracy of the forecasting models.

## Data

| | |
|---|---|
| **Source** | CEIC Premium Database |
| **Country** | India |
| **Period** | January 2011 – June 2023, monthly |
| **Target** | Inflation — YoY % change in Consumer Price Index (CPI) |

**Raw series pulled from CEIC:**

| Variable | Description |
|---|---|
| `CPI` | Consumer Price Index (2010=100) |
| `Repo_Rate` | RBI Policy Repo Rate (% p.a.) |
| `M2` | Money Supply M2 (USD mn) |
| `Exports` | Total exports (USD) |
| `Imports` | Total imports (USD) |
| `IP` | Industrial Production, constant 2005 USD (annual, interpolated to monthly) |
| `Forex` | Foreign Exchange Reserves (USD mn) |

`data.csv` is the raw CEIC export (contains metadata rows before the actual monthly observations begin).

## Methodology

### 1. Data cleaning (`code.ipynb`, cell 1)
- Load the raw CEIC export and locate the first row matching an `MM/YYYY` date pattern to skip metadata headers.
- Rename columns and parse dates to a monthly `DatetimeIndex`.
- Compute **Inflation** as the 12-period (YoY) percentage change in CPI.
- Linearly interpolate `IP` (originally annual) to monthly frequency.
- Restrict the sample to Jan 2011–Jun 2023 (the window over which Exports/Imports are available) and drop remaining missing values.

### 2. Exploratory Data Analysis
- 12-month rolling average of YoY inflation to expose underlying monetary cycles.
- Correlation matrix across all macro variables.
- Scatter plot with regression line: Inflation vs. FX Reserves.

### 3. Model comparison

Two feature sets are used to isolate the marginal effect of FX Reserves:

- **Model 1 (No Forex):** `Repo_Rate, M2, Exports, Imports, IP`
- **Model 3 (With Forex):** `Repo_Rate, M2, Exports, Imports, IP, Forex`

Each feature set is run through both traditional and ML models:

| Category | Models |
|---|---|
| Traditional (econometric) | Multiple Linear Regression, ARIMA(1,0,1) with exogenous regressors |
| Machine Learning | Random Forest, Support Vector Regression (RBF kernel), K-Nearest Neighbors, Gradient Boosting |

- **Split:** chronological 80% train / 20% test (no shuffling, to respect time-series ordering).
- **Metrics:** RMSE, MSE, MAPE.
- Feature importances are extracted from the best-performing model (Gradient Boosting, Model 3).

## Results

Selected results from the full model comparison (see the notebook output for all model × feature-set combinations, including SVR and K-NN):

| Model | Feature Set | RMSE | MAPE |
|---|---|---|---|
| Gradient Boosting | With Forex | 0.9465 | 12.7% |
| Random Forest | With Forex | 1.0272 | 15.1% |
| Gradient Boosting | No Forex | 1.5029 | 20.9% |
| ARIMA(1,0,1) | No Forex | 2.0092 | 28.6% |
| Multiple Regression | No Forex | 2.4776 | 40.3% |
| ARIMA(1,0,1) | With Forex | 2.8883 | 41.2% |
| Multiple Regression | With Forex | 3.0287 | 45.6% |

**Feature importance (Gradient Boosting, With Forex):**

| Feature | Importance |
|---|---|
| IP | 82.4% |
| Forex | 10.7% |
| Imports | 2.2% |
| M2 | 1.9% |
| Repo Rate | 1.8% |
| Exports | 0.9% |

### Findings

- **H1 confirmed:** Tree-based ML models substantially outperform linear models. Gradient Boosting reaches an RMSE of 0.95 vs. 3.03 for Multiple Regression.
- **H2 confirmed — but only for ML models:** Adding FX Reserves cuts Gradient Boosting's MAPE from 20.9% to 12.7%. For the traditional models (ARIMA, Multiple Regression), however, adding FX Reserves *increases* error — consistent with these models struggling to handle the multicollinearity FX Reserves introduces with `M2` and `IP`.
- Industrial Production is the dominant driver of inflation forecasts (82.4% importance); FX Reserves is the second-most important feature, ahead of the Repo Rate and Money Supply.

## Limitations

- **Black-box problem:** ML models (SVR, Gradient Boosting) lack the coefficient-level interpretability of linear regression.
- **Data frequency:** All series are monthly; the model cannot capture intra-week commodity or supply-chain shocks.
- **Hyperparameter sensitivity:** Ensemble models require careful tuning to avoid overfitting on historical noise (models here use default/lightly-tuned hyperparameters).

## Repository structure

```
.
├── code.ipynb                       # Full analysis: cleaning, EDA, modeling, evaluation
├── data.csv                         # Raw CEIC export (India macro series, 2011–2023)
└── ECO723_Project_compressed.pdf    # Presentation deck
```

## Getting started

**Requirements:** Python 3.x

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
```

**Run:**
1. Open `code.ipynb` in Jupyter or Google Colab.
2. Make sure `data.csv` is in the working directory. The notebook currently reads the file as `Series (7).csv` — update that line to `data.csv` (or rename the file) to match this repo.
3. Run all cells. Plots (`inflation_trend.png`, `correlation_heatmap.png`, `scatter_forex_inflation.png`, `feature_importance.png`) and the results tables will be generated in the working directory.

## References

- Mirza, N., Rizvi, S. K. A., Naqvi, B., & Umar, M. (2024). Inflation prediction in emerging economies: Machine learning and FX reserves integration for enhanced forecasting. *International Review of Financial Analysis*, 94, 103238.
- Mamdeli & Shibitov (2021). Machine Learning Real Time CPI Forecasting: A Replication Study.
- Aizenman, J., & Riera-Crichton, D. (2008). Real exchange rate and international reserves in an era of growing financial and trade integration. *The Review of Economics and Statistics*, 90(4), 812–815.
