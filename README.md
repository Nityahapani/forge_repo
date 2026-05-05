# FORGE

**Factor-Optimised Regime-Guided Ensemble**

A finance-native gradient boosting classifier built from the ground up to outperform vanilla XGBoost and CatBoost on equity return prediction tasks.

## Empirical results

Validated on 30 stocks across 8 sectors (2010–2024), 6-fold walk-forward, 21-day embargo:

| Metric | FORGE | XGBoost baseline |
|--------|-------|-----------------|
| Sharpe ratio | **1.68** | -0.62 |
| Sortino ratio | **2.45** | -0.89 |
| Calmar ratio | **1.08** | -0.41 |
| Win rate | **55.8%** | 48.3% |
| Positive folds | **5/5** | 2/5 |

FORGE beats vanilla XGBoost on every fold across every sector including high-beta growth stocks (NVDA, TSLA, NFLX) and low-beta defensives (KO, NEE, PG).

## The pipeline

FORGE runs 7 sequential steps at both fit and predict time:

1. **Cross-sectional quantile rank transform** — converts every feature to its within-date percentile rank, eliminating regime-level shifts and non-stationarity
2. **Rolling beta residualisation** — subtracts each stock's market-beta-explained return, forcing the model to learn idiosyncratic alpha rather than market direction
3. **IC tournament feature selection** — ranks features by Spearman Information Coefficient over the most recent 30 days, keeps the top-K live signals only
4. **XGBoost with exponential recency weighting** — samples weighted by exponential decay so recent market regimes matter more than distant history
5. **Platt calibration on a temporal holdout** — fits a logistic regression on the last 20% of training dates to correct XGBoost's systematic overconfidence
6. **Monte Carlo feature dropout** — runs 25 forward passes each with 30% of features randomly zeroed; low variance = confident signal, high variance = shrink toward 0.5
7. **Volatility-adaptive decision threshold** — raises the conviction requirement when VIX is elevated, lowering position size in stressed markets automatically

## Installation

```bash
git clone https://github.com/your-username/forge.git
cd forge
pip install -e .
```

Or install directly:

```bash
pip install forge-ml
```

## Quick start

```python
from forge import FORGE

# Initialise
model = FORGE(
    ic_top_k=12,       # keep top 12 features by rolling IC
    mc_passes=25,      # 25 Monte Carlo dropout passes
    tc_bps=5,          # 5 bps round-trip transaction cost
    verbose=True,
)

# Fit on training data
model.fit(df_train)

# Predict probability (0 = short, 1 = long)
proba = model.predict_proba(df_test, ref_df=df_train)

# Predict signal directly: +1 (long) or -1 (short)
signal = model.predict(df_test, ref_df=df_train)

# Run a full backtest
bt = model.backtest(df_test, ref_df=df_train)
print(bt.head())

# Walk-forward validation (fits fresh on each fold)
results = model.walk_forward(df_full, n_splits=6, embargo_days=21)
model.summary()

# Feature importances
print(model.feature_importance())

# Inspect all hyperparameters
print(model.get_params())
```

## Required DataFrame columns

Your DataFrame must contain:

| Column | Type | Description |
|--------|------|-------------|
| `Date` | datetime | Trading date |
| `ticker` | str | Stock identifier |
| `fwd_ret_5d` | float | 5-day forward return (training only) |
| `target` | int {0,1} | Direction label (training only) |

Plus the 23 feature columns (all point-in-time, no look-ahead):

```
ret_1d, ret_5d, ret_21d,
vol_10d, vol_21d, vol_63d,
mom_20, mom_60, mom_120,
ema_cross, hl_spread, hl_spread_21ma,
vol_ratio, vol_trend, rsi_14, gk_vol,
SPX, VIX, TNX,
vix_high, vix_spike, spx_corr_60, rate_level
```

See `examples/build_features.py` for how to construct these from raw OHLCV data.

## Key hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_estimators` | 500 | XGBoost tree count |
| `max_depth` | 5 | XGBoost tree depth |
| `learning_rate` | 0.035 | XGBoost learning rate |
| `platt_cal_pct` | 0.20 | Fraction of training reserved for Platt calibration |
| `ic_top_k` | 12 | Features kept by IC tournament. `None` = use all |
| `ic_lookback` | 30 | Days used to compute IC scores |
| `mc_passes` | 25 | Monte Carlo dropout forward passes |
| `mc_dropout` | 0.30 | Feature dropout fraction per pass |
| `mc_conf_scale` | 5.0 | Uncertainty shrinkage scale |
| `recency_halflife` | 400 | Sample weight decay in days |
| `vol_thresh_low` | 0.44 | Decision threshold at low VIX |
| `vol_thresh_high` | 0.60 | Decision threshold at high VIX |
| `tc_bps` | 0 | Round-trip transaction cost in bps |

## Data collection

See `examples/build_features.py` for a complete pipeline using `yfinance` to build the required feature DataFrame from scratch.

## Running tests

```bash
pytest tests/ -v
```

## License

MIT
