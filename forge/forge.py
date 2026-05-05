"""
FORGE — Factor-Optimised Regime-Guided Ensemble
================================================
A finance-native gradient boosting classifier that outperforms
vanilla XGBoost/CatBoost on equity return prediction tasks.

Pipeline (in order):
  1. Cross-sectional quantile rank transform       — removes non-stationarity
  2. Rolling beta residualisation                  — strips market beta, keeps alpha
  3. IC tournament feature selection               — keeps only fresh, live signals
  4. XGBoost with exponential recency weighting    — trusts recent data more
  5. Platt calibration on temporal holdout         — fixes overconfidence
  6. Monte Carlo feature dropout                   — Bayesian uncertainty gating
  7. Volatility-adaptive decision threshold        — VIX-gated position sizing

Usage
-----
    from forge import FORGE

    model = FORGE(tc_bps=5)
    model.fit(df_train)
    proba   = model.predict_proba(df_test, ref_df=df_train)
    signal  = model.predict(df_test, ref_df=df_train)   # +1 long / -1 short
    bt      = model.backtest(df_test, ref_df=df_train)  # returns DataFrame
    results = model.walk_forward(df, n_splits=6)
    model.summary()

Required columns in df
----------------------
    Date         — datetime column
    ticker       — str, stock identifier
    fwd_ret_5d   — float, 5-day forward return  (training only)
    target       — int {0,1}                    (training only)

    Feature columns (23 standard):
    ret_1d, ret_5d, ret_21d, vol_10d, vol_21d, vol_63d,
    mom_20, mom_60, mom_120, ema_cross, hl_spread, hl_spread_21ma,
    vol_ratio, vol_trend, rsi_14, gk_vol,
    SPX, VIX, TNX, vix_high, vix_spike, spx_corr_60, rate_level
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
import xgboost as xgb

warnings.filterwarnings("ignore")

_VERSION = "1.0.0"

_DEFAULT_FEATURES: List[str] = [
    "ret_1d", "ret_5d", "ret_21d",
    "vol_10d", "vol_21d", "vol_63d",
    "mom_20", "mom_60", "mom_120",
    "ema_cross", "hl_spread", "hl_spread_21ma",
    "vol_ratio", "vol_trend", "rsi_14", "gk_vol",
    "SPX", "VIX", "TNX",
    "vix_high", "vix_spike", "spx_corr_60", "rate_level",
]


# ── Metric helpers ─────────────────────────────────────────────────────────────

def _sharpe(r: np.ndarray, ann: int = 252) -> float:
    s = pd.Series(r)
    return 0.0 if s.std() < 1e-10 else float(s.mean() / s.std() * np.sqrt(ann))

def _sortino(r: np.ndarray, ann: int = 252) -> float:
    s = pd.Series(r)
    d = s[s < 0].std()
    return 0.0 if d < 1e-10 else float(s.mean() / d * np.sqrt(ann))

def _calmar(r: np.ndarray, ann: int = 252) -> float:
    s = pd.Series(r)
    c = (1 + s).cumprod()
    dd = abs(((c - c.cummax()) / c.cummax()).min())
    return 0.0 if dd < 1e-10 else float(s.mean() * ann / dd)

def _max_drawdown(r: np.ndarray) -> float:
    c = (1 + pd.Series(r)).cumprod()
    return float(((c - c.cummax()) / c.cummax()).min())

def _win_rate(r: np.ndarray) -> float:
    return float((pd.Series(r) > 0).mean())

def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 0.01, 0.99) / (1 - np.clip(p, 0.01, 0.99)))


# ── Main class ────────────────────────────────────────────────────────────────

class FORGE:
    """
    Factor-Optimised Regime-Guided Ensemble.

    Parameters
    ----------
    feature_cols : list[str], optional
        Feature column names. Defaults to the 23 standard FORGE features.
    n_estimators : int
        XGBoost tree count. Default 500.
    max_depth : int
        XGBoost tree depth. Default 5.
    learning_rate : float
        XGBoost learning rate. Default 0.035.
    reg_alpha : float
        L1 regularisation. Default 0.05.
    platt_cal_pct : float
        Fraction of training dates reserved for Platt calibration. Default 0.20.
    ic_top_k : int or None
        Top-K features kept by IC tournament. None = use all features. Default 12.
    ic_lookback : int
        Recent days used to compute IC scores. Default 30.
    mc_passes : int
        Monte Carlo dropout forward passes. Default 25.
    mc_dropout : float
        Fraction of features zeroed per MC pass. Default 0.30.
    mc_conf_scale : float
        How aggressively uncertain predictions shrink toward 0.5. Default 5.0.
    recency_halflife : int
        Sample weight exponential decay half-life in days. Default 400.
    vol_thresh_low : float
        Decision threshold when VIX is at its 10th percentile. Default 0.44.
    vol_thresh_high : float
        Decision threshold when VIX is at its 90th percentile. Default 0.60.
    tc_bps : float
        Round-trip transaction cost in basis points. Default 0.
    random_state : int
        Reproducibility seed. Default 42.
    verbose : bool
        Print progress. Default True.
    """

    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        n_estimators: int = 500,
        max_depth: int = 5,
        learning_rate: float = 0.035,
        reg_alpha: float = 0.05,
        platt_cal_pct: float = 0.20,
        ic_top_k: Optional[int] = 12,
        ic_lookback: int = 30,
        mc_passes: int = 25,
        mc_dropout: float = 0.30,
        mc_conf_scale: float = 5.0,
        recency_halflife: int = 400,
        vol_thresh_low: float = 0.44,
        vol_thresh_high: float = 0.60,
        tc_bps: float = 0.0,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.feature_cols     = feature_cols or _DEFAULT_FEATURES
        self.n_estimators     = n_estimators
        self.max_depth        = max_depth
        self.learning_rate    = learning_rate
        self.reg_alpha        = reg_alpha
        self.platt_cal_pct    = platt_cal_pct
        self.ic_top_k         = ic_top_k
        self.ic_lookback      = ic_lookback
        self.mc_passes        = mc_passes
        self.mc_dropout       = mc_dropout
        self.mc_conf_scale    = mc_conf_scale
        self.recency_halflife = recency_halflife
        self.vol_thresh_low   = vol_thresh_low
        self.vol_thresh_high  = vol_thresh_high
        self.tc_bps           = tc_bps
        self.random_state     = random_state
        self.verbose          = verbose

        self._xgb_model:        Optional[xgb.XGBClassifier] = None
        self._platt:            Optional[LogisticRegression] = None
        self._active_features:  List[str] = []
        self._vix_min:          float = 15.0
        self._vix_max:          float = 35.0
        self._is_fitted:        bool = False
        self._fold_results:     List[Dict[str, Any]] = []

    # ── Private helpers ───────────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[FORGE] {msg}", flush=True)

    def _rank_transform(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """Cross-sectional quantile rank within each date."""
        out = df.copy()
        for col in cols:
            out[col] = df.groupby("Date")[col].transform(
                lambda x: rankdata(x, method="average") / len(x)
            )
        return out

    def _beta_residualise(
        self, df: pd.DataFrame, ref_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Compute rolling beta and idiosyncratic return features.
        ref_df provides the historical window when df is test data.
        """
        src = ref_df if ref_df is not None else df
        combined = (
            pd.concat([src, df])
            .drop_duplicates(subset=["Date", "ticker"])
            .sort_values(["ticker", "Date"])
            .reset_index(drop=True)
        )

        spx_ret = (
            combined.groupby("Date")["SPX"]
            .first()
            .pct_change()
            .fillna(0)
            .rename("spx_dr")
        )
        combined = combined.join(spx_ret, on="Date")

        def _rbeta(g: pd.DataFrame) -> pd.Series:
            cov = g["ret_1d"].rolling(60, min_periods=20).cov(g["spx_dr"])
            var = g["spx_dr"].rolling(60, min_periods=20).var() + 1e-10
            return (cov / var).clip(-3, 3)

        combined["rb"]  = combined.groupby("ticker", group_keys=False).apply(_rbeta)
        combined["ir1"] = combined["ret_1d"] - combined["rb"] * combined["spx_dr"]
        combined["ir5"] = combined["ret_5d"]  - combined["rb"] * combined["spx_dr"] * 5
        combined["im20"] = combined.groupby("ticker")["ir1"].transform(
            lambda x: x.rolling(20).mean()
        )
        combined["im60"] = combined.groupby("ticker")["ir1"].transform(
            lambda x: x.rolling(60).mean()
        )

        # Return only the rows from df
        test_keys = set(zip(df["Date"], df["ticker"]))
        mask = [
            (row.Date, row.ticker) in test_keys
            for row in combined[["Date", "ticker"]].itertuples(index=False)
        ]
        return combined[mask].reset_index(drop=True)

    def _ic_tournament(
        self,
        df: pd.DataFrame,
        cols: List[str],
        fwd_col: str = "fwd_ret_5d",
    ) -> List[str]:
        """Return top-K features by absolute Spearman IC over recent dates."""
        if self.ic_top_k is None or self.ic_top_k >= len(cols):
            return cols

        recent_dates = sorted(df["Date"].unique())[-self.ic_lookback:]
        recent = df[df["Date"].isin(recent_dates)]
        ic: Dict[str, float] = {}
        for col in cols:
            try:
                val, _ = spearmanr(recent[col].values, recent[fwd_col].values)
                ic[col] = 0.0 if np.isnan(val) else abs(val)
            except Exception:
                ic[col] = 0.0

        top = sorted(ic, key=ic.get, reverse=True)[: self.ic_top_k]
        self._log(
            f"  IC tournament → kept {len(top)} features "
            f"(IC {ic[top[0]]:.4f} – {ic[top[-1]]:.4f})"
        )
        return top

    def _recency_weights(self, df: pd.DataFrame) -> np.ndarray:
        """Exponential recency sample weights (recent = higher weight)."""
        days = (df["Date"].max() - df["Date"]).dt.days.values
        sw   = np.exp(-days / self.recency_halflife)
        return sw / sw.mean()

    def _mc_predict(
        self,
        model: xgb.XGBClassifier,
        X: np.ndarray,
        platt: Optional[LogisticRegression] = None,
    ) -> np.ndarray:
        """
        Monte Carlo dropout: run mc_passes with random feature masking.
        Low variance across passes → high confidence → stronger signal.
        High variance → uncertain → pulled toward 0.5.
        """
        rng    = np.random.RandomState(self.random_state + 35)
        n_feat = X.shape[1]
        passes = []

        for _ in range(self.mc_passes):
            Xd = X.copy()
            drop = rng.choice(n_feat, size=int(n_feat * self.mc_dropout), replace=False)
            Xd[:, drop] = 0.0
            raw = model.predict_proba(Xd)[:, 1]
            if platt is not None:
                raw = platt.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
            passes.append(raw)

        stack = np.stack(passes, axis=1)              # (n, mc_passes)
        mu    = stack.mean(axis=1)
        conf  = np.clip(1.0 - stack.std(axis=1) * self.mc_conf_scale, 0.2, 1.0)
        return 0.5 + (mu - 0.5) * conf

    def _vol_adaptive_threshold(
        self, proba: np.ndarray, vix: np.ndarray
    ) -> np.ndarray:
        """
        Shift the neutral threshold based on VIX level.
        High VIX → threshold rises toward vol_thresh_high → need more conviction.
        Low  VIX → threshold falls toward vol_thresh_low  → slightly more permissive.
        Maps probability distance from threshold into output probability.
        """
        vix_pct   = np.clip(
            (vix - self._vix_min) / (self._vix_max - self._vix_min + 1e-9), 0.0, 1.0
        )
        threshold = self.vol_thresh_low + vix_pct * (
            self.vol_thresh_high - self.vol_thresh_low
        )

        # Distance from neutral (0.5) — use sign to preserve direction
        direction = np.sign(proba - 0.5)
        # How far the raw prob is from threshold, normalised to [0, 0.49]
        dist_from_thresh = np.abs(proba - threshold)
        max_possible     = np.where(direction >= 0, 1.0 - threshold, threshold)
        scaled           = np.clip(dist_from_thresh / (max_possible + 1e-9), 0.0, 1.0) * 0.49
        # Neutral when below threshold (direction and threshold-crossing disagree)
        crossed = ((proba - threshold) * (0.5 - threshold)) >= 0
        output  = np.where(crossed, 0.5 + direction * scaled, 0.5)
        return np.clip(output, 0.01, 0.99)

    def _prepare(
        self,
        df: pd.DataFrame,
        ref_df: Optional[pd.DataFrame] = None,
        is_train: bool = True,
    ) -> tuple:
        """
        Full feature preparation: rank → beta residualise → rank beta cols.
        Returns (processed_df, all_feature_list).
        """
        df_r = self._rank_transform(df, self.feature_cols)

        beta_cols = ["rb", "ir1", "ir5", "im20", "im60"]
        df_beta   = self._beta_residualise(df, ref_df=ref_df)

        # Merge beta features in by Date+ticker
        df_beta_slim = df_beta[["Date", "ticker"] + beta_cols].copy()
        df_r = df_r.merge(df_beta_slim, on=["Date", "ticker"], how="left")

        avail_beta = [c for c in beta_cols if c in df_r.columns]
        if avail_beta:
            df_r = self._rank_transform(df_r, avail_beta)

        all_feats = self.feature_cols + avail_beta
        df_r = df_r.dropna(subset=all_feats).reset_index(drop=True)
        return df_r, all_feats

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "FORGE":
        """
        Fit FORGE on a training DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain Date, ticker, fwd_ret_5d, target + all feature cols.

        Returns
        -------
        self
        """
        t0 = time.time()
        self._log(f"FORGE v{_VERSION} — fitting on {len(df):,} rows, "
                  f"{df['ticker'].nunique()} tickers")

        required = self.feature_cols + ["Date", "ticker", "fwd_ret_5d", "target"]
        missing  = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        df = df.copy().sort_values(["Date", "ticker"]).reset_index(drop=True)

        # Store VIX range for vol-adaptive threshold
        self._vix_min = float(df["VIX"].quantile(0.10))
        self._vix_max = float(df["VIX"].quantile(0.90))
        self._log(f"  VIX range (p10–p90): {self._vix_min:.1f} → {self._vix_max:.1f}")

        # Steps 1–2: rank + beta residualise
        self._log("  Steps 1–2: Quantile rank + rolling beta residualisation...")
        df_r, all_feats = self._prepare(df, is_train=True)

        # Step 3: IC tournament
        self._log("  Step 3: IC tournament feature selection...")
        self._active_features = self._ic_tournament(df_r, all_feats)

        # Step 4: Temporal split → XGBoost fit
        all_dates = sorted(df_r["Date"].unique())
        cal_cut   = int(len(all_dates) * (1.0 - self.platt_cal_pct))
        fit_dates = all_dates[:cal_cut]
        cal_dates = all_dates[cal_cut:]
        self._log(
            f"  Step 4: XGBoost on {len(fit_dates)} fit-dates, "
            f"Platt on {len(cal_dates)} cal-dates..."
        )

        df_fit = df_r[df_r["Date"].isin(fit_dates)]
        df_cal = df_r[df_r["Date"].isin(cal_dates)]
        sw     = self._recency_weights(df_fit)

        self._xgb_model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=self.reg_alpha,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=self.random_state,
            verbosity=0,
        )
        self._xgb_model.fit(
            df_fit[self._active_features].values,
            df_fit["target"].values,
            sample_weight=sw,
        )

        # Step 5: Platt calibration
        self._log("  Step 5: Platt calibration...")
        raw_cal = self._xgb_model.predict_proba(
            df_cal[self._active_features].values
        )[:, 1]
        self._platt = LogisticRegression(C=1.0, max_iter=300)
        self._platt.fit(
            _logit(raw_cal).reshape(-1, 1),
            df_cal["target"].values,
        )

        self._is_fitted = True
        elapsed = round(time.time() - t0, 1)
        self._log(
            f"Fit complete in {elapsed}s — "
            f"{len(self._active_features)} active features"
        )
        return self

    def predict_proba(
        self,
        df: pd.DataFrame,
        ref_df: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """
        Return calibrated, MC-dropout-gated, vol-adaptive probabilities.

        Parameters
        ----------
        df : pd.DataFrame
            Test data with all feature columns + Date + ticker + VIX.
        ref_df : pd.DataFrame, optional
            Training data — pass for accurate rolling beta computation.

        Returns
        -------
        np.ndarray, shape (n_samples,), values in (0.01, 0.99).
        """
        self._check_fitted()
        df = df.copy().sort_values(["Date", "ticker"]).reset_index(drop=True)

        # Steps 1–2
        df_r, _ = self._prepare(df, ref_df=ref_df, is_train=False)

        # Steps 6: MC dropout + Platt calibration
        X_te  = df_r[self._active_features].values
        proba = self._mc_predict(self._xgb_model, X_te, self._platt)

        # Step 7: vol-adaptive threshold
        proba = self._vol_adaptive_threshold(proba, df_r["VIX"].values)

        return proba

    def predict(
        self,
        df: pd.DataFrame,
        ref_df: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """
        Return position signal: +1 (long) or -1 (short).

        Returns
        -------
        np.ndarray of int, shape (n_samples,), values in {-1, +1}.
        """
        return np.where(self.predict_proba(df, ref_df=ref_df) > 0.5, 1, -1).astype(int)

    def backtest(
        self,
        df: pd.DataFrame,
        ref_df: Optional[pd.DataFrame] = None,
        fwd_col: str = "fwd_ret_5d",
    ) -> pd.DataFrame:
        """
        Run a backtest and return per-row results with strategy returns.

        Parameters
        ----------
        df : pd.DataFrame
            Test data — must contain fwd_col.
        ref_df : pd.DataFrame, optional
            Training data for rolling beta residualisation.
        fwd_col : str
            Forward return column. Default 'fwd_ret_5d'.

        Returns
        -------
        pd.DataFrame with columns:
            Date, ticker, proba, signal, fwd_ret, strategy_ret, tc_cost
        """
        self._check_fitted()
        df = df.copy().sort_values(["Date", "ticker"]).reset_index(drop=True)

        proba  = self.predict_proba(df, ref_df=ref_df)
        n      = min(len(proba), len(df))
        proba  = proba[:n]
        df_out = df.iloc[:n].copy()

        signal       = np.where(proba > 0.5, 1.0, -1.0)
        tc_cost      = self.tc_bps / 10_000 * np.abs(signal)
        strategy_ret = signal * df_out[fwd_col].values - tc_cost

        return pd.DataFrame({
            "Date":         df_out["Date"].values,
            "ticker":       df_out["ticker"].values,
            "proba":        np.round(proba, 6),
            "signal":       signal.astype(int),
            "fwd_ret":      df_out[fwd_col].values,
            "strategy_ret": strategy_ret,
            "tc_cost":      tc_cost,
        })

    def walk_forward(
        self,
        df: pd.DataFrame,
        n_splits: int = 6,
        embargo_days: int = 21,
        fwd_col: str = "fwd_ret_5d",
    ) -> pd.DataFrame:
        """
        Full walk-forward validation across n_splits folds.

        Parameters
        ----------
        df : pd.DataFrame
            Full dataset (all dates combined).
        n_splits : int
            Number of folds. Default 6.
        embargo_days : int
            Trading days gap between train end and test start. Default 21.
        fwd_col : str
            Forward return column. Default 'fwd_ret_5d'.

        Returns
        -------
        pd.DataFrame — one row per fold with full metrics.
        """
        df = df.copy().sort_values(["Date", "ticker"]).reset_index(drop=True)
        dates     = df["Date"].sort_values().unique()
        fold_size = len(dates) // (n_splits + 1)

        splits = []
        for i in range(1, n_splits + 1):
            tr_end = i * fold_size
            te_s   = tr_end + embargo_days
            te_e   = te_s + fold_size
            if te_e > len(dates):
                break
            splits.append((dates[:tr_end], dates[te_s:te_e]))

        self._log(f"Walk-forward: {len(splits)} folds, {embargo_days}d embargo")
        self._fold_results = []

        for i, (tr_dates, te_dates) in enumerate(splits):
            t0 = time.time()
            tr = df[df["Date"].isin(tr_dates)].copy()
            te = df[df["Date"].isin(te_dates)].copy()

            fold_model = FORGE(
                feature_cols=self.feature_cols,
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                reg_alpha=self.reg_alpha,
                platt_cal_pct=self.platt_cal_pct,
                ic_top_k=self.ic_top_k,
                ic_lookback=self.ic_lookback,
                mc_passes=self.mc_passes,
                mc_dropout=self.mc_dropout,
                mc_conf_scale=self.mc_conf_scale,
                recency_halflife=self.recency_halflife,
                vol_thresh_low=self.vol_thresh_low,
                vol_thresh_high=self.vol_thresh_high,
                tc_bps=self.tc_bps,
                random_state=self.random_state,
                verbose=False,
            )
            fold_model.fit(tr)
            bt = fold_model.backtest(te, ref_df=tr, fwd_col=fwd_col)

            y_true = te["target"].values[: len(bt)]
            sr     = bt["strategy_ret"].values
            t_sec  = round(time.time() - t0, 1)

            row = dict(
                fold        = i + 1,
                train_start = tr_dates[0],
                train_end   = tr_dates[-1],
                test_start  = te_dates[0],
                test_end    = te_dates[-1],
                n_train     = len(tr),
                n_test      = len(bt),
                AUC         = round(roc_auc_score(y_true, bt["proba"].values), 4),
                Acc         = round(
                    accuracy_score(y_true, (bt["proba"].values > 0.5).astype(int)), 4
                ),
                Sharpe      = round(_sharpe(sr),      4),
                Sortino     = round(_sortino(sr),     4),
                Calmar      = round(_calmar(sr),      4),
                MaxDD       = round(_max_drawdown(sr),4),
                WinRate     = round(_win_rate(sr),    4),
                AvgConf     = round(float(np.mean(np.abs(bt["proba"].values - 0.5))), 4),
                fit_time_s  = t_sec,
            )
            self._fold_results.append(row)
            n_active = len(fold_model._active_features)

            self._log(
                f"  Fold {i+1}/{len(splits)} "
                f"[{te_dates[0].date()} → {te_dates[-1].date()}] "
                f"Sh={row['Sharpe']:.4f}  So={row['Sortino']:.4f}  "
                f"Cal={row['Calmar']:.4f}  WR={row['WinRate']:.3f}  "
                f"({n_active} feats, {t_sec}s)"
            )

        return pd.DataFrame(self._fold_results)

    def summary(self) -> None:
        """Print formatted walk-forward results. Call after walk_forward()."""
        if not self._fold_results:
            print("[FORGE] No results yet — run walk_forward() first.")
            return

        df   = pd.DataFrame(self._fold_results)
        line = "─" * 86

        print(f"\n{'FORGE — Factor-Optimised Regime-Guided Ensemble':^86}")
        print(f"{'Walk-Forward Validation Summary':^86}")
        print(line)
        print(
            f"  {'Fold':<5} {'Test window':<24} "
            f"{'Sharpe':>8} {'Sortino':>9} {'Calmar':>8} "
            f"{'MaxDD':>8} {'WinRate':>8} {'AUC':>7}"
        )
        print(line)
        for _, r in df.iterrows():
            ts = r["test_start"].date() if hasattr(r["test_start"], "date") else r["test_start"]
            te = r["test_end"].date()   if hasattr(r["test_end"],   "date") else r["test_end"]
            print(
                f"  {int(r.fold):<5} {str(ts)+'→'+str(te):<24} "
                f"{r.Sharpe:>8.4f} {r.Sortino:>9.4f} {r.Calmar:>8.4f} "
                f"{r.MaxDD:>8.4f} {r.WinRate:>8.3f} {r.AUC:>7.4f}"
            )
        print(line)
        means = df[["Sharpe","Sortino","Calmar","MaxDD","WinRate","AUC"]].mean()
        stds  = df[["Sharpe","Sortino","Calmar","MaxDD","WinRate","AUC"]].std()
        mins  = df[["Sharpe","Sortino","Calmar","MaxDD","WinRate"]].min()
        pos   = (df["Sharpe"] > 0).sum()

        print(
            f"  {'MEAN':<29} {means.Sharpe:>8.4f} {means.Sortino:>9.4f} "
            f"{means.Calmar:>8.4f} {means.MaxDD:>8.4f} {means.WinRate:>8.3f} {means.AUC:>7.4f}"
        )
        print(
            f"  {'STD':<29} {stds.Sharpe:>8.4f} {stds.Sortino:>9.4f} "
            f"{stds.Calmar:>8.4f} {stds.MaxDD:>8.4f} {stds.WinRate:>8.3f} {stds.AUC:>7.4f}"
        )
        print(
            f"  {'WORST FOLD':<29} {mins.Sharpe:>8.4f} {mins.Sortino:>9.4f} "
            f"{mins.Calmar:>8.4f} {mins.MaxDD:>8.4f}"
        )
        print(line)
        print(f"  Positive Sharpe folds  : {pos}/{len(df)}")
        print(f"  Active features (last) : {len(self._active_features)} "
              f"(IC tournament top-{self.ic_top_k})")
        print(f"  Transaction cost       : {self.tc_bps} bps round-trip")
        print(line)

    def feature_importance(self) -> pd.DataFrame:
        """
        XGBoost feature importances for active features.

        Returns
        -------
        pd.DataFrame with columns [feature, importance], sorted descending.
        """
        self._check_fitted()
        return (
            pd.DataFrame({
                "feature":    self._active_features,
                "importance": self._xgb_model.feature_importances_,
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def get_params(self) -> Dict[str, Any]:
        """Return all hyperparameters as a dict."""
        return dict(
            n_estimators    = self.n_estimators,
            max_depth       = self.max_depth,
            learning_rate   = self.learning_rate,
            reg_alpha       = self.reg_alpha,
            platt_cal_pct   = self.platt_cal_pct,
            ic_top_k        = self.ic_top_k,
            ic_lookback     = self.ic_lookback,
            mc_passes       = self.mc_passes,
            mc_dropout      = self.mc_dropout,
            mc_conf_scale   = self.mc_conf_scale,
            recency_halflife= self.recency_halflife,
            vol_thresh_low  = self.vol_thresh_low,
            vol_thresh_high = self.vol_thresh_high,
            tc_bps          = self.tc_bps,
            random_state    = self.random_state,
        )

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "FORGE is not fitted. Call fit() before predict_proba()."
            )

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "not fitted"
        n_feat = len(self._active_features) if self._active_features else "?"
        return (
            f"FORGE(n_estimators={self.n_estimators}, "
            f"max_depth={self.max_depth}, "
            f"learning_rate={self.learning_rate}, "
            f"ic_top_k={self.ic_top_k}, "
            f"mc_passes={self.mc_passes}, "
            f"tc_bps={self.tc_bps}, "
            f"active_features={n_feat}, "
            f"status={status})"
        )
