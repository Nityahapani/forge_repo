"""
tests/test_forge.py
====================
Unit and integration tests for FORGE.
Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from forge import FORGE


# ── Fixtures ──────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_21d",
    "vol_10d", "vol_21d", "vol_63d",
    "mom_20", "mom_60", "mom_120",
    "ema_cross", "hl_spread", "hl_spread_21ma",
    "vol_ratio", "vol_trend", "rsi_14", "gk_vol",
    "SPX", "VIX", "TNX",
    "vix_high", "vix_spike", "spx_corr_60", "rate_level",
]


def make_fake_df(n_dates=1200, n_tickers=5, seed=42) -> pd.DataFrame:
    """Generate a synthetic DataFrame with all required FORGE columns."""
    rng     = np.random.RandomState(seed)
    dates   = pd.date_range("2015-01-01", periods=n_dates, freq="B")
    tickers = [f"TICK{i}" for i in range(n_tickers)]

    rows = []
    for ticker in tickers:
        for date in dates:
            row = {"Date": date, "ticker": ticker}
            for col in FEATURE_COLS:
                if col in ["vix_high", "vix_spike"]:
                    row[col] = int(rng.rand() > 0.8)
                elif col == "rate_level":
                    row[col] = float(rng.choice([0, 1, 2, 3]))
                elif col == "VIX":
                    row[col] = rng.uniform(10, 45)
                elif col == "SPX":
                    row[col] = rng.uniform(1500, 5000)
                elif col == "TNX":
                    row[col] = rng.uniform(0.5, 5.0)
                else:
                    row[col] = rng.randn() * 0.02
            row["fwd_ret_5d"] = rng.randn() * 0.03
            row["target"]     = int(row["fwd_ret_5d"] > 0)
            rows.append(row)

    return pd.DataFrame(rows).sort_values(["Date", "ticker"]).reset_index(drop=True)


@pytest.fixture
def fake_df():
    return make_fake_df(n_dates=400, n_tickers=5)


@pytest.fixture
def split_dfs(fake_df):
    dates = fake_df["Date"].sort_values().unique()
    split = int(len(dates) * 0.75)
    tr = fake_df[fake_df["Date"].isin(dates[:split])].copy()
    te = fake_df[fake_df["Date"].isin(dates[split + 5:])].copy()
    return tr, te


# ── Unit tests ────────────────────────────────────────────────────────────────

class TestInit:
    def test_default_params(self):
        model = FORGE()
        assert model.n_estimators == 500
        assert model.ic_top_k == 12
        assert model.mc_passes == 25
        assert model.tc_bps == 0.0
        assert not model._is_fitted

    def test_custom_params(self):
        model = FORGE(n_estimators=100, tc_bps=10, ic_top_k=8)
        assert model.n_estimators == 100
        assert model.tc_bps == 10
        assert model.ic_top_k == 8

    def test_repr_unfitted(self):
        model = FORGE()
        r = repr(model)
        assert "not fitted" in r
        assert "FORGE(" in r

    def test_get_params_keys(self):
        model = FORGE()
        params = model.get_params()
        assert "n_estimators" in params
        assert "tc_bps" in params
        assert "ic_top_k" in params
        assert "mc_passes" in params


class TestFit:
    def test_fit_returns_self(self, split_dfs):
        tr, _ = split_dfs
        model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=8, verbose=False)
        result = model.fit(tr)
        assert result is model

    def test_is_fitted_after_fit(self, split_dfs):
        tr, _ = split_dfs
        model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=8, verbose=False)
        model.fit(tr)
        assert model._is_fitted

    def test_active_features_set(self, split_dfs):
        tr, _ = split_dfs
        model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=8, verbose=False)
        model.fit(tr)
        assert len(model._active_features) > 0

    def test_ic_top_k_respected(self, split_dfs):
        tr, _ = split_dfs
        model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=6, verbose=False)
        model.fit(tr)
        # active features = top_k + beta-residual features
        assert len(model._active_features) >= 6

    def test_ic_top_k_none_uses_all(self, split_dfs):
        tr, _ = split_dfs
        model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=None, verbose=False)
        model.fit(tr)
        assert len(model._active_features) >= len(FEATURE_COLS)

    def test_missing_column_raises(self, split_dfs):
        tr, _ = split_dfs
        tr_bad = tr.drop(columns=["VIX"])
        model  = FORGE(n_estimators=50, mc_passes=3, verbose=False)
        with pytest.raises(ValueError, match="Missing required columns"):
            model.fit(tr_bad)

    def test_unfitted_predict_raises(self, split_dfs):
        _, te = split_dfs
        model = FORGE(verbose=False)
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict_proba(te)


class TestPredict:
    @pytest.fixture(autouse=True)
    def fitted_model(self, split_dfs):
        tr, te = split_dfs
        self.tr = tr
        self.te = te
        self.model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=8, verbose=False)
        self.model.fit(tr)

    def test_predict_proba_shape(self):
        p = self.model.predict_proba(self.te, ref_df=self.tr)
        assert p.ndim == 1
        assert len(p) <= len(self.te)

    def test_predict_proba_range(self):
        p = self.model.predict_proba(self.te, ref_df=self.tr)
        assert p.min() >= 0.0
        assert p.max() <= 1.0

    def test_predict_signal_values(self):
        s = self.model.predict(self.te, ref_df=self.tr)
        assert set(s).issubset({-1, 1})

    def test_predict_proba_not_all_same(self):
        p = self.model.predict_proba(self.te, ref_df=self.tr)
        # Should have some variation (not all identical)
        assert p.std() > 0.001

    def test_repr_fitted(self):
        r = repr(self.model)
        assert "fitted" in r
        assert "not fitted" not in r


class TestBacktest:
    @pytest.fixture(autouse=True)
    def fitted_model(self, split_dfs):
        tr, te = split_dfs
        self.tr = tr
        self.te = te
        self.model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=8,
                           tc_bps=5, verbose=False)
        self.model.fit(tr)
        self.bt = self.model.backtest(te, ref_df=tr)

    def test_backtest_columns(self):
        expected = {"Date", "ticker", "proba", "signal", "fwd_ret", "strategy_ret", "tc_cost"}
        assert expected.issubset(set(self.bt.columns))

    def test_tc_cost_positive(self):
        assert (self.bt["tc_cost"] >= 0).all()

    def test_strategy_ret_accounts_for_tc(self):
        # strategy_ret = signal * fwd_ret - tc_cost
        computed = self.bt["signal"] * self.bt["fwd_ret"] - self.bt["tc_cost"]
        pd.testing.assert_series_equal(
            self.bt["strategy_ret"].round(8),
            computed.round(8),
            check_names=False,
        )

    def test_signal_in_bt(self):
        assert set(self.bt["signal"].unique()).issubset({-1, 1})


class TestFeatureImportance:
    def test_returns_dataframe(self, split_dfs):
        tr, _ = split_dfs
        model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=8, verbose=False)
        model.fit(tr)
        fi = model.feature_importance()
        assert isinstance(fi, pd.DataFrame)
        assert "feature" in fi.columns
        assert "importance" in fi.columns

    def test_sorted_descending(self, split_dfs):
        tr, _ = split_dfs
        model = FORGE(n_estimators=50, mc_passes=5, ic_top_k=8, verbose=False)
        model.fit(tr)
        fi = model.feature_importance()
        assert (fi["importance"].diff().dropna() <= 0).all()


class TestWalkForward:
    def test_walk_forward_returns_df(self, fake_df):
        model   = FORGE(n_estimators=30, mc_passes=3, ic_top_k=6, verbose=False)
        results = model.walk_forward(fake_df, n_splits=3, embargo_days=5)
        assert isinstance(results, pd.DataFrame)
        assert len(results) >= 1

    def test_walk_forward_metric_columns(self, fake_df):
        model   = FORGE(n_estimators=30, mc_passes=3, ic_top_k=6, verbose=False)
        results = model.walk_forward(fake_df, n_splits=2, embargo_days=5)
        for col in ["Sharpe", "Sortino", "Calmar", "MaxDD", "WinRate", "AUC"]:
            assert col in results.columns

    def test_summary_runs_without_error(self, fake_df, capsys):
        model = FORGE(n_estimators=30, mc_passes=3, ic_top_k=6, verbose=False)
        model.walk_forward(fake_df, n_splits=2, embargo_days=5)
        model.summary()
        captured = capsys.readouterr()
        assert "FORGE" in captured.out
        assert "Sharpe" in captured.out

    def test_summary_before_walk_forward(self, capsys):
        model = FORGE(verbose=False)
        model.summary()
        captured = capsys.readouterr()
        assert "walk_forward" in captured.out
