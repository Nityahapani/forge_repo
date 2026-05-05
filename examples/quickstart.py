"""
examples/quickstart.py
=======================
Minimal working example — assumes features_merged.csv already exists.
Run build_features.py first to generate it.

Usage:
    python examples/quickstart.py --csv path/to/features_merged.csv
"""

import argparse
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from forge import FORGE


def main(csv_path: str):
    # ── Load data ─────────────────────────────────────────────
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values(["Date", "ticker"]).reset_index(drop=True)

    FC = [
        "ret_1d", "ret_5d", "ret_21d", "vol_10d", "vol_21d", "vol_63d",
        "mom_20", "mom_60", "mom_120", "ema_cross", "hl_spread", "hl_spread_21ma",
        "vol_ratio", "vol_trend", "rsi_14", "gk_vol",
        "SPX", "VIX", "TNX", "vix_high", "vix_spike", "spx_corr_60", "rate_level",
    ]
    df = df.dropna(subset=FC + ["target", "fwd_ret_5d"]).reset_index(drop=True)
    print(f"Dataset: {len(df):,} rows | {df['ticker'].nunique()} tickers | "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")

    # ── Walk-forward validation ───────────────────────────────
    model = FORGE(
        ic_top_k=12,
        mc_passes=25,
        tc_bps=5,
        verbose=True,
    )

    results = model.walk_forward(df, n_splits=6, embargo_days=21)
    model.summary()

    # ── Feature importance ────────────────────────────────────
    # Refit on full data to inspect feature importance
    print("\nRefitting on full dataset for feature importance...")
    model.fit(df)
    print("\nTop 10 features:")
    print(model.feature_importance().head(10).to_string(index=False))

    # ── Single train/test split example ──────────────────────
    print("\n── Single train/test split example ──")
    dates     = df["Date"].sort_values().unique()
    split_idx = int(len(dates) * 0.80)
    tr = df[df["Date"].isin(dates[:split_idx])].copy()
    te = df[df["Date"].isin(dates[split_idx + 21:])].copy()

    model2 = FORGE(tc_bps=5, verbose=False)
    model2.fit(tr)

    bt = model2.backtest(te, ref_df=tr)
    sr = bt["strategy_ret"]

    print(f"Test period  : {te['Date'].min().date()} → {te['Date'].max().date()}")
    print(f"Total trades : {len(bt):,}")
    print(f"Avg |prob-0.5|: {abs(bt['proba'] - 0.5).mean():.4f}")
    print(f"Win rate     : {(sr > 0).mean():.3f}")
    print(bt.head(8).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="features_merged.csv",
        help="Path to features_merged.csv",
    )
    args = parser.parse_args()
    main(args.csv)
