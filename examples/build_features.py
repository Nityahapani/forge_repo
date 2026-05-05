"""
examples/build_features.py
===========================
Complete data pipeline: yfinance → OHLCV → engineered features → features_merged.csv

Run this script to generate the DataFrame required by FORGE.
All features are point-in-time (no look-ahead bias).

Usage:
    python examples/build_features.py
"""

import yfinance as yf
import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────

START = "2010-01-01"
END   = "2024-12-31"

EQUITY_TICKERS = [
    # Technology
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "ORCL",
    # Financials
    "JPM", "GS", "BAC", "MS", "BLK",
    # Energy
    "XOM", "CVX", "COP",
    # Healthcare
    "JNJ", "UNH", "LLY",
    # Consumer
    "AMZN", "WMT", "HD", "MCD",
    # Industrials
    "CAT", "HON", "UPS",
    # High-beta / Growth
    "TSLA", "NFLX", "CRM",
    # Defensive / Low-beta
    "PG", "KO", "NEE",
]

MACRO_TICKERS = {"SPX": "^GSPC", "VIX": "^VIX", "TNX": "^TNX"}


# ── Step 1: Download raw OHLCV ────────────────────────────────────────────────

def download_equities(tickers, start, end):
    frames = {}
    for ticker in tickers:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        df.columns = [c.lower() for c in df.columns]
        df["ticker"] = ticker
        frames[ticker] = df
        print(f"  {ticker}: {len(df)} rows")
    return frames


def download_macro(macro_tickers, start, end):
    frames = {}
    for name, yticker in macro_tickers.items():
        df = yf.download(yticker, start=start, end=end, auto_adjust=True, progress=False)
        df.columns = [c.lower() for c in df.columns]
        frames[name] = df[["close"]].rename(columns={"close": name})
    macro_df = pd.concat(frames.values(), axis=1).dropna()
    return macro_df


# ── Step 2: Feature engineering ───────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    d = df.copy()

    # Returns
    d["ret_1d"]  = d["close"].pct_change(1)
    d["ret_5d"]  = d["close"].pct_change(5)
    d["ret_21d"] = d["close"].pct_change(21)

    # Rolling volatility
    d["vol_10d"] = d["ret_1d"].rolling(10).std()
    d["vol_21d"] = d["ret_1d"].rolling(21).std()
    d["vol_63d"] = d["ret_1d"].rolling(63).std()

    # Momentum
    d["mom_20"]  = d["close"] / d["close"].rolling(20).mean() - 1
    d["mom_60"]  = d["close"] / d["close"].rolling(60).mean() - 1
    d["mom_120"] = d["close"] / d["close"].rolling(120).mean() - 1

    # EMA crossover
    ema_fast     = d["close"].ewm(span=12).mean()
    ema_slow     = d["close"].ewm(span=26).mean()
    d["ema_cross"] = (ema_fast - ema_slow) / d["close"]

    # Microstructure
    d["hl_spread"]     = (d["high"] - d["low"]) / d["close"]
    d["hl_spread_21ma"] = d["hl_spread"].rolling(21).mean()

    # Volume
    d["vol_ratio"] = d["volume"] / d["volume"].rolling(21).mean()
    d["vol_trend"] = d["volume"].pct_change(5)

    # RSI (14-day)
    delta  = d["close"].diff()
    gain   = delta.clip(lower=0).rolling(14).mean()
    loss   = (-delta.clip(upper=0)).rolling(14).mean()
    rs     = gain / (loss + 1e-9)
    d["rsi_14"] = 100 - (100 / (1 + rs))

    # Garman-Klass volatility
    log_hl     = np.log(d["high"] / d["low"]) ** 2
    log_co     = np.log(d["close"] / d["open"]) ** 2
    d["gk_vol"] = np.sqrt(0.5 * log_hl - (2 * np.log(2) - 1) * log_co)

    # Target: 5-day forward return → binary label
    d["fwd_ret_5d"] = d["close"].pct_change(5).shift(-5)
    d["target"]     = (d["fwd_ret_5d"] > 0).astype(int)

    d["ticker"] = ticker
    return d


# ── Step 3: Merge with macro ──────────────────────────────────────────────────

def merge_macro(featured_frames: dict, macro_df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for ticker, df in featured_frames.items():
        merged = df.join(macro_df, how="left")

        # VIX regime flags
        merged["vix_high"]  = (merged["VIX"] > 25).astype(int)
        merged["vix_spike"] = (merged["VIX"].pct_change(5) > 0.3).astype(int)

        # SPX rolling correlation
        merged["spx_ret"]      = merged["SPX"].pct_change(1)
        merged["spx_corr_60"]  = (
            merged["ret_1d"].rolling(60).corr(merged["spx_ret"])
        )

        # Rate regime bucket
        merged["rate_level"] = pd.cut(
            merged["TNX"],
            bins=[0, 1.5, 2.5, 3.5, 100],
            labels=[0, 1, 2, 3],
        ).astype(float)

        parts.append(merged)

    return pd.concat(parts).sort_index()


# ── Step 4: Clean and export ──────────────────────────────────────────────────

FEATURE_COLS = [
    "ticker",
    "open", "high", "low", "close", "volume",
    "ret_1d", "ret_5d", "ret_21d",
    "vol_10d", "vol_21d", "vol_63d",
    "mom_20", "mom_60", "mom_120",
    "ema_cross", "hl_spread", "hl_spread_21ma",
    "vol_ratio", "vol_trend", "rsi_14", "gk_vol",
    "SPX", "VIX", "TNX",
    "vix_high", "vix_spike", "spx_corr_60", "rate_level",
    "fwd_ret_5d", "target",
]


def main():
    print(f"Downloading {len(EQUITY_TICKERS)} equities ({START} → {END})...")
    raw_frames = download_equities(EQUITY_TICKERS, START, END)

    print("\nDownloading macro data...")
    macro_df = download_macro(MACRO_TICKERS, START, END)
    print(f"  Macro shape: {macro_df.shape}")

    print("\nEngineering features...")
    featured = {t: engineer_features(df, t) for t, df in raw_frames.items()}

    print("\nMerging with macro...")
    all_data = merge_macro(featured, macro_df)

    # Export prices
    prices_df = pd.concat(raw_frames.values()).reset_index()
    prices_df.to_csv("prices.csv", index=False)
    print(f"\nprices.csv saved: {prices_df.shape}")

    # Export macro
    macro_df.reset_index().to_csv("macro.csv", index=False)
    print(f"macro.csv saved: {macro_df.shape}")

    # Export features
    out = all_data.reset_index()[["Date"] + FEATURE_COLS].dropna()
    out.to_csv("features_merged.csv", index=False)
    print(f"features_merged.csv saved: {out.shape}")

    print("\nDone. All 3 CSVs ready for FORGE.")


if __name__ == "__main__":
    main()
