from __future__ import annotations

import gzip
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier

from kronos_midcap150 import Constituent, filter_by_liquidity, load_constituents

# ── Configuration ─────────────────────────────────────────────────────────────
START_DATE = "2022-01-01"
END_DATE = "2027-01-01"
CSV_PATH = os.getenv("KRONOS_UNIVERSE_CSV", "data/ind_niftymidcap150list.csv")
EXCLUDED_ISINS_PATH = Path(os.getenv("KRONOS_EXCLUDED_ISINS", "data/excluded_isins.txt"))

INITIAL_CAPITAL = 5_000_000.0        # ₹50,00,000 (₹50 Lac)
BASE_RISK_PER_TRADE_PCT = 0.01       # 1.0% base NAV risk per trade
MAX_POSITIONS = 8
MAX_PER_SECTOR = 2
MAX_ENTRIES_PER_DAY = int(os.getenv("KRONOS_MAX_ENTRIES_PER_DAY", "3"))
COOLDOWN_DAYS = int(os.getenv("KRONOS_COOLDOWN_DAYS", "12"))
MIN_BREADTH_PCT = float(os.getenv("KRONOS_MIN_BREADTH", "0.50"))

SLIPPAGE_AND_COST_PCT = 0.0018       # ~0.18% round-trip STT/brokerage/impact
ANNUAL_MARGIN_RATE = float(os.getenv("KRONOS_MARGIN_RATE", "0.095"))
CASH_ONLY_BACKTEST = os.getenv("KRONOS_CASH_ONLY", "1").lower() in ("1", "true", "yes")

SIGNAL_TYPE = os.getenv("KRONOS_SIGNAL", "mean_reversion_20d").lower()  # mean_reversion_20d | pullback_20dma | breakout_20d
META_FILTER_MODE = os.getenv("KRONOS_META_MODE", "none").lower()            # none | quantile | threshold
META_PROB_THRESHOLD = float(os.getenv("KRONOS_META_THRESHOLD", "0.52"))
META_TOP_QUANTILE = float(os.getenv("KRONOS_META_QUANTILE", "0.80"))

TARGET_ATR = float(os.getenv("KRONOS_TARGET_ATR", "2.0"))
STOP_ATR = float(os.getenv("KRONOS_STOP_ATR", "1.0"))
HOLD_DAYS = int(os.getenv("KRONOS_HOLD_DAYS", "12"))

MR_STRETCH_PCT = float(os.getenv("KRONOS_MR_STRETCH", "-0.06"))
MR_TARGET_ATR = float(os.getenv("KRONOS_MR_TARGET_ATR", "1.2"))
MR_STOP_ATR = float(os.getenv("KRONOS_MR_STOP_ATR", "1.0"))
MR_HOLD_DAYS = int(os.getenv("KRONOS_MR_HOLD_DAYS", "7"))

RUN_MATRIX = os.getenv("KRONOS_SIGNAL_MATRIX", "0").lower() in ("1", "true", "yes")

MIN_ADV_INR = 150_000_000.0
OUTPUT_PATH = Path(os.getenv("KRONOS_BACKTEST_OUT", "static/backtest_5y.json"))
MATRIX_PATH = OUTPUT_PATH.parent / "signal_matrix.json"
MAX_WORKERS = 6

UPSTOX_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_NSE_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"

FEATURES = ["ret_20d", "ret_60d", "rvol_20", "vol_20", "vol_pct_rank", "dist_sma100"]


# ── 1. Upstox NSE Instrument Master Lookup ────────────────────────────────────
def load_upstox_isin_lookup(timeout: int = 25) -> Dict[str, Tuple[str, str]]:
    lookup: Dict[str, Tuple[str, str]] = {}
    try:
        resp = requests.get(UPSTOX_NSE_MASTER_URL, timeout=timeout)
        resp.raise_for_status()
        raw = resp.content
        text = (
            gzip.decompress(raw).decode("utf-8", errors="replace")
            if raw[:2] == b"\x1f\x8b"
            else raw.decode("utf-8", errors="replace")
        )
        rows = json.loads(text)
        for item in rows:
            if item.get("segment") != "NSE_EQ":
                continue
            isin = str(item.get("isin") or "").strip().upper()
            key = str(item.get("instrument_key") or "").strip()
            sym = str(item.get("trading_symbol") or item.get("symbol") or "").strip().upper()
            if isin and key and isin not in lookup:
                lookup[isin] = (sym or isin, key)
        print(f"Loaded Upstox NSE_EQ lookup: {len(lookup)} ISINs")
    except Exception as exc:
        print(f"[WARN] Upstox NSE master lookup skipped ({exc}); using NSE_EQ|<ISIN> fallback.")
    return lookup


def load_excluded_isins(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    items = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.split("#", 1)[0].strip().upper()
        if cleaned:
            items.add(cleaned)
    return items


# ── 2. Upstox V3 Daily Historical Data Fetcher ────────────────────────────────
def fetch_upstox_daily(constituent: Constituent) -> pd.DataFrame:
    encoded = quote(constituent.instrument_key, safe="")
    url = f"https://api.upstox.com/v3/historical-candle/{encoded}/days/1/{END_DATE}/{START_DATE}"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {UPSTOX_TOKEN}",
    }
    for attempt in range(3):
        resp = requests.get(url, headers=headers, timeout=25)
        if resp.status_code == 200:
            candles = resp.json().get("data", {}).get("candles", [])
            if not candles:
                return pd.DataFrame()
            df = pd.DataFrame(
                candles,
                columns=["timestamp", "open", "high", "low", "close", "volume", "oi"],
            )
            df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None).dt.normalize()
            df = df.sort_values("date").drop_duplicates("date").set_index("date")
            df["symbol"] = constituent.symbol
            df["isin"] = constituent.isin
            df["sector"] = constituent.industry or "UNKNOWN"
            return df[["symbol", "isin", "sector", "open", "high", "low", "close", "volume"]]
        if resp.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code == 400:
            print(f"  [SKIP-400] {constituent.symbol} ({constituent.instrument_key})")
            return pd.DataFrame()
        raise RuntimeError(f"{constituent.symbol} ({constituent.isin}) HTTP {resp.status_code}: {resp.text[:160]}")
    return pd.DataFrame()


def load_universe_data() -> Dict[str, pd.DataFrame]:
    if not UPSTOX_TOKEN:
        raise RuntimeError("Set UPSTOX_ACCESS_TOKEN in your environment first.")

    isin_lookup = load_upstox_isin_lookup()
    excluded = load_excluded_isins(EXCLUDED_ISINS_PATH)
    constituents = load_constituents(CSV_PATH, exchange="NSE_EQ", upstox_lookup=isin_lookup)
    if excluded:
        before = len(constituents)
        constituents = [c for c in constituents if c.isin not in excluded and c.symbol not in excluded]
        print(f"Excluded {before - len(constituents)} ISINs via {EXCLUDED_ISINS_PATH}")

    adv_path = os.getenv("KRONOS_ADV_JSON", "")
    if adv_path and os.path.exists(adv_path):
        with open(adv_path, "r", encoding="utf-8") as f:
            adv_map = json.load(f)
        constituents = filter_by_liquidity(constituents, adv_map, min_adv_inr=MIN_ADV_INR)

    print(f"Fetching 5-year daily candles for {len(constituents)} constituents...")
    data: Dict[str, pd.DataFrame] = {}
    failed_isins: List[str] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_upstox_daily, c): c for c in constituents}
        for fut in as_completed(futures):
            c = futures[fut]
            try:
                df = fut.result()
            except Exception as exc:
                print(f"  [ERR] {c.symbol} ({c.isin}): {exc}")
                failed_isins.append(c.isin)
                continue
            if not df.empty and len(df) > 150:
                key = f"{c.symbol}_{c.isin}" if c.symbol in data else c.symbol
                data[key] = df
            else:
                failed_isins.append(c.isin)

    if failed_isins:
        EXCLUDED_ISINS_PATH.parent.mkdir(parents=True, exist_ok=True)
        merged = sorted(excluded.union(failed_isins))
        EXCLUDED_ISINS_PATH.write_text("\n".join(merged) + "\n", encoding="utf-8")

    print(f"Fetched {len(data)}/{len(constituents)} symbols.")
    return data


# ── 3. Market Breadth Series (Fraction Above 100-DMA) ─────────────────────────
def build_breadth_series(data: Dict[str, pd.DataFrame]) -> pd.Series:
    above_flags: Dict[str, pd.Series] = {}
    for key, df in data.items():
        sma100 = df["close"].rolling(100).mean()
        above_flags[key] = (df["close"] > sma100).astype(float)
    return pd.DataFrame(above_flags).sort_index().mean(axis=1, skipna=True).fillna(0.0)


# ── 4. Features + Primary Signal Hypotheses + Triple-Barrier Labels ───────────
def build_signals_and_labels(
    df: pd.DataFrame,
    breadth: pd.Series,
    signal_type: str,
    target_atr: float,
    stop_atr: float,
    hold_days: int,
) -> Tuple[pd.DataFrame, float, float, int]:
    out = df.copy()
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_
