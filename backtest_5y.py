from __future__ import annotations

import gzip
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple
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

INITIAL_CAPITAL = 5_000_000.0        # ₹50,00,000 (₹50 Lac)
RISK_PER_TRADE_PCT = 0.01            # 1.0% NAV risk per trade
MAX_POSITIONS = 8                    # Max concurrent open trades
SLIPPAGE_AND_COST_PCT = 0.0018       # ~0.18% round-trip (STT, brokerage, impact)

META_FILTER_MODE = os.getenv("KRONOS_META_MODE", "threshold").lower()  # threshold | quantile | none
META_PROB_THRESHOLD = float(os.getenv("KRONOS_META_THRESHOLD", "0.50"))
META_TOP_QUANTILE = float(os.getenv("KRONOS_META_QUANTILE", "0.65"))    # top 35% of OOS probs

MIN_ADV_INR = 150_000_000.0
OUTPUT_PATH = Path(os.getenv("KRONOS_BACKTEST_OUT", "static/backtest_5y.json"))
MAX_WORKERS = 6

UPSTOX_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_NSE_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"


# ── 1. Upstox NSE Instrument Master Lookup (ISIN -> (symbol, key)) ───────────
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
            return df[["symbol", "isin", "open", "high", "low", "close", "volume"]]
        if resp.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code == 400:
            print(
                f"  [SKIP-400] {constituent.symbol} ({constituent.instrument_key}): "
                f"{resp.text[:140]}"
            )
            return pd.DataFrame()
        raise RuntimeError(
            f"{constituent.symbol} ({constituent.isin}) HTTP {resp.status_code}: {resp.text[:160]}"
        )
    return pd.DataFrame()


def load_universe_data() -> Dict[str, pd.DataFrame]:
    if not UPSTOX_TOKEN:
        raise RuntimeError(
            "Set UPSTOX_ACCESS_TOKEN in your environment first:\n"
            "  export UPSTOX_ACCESS_TOKEN='your_token_here'"
        )

    isin_lookup = load_upstox_isin_lookup()
    constituents = load_constituents(CSV_PATH, exchange="NSE_EQ", upstox_lookup=isin_lookup)

    matched = sum(1 for c in constituents if c.isin in isin_lookup)
    print(f"Universe loaded: {len(constituents)} constituents ({matched} matched in Upstox NSE_EQ master)")

    adv_path = os.getenv("KRONOS_ADV_JSON", "")
    if adv_path and os.path.exists(adv_path):
        with open(adv_path, "r", encoding="utf-8") as f:
            adv_map = json.load(f)
        constituents = filter_by_liquidity(constituents, adv_map, min_adv_inr=MIN_ADV_INR)

    print(
        f"Fetching 5-year daily candles ({START_DATE} -> {END_DATE}) "
        f"for {len(constituents)} constituents from {CSV_PATH}..."
    )

    data: Dict[str, pd.DataFrame] = {}
    skipped_400 = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_upstox_daily, c): c for c in constituents}
        for fut in as_completed(futures):
            c = futures[fut]
            try:
                df = fut.result()
            except Exception as exc:
                print(f"  [ERR] {c.symbol} ({c.isin}): {exc}")
                continue
            if not df.empty and len(df) > 150:
                key = f"{c.symbol}_{c.isin}" if c.symbol in data else c.symbol
                data[key] = df
                print(f"  [OK] {key}: {len(df)} bars")
            else:
                skipped_400 += 1
                print(f"  [SKIP] {c.symbol} ({c.isin}): no/insufficient data")

    print(f"Fetched {len(data)}/{len(constituents)} symbols (skipped/400: {skipped_400})")
    return data


# ── 3. Features + Primary Signal + Triple-Barrier Labeling ────────────────────
def build_signals_and_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["atr_14"] = tr.rolling(14).mean()
    out["sma_100"] = out["close"].rolling(100).mean()
    out["high_20"] = out["high"].rolling(20).max().shift(1)
    out["ret_20d"] = out["close"].pct_change(20)
    out["ret_60d"] = out["close"].pct_change(60)
    out["rvol_20"] = out["volume"] / out["volume"].rolling(20).mean().replace(0, np.nan)
    out["vol_20"] = out["close"].pct_change().rolling(20).std() * np.sqrt(252)
    out["vol_pct_rank"] = out["vol_20"].rolling(252, min_periods=60).rank(pct=True)
    out["dist_sma100"] = (out["close"] / out["sma_100"].replace(0, np.nan)) - 1.0

    regime_ok = (out["close"] > out["sma_100"]) & (out["vol_pct_rank"] < 0.85)
    out["primary_signal"] = (regime_ok & (out["close"] > out["high_20"])).astype(int)

    opens = out["open"].values
    highs = out["high"].values
    lows = out["low"].values
    closes = out["close"].values
    atrs = out["atr_14"].values
    signals = out["primary_signal"].values
    n = len(out)

    meta_label = np.full(n, np.nan)
    trade_ret = np.full(n, np.nan)
    exit_offset = np.full(n, 0)

    for i in range(n - 16):
        if signals[i] != 1 or np.isnan(atrs[i]) or atrs[i] <= 0:
            continue
        entry_idx = i + 1
        entry_px = opens[entry_idx]
        if entry_px <= 0:
            continue
        stop_px = entry_px - 1.5 * atrs[i]
        target_px = entry_px + 2.5 * atrs[i]

        outcome = 0
        exit_px = closes[entry_idx + 14]
        days_held = 15

        for j in range(entry_idx, min(n, entry_idx + 15)):
            if lows[j] <= stop_px:
                outcome = 0
                exit_px = stop_px
                days_held = j - entry_idx + 1
                break
            if highs[j] >= target_px:
                outcome = 1
                exit_px = target_px
                days_held = j - entry_idx + 1
                break

        net_r = (exit_px - entry_px) / entry_px - SLIPPAGE_AND_COST_PCT
        meta_label[i] = 1 if (outcome == 1 and net_r > 0) else 0
        trade_ret[i] = net_r
        exit_offset[i] = days_held

    out["meta_label"] = meta_label
    out["trade_ret"] = trade_ret
    out["exit_offset"] = exit_offset
    return out


# ── 4. Walk-Forward Meta-Labeling & Portfolio NAV Simulation ──────────────────
FEATURES = ["ret_20d", "ret_60d", "rvol_20", "vol_20", "vol_pct_rank", "dist_sma100"]


def run_backtest(data: Dict[str, pd.DataFrame]) -> Dict:
    frames: List[pd.DataFrame] = []
    for _, df in data.items():
        feat_df = build_signals_and_labels(df)
        sig_df = feat_df[feat_df["primary_signal"] == 1].dropna(subset=FEATURES + ["meta_label"]).copy()
        if not sig_df.empty:
            sig_df["signal_date"] = sig_df.index
            frames.append(sig_df)

    if not frames:
        raise RuntimeError("No valid breakout signals found in the 5-year range.")

    all_signals = pd.concat(frames).sort_values("signal_date").reset_index(drop=True)
    all_signals["year"] = all_signals["signal_date"].dt.year
    years = sorted(all_signals["year"].unique())
    all_signals["meta_prob"] = 0.5
    all_signals["is_oos"] = False

    print("\n── Walk-Forward Meta-Labeler Diagnostics ──")
    for idx in range(2, len(years)):
        test_yr = years[idx]
        train_mask = all_signals["year"] < test_yr
        test_mask = all_signals["year"] == test_yr

        if train_mask.sum() < 20 or test_mask.sum() == 0:
            continue

        y_train = all_signals.loc[train_mask, "meta_label"].astype(int)
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(all_signals.loc[train_mask, FEATURES], y_train)
        probs = clf.predict_proba(all_signals.loc[test_mask, FEATURES])[:, 1]
        all_signals.loc[test_mask, "meta_prob"] = probs
        all_signals.loc[test_mask, "is_oos"] = True
        print(
            f"  OOS {test_yr}: train={len(y_train)} (pos={y_train.mean():.1%}) | "
            f"test={len(probs)} | p50={np.median(probs):.3f} p75={np.percentile(probs,75):.3f} p90={np.percentile(probs,90):.3f}"
        )

    oos = all_signals[all_signals["is_oos"]].copy()
    if oos.empty:
        oos = all_signals.copy()
        oos["meta_prob"] = 1.0

    if META_FILTER_MODE == "none":
        q_cut = 0.0
        oos["passes_meta"] = True
    elif META_FILTER_MODE == "quantile":
        q_cut = float(np.quantile(oos["meta_prob"], META_TOP_QUANTILE))
        oos["passes_meta"] = oos["meta_prob"] >= q_cut
    else:
        q_cut = META_PROB_THRESHOLD
        oos["passes_meta"] = oos["meta_prob"] >= META_PROB_THRESHOLD

    equity = INITIAL_CAPITAL
    peak_equity = equity
    max_dd = 0.0
    nav_series: List[Dict] = []
    closed_trades: List[Dict] = []
    active_exits: List[pd.Timestamp] = []

    for _, row in oos.iterrows():
        sig_date = row["signal_date"]
        active_exits = [d for d in active_exits if d > sig_date]

        if not bool(row["passes_meta"]) or len(active_exits) >= MAX_POSITIONS:
            continue

        stop_pct = max(0.015, 1.5 * row["atr_14"] / max(0.01, row["close"]))
        alloc = min(equity / MAX_POSITIONS, equity * RISK_PER_TRADE_PCT / stop_pct)
        pnl = alloc * float(row["trade_ret"])
        equity = max(0.0, equity + pnl)
        peak_equity = max(peak_equity, equity)
        dd = (equity / peak_equity) - 1.0 if peak_equity > 0 else 0.0
        max_dd = min(max_dd, dd)

        exit_dt = sig_date + pd.Timedelta(days=int(row["exit_offset"]))
        active_exits.append(exit_dt)

        nav = (equity / INITIAL_CAPITAL) * 100.0
        nav_series.append({
            "date": sig_date.strftime("%Y-%m-%d"),
            "equity": round(equity, 2),
            "nav": round(nav, 4),
            "drawdown_pct": round(dd * 100, 2),
        })
        closed_trades.append({
            "date": sig_date.strftime("%Y-%m-%d"),
            "symbol": row["symbol"],
            "isin": row["isin"],
            "meta_prob": round(float(row["meta_prob"]), 3),
            "alloc": round(alloc, 2),
            "ret_pct": round(float(row["trade_ret"]) * 100, 2),
            "pnl": round(pnl, 2),
            "nav_after": round(nav, 4),
        })

    pnls = np.array([t["pnl"] for t in closed_trades], dtype=float) if closed_trades else np.array([0.0])
    gross_wins = float(pnls[pnls > 0].sum())
    gross_losses = float(abs(pnls[pnls < 0].sum()))
    win_rate = float((pnls > 0).mean() * 100.0) if closed_trades else 0.0
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else (9.99 if gross_wins > 0 else 0.0)

    oos_start_year = years[2] if len(years) > 2 else years[0]
    num_years = max(0.5, (pd.Timestamp(END_DATE) - pd.Timestamp(f"{oos_start_year}-01-01")).days / 365.25)
    cagr = ((max(1.0, equity) / INITIAL_CAPITAL) ** (1.0 / num_years) - 1.0) * 100.0

    result = {
        "period": f"{START_DATE} to {END_DATE} (OOS from {oos_start_year})",
        "universe_csv": CSV_PATH,
        "meta_filter_mode": META_FILTER_MODE,
        "meta_cutoff_used": round(q_cut, 4),
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": round(equity, 2),
        "final_nav": round((equity / INITIAL_CAPITAL) * 100.0, 4),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": profit_factor,
        "raw_signals_total": int(len(all_signals)),
        "total_oos_signals": int(len(oos)),
        "trades_taken": len(closed_trades),
        "nav_series": nav_series,
        "trades": closed_trades[-50:],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n── 5-Year Walk-Forward Backtest Summary ──")
    print(f"Filter Mode     : {META_FILTER_MODE} (cutoff={q_cut:.3f})")
    print(f"Initial Capital : ₹{INITIAL_CAPITAL:,.0f} (NAV 100.0000)")
    print(f"Final Equity    : ₹{result['final_equity']:,.0f} (NAV {result['final_nav']})")
    print(f"CAGR (OOS)      : {result['cagr_pct']}%")
    print(f"Max Drawdown    : {result['max_drawdown_pct']}%")
    print(f"Win Rate        : {result['win_rate_pct']}% | Profit Factor: {result['profit_factor']}")
    print(f"Trades Taken    : {result['trades_taken']} / {result['total_oos_signals']} OOS signals")
    print(f"Saved report -> {OUTPUT_PATH}")
    return result


if __name__ == "__main__":
    universe_data = load_universe_data()
    run_backtest(universe_data)
