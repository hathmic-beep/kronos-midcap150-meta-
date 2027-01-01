from __future__ import annotations

import gzip
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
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
RISK_PER_TRADE_PCT = 0.01            # 1.0% NAV risk per trade
MAX_POSITIONS = 8                    # Max concurrent open trades
MAX_PER_SECTOR = 2                   # Sector concentration cap
SLIPPAGE_AND_COST_PCT = 0.0018       # ~0.18% round-trip friction

META_FILTER_MODE = os.getenv("KRONOS_META_MODE", "quantile").lower()  # threshold | quantile | none
META_PROB_THRESHOLD = float(os.getenv("KRONOS_META_THRESHOLD", "0.50"))
META_TOP_QUANTILE = float(os.getenv("KRONOS_META_QUANTILE", "0.80"))    # top 20% default

TARGET_ATR = float(os.getenv("KRONOS_TARGET_ATR", "1.5"))
STOP_ATR = float(os.getenv("KRONOS_STOP_ATR", "1.0"))
HOLD_DAYS = int(os.getenv("KRONOS_HOLD_DAYS", "10"))
GRID_SEARCH = os.getenv("KRONOS_GRID_SEARCH", "0").lower() in ("1", "true", "yes")

MIN_ADV_INR = 150_000_000.0
OUTPUT_PATH = Path(os.getenv("KRONOS_BACKTEST_OUT", "static/backtest_5y.json"))
MAX_WORKERS = 6

UPSTOX_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_NSE_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"

BARRIER_GRID: List[Tuple[float, float, int]] = [
    (1.5, 1.0, 10),
    (2.0, 1.0, 12),
    (1.8, 1.2, 15),
    (2.5, 1.5, 15),
]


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
        print(f"Updated {EXCLUDED_ISINS_PATH} with {len(failed_isins)} skipped/400 ISINs.")

    print(f"Fetched {len(data)}/{len(constituents)} symbols.")
    return data


# ── 3. Features + Primary Signal + Triple-Barrier Labeling ────────────────────
FEATURES = ["ret_20d", "ret_60d", "rvol_20", "vol_20", "vol_pct_rank", "dist_sma100"]


def build_signals_and_labels(
    df: pd.DataFrame,
    target_atr: float,
    stop_atr: float,
    hold_days: int,
) -> pd.DataFrame:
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

    for i in range(n - hold_days - 1):
        if signals[i] != 1 or np.isnan(atrs[i]) or atrs[i] <= 0:
            continue
        entry_idx = i + 1
        entry_px = opens[entry_idx]
        if entry_px <= 0:
            continue
        stop_px = entry_px - stop_atr * atrs[i]
        target_px = entry_px + target_atr * atrs[i]

        outcome = 0
        exit_px = closes[entry_idx + hold_days - 1]
        days_held = hold_days

        for j in range(entry_idx, min(n, entry_idx + hold_days)):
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


# ── 4. Walk-Forward Meta-Labeling + Sector-Capped Portfolio Simulation ───────
def simulate_barrier(
    data: Dict[str, pd.DataFrame],
    target_atr: float,
    stop_atr: float,
    hold_days: int,
    filter_mode: str,
    verbose: bool = True,
) -> Dict:
    frames: List[pd.DataFrame] = []
    for _, df in data.items():
        feat_df = build_signals_and_labels(df, target_atr, stop_atr, hold_days)
        sig_df = feat_df[feat_df["primary_signal"] == 1].dropna(subset=FEATURES + ["meta_label"]).copy()
        if not sig_df.empty:
            sig_df["signal_date"] = sig_df.index
            frames.append(sig_df)

    if not frames:
        raise RuntimeError("No valid breakout signals found.")

    all_signals = pd.concat(frames).sort_values("signal_date").reset_index(drop=True)
    all_signals["year"] = all_signals["signal_date"].dt.year
    years = sorted(all_signals["year"].unique())
    all_signals["meta_prob"] = 0.5
    all_signals["is_oos"] = False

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

    oos = all_signals[all_signals["is_oos"]].copy()
    if oos.empty:
        oos = all_signals.copy()
        oos["meta_prob"] = 1.0

    if filter_mode == "none":
        q_cut = 0.0
        oos["passes_meta"] = True
    elif filter_mode == "quantile":
        q_cut = float(np.quantile(oos["meta_prob"], META_TOP_QUANTILE))
        oos["passes_meta"] = oos["meta_prob"] >= q_cut
    else:
        q_cut = META_PROB_THRESHOLD
        oos["passes_meta"] = oos["meta_prob"] >= META_PROB_THRESHOLD

    # Rank same-day candidates so leaders take scarce slots
    oos["rank_score"] = oos["meta_prob"] * 0.7 + oos["ret_60d"].clip(-0.5, 1.5) * 0.3
    oos = oos.sort_values(["signal_date", "rank_score"], ascending=[True, False])

    equity = INITIAL_CAPITAL
    peak_equity = equity
    max_dd = 0.0
    nav_series: List[Dict] = []
    closed_trades: List[Dict] = []
    active_positions: List[Tuple[pd.Timestamp, str]] = []  # (exit_date, sector)

    for _, row in oos.iterrows():
        sig_date = row["signal_date"]
        active_positions = [(d, sec) for (d, sec) in active_positions if d > sig_date]

        if not bool(row["passes_meta"]) or len(active_positions) >= MAX_POSITIONS:
            continue

        sector = str(row.get("sector") or "UNKNOWN")
        sector_count = sum(1 for (_, sec) in active_positions if sec == sector)
        if sector_count >= MAX_PER_SECTOR:
            continue

        stop_pct = max(0.015, stop_atr * row["atr_14"] / max(0.01, row["close"]))
        alloc = min(equity / MAX_POSITIONS, equity * RISK_PER_TRADE_PCT / stop_pct)
        pnl = alloc * float(row["trade_ret"])
        equity = max(0.0, equity + pnl)
        peak_equity = max(peak_equity, equity)
        dd = (equity / peak_equity) - 1.0 if peak_equity > 0 else 0.0
        max_dd = min(max_dd, dd)

        exit_dt = sig_date + pd.Timedelta(days=int(row["exit_offset"]))
        active_positions.append((exit_dt, sector))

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
            "sector": sector,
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
    max_dd_pct = round(max_dd * 100, 2)

    gate_passed = (profit_factor >= 1.30) and (max_dd_pct >= -18.0) and (len(closed_trades) >= 150)

    result = {
        "period": f"{START_DATE} to {END_DATE} (OOS from {oos_start_year})",
        "universe_csv": CSV_PATH,
        "barrier": {"target_atr": target_atr, "stop_atr": stop_atr, "hold_days": hold_days},
        "meta_filter_mode": filter_mode,
        "meta_cutoff_used": round(q_cut, 4),
        "gate_passed": gate_passed,
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": round(equity, 2),
        "final_nav": round((equity / INITIAL_CAPITAL) * 100.0, 4),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": max_dd_pct,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": profit_factor,
        "raw_signals_total": int(len(all_signals)),
        "total_oos_signals": int(len(oos)),
        "trades_taken": len(closed_trades),
        "nav_series": nav_series,
        "trades": closed_trades[-50:],
    }

    if verbose:
        print(
            f"  [{filter_mode:8s} T={target_atr}/S={stop_atr}/H={hold_days}d] "
            f"NAV={result['final_nav']:.2f} CAGR={result['cagr_pct']}% "
            f"MaxDD={result['max_drawdown_pct']}% WR={result['win_rate_pct']}% "
            f"PF={result['profit_factor']} Trades={result['trades_taken']} Gate={gate_passed}"
        )
    return result


def run_backtest(data: Dict[str, pd.DataFrame]) -> Dict:
    if GRID_SEARCH:
        print("\n── Barrier & Meta-Filter Calibration Matrix ──")
        candidates: List[Dict] = []
        for t_atr, s_atr, h_days in BARRIER_GRID:
            for mode in ("none", "quantile"):
                candidates.append(simulate_barrier(data, t_atr, s_atr, h_days, mode))
        best = max(candidates, key=lambda r: (r["profit_factor"], -abs(r["max_drawdown_pct"])))
        result = best
    else:
        result = simulate_barrier(data, TARGET_ATR, STOP_ATR, HOLD_DAYS, META_FILTER_MODE)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved report -> {OUTPUT_PATH} (gate_passed={result['gate_passed']})")
    return result


if __name__ == "__main__":
    universe_data = load_universe_data()
    run_backtest(universe_data)
