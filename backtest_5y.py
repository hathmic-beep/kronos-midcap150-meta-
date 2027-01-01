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
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["atr_14"] = tr.rolling(14).mean()
    out["sma_20"] = out["close"].rolling(20).mean()
    out["sma_50"] = out["close"].rolling(50).mean()
    out["sma_100"] = out["close"].rolling(100).mean()
    out["high_20"] = out["high"].rolling(20).max().shift(1)
    out["low_5"] = out["low"].rolling(5).min()

    out["ret_5d"] = out["close"].pct_change(5)
    out["ret_20d"] = out["close"].pct_change(20)
    out["ret_60d"] = out["close"].pct_change(60)
    out["rvol_20"] = out["volume"] / out["volume"].rolling(20).mean().replace(0, np.nan)
    out["vol_20"] = out["close"].pct_change().rolling(20).std() * np.sqrt(252)
    out["vol_pct_rank"] = out["vol_20"].rolling(252, min_periods=60).rank(pct=True)
    out["dist_sma100"] = (out["close"] / out["sma_100"].replace(0, np.nan)) - 1.0
    out["breadth_100"] = breadth.reindex(out.index).ffill().fillna(0.0)

    regime_ok = (out["vol_pct_rank"] < 0.85) & (out["breadth_100"] >= MIN_BREADTH_PCT)

    if signal_type == "mean_reversion_20d":
        uptrend_floor = out["close"] > out["sma_100"]
        stretched = (out["ret_5d"] <= MR_STRETCH_PCT) & (out["rvol_20"] >= 1.15)
        reclaim_bounce = out["close"] > out["open"]
        out["primary_signal"] = (regime_ok & uptrend_floor & stretched & reclaim_bounce).astype(int)
        eff_target, eff_stop, eff_hold = MR_TARGET_ATR, MR_STOP_ATR, MR_HOLD_DAYS
    elif signal_type == "pullback_20dma":
        uptrend = (out["close"] > out["sma_100"]) & (out["sma_50"] > out["sma_100"])
        touched_20 = out["low_5"] <= (out["sma_20"] * 1.005)
        reclaimed_20 = (out["close"] > out["sma_20"]) & (prev_close <= out["sma_20"].shift(1) * 1.01)
        out["primary_signal"] = (regime_ok & uptrend & touched_20 & reclaimed_20).astype(int)
        eff_target, eff_stop, eff_hold = target_atr, stop_atr, hold_days
    else:
        out["primary_signal"] = (regime_ok & (out["close"] > out["sma_100"]) & (out["close"] > out["high_20"])).astype(int)
        eff_target, eff_stop, eff_hold = target_atr, stop_atr, hold_days

    opens = out["open"].values
    highs = out["high"].values
    lows = out["low"].values
    closes = out["close"].values
    atrs = out["atr_14"].values
    signals = out["primary_signal"].values
    n = len(out)

    meta_label = np.full(n, np.nan)
    gross_ret = np.full(n, np.nan)
    net_ret = np.full(n, np.nan)
    exit_offset = np.full(n, 0)

    for i in range(n - eff_hold - 1):
        if signals[i] != 1 or np.isnan(atrs[i]) or atrs[i] <= 0:
            continue
        entry_idx = i + 1
        entry_px = opens[entry_idx]
        if entry_px <= 0:
            continue
        stop_px = entry_px - eff_stop * atrs[i]
        target_px = entry_px + eff_target * atrs[i]

        outcome = 0
        exit_px = closes[entry_idx + eff_hold - 1]
        days_held = eff_hold

        for j in range(entry_idx, min(n, entry_idx + eff_hold)):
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

        g_ret = (exit_px - entry_px) / entry_px
        margin_drag = 0.0 if CASH_ONLY_BACKTEST else (ANNUAL_MARGIN_RATE * (days_held / 365.0)) * 0.5
        n_ret = g_ret - SLIPPAGE_AND_COST_PCT - margin_drag

        gross_ret[i] = g_ret
        net_ret[i] = n_ret
        meta_label[i] = 1 if (outcome == 1 and n_ret > 0) else 0
        exit_offset[i] = days_held

    out["meta_label"] = meta_label
    out["gross_ret"] = gross_ret
    out["net_ret"] = net_ret
    out["exit_offset"] = exit_offset
    return out, eff_target, eff_stop, eff_hold


# ── 5. Hysteresis Risk Scaling & Walk-Forward Simulation ──────────────────────
def next_risk_pct(nav: float, current_tier: int) -> Tuple[float, int]:
    tier = current_tier
    if nav < 88.0:
        tier = 2
    elif nav < 92.0 and tier < 1:
        tier = 1
    elif tier == 2 and nav >= 90.0:
        tier = 1
    elif tier == 1 and nav >= 94.0:
        tier = 0
    scale = {0: 1.0, 1: 0.5, 2: 0.25}[tier]
    return BASE_RISK_PER_TRADE_PCT * scale, tier


def simulate_run(
    data: Dict[str, pd.DataFrame],
    breadth: pd.Series,
    signal_type: str,
    target_atr: float,
    stop_atr: float,
    hold_days: int,
    filter_mode: str,
    quantile_cutoff: float,
) -> Dict:
    frames: List[pd.DataFrame] = []
    eff_t, eff_s, eff_h = target_atr, stop_atr, hold_days
    for _, df in data.items():
        feat_df, eff_t, eff_s, eff_h = build_signals_and_labels(df, breadth, signal_type, target_atr, stop_atr, hold_days)
        sig_df = feat_df[feat_df["primary_signal"] == 1].dropna(subset=FEATURES + ["meta_label"]).copy()
        if not sig_df.empty:
            sig_df["signal_date"] = sig_df.index
            frames.append(sig_df)

    if not frames:
        raise RuntimeError(f"No valid signals for {signal_type}.")

    all_signals = pd.concat(frames).sort_values("signal_date").reset_index(drop=True)
    all_signals["year"] = all_signals["signal_date"].dt.year
    years = sorted(all_signals["year"].unique())
    all_signals["meta_prob"] = 0.5
    all_signals["is_oos"] = False

    if filter_mode != "none":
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
            all_signals.loc[test_mask, "meta_prob"] = clf.predict_proba(all_signals.loc[test_mask, FEATURES])[:, 1]
            all_signals.loc[test_mask, "is_oos"] = True
    else:
        oos_cutoff_year = years[2] if len(years) > 2 else years[0]
        all_signals["is_oos"] = all_signals["year"] >= oos_cutoff_year

    oos = all_signals[all_signals["is_oos"]].copy()
    if filter_mode == "none":
        q_cut = 0.0
        oos["passes_meta"] = True
    elif filter_mode == "quantile":
        q_cut = float(np.quantile(oos["meta_prob"], quantile_cutoff))
        oos["passes_meta"] = oos["meta_prob"] >= q_cut
    else:
        q_cut = META_PROB_THRESHOLD
        oos["passes_meta"] = oos["meta_prob"] >= META_PROB_THRESHOLD

    oos["rank_score"] = (oos["meta_prob"] * 0.7 if filter_mode != "none" else 0.0) + oos["ret_5d"].abs().clip(0, 0.5) * 0.3
    oos = oos.sort_values(["signal_date", "rank_score"], ascending=[True, False])

    equity = INITIAL_CAPITAL
    peak_equity = equity
    max_dd = 0.0
    risk_tier = 0
    gross_pnl_total = 0.0
    friction_total = 0.0

    daily_nav: Dict[str, Dict] = {}
    closed_trades: List[Dict] = []
    active_positions: List[Tuple[pd.Timestamp, str]] = []
    last_entry_by_isin: Dict[str, pd.Timestamp] = {}
    entries_on_day: Dict[str, int] = {}

    for _, row in oos.iterrows():
        sig_date = row["signal_date"]
        day_str = sig_date.strftime("%Y-%m-%d")
        active_positions = [(d, sec) for (d, sec) in active_positions if d > sig_date]

        if not bool(row["passes_meta"]) or len(active_positions) >= MAX_POSITIONS:
            continue
        if entries_on_day.get(day_str, 0) >= MAX_ENTRIES_PER_DAY:
            continue

        isin = str(row["isin"])
        prev_dt = last_entry_by_isin.get(isin)
        if prev_dt is not None and (sig_date - prev_dt).days < COOLDOWN_DAYS:
            continue

        sector = str(row.get("sector") or "UNKNOWN")
        if sum(1 for (_, sec) in active_positions if sec == sector) >= MAX_PER_SECTOR:
            continue

        nav_now = (equity / INITIAL_CAPITAL) * 100.0
        risk_pct, risk_tier = next_risk_pct(nav_now, risk_tier)
        stop_pct = max(0.015, eff_s * row["atr_14"] / max(0.01, row["close"]))
        alloc = min(equity / MAX_POSITIONS, equity * risk_pct / stop_pct)

        g_pnl = alloc * float(row["gross_ret"])
        n_pnl = alloc * float(row["net_ret"])
        gross_pnl_total += g_pnl
        friction_total += (g_pnl - n_pnl)
        equity = max(0.0, equity + n_pnl)
        peak_equity = max(peak_equity, equity)
        dd = (equity / peak_equity) - 1.0 if peak_equity > 0 else 0.0
        max_dd = min(max_dd, dd)

        active_positions.append((sig_date + pd.Timedelta(days=int(row["exit_offset"])), sector))
        last_entry_by_isin[isin] = sig_date
        entries_on_day[day_str] = entries_on_day.get(day_str, 0) + 1

        nav_after = (equity / INITIAL_CAPITAL) * 100.0
        daily_nav[day_str] = {
            "date": day_str,
            "equity": round(equity, 2),
            "nav": round(nav_after, 4),
            "drawdown_pct": round(dd * 100, 2),
        }
        closed_trades.append({
            "date": day_str,
            "year": int(sig_date.year),
            "symbol": row["symbol"],
            "isin": isin,
            "sector": sector,
            "meta_prob": round(float(row["meta_prob"]), 3),
            "risk_pct": round(risk_pct * 100, 2),
            "alloc": round(alloc, 2),
            "gross_pnl": round(g_pnl, 2),
            "ret_pct": round(float(row["net_ret"]) * 100, 2),
            "pnl": round(n_pnl, 2),
            "nav_after": round(nav_after, 4),
        })

    nav_series = [daily_nav[k] for k in sorted(daily_nav.keys())]
    g_pnls = np.array([t["gross_pnl"] for t in closed_trades], dtype=float) if closed_trades else np.array([0.0])
    n_pnls = np.array([t["pnl"] for t in closed_trades], dtype=float) if closed_trades else np.array([0.0])

    g_win, g_loss = float(g_pnls[g_pnls > 0].sum()), float(abs(g_pnls[g_pnls < 0].sum()))
    n_win, n_loss = float(n_pnls[n_pnls > 0].sum()), float(abs(n_pnls[n_pnls < 0].sum()))
    gross_pf = round(g_win / g_loss, 2) if g_loss > 0 else (9.99 if g_win > 0 else 0.0)
    net_pf = round(n_win / n_loss, 2) if n_loss > 0 else (9.99 if n_win > 0 else 0.0)
    win_rate = float((n_pnls > 0).mean() * 100.0) if closed_trades else 0.0

    yearly_pnl: Dict[str, float] = {}
    for t in closed_trades:
        yr = str(t["year"])
        yearly_pnl[yr] = round(yearly_pnl.get(yr, 0.0) + float(t["pnl"]), 2)

    oos_start_year = years[2] if len(years) > 2 else years[0]
    num_years = max(0.5, (pd.Timestamp(END_DATE) - pd.Timestamp(f"{oos_start_year}-01-01")).days / 365.25)
    cagr = ((max(1.0, equity) / INITIAL_CAPITAL) ** (1.0 / num_years) - 1.0) * 100.0
    max_dd_pct = round(max_dd * 100, 2)
    final_nav = round((equity / INITIAL_CAPITAL) * 100.0, 4)

    gate_passed = (net_pf >= 1.30) and (max_dd_pct >= -18.0) and (len(closed_trades) >= 150) and (final_nav > 100.0)

    print(
        f"  [{signal_type:18s} | {filter_mode:8s}] "
        f"GrossPF={gross_pf:.2f} NetPF={net_pf:.2f} "
        f"NAV={final_nav:.2f} CAGR={cagr:.2f}% MaxDD={max_dd_pct:.2f}% "
        f"WR={win_rate:.1f}% Trades={len(closed_trades)} Gate={gate_passed}"
    )

    return {
        "period": f"{START_DATE} to {END_DATE} (OOS from {oos_start_year})",
        "signal_type": signal_type,
        "cash_only": CASH_ONLY_BACKTEST,
        "barrier": {"target_atr": eff_t, "stop_atr": eff_s, "hold_days": eff_h},
        "meta_filter_mode": filter_mode,
        "meta_cutoff_used": round(q_cut, 4),
        "gate_passed": gate_passed,
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": round(equity, 2),
        "final_nav": final_nav,
        "gross_pnl_inr": round(gross_pnl_total, 2),
        "friction_and_financing_inr": round(friction_total, 2),
        "gross_profit_factor": gross_pf,
        "profit_factor": net_pf,
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": max_dd_pct,
        "win_rate_pct": round(win_rate, 2),
        "yearly_net_pnl_inr": yearly_pnl,
        "raw_signals_total": int(len(all_signals)),
        "total_oos_signals": int(len(oos)),
        "trades_taken": len(closed_trades),
        "nav_series": nav_series,
        "trades": closed_trades[-50:],
    }


def run_backtest(data: Dict[str, pd.DataFrame]) -> Dict:
    breadth = build_breadth_series(data)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if RUN_MATRIX:
        print("\n── Signal Hypothesis Matrix (Unfiltered Baseline vs Meta-Labeler) ──")
        matrix: List[Dict] = []
        keep_ml_notes: Dict[str, bool] = {}

        for sig in ("mean_reversion_20d", "pullback_20dma", "breakout_20d"):
            base_res = simulate_run(data, breadth, sig, TARGET_ATR, STOP_ATR, HOLD_DAYS, "none", 0.0)
            ml_res = simulate_run(data, breadth, sig, TARGET_ATR, STOP_ATR, HOLD_DAYS, "quantile", META_TOP_QUANTILE)
            ml_helps = ml_res["gross_profit_factor"] > base_res["gross_profit_factor"]
            keep_ml_notes[sig] = ml_helps
            print(
                f"    -> Keep ML for {sig}? {ml_helps} "
                f"(base GrossPF={base_res['gross_profit_factor']} vs ML={ml_res['gross_profit_factor']})"
            )
            matrix.extend([base_res, ml_res])

        MATRIX_PATH.write_text(json.dumps({"keep_ml": keep_ml_notes, "runs": matrix}, indent=2), encoding="utf-8")
        best = max(matrix, key=lambda r: (r["gross_profit_factor"], r["profit_factor"]))
        OUTPUT_PATH.write_text(json.dumps(best, indent=2), encoding="utf-8")
        print(f"\nSaved matrix -> {MATRIX_PATH}")
        print(f"Best run saved -> {OUTPUT_PATH} ({best['signal_type']} / {best['meta_filter_mode']}, gate_passed={best['gate_passed']})")
        return best

    result = simulate_run(data, breadth, SIGNAL_TYPE, TARGET_ATR, STOP_ATR, HOLD_DAYS, META_FILTER_MODE, META_TOP_QUANTILE)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved report -> {OUTPUT_PATH} (gate_passed={result['gate_passed']})")
    return result


if __name__ == "__main__":
    universe_data = load_universe_data()
    run_backtest(universe_data)
