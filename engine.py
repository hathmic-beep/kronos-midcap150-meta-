from __future__ import annotations

import gzip
import json
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from kronos_midcap150 import Constituent, load_constituents

IST = timezone(timedelta(hours=5, minutes=30))
BASE_DIR = Path(__file__).resolve().parent
UPSTOX_NSE_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"


def now_ist() -> str:
    return datetime.now(IST).strftime("%H:%M:%S")


def atomic_write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


@dataclass
class Config:
    starting_capital: float = 5_000_000.0  # ₹50,00,000
    risk_per_trade_pct: float = 0.005      # 0.5% = ₹25,000
    max_daily_loss_pct: float = 0.02       # 2.0% = ₹1,00,000
    meta_threshold: float = 0.58           # Min Meta-Labeling probability (p)
    mode: str = "PAPER"                    # PAPER or LIVE
    auto_square_off: str = "15:10"


@dataclass
class Signal:
    id: int
    time: str
    symbol: str
    isin: str
    instrument: str   # EQ or OPT
    setup: str
    meta_prob: float
    regime: str
    taken: bool
    reason: str
    entry: float
    stop: float
    target: float
    rvol: float
    vwap_dist: float


@dataclass
class Position:
    id: int
    symbol: str
    isin: str
    instrument: str
    side: str
    qty: int
    entry: float
    ltp: float
    stop: float
    target: float
    opened_at: str
    elapsed_sec: int
    time_barrier_sec: int = 2700
    pnl: float = 0.0


FALLBACK_UNIVERSE: List[Tuple[str, str, str, float]] = [
    ("MAXHEALTH", "INE027H01010", "EQ", 1085.0),
    ("AUBANK", "INE949L01017", "EQ", 615.0),
    ("HDFCBANK 1740 CE", "INE040A01034", "OPT", 34.5),
    ("NIFTY 24500 CE", "NSE_INDEX_NIFTY", "OPT", 142.0),
    ("NIFTY 24400 PE", "NSE_INDEX_NIFTY", "OPT", 118.0),
    ("PERSISTENT", "INE262H01021", "EQ", 5680.0),
    ("DIXON", "INE935N01020", "EQ", 14120.0),
]

SETUPS = ["VWAP Reclaim", "ORB Breakout", "Pullback Support", "IV Compression Pop", "Failed Breakdown"]
REGIMES = ["TREND", "CHOP", "HIGH-VOL"]


def load_upstox_isin_lookup(timeout: int = 15) -> Dict[str, Tuple[str, str]]:
    lookup: Dict[str, Tuple[str, str]] = {}
    if os.getenv("KRONOS_SKIP_MASTER", "").lower() in ("1", "true", "yes"):
        return lookup
    try:
        resp = requests.get(UPSTOX_NSE_MASTER_URL, timeout=timeout)
        resp.raise_for_status()
        raw = resp.content
        text = gzip.decompress(raw).decode("utf-8", errors="replace") if raw[:2] == b"\x1f\x8b" else raw.decode("utf-8", errors="replace")
        for item in json.loads(text):
            if item.get("segment") != "NSE_EQ":
                continue
            isin = str(item.get("isin") or "").strip().upper()
            key = str(item.get("instrument_key") or "").strip()
            sym = str(item.get("trading_symbol") or item.get("symbol") or "").strip().upper()
            if isin and key and isin not in lookup:
                lookup[isin] = (sym or isin, key)
    except Exception:
        pass
    return lookup


class KronOSEngine:
    def __init__(self, csv_path: Optional[str] = None):
        self.cfg = Config()
        self.running: bool = True
        self.killed: bool = False
        self.regime: str = "TREND"
        self.upstox_auth_ok: bool = bool(os.getenv("UPSTOX_ACCESS_TOKEN", ""))
        self.realized_pnl: float = 0.0
        self.signals: List[Signal] = []
        self.positions: List[Position] = []
        self.nav_history: List[Dict] = []
        self._seq: int = 1
        self.universe: List[Tuple[str, str, str, float]] = self._init_universe(csv_path)
        self._record_nav()

    def _init_universe(self, csv_path: Optional[str]) -> List[Tuple[str, str, str, float]]:
        resolved = Path(csv_path or os.getenv("KRONOS_UNIVERSE_CSV", BASE_DIR / "data" / "ind_niftymidcap150list.csv"))
        items: List[Tuple[str, str, str, float]] = []
        if resolved.exists():
            try:
                lookup = load_upstox_isin_lookup()
                constituents: List[Constituent] = load_constituents(resolved, exchange="NSE_EQ", upstox_lookup=lookup)
                for c in constituents[:50]:
                    base_px = float(random.uniform(450.0, 4500.0))
                    items.append((c.symbol, c.isin, "EQ", round(base_px, 2)))
            except Exception:
                items = []
        if not items:
            return list(FALLBACK_UNIVERSE)
        # Keep a couple of option contracts in the simulated intraday queue
        items.extend(FALLBACK_UNIVERSE[2:5])
        return items

    def _record_nav(self) -> None:
        unrealized = sum(p.pnl for p in self.positions)
        total_pnl = self.realized_pnl + unrealized
        equity = self.cfg.starting_capital + total_pnl
        nav = (equity / self.cfg.starting_capital) * 100.0 if self.cfg.starting_capital else 100.0
        self.nav_history.append({
            "time": now_ist(),
            "equity": round(equity, 2),
            "pnl": round(total_pnl, 2),
            "nav": round(nav, 4),
        })
        if len(self.nav_history) > 120:
            self.nav_history.pop(0)

    def current_metrics(self) -> Dict:
        unrealized = sum(p.pnl for p in self.positions)
        day_pnl = self.realized_pnl + unrealized
        equity = self.cfg.starting_capital + day_pnl
        nav = (equity / self.cfg.starting_capital) * 100.0 if self.cfg.starting_capital else 100.0
        ret_pct = (day_pnl / self.cfg.starting_capital) * 100.0 if self.cfg.starting_capital else 0.0
        max_loss = self.cfg.starting_capital * self.cfg.max_daily_loss_pct
        risk_left = max(0.0, max_loss + min(0.0, day_pnl))
        taken_count = sum(1 for s in self.signals if s.taken)
        pass_rate = round((taken_count / len(self.signals)) * 100.0, 1) if self.signals else 0.0
        return {
            "starting_capital": self.cfg.starting_capital,
            "equity": round(equity, 2),
            "nav": round(nav, 4),
            "return_pct": round(ret_pct, 3),
            "day_pnl": round(day_pnl, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "unrealized_pnl": round(unrealized, 2),
            "risk_left": round(risk_left, 2),
            "max_loss": round(max_loss, 2),
            "pass_rate": pass_rate,
            "open_positions": len(self.positions),
        }

    def step(self) -> None:
        if not self.running or self.killed:
            return

        to_close: List[Position] = []
        for p in self.positions:
            p.elapsed_sec += 15
            drift = 0.0025 if self.regime == "TREND" else (-0.001 if self.regime == "HIGH-VOL" else 0.0)
            pct = random.gauss(drift, 0.006 if p.instrument == "EQ" else 0.035)
            p.ltp = round(max(0.05, p.ltp * (1 + pct)), 2)
            p.pnl = round((p.ltp - p.entry) * p.qty, 2)
            if p.ltp >= p.target or p.ltp <= p.stop or p.elapsed_sec >= p.time_barrier_sec:
                to_close.append(p)

        for p in to_close:
            self.realized_pnl += p.pnl
            self.positions.remove(p)

        m = self.current_metrics()
        if m["day_pnl"] <= -m["max_loss"]:
            self.kill_switch()
            return

        if random.random() < 0.35 and self.universe:
            sym, isin, inst, base_price = random.choice(self.universe)
            setup = random.choice(SETUPS)
            rvol = round(random.uniform(0.6, 3.2), 2)
            vwap_dist = round(random.uniform(-0.8, 1.4), 2)

            base_p = random.uniform(0.32, 0.86)
            if self.regime == "TREND" and rvol > 1.3:
                base_p += 0.08
            elif self.regime == "CHOP":
                base_p -= 0.12
            meta_prob = round(min(0.96, max(0.15, base_p)), 3)

            taken = meta_prob >= self.cfg.meta_threshold and len(self.positions) < 6
            if meta_prob < self.cfg.meta_threshold:
                reason = f"p={meta_prob:.2f} < threshold {self.cfg.meta_threshold:.2f} (RVOL {rvol}x)"
            elif len(self.positions) >= 6:
                reason = "Max concurrent positions (6) reached"
            else:
                reason = f"Approved | RVOL {rvol}x, VWAP {vwap_dist:+.2f}%"

            entry = round(base_price * random.uniform(0.99, 1.01), 2)
            stop_pct = 0.01 if inst == "EQ" else 0.18
            stop = round(entry * (1 - stop_pct), 2)
            target = round(entry * (1 + stop_pct * 2.0), 2)

            sig = Signal(
                id=self._seq,
                time=now_ist(),
                symbol=sym,
                isin=isin,
                instrument=inst,
                setup=setup,
                meta_prob=meta_prob,
                regime=self.regime,
                taken=taken,
                reason=reason,
                entry=entry,
                stop=stop,
                target=target,
                rvol=rvol,
                vwap_dist=vwap_dist,
            )
            self._seq += 1
            self.signals.insert(0, sig)
            if len(self.signals) > 30:
                self.signals.pop()

            if taken:
                risk_amt = self.cfg.starting_capital * self.cfg.risk_per_trade_pct
                stop_dist = max(0.05, entry - stop)
                qty = max(1, int(risk_amt / stop_dist))
                self.positions.append(Position(
                    id=sig.id,
                    symbol=sym,
                    isin=isin,
                    instrument=inst,
                    side="LONG",
                    qty=qty,
                    entry=entry,
                    ltp=entry,
                    stop=stop,
                    target=target,
                    opened_at=sig.time,
                    elapsed_sec=0,
                ))

        self._record_nav()

    def close_position(self, pos_id: int) -> Optional[Position]:
        for p in self.positions:
            if p.id == pos_id:
                self.realized_pnl += p.pnl
                self.positions.remove(p)
                self._record_nav()
                return p
        return None

    def kill_switch(self) -> None:
        for p in self.positions:
            self.realized_pnl += p.pnl
        self.positions.clear()
        self.running = False
        self.killed = True
        self._record_nav()

    def snapshot(self) -> Dict:
        return {
            "updated_at": now_ist(),
            "running": self.running,
            "killed": self.killed,
            "regime": self.regime,
            "upstox_auth_ok": self.upstox_auth_ok,
            "universe_count": len(self.universe),
            "config": asdict(self.cfg),
            "metrics": self.current_metrics(),
            "signals": [asdict(s) for s in self.signals],
            "positions": [asdict(p) for p in self.positions],
            "nav_history": self.nav_history,
        }

    def persist_snapshot(self, out_path: Optional[Path] = None) -> None:
        target = out_path or (BASE_DIR / "static" / "live_state.json")
        atomic_write_json(target, self.snapshot())
