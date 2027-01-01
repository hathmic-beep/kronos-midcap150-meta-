from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional
import pandas as pd


@dataclass(frozen=True)
class Constituent:
    symbol: str
    isin: str
    instrument_key: str
    industry: str = ""
    series: str = "EQ"


def load_constituents(
    csv_path: str | Path = "data/ind_niftymidcap150list.csv",
    exchange: str = "NSE_EQ",
) -> List[Constituent]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Constituent CSV not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    symbol_col = next((c for c in ("Symbol", "SYMBOL", "Ticker") if c in df.columns), None)
    isin_col = next((c for c in ("ISIN Code", "ISIN", "isin") if c in df.columns), None)
    if not symbol_col or not isin_col:
        raise ValueError(f"CSV missing Symbol/ISIN columns. Found: {list(df.columns)}")

    industry_col = "Industry" if "Industry" in df.columns else None
    series_col = "Series" if "Series" in df.columns else None

    constituents: List[Constituent] = []
    seen = set()

    for _, row in df.iterrows():
        symbol = str(row[symbol_col]).strip().upper()
        isin = str(row[isin_col]).strip().upper()
        if not symbol or not isin or isin in seen:
            continue
        seen.add(isin)

        series = str(row[series_col]).strip().upper() if series_col and pd.notna(row[series_col]) else "EQ"
        industry = str(row[industry_col]).strip() if industry_col and pd.notna(row[industry_col]) else ""
        instrument_key = f"{exchange}|{isin}"

        constituents.append(
            Constituent(
                symbol=symbol,
                isin=isin,
                instrument_key=instrument_key,
                industry=industry,
                series=series,
            )
        )

    return constituents


def filter_by_liquidity(
    constituents: Iterable[Constituent],
    adv_inr_map: dict[str, float],
    min_adv_inr: float = 150_000_000.0,  # ₹15 Cr default ADV floor
    exclude_symbols: Optional[set[str]] = None,
) -> List[Constituent]:
    blocked = {s.upper() for s in (exclude_symbols or set())}
    filtered: List[Constituent] = []
    for item in constituents:
        if item.symbol in blocked:
            continue
        if adv_inr_map.get(item.symbol, 0.0) >= min_adv_inr:
            filtered.append(item)
    return filtered
