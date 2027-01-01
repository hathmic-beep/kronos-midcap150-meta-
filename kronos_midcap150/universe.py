from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional
import pandas as pd


@dataclass(frozen=True)
class Constituent:
    symbol: str
    isin: str
    instrument_key: str
    name: str = ""
    industry: str = ""
    series: str = "EQ"


def _fallback_symbol(name: str, isin: str) -> str:
    cleaned = re.sub(r"\b(LIMITED|LTD|INDIA|OF|THE|AND)\b", "", name.upper())
    tokens = [t for t in re.findall(r"[A-Z0-9]+", cleaned) if t]
    return "_".join(tokens[:2]) if tokens else isin


def load_constituents(
    csv_path: str | Path = "data/ind_niftymidcap150list.csv",
    exchange: str = "NSE_EQ",
    upstox_lookup: Optional[Dict[str, tuple[str, str]]] = None,
) -> List[Constituent]:
    """
    Loads constituent CSVs shaped like:
      ISIN,Name of the Instrument,Industry / Rating,,,,

    `upstox_lookup` optionally maps ISIN -> (trading_symbol, instrument_key).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Constituent CSV not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.loc[:, ~df.columns.str.fullmatch(r"Unnamed:.*")]
    df.columns = [str(c).strip() for c in df.columns]

    isin_col = next((c for c in ("ISIN", "ISIN Code", "isin") if c in df.columns), None)
    name_col = next(
        (c for c in ("Name of the Instrument", "Company Name", "Name") if c in df.columns),
        None,
    )
    ind_col = next(
        (c for c in ("Industry / Rating", "Industry", "Sector") if c in df.columns),
        None,
    )
    sym_col = next((c for c in ("Symbol", "SYMBOL", "Ticker") if c in df.columns), None)

    if not isin_col:
        raise ValueError(f"CSV missing ISIN column. Found: {list(df.columns)}")

    lookup = {k.strip().upper(): v for k, v in (upstox_lookup or {}).items()}
    constituents: List[Constituent] = []
    seen = set()

    for _, row in df.iterrows():
        raw_isin = row.get(isin_col)
        if pd.isna(raw_isin):
            continue
        isin = str(raw_isin).strip().upper()
        if not re.fullmatch(r"IN[A-Z0-9]{10}", isin) or isin in seen:
            continue
        seen.add(isin)

        name = str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else isin
        industry = str(row[ind_col]).strip() if ind_col and pd.notna(row[ind_col]) else ""

        if isin in lookup:
            symbol, instrument_key = lookup[isin]
            symbol = symbol.strip().upper()
            instrument_key = instrument_key.strip()
        else:
            csv_sym = str(row[sym_col]).strip().upper() if sym_col and pd.notna(row[sym_col]) else ""
            symbol = csv_sym or _fallback_symbol(name, isin)
            instrument_key = f"{exchange}|{isin}"

        constituents.append(
            Constituent(
                symbol=symbol,
                isin=isin,
                instrument_key=instrument_key,
                name=name,
                industry=industry,
                series="EQ",
            )
        )

    return constituents


def filter_by_liquidity(
    constituents: Iterable[Constituent],
    adv_inr_map: Dict[str, float],
    min_adv_inr: float = 150_000_000.0,
    exclude_isins: Optional[set[str]] = None,
) -> List[Constituent]:
    blocked = {x.strip().upper() for x in (exclude_isins or set())}
    out: List[Constituent] = []
    for c in constituents:
        if c.isin in blocked or c.symbol in blocked:
            continue
        adv = adv_inr_map.get(c.isin, adv_inr_map.get(c.symbol, 0.0))
        if adv >= min_adv_inr:
            out.append(c)
    return out
