"""Yahoo daily history adapter. Provider snapshots are not vintage PIT data."""

import hashlib
import json
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from bist_harness.schemas import ToolResult
from .calendar import session_dates
from .manifest import load_snapshot, save_snapshot


def normalize_history(frame: pd.DataFrame, ticker: str, start: str, end: str,
                      *, currency: str, is_index: bool = False) -> tuple[pd.DataFrame, list[str]]:
    expected = set(session_dates(start, end))
    if frame.empty:
        raise ValueError("provider returned no bars")
    data = frame.copy()
    index = pd.DatetimeIndex(data.index)
    if index.tz is not None:
        index = index.tz_convert("Europe/Istanbul")
    dates = index.strftime("%Y-%m-%d")
    if dates.duplicated().any():
        raise ValueError("duplicate daily bar")
    if not set(dates).issubset(expected):
        raise ValueError("bar outside requested exchange session range")
    required = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    if not set(required).issubset(data.columns):
        raise ValueError("missing required OHLCV/adjusted-close columns")
    values = data[required].apply(pd.to_numeric, errors="raise")
    empty = values.drop(columns="Volume").isna().all(axis=1) & values.Volume.eq(0)
    if empty.any():
        if data.loc[empty, ["Dividends", "Stock Splits"]].ne(0).any().any():
            raise ValueError("corporate action without price data")
        dates = dates[~empty.to_numpy()]
        data, values = data.loc[~empty], values.loc[~empty]
        if values.empty:
            raise ValueError("provider returned no priced sessions")
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("non-finite price or volume")
    if (values.drop(columns="Volume") <= 0).any().any() or (values.Volume < 0).any():
        raise ValueError("nonpositive price or negative volume")
    if ((values.High < values[["Open", "Close", "Low"]].max(axis=1)) |
        (values.Low > values[["Open", "Close", "High"]].min(axis=1))).any():
        raise ValueError("inconsistent OHLC bounds")
    result = values.rename(columns=lambda c: c.lower().replace(" ", "_")).reset_index(drop=True)
    result.insert(0, "session_date", dates)
    result.insert(0, "ticker", ticker)
    factor = result.adj_close / result.close
    for name in ["open", "high", "low", "close"]:
        result[f"adjusted_{name}"] = result[name] * factor
    result["adjustment_factor"] = factor
    for source, target in [("Dividends", "dividends"), ("Stock Splits", "stock_splits")]:
        if source not in data:
            raise ValueError(f"missing corporate action column: {source}")
        actions = pd.to_numeric(data[source], errors="raise").to_numpy()
        if not np.isfinite(actions).all() or (actions < 0).any():
            raise ValueError("invalid corporate action")
        result[target] = actions
    result["currency"] = currency
    result["price_unit"] = "index_points" if is_index else currency
    result["tradable"] = False if is_index else result.volume > 0
    result = result.sort_values("session_date").reset_index(drop=True)
    warnings = [f"MISSING_SESSION:{day}" for day in sorted(expected - set(dates))]
    if not is_index and (result.volume == 0).any():
        warnings.append("ZERO_VOLUME_NOT_TRADABLE")
    return result, warnings


UNAVAILABLE_YAHOO_INDICES = frozenset({"XKMYA.IS", "XTCRT.IS"})


def fetch_yahoo(ticker: str, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    import yfinance as yf

    instrument = yf.Ticker(ticker)
    frame = instrument.history(start=start, end=end, interval="1d", auto_adjust=False,
                               back_adjust=False, actions=True, repair=False,
                               keepna=True, timeout=30, raise_errors=True)
    metadata = instrument.get_history_metadata()
    return frame, {key: metadata.get(key) for key in (
        "symbol", "currency", "exchangeName", "instrumentType", "exchangeTimezoneName"
    )}


_MANIFEST_META_CACHE: dict[Path, dict] = {}
_SUPERSET_FRAME_CACHE: dict[Path, tuple[pd.DataFrame, dict]] = {}


class MarketClient:
    def __init__(self, cache_root: Path = Path("data/market"), fetcher=fetch_yahoo):
        self.cache_root = Path(cache_root)
        self.fetcher = fetcher

    def _find_superset_snapshot(self, ticker: str, start: str, end: str, is_index: bool):
        processed_dir = self.cache_root / "processed"
        if not processed_dir.is_dir():
            return None
        candidates = []
        for manifest_path in processed_dir.glob("*/manifest.json"):
            try:
                manifest = _MANIFEST_META_CACHE.get(manifest_path)
                if manifest is None:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    # Cache lightweight metadata without reloading on every subsequent call
                    _MANIFEST_META_CACHE[manifest_path] = manifest
                meta = manifest.get("metadata", {})
                if (
                    meta.get("schema") == 2
                    and meta.get("ticker") == ticker
                    and bool(meta.get("is_index")) == is_index
                    and meta.get("start", "") <= start
                    and end <= meta.get("end", "")
                    and not meta.get("sliced_from_manifest")
                ):
                    candidates.append((meta.get("retrieved_at", ""), manifest_path))
            except Exception:
                continue
        if not candidates:
            return None
        _, best_path = max(candidates, key=lambda item: item[0])
        cached = _SUPERSET_FRAME_CACHE.get(best_path)
        if cached is None:
            cached = load_snapshot(best_path)
            _SUPERSET_FRAME_CACHE[best_path] = cached
        return cached

    def history(self, ticker: str, start: str, end: str, *, is_index: bool = False,
                refresh: bool = False) -> ToolResult:
        arguments = {"ticker": ticker, "start": start, "end": end, "is_index": is_index}
        tool_name = "get_index_history" if is_index else "get_stock_history"
        try:
            if not re.fullmatch(r"[A-Z0-9]+\.IS", ticker):
                raise ValueError("expected a Yahoo Istanbul symbol such as FROTO.IS")
            session_dates(start, end)
            # Excludes today's potentially incomplete bar, even after normal close.
            if end > datetime.now(ZoneInfo("Europe/Istanbul")).date().isoformat():
                raise ValueError("end must exclude the current incomplete session")
            key_input = {**arguments, "schema": 2, "provider": "yahoo", "auto_adjust": False,
                         "calendar_version": version("exchange-calendars"), "yfinance": version("yfinance")}
            key = hashlib.sha256(json.dumps(key_input, sort_keys=True).encode()).hexdigest()
            pointer = self.cache_root / "requests" / f"{key}.json"
            if pointer.exists() and not refresh:
                manifest_path = Path(json.loads(pointer.read_text(encoding="utf-8"))["manifest"])
                _, manifest = load_snapshot(manifest_path)
            elif not refresh and is_index and self.fetcher is fetch_yahoo and ticker in UNAVAILABLE_YAHOO_INDICES:
                raise ValueError(f"${ticker}: possibly delisted; no price data found on Yahoo Finance")
            elif not refresh and (superset := self._find_superset_snapshot(ticker, start, end, is_index)) is not None:
                superset_frame, superset_manifest = superset
                expected = set(session_dates(start, end))
                sliced = superset_frame[(superset_frame.session_date >= start) & (superset_frame.session_date < end)].reset_index(drop=True)
                if sliced.empty:
                    raise ValueError("provider returned no bars in requested slice")
                warnings = [f"MISSING_SESSION:{day}" for day in sorted(expected - set(sliced.session_date))]
                if not is_index and (sliced.volume == 0).any():
                    warnings.append("ZERO_VOLUME_NOT_TRADABLE")
                warnings.append("CURRENT_PROVIDER_SNAPSHOT_NOT_POINT_IN_TIME")
                src_meta = superset_manifest["metadata"]
                metadata = {**key_input, "retrieved_at": src_meta["retrieved_at"],
                            "source_url": src_meta["source_url"],
                            "license_note": src_meta["license_note"],
                            "adjustment": src_meta["adjustment"],
                            "raw_manifest": src_meta["raw_manifest"],
                            "sliced_from_manifest": superset_manifest["sha256"],
                            "warnings": warnings,
                            "first_session": sliced.session_date.min(), "last_session": sliced.session_date.max(),
                            "currency": src_meta["currency"]}
                manifest_path = save_snapshot(self.cache_root / "processed", sliced, metadata)
                _, manifest = load_snapshot(manifest_path)
                pointer.parent.mkdir(parents=True, exist_ok=True)
                temporary = pointer.with_suffix(".tmp")
                temporary.write_text(json.dumps({"manifest": str(manifest_path.resolve())}), encoding="utf-8")
                temporary.replace(pointer)
            else:
                raw, source = self.fetcher(ticker, start, end)
                if source.get("symbol", ticker) != ticker:
                    raise ValueError("provider symbol mismatch")
                currency = source.get("currency")
                if currency != "TRY":
                    raise ValueError(f"unexpected or missing currency: {currency}")
                retrieved = datetime.now(timezone.utc).isoformat()
                raw_manifest = save_snapshot(self.cache_root / "raw", raw, {
                    **key_input, "retrieved_at": retrieved, "source_metadata": source,
                })
                frame, warnings = normalize_history(raw, ticker, start, end, currency=currency,
                                                     is_index=is_index)
                warnings.append("CURRENT_PROVIDER_SNAPSHOT_NOT_POINT_IN_TIME")
                metadata = {**key_input, "retrieved_at": retrieved,
                            "source_url": f"https://finance.yahoo.com/quote/{ticker}/history/",
                            "license_note": "Yahoo terms apply; personal educational research; no redistribution assumed",
                            "adjustment": "provider OHLC retained; adjusted OHLC = OHLC * (Adj Close / Close); volume unchanged; no second split adjustment",
                            "raw_manifest": str(raw_manifest.resolve()), "warnings": warnings,
                            "first_session": frame.session_date.min(), "last_session": frame.session_date.max(),
                            "currency": currency}
                manifest_path = save_snapshot(self.cache_root / "processed", frame, metadata)
                _, manifest = load_snapshot(manifest_path)
                pointer.parent.mkdir(parents=True, exist_ok=True)
                temporary = pointer.with_suffix(".tmp")
                temporary.write_text(json.dumps({"manifest": str(manifest_path.resolve())}), encoding="utf-8")
                temporary.replace(pointer)
            metadata = manifest["metadata"]
            return ToolResult(tool_name=tool_name, arguments=arguments, status="SUCCESS",
                              payload={"manifest": str(manifest_path.resolve()), "sha256": manifest["sha256"],
                                       "rows": manifest["rows"], "first_session": metadata["first_session"],
                                       "last_session": metadata["last_session"]},
                              source_ids=[manifest["sha256"]], warnings=metadata["warnings"])
        except Exception as exc:
            return ToolResult(tool_name=tool_name, arguments=arguments, status="ERROR",
                              payload={"error": str(exc), "type": type(exc).__name__},
                              source_ids=[], warnings=["DATA_UNAVAILABLE_OR_INVALID"])


def get_stock_history(ticker: str, start: str, end: str) -> ToolResult:
    return MarketClient().history(ticker, start, end)


def get_index_history(index: str, start: str, end: str) -> ToolResult:
    return MarketClient().history("XU100.IS" if index == "XU100" else index, start, end, is_index=True)
