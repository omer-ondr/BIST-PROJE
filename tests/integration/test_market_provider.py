import os

import pandas as pd
import pytest

from bist_harness.data.market import MarketClient, get_index_history


def test_yahoo_metadata_serializable(monkeypatch):
    from collections import UserDict
    from bist_harness.data.market import fetch_yahoo
    import json
    import yfinance

    class Instrument:
        def history(self, **kwargs):
            return pd.DataFrame()

        def get_history_metadata(self):
            return UserDict({"symbol": "FROTO.IS", "currency": "TRY",
                             "exchangeName": "IST", "instrumentType": "EQUITY",
                             "exchangeTimezoneName": "Europe/Istanbul",
                             "tradingPeriods": pd.DataFrame({"irrelevant": [1]})})

    monkeypatch.setattr(yfinance, "Ticker", lambda symbol: Instrument())
    _, metadata = fetch_yahoo("FROTO.IS", "2025-01-02", "2025-01-03")
    assert json.loads(json.dumps(metadata))["currency"] == "TRY"
    assert "tradingPeriods" not in metadata


def test_cached_fetch_does_not_call_provider_twice(tmp_path):
    calls = []

    def fetch(ticker, start, end):
        calls.append(ticker)
        frame = pd.DataFrame({"Open": [10.], "High": [12.], "Low": [9.],
                              "Close": [11.], "Adj Close": [11.], "Volume": [100],
                              "Dividends": [0.], "Stock Splits": [0.]},
                             index=pd.to_datetime(["2025-01-02"]))
        return frame, {"currency": "TRY", "symbol": ticker}

    client = MarketClient(cache_root=tmp_path, fetcher=fetch)
    first = client.history("FROTO.IS", "2025-01-02", "2025-01-03")
    second = client.history("FROTO.IS", "2025-01-02", "2025-01-03")
    assert first.status == "SUCCESS"
    assert first.payload == second.payload
    assert calls == ["FROTO.IS"]


def test_provider_error_is_explicit(tmp_path):
    def fail(*args):
        raise RuntimeError("offline")

    result = MarketClient(cache_root=tmp_path, fetcher=fail).history(
        "FROTO.IS", "2025-01-02", "2025-01-03")
    assert result.status == "ERROR"
    assert result.payload["error"] == "offline"


@pytest.mark.network
@pytest.mark.skipif(os.getenv("BIST_RUN_NETWORK") != "1", reason="opt-in live source test")
def test_live_index_history():
    result = get_index_history("XU100", "2025-01-02", "2025-01-10")
    assert result.status == "SUCCESS", result.payload
    assert result.payload["rows"] > 0
