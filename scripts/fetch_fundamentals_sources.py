"""Download the raw sources behind src/bist_harness/data/publications.csv (run from the repository root).

    python scripts/fetch_fundamentals_sources.py isyatirim   # 30 companies' statements, 2024/3 .. 2026/12
    python scripts/fetch_fundamentals_sources.py kap          # KAP financial-report notifications, 14-day windows
    python scripts/fetch_fundamentals_sources.py cpi          # TCMB consumer prices page (monthly CPI %)

The build itself (python -m bist_harness.data.fundamentals_build write) reads only the saved files, so the
catalog is reproducible offline. KAP answers HTTP 429 to bursts of requests; the script waits 90 s between
windows and 15 min after a 429, and skips windows that are already saved. Raw responses are kept unchanged
except that KAP rows are filtered to notifications naming a universe stock.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

RAW = Path("data_sources/fundamentals")
HEADERS = {"User-Agent": "Mozilla/5.0"}
UNIVERSE = [r["ticker"] for r in csv.DictReader(open("configs/universe.csv", encoding="utf-8"))]

ISY_URL = "https://www.isyatirim.com.tr/_layouts/15/IsYatirim.Website/Common/Data.aspx/MaliTablo"
ISY_PERIODS = [[(2025, 3), (2025, 6), (2025, 9), (2025, 12)], [(2026, 3), (2026, 6), (2026, 9), (2026, 12)],
               [(2024, 9), (2024, 12), (2024, 6), (2024, 3)]]
KAP_URL = "https://www.kap.org.tr/tr/api/disclosure/members/byCriteria"
CPI_URL = ("https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB+TR/Main+Menu/Istatistikler/"
           "Enflasyon+Verileri/Tuketici+Fiyatlari")


def get_json(url: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    headers = dict(HEADERS, **({"Content-Type": "application/json"} if body is not None else {}))
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_isyatirim() -> None:
    out = RAW / "isyatirim"
    out.mkdir(parents=True, exist_ok=True)
    for ticker in UNIVERSE:
        # Industrial template first; banks and insurers only answer the UFRS templates.
        for group in ("XI_29", "UFRS_K", "UFRS"):
            q = "&".join(f"year{i+1}={y}&period{i+1}={p}" for i, (y, p) in enumerate(ISY_PERIODS[0]))
            if get_json(f"{ISY_URL}?companyCode={ticker}&exchange=TRY&financialGroup={group}&{q}").get("value"):
                break
        rec = {"ticker": ticker, "financialGroup": group, "exchange": "TRY",
               "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "calls": []}
        for ps in ISY_PERIODS:
            q = "&".join(f"year{i+1}={y}&period{i+1}={p}" for i, (y, p) in enumerate(ps))
            url = f"{ISY_URL}?companyCode={ticker}&exchange=TRY&financialGroup={group}&{q}"
            rec["calls"].append({"url": url, "periods": ps, "value": get_json(url).get("value", [])})
            time.sleep(0.5)
        (out / f"{ticker}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        print(ticker, group, flush=True)


def kap_body(start: str, end: str) -> dict:
    return {"fromDate": start, "toDate": end, "memberType": "IGS", "mkkMemberOidList": [],
            "inactiveMkkMemberOidList": [], "disclosureClass": "FR", "subjectList": [], "isLate": "",
            "mainSector": "", "sector": "", "subSector": "", "marketOid": "", "index": "", "bdkReview": "",
            "bdkMemberOidList": [], "year": "", "term": "", "ruleType": "", "period": "", "fromSrc": False,
            "srcCategory": "", "disclosureIndexList": []}


def fetch_kap(first: date = date(2025, 1, 1), last: date = date(2026, 11, 30)) -> None:
    out = RAW / "kap" / "windows"
    out.mkdir(parents=True, exist_ok=True)
    universe = set(UNIVERSE)
    start = first
    while start <= last:
        end = min(start + timedelta(days=13), last)
        path = out / f"{start}.json"
        if not path.exists():
            while True:
                try:
                    rows = get_json(KAP_URL, kap_body(start.isoformat(), end.isoformat()))
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code != 429:
                        raise
                    print(time.strftime("%H:%M"), "429, waiting 15 min", flush=True)
                    time.sleep(900)
            kept = [r for r in rows if {c.strip() for c in (r.get("stockCodes") or "").split(",")} & universe]
            path.write_text(json.dumps({"source": KAP_URL, "from": str(start), "to": str(end), "n_all": len(rows),
                                        "rows": kept}, ensure_ascii=False), encoding="utf-8")
            print(time.strftime("%H:%M"), start, end, len(rows), len(kept), flush=True)
            time.sleep(90)
        start = end + timedelta(days=1)


def fetch_cpi() -> None:
    with urllib.request.urlopen(urllib.request.Request(CPI_URL, headers=HEADERS), timeout=60) as resp:
        (RAW / "tcmb_tufe.html").write_bytes(resp.read())


if __name__ == "__main__":
    {"isyatirim": fetch_isyatirim, "kap": fetch_kap, "cpi": fetch_cpi}[sys.argv[1]]()
