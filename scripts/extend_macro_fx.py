"""Download TCMB daily FX bulletins (weekly, Fridays, plus the cutoff day) after the old cutoff and add USD/EUR
indicative buying rates to the publications catalog, in the same format as the existing rows.

    python scripts/extend_macro_fx.py --after 2026-09-10 --through 2026-11-30

A Friday that was a holiday (no bulletin) is replaced by the previous business day that has one.
"""
from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from xml.etree import ElementTree

CATALOG = Path("src/bist_harness/data/publications.csv")
FX_DIR = Path("data/tcmb_fx")


def bulletin(day: date) -> bytes | None:
    url = day.strftime("https://www.tcmb.gov.tr/kurlar/%Y%m/%d%m%Y.xml")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", required=True)
    ap.add_argument("--through", required=True)
    a = ap.parse_args()
    after, through = date.fromisoformat(a.after), date.fromisoformat(a.through)
    targets, d = [], after + timedelta(days=1)
    while d <= through:
        if d.weekday() == 4:
            targets.append(d)
        d += timedelta(days=1)
    if through not in targets:
        targets.append(through)
    rows = []
    for target in targets:
        day, raw = target, None
        for _ in range(5):
            raw = bulletin(day)
            if raw:
                break
            day -= timedelta(days=1)
            time.sleep(1)
        if not raw or day <= after:
            print("no bulletin near", target)
            continue
        root = ElementTree.fromstring(raw)
        assert root.get("Tarih") == day.strftime("%d.%m.%Y"), day
        (FX_DIR / f"{day.isoformat()}.xml").write_bytes(raw)
        url = day.strftime("https://www.tcmb.gov.tr/kurlar/%Y%m/%d%m%Y.xml")
        for cur in ("USD", "EUR"):
            node = root.find(f"./Currency[@CurrencyCode='{cur}']")
            assert node.findtext("Unit") == "1"
            rows.append(f"MACRO,{cur}_TRY_BUY,{day.isoformat()},{node.findtext('ForexBuying')},1,TRY/{cur},indicative_buy,"
                        f"official,{day.isoformat()}T15:30:00+03:00,{url}")
        print(day, "ok")
        time.sleep(1)
    lines = CATALOG.read_text(encoding="utf-8").splitlines()
    existing = set(lines)
    rows = [r for r in rows if r not in existing]
    last_fx = max(i for i, l in enumerate(lines) if l.startswith("MACRO,EUR_TRY_BUY,") or l.startswith("MACRO,USD_TRY_BUY,"))
    lines[last_fx + 1:last_fx + 1] = rows
    CATALOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(rows), "catalog rows added")


if __name__ == "__main__":
    main()
