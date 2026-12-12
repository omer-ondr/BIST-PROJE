"""Manual point-in-time fundamentals entry: Excel template -> validation -> publications.csv rows.

    python -m bist_harness.data.fundamentals_entry template   # writes data_entry/temel_veri_girisi.xlsx
    python -m bist_harness.data.fundamentals_entry check      # validates the filled workbook, prints problems
    python -m bist_harness.data.fundamentals_entry import     # appends validated rows to publications.csv

Values are *quarterly* (not year-to-date cumulative), consolidated, in thousand TRY, exactly like the existing
catalog. Ratios that need trailing figures (Net debt/EBITDA, ROE) are copied from Fintables; EBITDA margin is
computed here as quarterly EBITDA / quarterly revenue. Publication time is the KAP disclosure time (Istanbul).
"""
from __future__ import annotations

import argparse
import csv
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
CATALOG = Path(__file__).with_name("publications.csv")
WORKBOOK = ROOT / "data_entry" / "temel_veri_girisi.xlsx"

QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"]
# MAVI reports on a February–January fiscal year
FISCAL_QUARTERS = {"MAVI": ["2025-04-30", "2025-07-31", "2025-10-31", "2026-01-31", "2026-04-30"]}
FINANCIALS = {"AKBNK": "BDDK", "TURSG": "TMS29", "ISMEN": "TMS29"}  # no EBITDA for banks/insurers/brokers
# THY reports in USD (functional currency); the catalog keeps one unit per company so periods stay comparable
CURRENCY = {"THYAO": "USD"}
EXISTING_NOTE = "MEVCUT VERİ: KAP/Fintables ile karşılaştırın; yanlışsa düzeltin, doğruysa bu notu 'kontrol edildi' yapın"

COLUMNS = [
    ("ticker", "Hisse", "Değiştirmeyin"),
    ("period", "Dönem sonu", "Değiştirmeyin (YYYY-AA-GG)"),
    ("published_date", "KAP yayın tarihi", "GG.AA.YYYY  (KAP > Finansal Rapor bildirimi)"),
    ("published_time", "KAP yayın saati", "SS:DD  (bildirimin saati, örn. 18:33)"),
    ("kap_url", "KAP bildirim linki", "https://www.kap.org.tr/tr/Bildirim/..."),
    ("revenue", "Hasılat (çeyreklik, bin TL)", "Fintables çeyreklik; bankada toplam faiz+ücret geliri"),
    ("ebitda", "FAVÖK (çeyreklik, bin TL)", "Banka/sigorta/aracı kurumda boş bırakın"),
    ("net_profit", "Net kâr – ana ortaklık (çeyreklik, bin TL)", "Zararsa eksi işaretli"),
    ("net_debt", "Net borç (dönem sonu, bin TL)", "Net nakitse eksi; bankada boş"),
    ("operating_cash_flow", "İşletme faaliyetlerinden nakit akışı (çeyreklik, bin TL)", "Bankada boş bırakılabilir"),
    ("net_debt_ebitda", "Net borç / FAVÖK (Fintables oranı)", "Örn. 0,45 ; bankada boş"),
    ("roe", "Özkaynak kârlılığı % (Fintables)", "Örn. 18,0"),
    ("note", "Not", "İsteğe bağlı"),
]
AMOUNT_FIELDS = ["revenue", "ebitda", "net_profit", "net_debt", "operating_cash_flow"]
RATIO_FIELDS = {"net_debt_ebitda": ("1", "ratio"), "roe": ("1", "percent")}


def _universe() -> list[str]:
    with (ROOT / "configs" / "universe.csv").open(encoding="utf-8") as fh:
        return [r["ticker"] for r in csv.DictReader(fh)]


def _existing() -> set[tuple[str, str]]:
    with CATALOG.open(encoding="utf-8") as fh:
        return {(r["entity"], r["period"]) for r in csv.DictReader(fh) if r["entity"] != "MACRO" and r["metric"] == "revenue"}


def existing_rows() -> dict[tuple[str, str], dict[str, Any]]:
    """Catalog values for template quarters, so they can be re-checked and corrected in the same workbook."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with CATALOG.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["entity"], r["period"])
            if r["entity"] == "MACRO" or r["period"] < QUARTERS[0][:4] + "-01-01":
                continue
            rec = out.setdefault(key, {"published_at": r["published_at"], "kap_url": r["source_url"]})
            if r["metric"] in AMOUNT_FIELDS or r["metric"] in RATIO_FIELDS:
                rec[r["metric"]] = float(r["value_reported"])
    return {k: v for k, v in out.items() if "revenue" in v}


def missing_rows() -> list[tuple[str, str]]:
    have = _existing()
    out = []
    for t in _universe():
        for q in FISCAL_QUARTERS.get(t, QUARTERS):
            if (t, q) not in have:
                out.append((t, q))
    return out


def write_template(path: Path = WORKBOOK) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Giris"
    ws.append([c[1] for c in COLUMNS])
    ws.append([c[2] for c in COLUMNS])
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[2]:
        cell.font = Font(italic=True, color="666666", size=9)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    grey = PatternFill("solid", fgColor="F2F2F2")
    have = existing_rows()
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for t in _universe():
        for q in sorted(set(FISCAL_QUARTERS.get(t, QUARTERS)) | {p for (e, p) in have if e == t}):
            rec = have.get((t, q))
            notes = []
            if rec:
                pub = datetime.fromisoformat(rec["published_at"])
                ws.append([t, q, pub.strftime("%d.%m.%Y"), pub.strftime("%H:%M"), rec["kap_url"]]
                          + [rec.get(k, "") for k, *_ in COLUMNS[5:-1]] + [""])
                for c in range(3, len(COLUMNS)):
                    ws.cell(ws.max_row, c).fill = yellow
                notes.append(EXISTING_NOTE)
            else:
                ws.append([t, q] + [""] * (len(COLUMNS) - 2))
            ws.cell(ws.max_row, 1).fill = grey
            ws.cell(ws.max_row, 2).fill = grey
            if t in FINANCIALS:
                notes.append("Finansal kuruluş: FAVÖK, net borç, Net borç/FAVÖK boş")
            if t in CURRENCY:
                notes.append(f"Tutarlar BİN {CURRENCY[t]} (şirket raporu {CURRENCY[t]})")
            ws.cell(ws.max_row, len(COLUMNS)).value = " | ".join(notes)
    widths = [8, 12, 14, 10, 34, 18, 18, 20, 18, 22, 16, 14, 30]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    ws.row_dimensions[1].height = 45
    ws.row_dimensions[2].height = 45
    ws.freeze_panes = "C3"
    dv = DataValidation(type="time", allow_blank=True)
    ws.add_data_validation(dv)
    info = wb.create_sheet("Aciklama")
    for line in [
        "NASIL DOLDURULUR",
        "1. Her satır bir şirketin bir çeyreğidir. Gri sütunlara dokunmayın.",
        "2. Tutarlar ÇEYREKLİK (yıl başından birikimli DEĞİL), konsolide, BİN TL. Fintables'ta 'Çeyreklik' görünümünü seçin.",
        "   Fintables tutarı milyon TL gösteriyorsa 1000 ile çarpın. Binlik ayırıcı koymayın; ondalık için virgül kullanabilirsiniz.",
        "3. KAP yayın tarihi ve saati: kap.org.tr > şirket > Bildirimler > 'Finansal Rapor'. Bildirimin tarih ve saatini yazın.",
        "   Dönem sonu tarihini DEĞİL, bildirimin yayınlandığı anı yazın (look-ahead önlemi). Linki de kopyalayın.",
        "4. Net borç / FAVÖK ve Özkaynak kârlılığı oranlarını Fintables'taki değerden yazın. FAVÖK marjını kod hesaplar.",
        "5. Banka (AKBNK), sigorta (TURSG), aracı kurum (ISMEN): FAVÖK, net borç, Net borç/FAVÖK boş kalır.",
        "6. Bir değer bulunamıyorsa boş bırakın ve Not sütununa yazın; tahmin yazmayın.",
        "7. SARI satırlar sistemde ZATEN OLAN verilerdir. Bunları KAP/Fintables ile karşılaştırın: yanlış değeri düzeltin.",
        "   Özellikle yayın SAATİNİ KAP'taki gerçek saatle değiştirin (çoğu 18:30 olarak yaklaşık girilmişti).",
        "   Kontrol ettiğiniz sarı satırın Not hücresine 'kontrol edildi' yazın. Aktarımda düzeltilmiş değerler eskilerinin yerine geçer.",
        "8. THYAO tutarları BİN USD'dir (THY raporunu dolar ile yayınlar). Diğer tüm şirketler BİN TL.",
        "9. Bitince dosyayı kaydedin; denetim: python -m bist_harness.data.fundamentals_entry check",
    ]:
        info.append([line])
    info.column_dimensions["A"].width = 130
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def _num(v: Any) -> float | None:
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(" ", "").replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", s):  # 1.234.567,8
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", ".")
    return float(s)


def _published(d: Any, t: Any) -> str:
    if isinstance(d, datetime):
        day = d.date()
    elif isinstance(d, date):
        day = d
    else:
        day = datetime.strptime(str(d).strip(), "%d.%m.%Y").date()
    if hasattr(t, "hour"):
        hh, mm = t.hour, t.minute
    else:
        m = re.fullmatch(r"(\d{1,2})[:.](\d{2})(?::\d{2})?", str(t).strip())
        if not m:
            raise ValueError(f"saat biçimi SS:DD olmalı: {t!r}")
        hh, mm = int(m.group(1)), int(m.group(2))
    return f"{day.isoformat()}T{hh:02d}:{mm:02d}:00+03:00"


def read_workbook(path: Path = WORKBOOK) -> tuple[list[dict[str, Any]], list[str]]:
    from openpyxl import load_workbook

    ws = load_workbook(path, data_only=True)["Giris"]
    keys = [c[0] for c in COLUMNS]
    rows, problems = [], []
    for i, values in enumerate(ws.iter_rows(min_row=3, values_only=True), start=3):
        r = dict(zip(keys, values))
        if not r.get("ticker"):
            continue
        filled = [k for k in keys[2:-1] if r.get(k) not in (None, "")]
        r["existing"] = EXISTING_NOTE in str(r.get("note") or "")
        if not filled:
            continue  # untouched row: skipped, reported as missing coverage
        tag = f"satır {i} ({r['ticker']} {r['period']})"
        try:
            pub = _published(r["published_date"], r["published_time"])
        except Exception as exc:
            problems.append(f"{tag}: yayın tarihi/saati okunamadı ({exc})")
            continue
        if pub[:10] <= str(r["period"]):
            problems.append(f"{tag}: yayın tarihi dönem sonundan önce olamaz")
        if not str(r.get("kap_url") or "").startswith("https://www.kap.org.tr/"):
            problems.append(f"{tag}: KAP linki eksik veya kap.org.tr değil")
        vals = {}
        for k in AMOUNT_FIELDS + list(RATIO_FIELDS):
            try:
                vals[k] = _num(r.get(k))
            except ValueError:
                problems.append(f"{tag}: '{k}' sayı değil: {r.get(k)!r}")
        fin = r["ticker"] in FINANCIALS
        need = ["revenue", "net_profit"] + ([] if fin else ["ebitda", "net_debt"])
        for k in need:
            if vals.get(k) is None:
                problems.append(f"{tag}: '{k}' boş")
        rev, ebitda = vals.get("revenue"), vals.get("ebitda")
        if rev is not None and rev <= 0:
            problems.append(f"{tag}: hasılat pozitif olmalı")
        if rev and ebitda is not None and not (-0.5 <= ebitda / rev <= 0.9):
            problems.append(f"{tag}: FAVÖK marjı olağandışı (%{ebitda / rev * 100:.1f}) — birim veya birikimli değer hatası olabilir")
        nde = vals.get("net_debt_ebitda")
        if nde is not None and abs(nde) > 25:
            problems.append(f"{tag}: Net borç/FAVÖK olağandışı ({nde})")
        roe = vals.get("roe")
        if roe is not None and abs(roe) > 200:
            problems.append(f"{tag}: ROE olağandışı ({roe})")
        rows.append({**r, **vals, "published_at": pub})
    # quarter-to-quarter jumps (cumulative values or unit mistakes show up as x3-x10 jumps)
    by_t: dict[str, list[dict]] = {}
    for r in rows:
        by_t.setdefault(r["ticker"], []).append(r)
    for t, rs in by_t.items():
        rs.sort(key=lambda r: str(r["period"]))
        for a, b in zip(rs, rs[1:]):
            if a.get("revenue") and b.get("revenue") and not (0.25 <= b["revenue"] / a["revenue"] <= 4):
                problems.append(f"{t} {a['period']}→{b['period']}: hasılat {a['revenue']:.0f}→{b['revenue']:.0f}; "
                                "çeyreklik yerine birikimli veya farklı birim girilmiş olabilir")
            if b["published_at"] <= a["published_at"]:
                problems.append(f"{t}: {b['period']} yayın zamanı {a['period']} yayınından önce")
    return rows, problems


def to_catalog_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    out = []
    for r in rows:
        basis = FINANCIALS.get(r["ticker"], "TMS29")
        base = {"entity": r["ticker"], "period": str(r["period"]), "basis": basis, "scope": "consolidated",
                "published_at": r["published_at"], "source_url": str(r["kap_url"]).strip()}

        def add(metric, value, scale, unit):
            if value is None:
                return
            reported = f"{value:.0f}" if scale == "1000" else f"{round(value, 4)}"
            out.append({**base, "metric": metric, "value_reported": reported, "scale": scale, "unit": unit})

        for k in AMOUNT_FIELDS:
            add(k, r.get(k), "1000", CURRENCY.get(r["ticker"], "TRY"))
        if r.get("ebitda") is not None and r.get("revenue"):
            add("ebitda_margin", round(r["ebitda"] / r["revenue"] * 100, 2), "1", "percent")
        for k, (scale, unit) in RATIO_FIELDS.items():
            add(k, r.get(k), scale, unit)
    return out


def import_rows(path: Path = WORKBOOK) -> int:
    rows, problems = read_workbook(path)
    if problems:
        raise SystemExit("Önce sorunları düzeltin:\n- " + "\n- ".join(problems))
    new = to_catalog_rows(rows)
    with CATALOG.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames
        existing = list(reader)
    # a workbook row is the corrected truth for its (company, quarter): replace the metrics it provides
    replaced = {(r["entity"], r["period"], r["metric"]) for r in new}
    kept = [r for r in existing if (r["entity"], r["period"], r["metric"]) not in replaced]
    changed = sum(1 for r in new if not any(
        e["entity"] == r["entity"] and e["period"] == r["period"] and e["metric"] == r["metric"]
        and e["published_at"] == r["published_at"] and e["value_reported"] == r["value_reported"] for e in existing))
    with CATALOG.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in kept + new:
            w.writerow({k: r.get(k, "") for k in fields})
    return changed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["template", "check", "import"])
    ap.add_argument("--path", type=Path, default=WORKBOOK)
    a = ap.parse_args()
    if a.cmd == "template":
        p = write_template(a.path)
        print(f"{p} yazıldı; {len(missing_rows())} satır doldurulacak")
    elif a.cmd == "check":
        rows, problems = read_workbook(a.path)
        unchecked = [f"{r['ticker']} {r['period']}" for r in rows if r["existing"]]
        print(f"Doldurulmuş satır: {len(rows)} (yeni eklenecek {len(missing_rows())} satırdan "
              f"{sum(1 for r in rows if (r['ticker'], str(r['period'])) in set(missing_rows()))} tanesi)")
        if unchecked:
            print(f"Henüz 'kontrol edildi' işaretlenmemiş mevcut satır: {len(unchecked)}")
        print("Sorun yok." if not problems else "Sorunlar:\n- " + "\n- ".join(problems))
    else:
        print(f"Katalogda {import_rows(a.path)} kayıt eklendi veya düzeltildi.")
