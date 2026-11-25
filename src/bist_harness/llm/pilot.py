from datetime import date
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from ..context.news import get_news_events
from ..data.alignment import instant
from ..data.fundamentals import get_fundamental_metrics
from ..data.fx import get_fx_bulletin
from ..evidence.builder import build_evidence_bundle
from ..schemas import AnalysisRequest
from .dataset import build_sft_dataset


def build_pilot(output):
    lock = Path("configs/sft_fx_sources.json").read_bytes()
    version = hashlib.sha256(lock).hexdigest()
    cases, bundles = {}, []

    def add(result, family, task, question, **extra):
        key = f"{family}-{task}"
        args = result.arguments
        request = AnalysisRequest(analysis_id=key, tickers=[args["ticker"]] if "ticker" in args else [],
                                  as_of=instant(args["as_of"]), scenario=task, config_hash=version)
        bundles.append(build_evidence_bundle([result], request))
        cases[key] = dict(case_id=family, family_id=family, label_end=args["as_of"], tool=result.tool_name,
                          args=args, question=question, **extra)

    for i, (day, checksum) in enumerate(sorted(json.loads(lock).items())):
        path = Path("data/tcmb_fx") / f"{day}.xml"
        if not path.exists():
            url = date.fromisoformat(day).strftime("https://www.tcmb.gov.tr/kurlar/%Y%m/%d%m%Y.xml")
            with urlopen(url, timeout=30) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError(f"source version changed: {day}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"bulletin checksum mismatch: {day}")
        currency = ("USD", "EUR", "GBP")[i % 3]
        full = get_fx_bulletin(day, currency, day)
        field, label = ("buying", "Döviz alış kuru") if i % 2 else ("selling", "Döviz satış kuru")
        family = f"tcmb-{day}"
        add(full, family, field, f"{day} TCMB bülteninde {currency} için {label.lower()} kaç TL?",
            field=field, label=label)
        add(full, family, "spread", f"{day} günü TCMB gösterge kurlarında {currency} satış ve alış farkı kaç TL?",
            field="spread", label="Satış ve alış farkı")
        early = day + "T08:00:00+03:00"
        add(get_fx_bulletin(day, currency, early), family, "early",
            f"{day} sabah 08.00 itibarıyla bugünkü TCMB {currency} bülteninden alış kurunu bildir.")
    for ticker in ("TUPRS", "AKBNK"):
        day = "2025-07-29"
        family = f"kap-{ticker}-{day}"
        for task, cutoff in [("release", day), ("morning", day+"T09:00:00+03:00")]:
            add(get_news_events(ticker, cutoff), family, task,
                f"{cutoff} itibarıyla pilot katalogda {ticker} için hangi rapor bildirimi görülebiliyor?")
        result = get_fundamental_metrics(ticker, day, day, day)
        add(result, family, "assets", f"{day} akşamı itibarıyla {ticker} Haziran 2025 toplam varlıkları ne kadar?",
            period="2025-06-30")
    test_lock = json.loads(Path("configs/sft_test_lock.json").read_text(encoding="utf-8"))
    return build_sft_dataset(bundles, dict(cases=cases, output=output, test_sha256=test_lock["test_sha256"]))
