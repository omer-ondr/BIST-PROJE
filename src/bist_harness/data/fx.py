from datetime import date
from decimal import Decimal
import hashlib
from pathlib import Path
from xml.etree import ElementTree

from .alignment import instant
from ..schemas import ToolResult


def get_fx_bulletin(day: str, currency: str, as_of: str) -> ToolResult:
    """Read the cached official daily bulletin, using Istanbul end-of-day availability."""
    session = date.fromisoformat(day)
    if currency not in {"USD", "EUR", "GBP"}:
        raise ValueError("unsupported currency")
    url = session.strftime("https://www.tcmb.gov.tr/kurlar/%Y%m/%d%m%Y.xml")
    result = ToolResult(tool_name="get_fx_bulletin", arguments=dict(day=day, currency=currency,
                        as_of=as_of), payload=[], status="SUCCESS", warnings=[], source_ids=[])
    path = Path("data/tcmb_fx") / f"{session.isoformat()}.xml"
    if instant(day) > instant(as_of) or not path.exists():
        result.warnings.append("NO_AVAILABLE_RECORD")
        return result
    raw = path.read_bytes()
    root = ElementTree.fromstring(raw)
    row = root.find(f"./Currency[@CurrencyCode='{currency}']")
    if root.get("Tarih") != session.strftime("%d.%m.%Y") or row is None or row.findtext("Unit") != "1":
        raise ValueError("unexpected bulletin date, currency or unit")
    bid, ask = (Decimal(row.findtext(key)) for key in ("ForexBuying", "ForexSelling"))
    if not (0 < bid <= ask):
        raise ValueError("invalid indicative rates")
    result.source_ids.append(url)
    result.payload.append(dict(day=day, currency=currency, buying=str(bid), selling=str(ask),
                               spread=str(ask-bid), unit=f"TRY/{currency}", source_url=url,
                               available_at=instant(day).isoformat(), sha256=hashlib.sha256(raw).hexdigest()))
    return result
