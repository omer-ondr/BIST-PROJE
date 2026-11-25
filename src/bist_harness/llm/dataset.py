import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..evidence.quality import check_data_quality
from ..schemas import EvidenceBundle
from .split import partition


def write_lines(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def build_sft_dataset(bundles: list[EvidenceBundle], config: dict) -> dict[str, str]:
    output = Path(config["output"])
    rows, provenance = [], []
    for bundle in bundles:
        case = config["cases"][bundle.analysis_id]
        gate = check_data_quality(bundle)
        usable = [e for e in bundle.observed if e.evidence_id in bundle.committed_ids
                  and gate.status in {"PASS", "PASS_WITH_WARNINGS"}]
        if usable and gate.status in {"PASS", "PASS_WITH_WARNINGS"}:
            item = usable[0]
            if item.kind == "get_fx_bulletin":
                field = case["field"]
                answer = f"{case['label']} {item.value[field]} {item.unit}. [{item.evidence_id}]"
            elif item.kind == "get_news_events":
                answer = f"{item.value['ticker']} finansal raporunu {item.value['published_at']} tarihinde yayımladı. [{item.evidence_id}]"
            elif item.kind == "get_fundamental_metrics":
                item = next(e for e in usable if e.value["period"] == case["period"])
                answer = f"{item.value['period']} toplam varlıkları {item.value['value']} {item.unit}. [{item.evidence_id}]"
            else:
                raise ValueError(f"unsupported pilot task {item.kind}")
            action = "WATCH"
        else:
            answer = "Seçilen kesim anında bu soruyu yanıtlayacak doğrulanmış kanıt yok."
            if gate.status == "HARD_BLOCK":
                answer = "Kanıt zaman veya bütünlük kontrolünü geçemedi. Analiz durduruldu."
            action = "ANALYSIS_UNSAFE" if gate.status in {"HARD_BLOCK", "ANALYSIS_UNSAFE"} else "INVESTIGATE"
        call = dict(name=case["tool"], arguments=case["args"])
        content = dict(evidence=[e.model_dump(mode="json") for e in usable], gate=gate.model_dump())
        messages = [
            dict(role="system", content="Araç çıktısına dayan. Sayısal yanıtta kanıt kimliğini belirt."),
            dict(role="user", content=case["question"]),
            dict(role="assistant", content="", tool_calls=[dict(type="function", function=call)]),
            dict(role="tool", name=call["name"], content=json.dumps(content, ensure_ascii=False)),
            dict(role="assistant", content=answer)]
        rows.append(dict(sample_id=bundle.analysis_id, case_id=case["case_id"], family_id=case["family_id"],
                         as_of=bundle.as_of.isoformat(), label_end=case["label_end"], messages=messages,
                         source_ids=sorted({s for e in usable for s in e.source_ids}),
                         evidence_bundle_id=bundle.data_version, expected_action=action,
                         review_status="pending_human_review"))
        provenance.append(bundle.model_dump(mode="json"))
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate sample_id")
    splits, purged = partition(rows)
    if any(not v for v in splits.values()):
        raise ValueError("empty dataset split")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split, records in splits.items():
            write_lines(stage / f"{split}.jsonl", records)
        write_lines(stage / "provenance.jsonl", provenance)
        lock = dict(test_sha256=hashlib.sha256((stage / "test.jsonl").read_bytes()).hexdigest(),
                    test_cases=sorted({r["case_id"] for r in splits["test"]}),
                    counts={k: len(v) for k,v in splits.items()}, purged=len(purged))
        if config.get("test_sha256") and lock["test_sha256"] != config["test_sha256"]:
            raise ValueError("locked test content changed")
        (stage / "manifest.json").write_bytes(json.dumps(lock, indent=2).encode())
        if output.exists():
            for file in stage.iterdir():
                if not (output/file.name).is_file() or file.read_bytes() != (output/file.name).read_bytes():
                    raise ValueError("dataset snapshot differs; choose a new version directory")
        else:
            stage.rename(output)
    return {k: str(output / f"{k}.jsonl") for k in splits}
