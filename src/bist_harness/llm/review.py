import csv
import json
from pathlib import Path

from ..schemas import EvidenceBundle
from ..evidence.quality import check_data_quality


def review_sheet(output):
    """Export a human review worklist without changing the locked conversations."""
    output = Path(output)
    bundles = {b.data_version: b for line in (output / "provenance.jsonl").read_text(encoding="utf-8").splitlines()
               if (b := EvidenceBundle.model_validate_json(line))}
    records = []
    for split in ("train", "validation", "test"):
        for line in (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            bundle = bundles[row["evidence_bundle_id"]]
            messages = row["messages"]
            gate = check_data_quality(bundle)
            records.append(dict(sample_id=row["sample_id"], split=split, as_of=row["as_of"],
                                question=messages[1]["content"], answer=messages[-1]["content"],
                                sources=" ".join(row["source_ids"]), gate=gate.status,
                                reviewer="", decision="", note=""))
    path = output / "review.csv"
    if not path.exists():
        with path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter=";")
            writer.writeheader()
            writer.writerows(records)
    return path
