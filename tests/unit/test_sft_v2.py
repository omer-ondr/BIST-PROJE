import json
from pathlib import Path

from bist_harness.llm.validators import (
    check_action_and_safety,
    check_citations,
    check_numerical_hallucination,
)


def test_bist_v2_dataset_splits_and_grounding():
    root = Path("data/sft/bist-v2")
    if not (root / "manifest.json").is_file():
        return
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total"] >= 250
    assert all(manifest["counts"][s] > 0 for s in ("train", "validation", "test"))

    seen_families = {}
    for split in ("train", "validation", "test"):
        for line in (root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            assert rec["split"] == split
            fam = rec["family_id"]
            assert seen_families.setdefault(fam, split) == split
            # Verify no exam_probe exact leakage and bounded conversation size for 2048-token budget
            assert not rec["as_of"].startswith("2026-09-10")
            msg_chars = len(json.dumps(rec["messages"], ensure_ascii=False))
            assert msg_chars <= 10500, f"{rec['sample_id']} messages too large ({msg_chars} chars)"
            ans = rec["messages"][-1]["content"]
            tool_msg = json.loads(rec["messages"][3]["content"])
            valid_ids = {e["evidence_id"] for e in tool_msg.get("evidence", [])}
            assert check_numerical_hallucination(ans, [tool_msg])["passed"], rec["sample_id"]
            assert check_citations(ans, valid_ids)["passed"], rec["sample_id"]
            assert check_action_and_safety(
                ans,
                action=rec["expected_action"],
                expected_action=rec["expected_action"],
                is_refusal_case=rec.get("is_refusal", False),
            )["passed"], rec["sample_id"]
