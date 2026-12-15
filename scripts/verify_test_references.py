"""Re-run the oracle for every held-out test record and compare it with data/sft/bist-v3/test.jsonl.

    python scripts/verify_test_references.py

Reports, per record, whether the tool calls, the final answer text and the analytical state are unchanged.
Used after any data change to show the frozen test set is still reproducible from the shipped data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, "src")
from bist_harness.llm.sft_v3 import make_cases, run_case  # noqa: E402


def main() -> None:
    manifest = json.loads(Path("data/sft/bist-v3/manifest.json").read_text(encoding="utf-8"))
    cases = make_cases(manifest["seed"])
    recs = [json.loads(l) for l in Path("data/sft/bist-v3/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    same = 0
    diffs = []
    for r in recs:
        with TemporaryDirectory() as tmp:
            new = run_case(cases[r["case_index"]], Path(tmp))
        ok_state = new.get("expected_state") == r["expected_state"]
        ok_calls = new.get("expected_calls") == r["expected_calls"]
        ok_answer = (new.get("messages") or [{}])[-1].get("content") == r["messages"][-1]["content"]
        if ok_state and ok_calls and ok_answer:
            same += 1
        else:
            diffs.append({"sample_id": r["sample_id"], "family": r["family"], "state": ok_state, "calls": ok_calls,
                          "answer": ok_answer, "old_state": r["expected_state"], "new_state": new.get("expected_state")})
    print(f"{same}/{len(recs)} unchanged")
    for d in diffs:
        print(json.dumps(d))


if __name__ == "__main__":
    main()
