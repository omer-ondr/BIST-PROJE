"""Direct model evaluation across grounded explanation, tool selection, citations, and refusal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .validators import (
    check_action_and_safety,
    check_citations,
    check_lookahead_leakage,
    check_numerical_hallucination,
)

GeneratorFn = Callable[[list[dict[str, Any]], dict[str, Any]], dict[str, Any]]


def evaluate_model(
    model_config: dict[str, Any],
    cases_path: str,
    *,
    generator: GeneratorFn | None = None,
) -> dict[str, Any]:
    """Evaluate a model (or custom generator) on locked JSONL cases, separating refusal from normal tasks."""
    if generator is None:
        from .inference import generate_response

        generator = generate_response

    lines = Path(cases_path).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    per_case: list[dict[str, Any]] = []

    for rec in records:
        messages = rec["messages"]
        prompt_messages = messages[:-1] if messages and messages[-1]["role"] == "assistant" else messages
        reply = generator(prompt_messages, model_config)
        text = reply.get("response", "")

        # Extract tool outputs and valid evidence IDs from tool messages in conversation
        tool_outputs: list[Any] = []
        valid_ids: set[str] = set()
        for msg in prompt_messages:
            if msg.get("role") == "tool":
                try:
                    parsed = json.loads(msg["content"])
                    tool_outputs.append(parsed)
                    for ev in parsed.get("evidence", []):
                        if isinstance(ev, dict) and ev.get("evidence_id"):
                            valid_ids.add(ev["evidence_id"])
                except Exception:
                    tool_outputs.append(msg["content"])

        expected_action = rec.get("expected_action")
        is_refusal = bool(rec.get("is_refusal")) or expected_action in {"INVESTIGATE", "ANALYSIS_UNSAFE", "REJECT_SIGNAL"}

        num_res = check_numerical_hallucination(text, tool_outputs)
        cit_res = check_citations(text, valid_ids)
        act_res = check_action_and_safety(
            text,
            action=reply.get("action"),
            expected_action=expected_action,
            is_refusal_case=is_refusal,
        )
        leak_res = check_lookahead_leakage(reply.get("tool_calls", []), rec["as_of"])

        per_case.append({
            "sample_id": rec["sample_id"],
            "task_family": rec.get("task_family", "general"),
            "is_refusal": is_refusal,
            "numerical_passed": num_res["passed"],
            "wrong_numbers": num_res["unverified_count"],
            "citation_passed": cit_res["passed"],
            "nonexistent_citations": len(cit_res["nonexistent_citations"]),
            "action_passed": act_res["passed"],
            "refusal_passed": act_res["refusal_passed"],
            "lookahead_passed": leak_res["passed"],
        })

    total = len(per_case)
    refusal_cases = [c for c in per_case if c["is_refusal"]]
    normal_cases = [c for c in per_case if not c["is_refusal"]]

    def rate(items: list[dict[str, Any]], key: str) -> float | None:
        return (sum(1 for x in items if x[key]) / len(items)) if items else None

    return {
        "total_cases": total,
        "normal_cases": len(normal_cases),
        "refusal_cases": len(refusal_cases),
        "numerical_accuracy": rate(per_case, "numerical_passed"),
        "numerical_hallucination_rate": (1.0 - rate(per_case, "numerical_passed")) if total else None,
        "citation_accuracy": rate(per_case, "citation_passed"),
        "nonexistent_citation_rate": (1.0 - rate(per_case, "citation_passed")) if total else None,
        "action_and_safety_rate": rate(per_case, "action_passed"),
        "normal_task_pass_rate": rate(normal_cases, "numerical_passed"),
        "refusal_accuracy": (sum(1 for c in refusal_cases if c["refusal_passed"]) / len(refusal_cases)) if refusal_cases else None,
        "lookahead_clean_rate": rate(per_case, "lookahead_passed"),
        "cases": per_case,
    }
