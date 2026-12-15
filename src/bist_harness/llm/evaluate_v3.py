"""Held-out evaluation: base vs fine-tuned model through the same stateful agent harness.

Each test record carries the question, its as-of date, the reference tool calls and the reference analytical
state (produced by the oracle trajectory). The model under test answers through `run_agent`; we measure

* tool_selection_rate   - the set of tools the model called equals the reference set
* parameter_accuracy    - share of reference calls matched by a model call with the same key parameters
* invented_number_rate  - share of first answer drafts containing an uncited number block or a number not in
                          the cited evidence
* label_accuracy        - final analytical state equals the reference state
* format_compliance     - first draft has a single final `Analitik durum` line, no repetition, no truncation
* final_pass_rate       - answer accepted by the validator (after at most one corrective retry)

Usage (one process per model; on Kaggle run base on GPU 0 and fine-tuned on GPU 1 in parallel):
    python -m bist_harness.llm.evaluate_v3 run --model base --config configs/eval.yaml --out reports/eval_v3
    python -m bist_harness.llm.evaluate_v3 run --model finetuned --config configs/eval.yaml --out reports/eval_v3
    python -m bist_harness.llm.evaluate_v3 summarize --out reports/eval_v3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

KEY_PARAMS = {
    "detect_reversal_events": ("ticker", "event_type", "conditions", "horizons", "periods", "start", "as_of"),
    "rank_sector_relative_strength": ("members", "horizon", "as_of"),
    "compare_stock_returns": ("tickers", "start", "as_of", "frequency"),
    "test_weekday_pattern": ("ticker", "start", "split", "as_of"),
    "analyze_disclosure_reaction": ("ticker", "as_of"),
    "get_fundamental_metrics": ("ticker",),
    "get_macro_context": ("series_ids",),
    "calculate_indicators": ("ticker", "as_of"),
    "run_backtest": ("strategy_spec",),
}


def _norm(v: Any) -> Any:
    from .agent import normalize_arguments  # noqa: F401  (normalisation of tickers/dates happens below)

    if isinstance(v, str):
        s = v.strip().upper().removesuffix(".IS")
        if len(s) == 10 and s[2] == "." and s[5] == ".":
            s = f"{s[6:]}-{s[3:5]}-{s[:2]}"
        return s
    if isinstance(v, list):
        items = [_norm(x) for x in v]
        try:
            return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
        except TypeError:
            return items
    if isinstance(v, dict):
        if "variant" in v:
            return _norm(v["variant"])
        return {k: _norm(x) for k, x in sorted(v.items()) if x is not None}
    return v


def _param_match(ref: dict, got: dict) -> bool:
    for k in KEY_PARAMS.get(ref["name"], ()):
        if k not in ref["arguments"]:
            continue
        if _norm(ref["arguments"][k]) != _norm(got["arguments"].get(k)):
            return False
    return True


def score_record(rec: dict, out: dict, trace: dict) -> dict[str, Any]:
    ref_calls = rec["expected_calls"]
    got_calls = [{"name": t["tool_name"], "arguments": t["arguments_raw"]} for t in trace["tool_calls"]]
    ref_tools = {c["name"] for c in ref_calls}
    got_tools = {c["name"] for c in got_calls}
    matched = 0
    used = set()
    for rc in ref_calls:
        for j, gc in enumerate(got_calls):
            if j not in used and gc["name"] == rc["name"] and _param_match(rc, gc):
                used.add(j)
                matched += 1
                break
    first = (trace.get("answer_attempts") or [{}])[0]
    v = first.get("validation") or {}
    ground = v.get("grounding") or {}
    invented = bool(ground.get("uncited_number_blocks") or ground.get("unverified_numbers") or ground.get("unknown_citations"))
    comp = v.get("completeness") or {}
    rep = v.get("repetition") or {}
    fmt = bool(comp.get("passed", False) and rep.get("passed", False))
    return {
        "sample_id": rec["sample_id"], "family": rec["family"], "question": rec["question"],
        "reference_tools": sorted(ref_tools), "model_tools": sorted(got_tools),
        "tool_selection_correct": ref_tools == got_tools,
        "parameter_matches": matched, "reference_calls": len(ref_calls),
        "invented_number": invented if first else None,
        "format_compliant": fmt if first else None,
        "reference_state": rec["expected_state"], "model_state": out["analytical_state"],
        "label_correct": out["analytical_state"] == rec["expected_state"],
        "final_status": out["status"], "final_passed": out["status"] == "ANSWERED",
        "rejected_tool_calls": len(trace.get("rejected_tool_calls") or []),
        "parse_errors": len(trace.get("parse_errors") or []),
        "trace_path": out.get("trace_path"),
    }


def run_eval(model: str, config_path: str, out_dir: Path, limit: int | None = None, data: str | None = None) -> Path:
    from .agent import model_generate_fn, run_agent

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    test_path = Path(data or Path(cfg["data_dir"]) / "test.jsonl")
    records = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        records = records[:limit]
    gen = model_generate_fn(cfg, temperature=0.0, seed=cfg.get("seed", 42), use_adapter=(model == "finetuned"))
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{model}.jsonl"
    done = set()
    if result_path.exists():
        done = {json.loads(line)["sample_id"] for line in result_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    with result_path.open("a", encoding="utf-8") as fh:
        for i, rec in enumerate(records):
            if rec["sample_id"] in done:
                continue
            t0 = time.monotonic()
            try:
                res = run_agent(rec["question"], gen, as_of=rec["as_of"], db_path=out_dir / f"{model}_memory.sqlite",
                                trace_dir=out_dir / "traces" / model, analysis_id=f"eval-{model}-{rec['sample_id']}")
                row = score_record(rec, res["output"], res["trace"])
            except Exception as exc:  # a crash is a failure of the model run, not of the evaluation
                if "OutOfMemory" in type(exc).__name__:
                    raise  # the GPU, not the model, failed: stop instead of scoring every record as a crash
                row = {"sample_id": rec["sample_id"], "family": rec["family"], "question": rec["question"],
                       "error": f"{type(exc).__name__}: {exc}", "tool_selection_correct": False, "parameter_matches": 0,
                       "reference_calls": len(rec["expected_calls"]), "invented_number": None, "format_compliant": None,
                       "label_correct": False, "final_passed": False}
            row["seconds"] = round(time.monotonic() - t0, 1)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{model}] {i + 1}/{len(records)} {row['family']} tool={row['tool_selection_correct']} "
                  f"label={row['label_correct']} pass={row['final_passed']} {row['seconds']}s", flush=True)
    return result_path


def _rate(rows: list[dict], key: str) -> dict[str, Any]:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return {"rate": round(sum(bool(v) for v in vals) / len(vals), 4) if vals else None, "n": len(vals)}


def summarize(out_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for model in ("base", "finetuned"):
        p = out_dir / f"{model}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        ref_calls = sum(r["reference_calls"] for r in rows)
        s = {
            "questions": len(rows),
            "tool_selection_rate": _rate(rows, "tool_selection_correct"),
            "parameter_accuracy": {"rate": round(sum(r["parameter_matches"] for r in rows) / ref_calls, 4) if ref_calls else None,
                                   "n": ref_calls},
            "invented_number_rate": _rate(rows, "invented_number"),
            "label_accuracy": _rate(rows, "label_correct"),
            "format_compliance": _rate(rows, "format_compliant"),
            "final_pass_rate": _rate(rows, "final_passed"),
            "crashes": sum(1 for r in rows if r.get("error")),
            "by_family": {},
        }
        for fam in sorted({r["family"] for r in rows}):
            fr = [r for r in rows if r["family"] == fam]
            s["by_family"][fam] = {"n": len(fr), "tool": _rate(fr, "tool_selection_correct")["rate"],
                                   "label": _rate(fr, "label_correct")["rate"], "pass": _rate(fr, "final_passed")["rate"]}
        summary[model] = s
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["| Metrik | Base | Fine-tuned |", "|---|---|---|"]
    for key, label in (("tool_selection_rate", "Doğru araç seçimi"), ("parameter_accuracy", "Doğru parametre"),
                       ("invented_number_rate", "Uydurma sayı (düşük iyi)"), ("label_accuracy", "Doğru etiket"),
                       ("format_compliance", "Format uyumu"), ("final_pass_rate", "Doğrulayıcıdan geçen")):
        cells = [f"{summary[m][key]['rate']:.2%} (n={summary[m][key]['n']})" if m in summary and summary[m][key]["rate"] is not None
                 else "-" for m in ("base", "finetuned")]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=["base", "finetuned"], required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--out", default="reports/eval_v3")
    r.add_argument("--limit", type=int)
    r.add_argument("--data")
    s = sub.add_parser("summarize")
    s.add_argument("--out", default="reports/eval_v3")
    a = ap.parse_args()
    if a.cmd == "run":
        print(run_eval(a.model, a.config, Path(a.out), a.limit, a.data))
    else:
        print(json.dumps(summarize(Path(a.out)), ensure_ascii=False, indent=2))
