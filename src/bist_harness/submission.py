"""Unified RAG knowledge base and submission.json manifest builder for sunum.txt Section 4."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from .data.alignment import catalog


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_rag_file(output_path: Path = Path("artifacts/rag_knowledge_base.json")) -> dict[str, Any]:
    """Assemble all point-in-time KAP/macro publications, KAP disclosure documents, and source metadata into a single RAG JSON file."""
    approved_cfg = yaml.safe_load(Path("configs/approved_sources.yaml").read_text(encoding="utf-8"))
    kap_urls: list[str] = approved_cfg.get("kap_disclosures", [])
    speech_sources: list[dict[str, Any]] = approved_cfg.get("approved_speech", [])

    approved_sources = [
        {
            "source_id": f"kap_disclosure_{idx + 1:03d}",
            "url": url,
            "publisher": "Kamuyu Aydınlatma Platformu (KAP)",
            "source_type": "official_financial_disclosure",
            "license_note": "Public statutory corporate disclosure (KAP) — educational research use",
        }
        for idx, url in enumerate(kap_urls)
    ]
    approved_sources.extend([
        {
            "source_id": "tcmb_today_xml",
            "url": "https://www.tcmb.gov.tr/kurlar/today.xml",
            "publisher": "Türkiye Cumhuriyet Merkez Bankası (TCMB)",
            "source_type": "official_fx_bulletin",
            "license_note": "Official TCMB indicative exchange rate bulletin (15:30 TRT)",
        },
        {
            "source_id": "tcmb_ppk_policy_rate",
            "url": "https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB+TR/Main+Menu/Temel+Faaliyetler/Para+Politikasi/Merkez+Bankasi+Faiz+Oranlari/1+Hafta+Repo",
            "publisher": "Türkiye Cumhuriyet Merkez Bankası (TCMB)",
            "source_type": "official_monetary_policy",
            "license_note": "Official CBRT Monetary Policy Committee (PPK) 1-week repo rate decisions",
        },
        {
            "source_id": "tuik_cpi_releases",
            "url": "https://data.tuik.gov.tr/Bulten/Index?p=Tuketici-Fiyat-Endeksi",
            "publisher": "Türkiye İstatistik Kurumu (TÜİK)",
            "source_type": "official_inflation_release",
            "license_note": "Official TÜİK monthly Consumer Price Index (CPI YoY) release bulletins (10:00 TRT)",
        },
        {
            "source_id": "fed_fomc_decisions",
            "url": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
            "publisher": "Board of Governors of the Federal Reserve System",
            "source_type": "official_monetary_policy",
            "license_note": "Public FOMC federal funds target rate upper bound releases",
        },
    ])

    publications = list(catalog())

    doc_groups: dict[str, dict[str, Any]] = {}
    for row in publications:
        url = row["source_url"]
        if url not in doc_groups:
            doc_groups[url] = {
                "document_id": hashlib.sha256(url.encode("utf-8")).hexdigest()[:16],
                "entity": row["entity"],
                "period": row["period"],
                "published_at": row["published_at"],
                "available_at": row["available_at"],
                "source_url": url,
                "metrics": {},
            }
        doc_groups[url]["metrics"][f"{row['metric']}:{row['period']}"] = {
            "metric": row["metric"],
            "period": row["period"],
            "value": row.get("value", row.get("value_reported")),
            "unit": row["unit"],
        }

    universe_rows: list[dict[str, str]] = []
    universe_path = Path("configs/universe.csv")
    if universe_path.is_file():
        with universe_path.open(encoding="utf-8") as handle:
            universe_rows = list(csv.DictReader(handle))

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "description": "BIST 100 Point-in-Time Financial Disclosures, Macro Bulletins, Universe Metadata, and Approved Sources Knowledge Base",
        "universe": universe_rows,
        "approved_sources": approved_sources,
        "approved_speech": speech_sources,
        "context_documents": list(doc_groups.values()),
        "publications": publications,
        "metadata": {
            "universe_count": len(universe_rows),
            "approved_source_count": len(approved_sources),
            "context_document_count": len(doc_groups),
            "publication_record_count": len(publications),
        },
    }
    raw_without_hash = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    payload["metadata"]["sha256"] = hashlib.sha256(raw_without_hash).hexdigest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def build_submission_manifest(
    output_path: Path = Path("submission.json"),
    traces_path: Path = Path("reports/scenario_traces.json"),
    rag_path: Path = Path("artifacts/rag_knowledge_base.json"),
    adapter_dir: Path = Path("artifacts/qwen-bist-v2"),
) -> dict[str, Any]:
    """Build the root submission.json manifest required by sunum.txt Section 4."""
    if not rag_path.is_file():
        build_rag_file(rag_path)

    tool_files = [
        "src/bist_harness/mcp/server.py",
        "src/bist_harness/mcp/client.py",
        "src/bist_harness/analytics/technical.py",
        "src/bist_harness/analytics/reversal.py",
        "src/bist_harness/analytics/research.py",
        "src/bist_harness/analytics/fundamental_reaction.py",
        "src/bist_harness/data/market.py",
        "src/bist_harness/data/fundamentals.py",
        "src/bist_harness/data/macro.py",
        "src/bist_harness/context/news.py",
        "src/bist_harness/context/speech.py",
        "src/bist_harness/backtest/engine.py",
        "src/bist_harness/evidence/builder.py",
        "src/bist_harness/evidence/quality.py",
    ]
    harness_files = [
        "src/bist_harness/harness/states.py",
        "src/bist_harness/harness/permissions.py",
        "src/bist_harness/harness/agents.py",
        "src/bist_harness/harness/orchestrator.py",
        "src/bist_harness/harness/memory.py",
        "src/bist_harness/harness/review.py",
        "src/bist_harness/harness/replay.py",
        "src/bist_harness/harness/experiments.py",
    ]
    runner_files = [
        "src/bist_harness/cli.py",
        "src/bist_harness/llm/train.py",
        "src/bist_harness/llm/inference.py",
        "src/bist_harness/llm/live_runner.py",
        "src/bist_harness/llm/sft_builder.py",
        "src/bist_harness/llm/validators.py",
        "src/bist_harness/submission.py",
    ]

    def _entry_list(rel_paths: list[str]) -> list[dict[str, Any]]:
        out = []
        for rel in rel_paths:
            p = Path(rel)
            if p.is_file():
                out.append({
                    "path": rel,
                    "size_bytes": p.stat().st_size,
                    "sha256": _sha256_file(p),
                })
        return out

    # Describe the adapter with the configuration it was trained with: configs/train.yaml
    # follows the latest run and would mislabel an older adapter.
    run_config_path = adapter_dir / "run_config.json"
    if run_config_path.is_file():
        train_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    else:
        run_config_path = Path("configs/train.yaml")
        train_config = yaml.safe_load(run_config_path.read_text(encoding="utf-8"))
    dataset_dir = Path(train_config["data_dir"])
    training_report_path = adapter_dir / "training.json"
    training_report = (
        json.loads(training_report_path.read_text(encoding="utf-8"))
        if training_report_path.is_file()
        else json.loads(Path("reports/training_summary.json").read_text(encoding="utf-8"))["training"]
    )
    sft_manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    dataset_files: dict[str, Any] = {
        split: {
            "path": (dataset_dir / f"{split}.jsonl").as_posix(),
            "examples": sft_manifest["counts"][split],
            "sha256": sft_manifest["hashes"][split],
        }
        for split in ("train", "validation", "test")
    }
    provenance_path = dataset_dir / "provenance.jsonl"
    if provenance_path.is_file():
        dataset_files["provenance"] = {
            "path": provenance_path.as_posix(),
            "sha256": _sha256_file(provenance_path),
        }

    adapter_file = adapter_dir / "adapter" / "adapter_model.safetensors"
    adapter_sha = _sha256_file(adapter_file) if adapter_file.is_file() else training_report["adapter_sha256"]

    traces_data = json.loads(traces_path.read_text(encoding="utf-8")) if traces_path.is_file() else {"scenario_count": 0, "scenarios": []}

    manifest: dict[str, Any] = {
        "manifest_version": "1.0",
        "course": "CSE-481 Engineering Economics (2026)",
        "project_title": "Integrated BIST 100 Agentic Financial Analytics Harness",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_source_codes": {
            "tool_definitions": _entry_list(tool_files),
            "agent_and_harness": _entry_list(harness_files),
            "execution_scripts": _entry_list(runner_files),
            "cli_commands": {
                "precomputed_5_scenarios": "python -m bist_harness.cli generate-traces --output reports/scenario_traces.json",
                "live_classroom_question": "python -m bist_harness.cli live-question --question \"<SORU>\" --output reports/live_question_trace.json",
                "stateful_17_state_harness": "python -m bist_harness.cli analyze --id demo-01 --tickers BIMAS.IS MGROS.IS MAVI.IS --as-of 2026-09-10 --scenario sector_laggard",
            },
        },
        "fine_tuning": {
            "config_file": run_config_path.as_posix(),
            "run_config_file": str((adapter_dir / "run_config.json").as_posix()),
            "training_log_file": str(training_report_path.as_posix()),
            "dataset_directory": dataset_dir.as_posix(),
            "dataset_files": dataset_files,
            "hyperparameters": {
                "method": "QLoRA (4-bit NF4 double quantization + all-linear LoRA)",
                "lora_rank_r": train_config["rank"],
                "lora_alpha": train_config["alpha"],
                "lora_dropout": train_config["dropout"],
                "target_modules": "all-linear",
                "learning_rate": train_config["learning_rate"],
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": train_config["accumulation"],
                "effective_batch_size": train_config["accumulation"],
                "epochs": train_config.get("epochs"),
                "max_steps": training_report["steps"],
                "warmup_ratio": train_config.get("warmup_ratio"),
                "decision_token_weight": train_config.get("decision_weight"),
                "max_sequence_length": train_config["max_length"],
                "seed": train_config["seed"],
                "best_validation_loss": training_report["best_validation_loss"],
                "best_checkpoint": training_report["best_checkpoint"],
                "gpu": training_report["gpu"],
                "peak_vram_gib": training_report["peak_vram_gib"],
            },
        },
        "model_weights": {
            "base_model_name": training_report["model"],
            "base_model_revision": training_report["revision"],
            "download_source": f"https://huggingface.co/{training_report['model']}/tree/{training_report['revision']}",
            "adapter_safetensors_path": str(adapter_file.as_posix()),
            "adapter_config_path": str((adapter_dir / "adapter" / "adapter_config.json").as_posix()),
            "tokenizer_path": str((adapter_dir / "adapter" / "tokenizer.json").as_posix()),
            "adapter_sha256": adapter_sha,
            "adapter_size_bytes": adapter_file.stat().st_size if adapter_file.is_file() else None,
        },
        "rag_file": {
            "path": str(rag_path.as_posix()),
            "size_bytes": rag_path.stat().st_size,
            "sha256": _sha256_file(rag_path),
            "description": "Point-in-time KAP financial statements, TCMB FX/rate bulletins, TÜİK CPI releases, Fed FOMC decisions, and approved source metadata",
        },
        "trace_records": {
            "path": str(traces_path.as_posix()),
            "markdown_report_path": "reports/scenario_traces.md",
            "scenario_count": traces_data.get("scenario_count", len(traces_data.get("scenarios", []))),
            "scenarios_included": [s.get("question_id") for s in traces_data.get("scenarios", [])],
            "sha256": _sha256_file(traces_path) if traces_path.is_file() else None,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
