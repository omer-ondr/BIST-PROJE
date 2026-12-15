import hashlib
import json

from bist_harness.submission import build_rag_file, build_submission_manifest


def test_build_rag_file_contains_documents_and_source_metadata(tmp_path):
    out = tmp_path / "rag_knowledge_base.json"
    rag = build_rag_file(out)
    assert out.is_file()
    assert len(rag["publications"]) >= 700
    assert len(rag["approved_sources"]) >= 40
    assert len(rag["context_documents"]) >= 1
    assert "sha256" in rag["metadata"]


def test_build_submission_manifest_verifies_all_five_deliverable_sections(tmp_path):
    rag_path = tmp_path / "rag_knowledge_base.json"
    build_rag_file(rag_path)

    traces_path = tmp_path / "scenario_traces.json"
    traces_path.write_text(
        json.dumps(
            {
                "scenario_count": 5,
                "scenarios": [{"question_id": f"Q{i}"} for i in range(1, 6)],
            }
        ),
        encoding="utf-8",
    )

    manifest_path = tmp_path / "submission.json"
    manifest = build_submission_manifest(
        output_path=manifest_path,
        traces_path=traces_path,
        rag_path=rag_path,
    )
    assert manifest_path.is_file()
    for section in (
        "python_source_codes",
        "fine_tuning",
        "model_weights",
        "rag_file",
        "trace_records",
    ):
        assert section in manifest

    weights = manifest["model_weights"]
    assert weights["base_model_name"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert weights["base_model_revision"] == "cdbee75f17c01a7cc42f958dc650907174af0554"
    assert "huggingface.co/Qwen/Qwen3-4B-Instruct-2507" in weights["download_source"]
    assert weights["adapter_sha256"] == "93b155d1d0e4f5dda8d4c521de9507343aea8a27c7ff5ce278fd90082341c847"
    assert hashlib.sha256(rag_path.read_bytes()).hexdigest() == manifest["rag_file"]["sha256"]
    assert hashlib.sha256(traces_path.read_bytes()).hexdigest() == manifest["trace_records"]["sha256"]


def test_submission_manifest_takes_hyperparameters_and_dataset_from_the_adapter_run(tmp_path):
    rag_path = tmp_path / "rag_knowledge_base.json"
    build_rag_file(rag_path)
    traces_path = tmp_path / "scenario_traces.json"
    traces_path.write_text(json.dumps({"scenario_count": 0, "scenarios": []}), encoding="utf-8")

    v2 = build_submission_manifest(
        output_path=tmp_path / "v2.json", traces_path=traces_path, rag_path=rag_path,
    )["fine_tuning"]
    assert v2["dataset_directory"] == "data/sft/bist-v2"
    assert v2["hyperparameters"]["max_steps"] == 20
    assert v2["hyperparameters"]["learning_rate"] == 0.0001

    from pathlib import Path

    v4 = build_submission_manifest(
        output_path=tmp_path / "v4.json", traces_path=traces_path, rag_path=rag_path,
        adapter_dir=Path("artifacts/qwen-bist-v4"),
    )["fine_tuning"]
    assert v4["config_file"] == "artifacts/qwen-bist-v4/run_config.json"
    assert v4["dataset_directory"] == "data/sft/bist-v3"
    assert v4["dataset_files"]["train"]["path"] == "data/sft/bist-v3/train.jsonl"
    assert "provenance" not in v4["dataset_files"]
    assert v4["hyperparameters"]["epochs"] == 3
    assert v4["hyperparameters"]["max_steps"] == 123
    assert v4["hyperparameters"]["learning_rate"] == 0.0002
