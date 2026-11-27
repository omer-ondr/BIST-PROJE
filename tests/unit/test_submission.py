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
