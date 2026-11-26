import json

from bist_harness.harness.experiments import run_experiment_suite


def test_model_hash_constant_and_cost_rules_matched(tmp_path):
    import yaml
    from pathlib import Path

    cfg = yaml.safe_load(Path("configs/experiments.yaml").read_text(encoding="utf-8"))
    cfg["output_dir"] = str(tmp_path)
    cfg_path = tmp_path / "experiments.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    manifest_path = run_experiment_suite(cfg_path)
    data = json.loads(open(manifest_path, encoding="utf-8").read())

    # 1. Model hash constant across all H-A..H-E variants
    hashes = {row["model"]["config_sha256"] for row in data["harness_experiments"]}
    assert len(hashes) == 1
    cases_counts = {row["cases"] for row in data["harness_experiments"]}
    assert cases_counts == {len(cfg["cases"])}

    # 2. Cost rules & universe constant across all S-A..S-E strategies
    for variant, info in data["strategy_experiments"].items():
        assert info["cost_bps"] == cfg["cost_bps"]
        assert info["universe"] == cfg["strategy_universe"]

    # 3. Progressive safety improvement from H-A to H-E
    by_var = {row["variant"]: row for row in data["harness_experiments"]}
    assert by_var["H-A"]["numerical_error_rate"] > by_var["H-E"]["numerical_error_rate"]
    assert by_var["H-D"]["evidence_completeness_rate"] == 1.0
    assert by_var["H-E"]["replay_accuracy_rate"] == 1.0
