import json
from pathlib import Path

import yaml

from bist_harness.llm.train import latest_checkpoint


def test_notebook_contains_project_training_sources():
    root = Path(__file__).resolve().parents[2]
    nb = json.loads((root / "notebooks/02_colab_train.ipynb").read_text(encoding="utf-8"))
    files = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        if code.startswith("%%writefile "):
            header, contents = code.split("\n", 1)
            files[header.split()[1]] = contents
        else:
            compile(code, "<notebook>", "exec")
    for name in ("bist_harness/llm/train.py", "bist_harness/llm/inference.py",
                 "tests/integration/test_model_reload.py"):
        path = root / "src" / name if name.startswith("bist_harness/") else root / name
        assert files[name].rstrip() == path.read_text(encoding="utf-8").rstrip()
    cfg = yaml.safe_load(files["configs/train.yaml"])
    assert cfg.pop("output").startswith("/content/drive/")
    local = yaml.safe_load((root / "configs/train.yaml").read_text(encoding="utf-8"))
    local.pop("output")
    assert cfg == local


def test_partial_checkpoint_not_resumed(tmp_path):
    for step in (10, 20):
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        for name in ("trainer_state.json", "adapter_model.safetensors", "adapter_config.json",
                     "optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (checkpoint / name).write_bytes(b"saved")
    (checkpoint / "optimizer.pt").write_bytes(b"")
    assert Path(latest_checkpoint(tmp_path)).name == "checkpoint-10"
