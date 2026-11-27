import json
import os
from pathlib import Path

import pytest


pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not os.getenv("BIST_PILOT_OUTPUT"),
             reason="requires a completed pilot; set BIST_PILOT_OUTPUT")]


def test_adapter_weights_change():
    from safetensors.torch import load_file

    out = Path(os.environ["BIST_PILOT_OUTPUT"])
    run = json.loads((out / "training.json").read_text())
    config = json.loads((out / "run_config.json").read_text())
    weights = load_file(out / "adapter" / "adapter_model.safetensors")
    # LoRA B starts at zero (or >= max_abs_change when resumed from an intermediate checkpoint).
    key = run["adapter_parameter"].replace(".default.", ".")
    tensor_max = weights[key].abs().max().item()
    assert tensor_max >= run["max_abs_change"] - 1e-6 and tensor_max > 0
    assert run["steps"] == config["steps"] and run["max_abs_change"] > 0


def test_saved_adapter_loads_cleanly():
    from bist_harness.llm.inference import generate_response
    from bist_harness.llm.train import slim_messages

    out = Path(os.environ["BIST_PILOT_OUTPUT"])
    config = json.loads((out / "run_config.json").read_text())
    with (Path(config["data_dir"]) / "validation.jsonl").open(encoding="utf-8") as stream:
        example = json.loads(next(stream))
    reply = generate_response(slim_messages(example["messages"])[:-1], config)
    assert reply["response"].strip() and reply["output_tokens"] > 0
    reply.update(sample_id=example["sample_id"], reference=example["messages"][-1]["content"])
    (out / "reload.json").write_text(json.dumps(reply, ensure_ascii=False, indent=2), encoding="utf-8")
