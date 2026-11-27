import hashlib
import json

from bist_harness.llm.inference import generate_response


class _DummyTensor:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def to(self, _device):
        return self

    def __getitem__(self, idx):
        r, c = idx
        return _DummySlice(self.rows[r][c])


class _DummySlice:
    def __init__(self, vals):
        self._vals = vals

    def tolist(self):
        return list(self._vals)


class _DummyTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, return_tensors="pt"):
        return {"input_ids": _DummyTensor([[10, 11, 12]])}

    def decode(self, token_ids, skip_special_tokens=True):
        return "TOASO.IS medyanın -1.32 yüzde puan gerisinde. Durum: INVESTIGATE. [a565ebe5fee647ca]"


class _DummyModel:
    device = "cpu"

    def eval(self):
        return self

    def generate(self, ids, attention_mask=None, do_sample=False, max_new_tokens=192, pad_token_id=2, **kwargs):
        return _DummyTensor([[10, 11, 12, 20, 21, 22, 23]])


def test_generate_response_records_trace_metadata_on_cpu(monkeypatch, tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir(parents=True)
    weights = b"fake-lora-safetensors-bytes"
    (adapter_dir / "adapter_model.safetensors").write_bytes(weights)
    sha = hashlib.sha256(weights).hexdigest()
    (tmp_path / "training.json").write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen3-4B-Instruct-2507",
                "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
                "adapter_sha256": sha,
            }
        ),
        encoding="utf-8",
    )

    import bist_harness.llm.inference as inf

    monkeypatch.setattr(
        inf,
        "load_runtime_model",
        lambda cfg: (_DummyModel(), _DummyTokenizer(), {"device": "cpu", "dtype": "bfloat16", "adapter_sha256": sha}),
        raising=False,
    )

    result = generate_response(
        [{"role": "user", "content": "Test sorusu"}],
        {
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
            "output": str(tmp_path),
            "max_length": 512,
        },
        temperature=0.0,
        seed=42,
    )
    assert result["response"].startswith("TOASO.IS")
    assert result["temperature"] == 0.0
    assert result["seed"] == 42
    assert result["adapter_sha256"] == sha
    assert result["device"] == "cpu"
    assert "started_at" in result and "completed_at" in result
