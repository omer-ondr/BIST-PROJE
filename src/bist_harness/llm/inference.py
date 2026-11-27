from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .train import load_base

_RUNTIME_MODEL_CACHE: dict[str, tuple[Any, Any, dict[str, Any]]] = {}


def load_runtime_model(model_config: dict) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    out = Path(model_config["output"]).resolve()
    report = json.loads((out / "training.json").read_text(encoding="utf-8"))
    adapter = out / "adapter"
    if any(report[key] != model_config[key] for key in ("model", "revision")):
        raise ValueError("base model/revision differs from training")
    actual_sha = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    if actual_sha != report["adapter_sha256"]:
        raise ValueError("adapter checksum mismatch")

    device_key = "cuda" if torch.cuda.is_available() else "cpu"
    cache_key = f"{out}::{device_key}::{actual_sha}"
    if cache_key in _RUNTIME_MODEL_CACHE:
        return _RUNTIME_MODEL_CACHE[cache_key]

    tokenizer = AutoTokenizer.from_pretrained(adapter)
    base = load_base(model_config, allow_cpu=True)
    model = PeftModel.from_pretrained(base, adapter).eval()
    meta = {
        "device": str(getattr(model, "device", device_key)),
        "dtype": "nf4-4bit" if device_key == "cuda" else "bfloat16",
        "adapter_sha256": actual_sha,
    }
    _RUNTIME_MODEL_CACHE[cache_key] = (model, tokenizer, meta)
    return model, tokenizer, meta


def generate_response(
    messages: list[dict],
    model_config: dict,
    *,
    temperature: float = 0.0,
    seed: int = 42,
    max_new_tokens: int = 192,
) -> dict:
    try:
        import torch
        from transformers import set_seed
    except ImportError:
        torch = None  # type: ignore[assignment]
        set_seed = None  # type: ignore[assignment]

    if set_seed is not None:
        set_seed(seed)

    model, tokenizer, meta = load_runtime_model(model_config)
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
    )
    raw_ids = encoded["input_ids"] if isinstance(encoded, dict) or hasattr(encoded, "keys") else encoded
    ids = raw_ids.to(model.device)
    budget = min(max_new_tokens, int(model_config.get("max_length", 5120)) - ids.shape[1])
    if budget <= 0:
        raise ValueError("prompt exceeds inference context")

    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    started_iso = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    ctx = torch.inference_mode() if torch is not None else nullcontext()
    attn_mask = torch.ones_like(ids) if torch is not None and isinstance(ids, torch.Tensor) else None
    gen_kwargs: dict[str, Any] = {
        "do_sample": temperature > 0.0,
        "max_new_tokens": budget,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if attn_mask is not None:
        gen_kwargs["attention_mask"] = attn_mask
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
    with ctx:
        generated = model.generate(ids, **gen_kwargs)
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    completed_iso = datetime.now(timezone.utc).isoformat()
    tail = generated[0, ids.shape[1]:].tolist()
    answer = tokenizer.decode(tail, skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("reloaded adapter produced an empty response")
    return {
        "response": answer,
        "input_tokens": int(ids.shape[1]),
        "output_tokens": len(tail),
        "seconds": elapsed,
        "started_at": started_iso,
        "completed_at": completed_iso,
        "temperature": float(temperature),
        "seed": int(seed),
        "device": meta.get("device", "cpu"),
        "dtype": meta.get("dtype", "bfloat16"),
        "model": model_config["model"],
        "revision": model_config["revision"],
        "adapter_sha256": meta.get("adapter_sha256"),
    }
