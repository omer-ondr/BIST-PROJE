from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from pathlib import Path
from typing import Any

from .train import load_base, native_bf16, use_memory_efficient_attention

_RUNTIME_MODEL_CACHE: dict[str, tuple[Any, Any, dict[str, Any]]] = {}
_FALLBACK_PYTHON = Path("data/train-check/Scripts/python.exe")
_PERSISTENT_WORKER: subprocess.Popen[str] | None = None


def _get_fallback_worker() -> subprocess.Popen[str]:
    global _PERSISTENT_WORKER
    if _PERSISTENT_WORKER is not None and _PERSISTENT_WORKER.poll() is None:
        return _PERSISTENT_WORKER
    import atexit
    import os

    worker_code = (
        "import json, sys\n"
        "if hasattr(sys.stdin, 'reconfigure'): sys.stdin.reconfigure(encoding='utf-8')\n"
        "if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')\n"
        "sys.path.insert(0, 'src')\n"
        "from bist_harness.llm.inference import generate_responses_batch\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line: continue\n"
        "    req = json.loads(line)\n"
        "    try:\n"
        "        out = generate_responses_batch("
        "req['batch_messages'], req['model_config'], "
        "temperature=req['temperature'], seed=req['seed'], "
        "max_new_tokens=req['max_new_tokens'], use_adapter=req.get('use_adapter', True), "
        "repetition_penalty=req.get('repetition_penalty', 1.0), tools=req.get('tools'))\n"
        "        sys.stdout.write(json.dumps({'ok': True, 'result': out}, ensure_ascii=True) + '\\n')\n"
        "    except Exception as exc:\n"
        "        sys.stdout.write(json.dumps({'ok': False, 'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=True) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    worker_env = dict(os.environ)
    worker_env["PYTHONUTF8"] = "1"
    worker_env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [str(_FALLBACK_PYTHON), "-u", "-c", worker_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        encoding="utf-8",
        env=worker_env,
    )
    _PERSISTENT_WORKER = proc

    def _cleanup() -> None:
        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    atexit.register(_cleanup)
    return proc


def load_runtime_model(model_config: dict, *, use_adapter: bool = True) -> tuple[Any, Any, dict[str, Any]]:
    import inspect
    import os
    import torch
    from peft import LoraConfig, PeftModel
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        torch.set_num_threads(os.cpu_count() or 8)
    use_memory_efficient_attention()

    out = Path(model_config["output"]).resolve()
    actual_sha = None
    adapter = out / "adapter"
    if use_adapter:
        report = json.loads((out / "training.json").read_text(encoding="utf-8"))
        if any(report[key] != model_config[key] for key in ("model", "revision")):
            raise ValueError("base model/revision differs from training")
        actual_sha = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        if actual_sha != report["adapter_sha256"]:
            raise ValueError("adapter checksum mismatch")

    device_key = "cuda" if torch.cuda.is_available() else "cpu"
    # Default "nf4": run the base exactly as it was quantized during QLoRA training, adapter unmerged. Measured on
    # Kaggle (17 held-out questions, same adapter): NF4 9/17 correct labels, an fp16 base with the adapter merged 0/17.
    # "full" (fp16/bf16 base, merged adapter) is kept only for that comparison.
    nf4 = model_config.get("runtime_quantization", "nf4") == "nf4" and device_key == "cuda"
    cache_key = f"{out}::{device_key}::{use_adapter}::{actual_sha}::{'nf4' if nf4 else 'full'}"
    if cache_key in _RUNTIME_MODEL_CACHE:
        return _RUNTIME_MODEL_CACHE[cache_key]

    try:
        tokenizer = AutoTokenizer.from_pretrained(adapter if use_adapter else model_config.get("model_path", model_config["model"]),
                                                  revision=None if (use_adapter or model_config.get("model_path")) else model_config["revision"])
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_config.get("model_path", model_config["model"]),
                                                  revision=None if model_config.get("model_path") else model_config["revision"])

    if not nf4 and device_key == "cuda" and torch.cuda.get_device_properties(0).total_memory >= 12 * (2**30):
        from transformers import AutoModelForCausalLM
        gpu_dtype = torch.bfloat16 if native_bf16() else torch.float16
        base = AutoModelForCausalLM.from_pretrained(
            model_config.get("model_path", model_config["model"]),
            revision=None if model_config.get("model_path") else model_config["revision"],
            torch_dtype=gpu_dtype,
            device_map={"": 0},
        )
        runtime_dtype = "bfloat16" if gpu_dtype == torch.bfloat16 else "float16"
    else:
        base = load_base(model_config, allow_cpu=True)
        runtime_dtype = "nf4-4bit" if device_key == "cuda" else "bfloat16"
    if use_adapter:
        raw_adapter_cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        valid_lora_keys = set(inspect.signature(LoraConfig.__init__).parameters.keys()) - {"self"}
        filtered_lora_cfg = {k: v for k, v in raw_adapter_cfg.items() if k in valid_lora_keys}
        lora_config = LoraConfig(**filtered_lora_cfg)
        model = PeftModel.from_pretrained(base, adapter, config=lora_config).eval()
        # Merge LoRA weights in-memory when not 4-bit quantized for faster mathematically equivalent inference
        if not getattr(base, "is_loaded_in_4bit", False) and hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload().eval()
    else:
        model = base.eval()
    meta = {
        "device": str(getattr(model, "device", device_key)),
        "dtype": runtime_dtype,
        "adapter_sha256": actual_sha,
        "use_adapter": use_adapter,
    }
    _RUNTIME_MODEL_CACHE[cache_key] = (model, tokenizer, meta)
    return model, tokenizer, meta


def _delegate_batch_to_train_check(
    batch_messages: list[list[dict]],
    model_config: dict,
    *,
    temperature: float,
    seed: int,
    max_new_tokens: int,
    use_adapter: bool = True,
    repetition_penalty: float = 1.0,
    tools: list[dict] | None = None,
) -> list[dict]:
    if not _FALLBACK_PYTHON.is_file():
        raise RuntimeError(
            "PyTorch is not installed in the current environment and data/train-check/Scripts/python.exe was not found."
        )
    proc = _get_fallback_worker()
    assert proc.stdin is not None and proc.stdout is not None
    payload = {
        "batch_messages": batch_messages,
        "model_config": model_config,
        "temperature": temperature,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "use_adapter": use_adapter,
        "repetition_penalty": repetition_penalty,
        "tools": tools,
    }
    proc.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("fallback inference worker exited unexpectedly")
    resp = json.loads(line)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "fallback inference error"))
    return resp["result"]


def generate_responses_batch(
    batch_messages: list[list[dict]],
    model_config: dict,
    *,
    temperature: float = 0.0,
    seed: int = 42,
    max_new_tokens: int = 192,
    use_adapter: bool = True,
    repetition_penalty: float = 1.0,
    tools: list[dict] | None = None,
) -> list[dict]:
    try:
        model, tokenizer, meta = (
            load_runtime_model(model_config)
            if use_adapter
            else load_runtime_model(model_config, use_adapter=False)
        )
    except ModuleNotFoundError as exc:
        if exc.name in {"torch", "transformers", "peft"} and _FALLBACK_PYTHON.is_file():
            return _delegate_batch_to_train_check(
                batch_messages,
                model_config,
                temperature=temperature,
                seed=seed,
                max_new_tokens=max_new_tokens,
                use_adapter=use_adapter,
                repetition_penalty=repetition_penalty,
                tools=tools,
            )
        raise

    try:
        import torch
        from transformers import set_seed
    except ImportError:
        torch = None  # type: ignore[assignment]
        set_seed = None  # type: ignore[assignment]

    results: list[dict] = []
    for messages in batch_messages:
        if set_seed is not None:
            set_seed(seed)
        template_kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": True, "return_tensors": "pt"}
        if tools:
            template_kwargs["tools"] = tools
        encoded = tokenizer.apply_chat_template(messages, **template_kwargs)
        raw_ids = encoded["input_ids"] if isinstance(encoded, dict) or hasattr(encoded, "keys") else encoded
        ids = raw_ids.to(model.device)
        budget = min(max_new_tokens, int(model_config.get("inference_context", 16384)) - ids.shape[1])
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
        if repetition_penalty and repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = float(repetition_penalty)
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
        hit_token_limit = bool(len(tail) >= budget and (not tail or tail[-1] != tokenizer.eos_token_id))
        results.append({
            "response": answer,
            "input_tokens": int(ids.shape[1]),
            "output_tokens": len(tail),
            "max_new_tokens": int(budget),
            "hit_token_limit": hit_token_limit,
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
        })
    return results


def generate_response(
    messages: list[dict],
    model_config: dict,
    *,
    temperature: float = 0.0,
    seed: int = 42,
    max_new_tokens: int = 192,
    use_adapter: bool = True,
    repetition_penalty: float = 1.0,
    tools: list[dict] | None = None,
) -> dict:
    return generate_responses_batch(
        [messages],
        model_config,
        temperature=temperature,
        seed=seed,
        max_new_tokens=max_new_tokens,
        use_adapter=use_adapter,
        repetition_penalty=repetition_penalty,
        tools=tools,
    )[0]
