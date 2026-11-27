import hashlib
import json
import time
from pathlib import Path

from .train import load_base


def generate_response(messages: list[dict], model_config: dict) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    out = Path(model_config["output"])
    report = json.loads((out/"training.json").read_text())
    adapter = out / "adapter"
    if any(report[key] != model_config[key] for key in ("model", "revision")):
        raise ValueError("base model/revision differs from training")
    if hashlib.sha256((adapter/"adapter_model.safetensors").read_bytes()).hexdigest() != report["adapter_sha256"]:
        raise ValueError("adapter checksum mismatch")
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    model = PeftModel.from_pretrained(load_base(model_config), adapter).eval()
    encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            tokenize=True, return_tensors="pt")
    ids = (encoded["input_ids"] if isinstance(encoded, dict) or hasattr(encoded, "keys") else encoded).to(model.device)
    budget = min(192, model_config["max_length"] - ids.shape[1])
    if budget <= 0:
        raise ValueError("prompt exceeds inference context")
    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode():
        generated = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                   max_new_tokens=budget, pad_token_id=tokenizer.eos_token_id)
    tail = generated[0, ids.shape[1]:].tolist()
    answer = tokenizer.decode(tail, skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("reloaded adapter produced an empty response")
    return dict(response=answer, input_tokens=ids.shape[1], output_tokens=len(tail),
                seconds=time.monotonic()-start)
