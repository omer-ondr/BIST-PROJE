"""Bounded Colab QLoRA pilot. Run with python -m bist_harness.llm.train."""
import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import yaml

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def slim_messages(messages):
    """Trim redundant tool-payload arrays in memory after SHA-256 file verification to fit T4 VRAM."""
    ans = messages[-1].get("content", "") if messages else ""
    cited = set(re.findall(r"\[([0-9a-f]{12,64})\]", ans))
    out = []
    for m in messages:
        if m.get("role") == "tool":
            try:
                data = json.loads(m["content"])
                evs = data.get("evidence", [])
                kept = [e for e in evs if any(str(e.get("evidence_id", "")).startswith(c) for c in cited)] or evs[:1]
                slim_evs = []
                for e in kept[:2]:
                    v = e.get("value")
                    if isinstance(v, dict):
                        v = {k: val for k, val in v.items() if k not in ("comparison", "failure_examples")}
                        if isinstance(v.get("events"), list):
                            v["events"] = v["events"][-1:]
                        if isinstance(v.get("observations"), list):
                            v["observations"] = v["observations"][-1:]
                        if isinstance(v.get("history"), dict):
                            v["history"] = {
                                hk: {kk: vv for kk, vv in hv.items() if kk != "failure_examples"}
                                for hk, hv in v["history"].items() if isinstance(hv, dict)
                            }
                    slim_evs.append({"evidence_id": e.get("evidence_id"), "kind": e.get("kind"), "value": v})
                m = dict(m, content=json.dumps({"evidence": slim_evs, "gate": data.get("gate", {}).get("status")}, ensure_ascii=False))
            except Exception:
                pass
        out.append(m)
    return out


def encode_chat(messages, tokenizer, limit):
    """Use the pinned template for both tool calls and answers; mask all prompt tokens."""
    def render(history, prompt=False):
        return tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=prompt)

    text = render(messages)
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = tokens["input_ids"]
    if len(ids) > limit:
        raise ValueError(f"chat requires {len(ids)} tokens, limit is {limit}")
    labels = [-100] * len(ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = render(messages[:i], True)
        through = render(messages[:i+1]).rstrip("\n")
        if not text.startswith(through) or not through.startswith(prefix) or not through.endswith(tokenizer.eos_token):
            raise ValueError("unexpected assistant template boundaries")
        selected = [j for j, (a,b) in enumerate(tokens["offset_mapping"])
                    if len(prefix) <= a < b <= len(through)]
        target = tokenizer.decode([ids[j] for j in selected], clean_up_tokenization_spaces=False)
        if target != through[len(prefix):]:
            raise ValueError("assistant label boundary lost content")
        for j in selected:
            labels[j] = ids[j]
    if all(label == -100 for label in labels):
        raise ValueError("missing assistant target")
    return dict(input_ids=ids, attention_mask=[1]*len(ids), labels=labels)


def prepare(config, tokenizer):
    splits, families, samples = {}, {}, set()
    for split in ("train", "validation"):
        raw = (Path(config["data_dir"]) / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != config["hashes"][split]:
            raise ValueError(f"{split} data fingerprint differs from the reviewed pilot")
        rows = []
        for line in raw.splitlines():
            record = json.loads(line)
            if record["split"] != split or record["sample_id"] in samples:
                raise ValueError("invalid split or duplicate sample")
            samples.add(record["sample_id"])
            if families.setdefault(record["family_id"], split) != split:
                raise ValueError("case family overlaps splits")
            rows.append(encode_chat(slim_messages(record["messages"]), tokenizer, config["max_length"]))
        splits[split] = rows
    return splits


def load_base(config, *, allow_cpu: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        if not allow_cpu and not config.get("allow_cpu", False):
            raise RuntimeError("Select a Colab GPU runtime")
        return AutoModelForCausalLM.from_pretrained(
            config["model"],
            revision=config["revision"],
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"],
                torch_dtype=dtype, device_map={"": 0}, quantization_config=quant)


def latest_checkpoint(directory):
    required = ("trainer_state.json", "adapter_model.safetensors", "adapter_config.json",
                "optimizer.pt", "scheduler.pt", "rng_state.pth")
    candidates = [p for p in directory.glob("checkpoint-*") if p.name[11:].isdigit()
                  and all((p / name).is_file() and (p / name).stat().st_size for name in required)]
    return str(max(candidates, key=lambda p: int(p.name[11:]))) if candidates else None


def train_adapter(config_path: str) -> str:
    import torch
    from importlib.metadata import version
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    rows = prepare(cfg, tokenizer)
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    config_copy = out / "run_config.json"
    if config_copy.exists() and json.loads(config_copy.read_text()) != cfg:
        raise ValueError("output contains a different training configuration")
    config_copy.write_text(json.dumps(cfg, indent=2))
    checkpoints = out / "checkpoints"
    last = latest_checkpoint(checkpoints)
    base = prepare_model_for_kbit_training(load_base(cfg))
    base.config.use_cache = False
    adapter = LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear",
                         r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"])
    model = get_peft_model(base, adapter)
    name, weight = next((n,p) for n,p in model.named_parameters() if ".lora_B." in n)
    initial = weight.detach().cpu().clone()
    bf16 = torch.cuda.is_bf16_supported()
    args = TrainingArguments(output_dir=str(checkpoints), max_steps=cfg["steps"],
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=cfg["accumulation"], learning_rate=cfg["learning_rate"],
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bf16, fp16=not bf16, seed=cfg["seed"], logging_steps=1, report_to="none",
            eval_strategy="steps", eval_steps=10, save_strategy="steps", save_steps=10,
            save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
            greater_is_better=False, prediction_loss_only=True, torch_empty_cache_steps=1,
            label_names=["labels"])
    trainer = Trainer(model=model, args=args, train_dataset=rows["train"], eval_dataset=rows["validation"][:24])
    start = time.monotonic()
    trainer.train(resume_from_checkpoint=last)
    delta = (weight.detach().cpu()-initial).abs().max().item()
    if not math.isfinite(delta) or delta <= 0 or not math.isfinite(trainer.state.best_metric):
        raise RuntimeError("adapter update or validation loss is invalid")
    dest = out / "adapter"
    model.save_pretrained(dest)
    tokenizer.save_pretrained(dest)
    summary = dict(model=cfg["model"], revision=cfg["revision"], hashes=cfg["hashes"],
                   steps=trainer.state.global_step, best_validation_loss=trainer.state.best_metric,
                   best_checkpoint=trainer.state.best_model_checkpoint, history=trainer.state.log_history,
                   adapter_parameter=name, max_abs_change=delta, gpu=torch.cuda.get_device_name(),
                   peak_vram_gib=torch.cuda.max_memory_allocated()/2**30, seconds=time.monotonic()-start,
                   versions={p:version(p) for p in ("torch","transformers","peft","bitsandbytes","accelerate")},
                   adapter_sha256=hashlib.sha256((dest/"adapter_model.safetensors").read_bytes()).hexdigest())
    summary["token_counts"] = {
        split: dict(examples=len(records), max_length=max(len(r["labels"]) for r in records),
                    assistant_tokens=sum(sum(v != -100 for v in r["labels"]) for r in records))
        for split, records in rows.items()
    }
    temporary = out / "training.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False))
    temporary.replace(out / "training.json")
    return str(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    print(train_adapter(parser.parse_args().config))
