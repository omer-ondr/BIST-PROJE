"""QLoRA fine-tuning on multi-step tool-calling trajectories (SFT v3). Run with python -m bist_harness.llm.train CONFIG.

Records are rendered with the same chat template *and tool schema* used at inference. Loss is computed only on
assistant turns that are marked trainable (tool calls, the evidence-done sentinel and the final answer); system,
user, tool results and rejected drafts (``"train": false``) are context only. Logits are produced only at target
positions, which keeps 8k-token trajectories inside a 16 GB T4.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import yaml

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def use_memory_efficient_attention() -> None:
    """Keep attention memory linear in sequence length on GPUs without FlashAttention (T4, GTX 16xx: sm75).

    With no attention mask transformers asks SDPA for native GQA (``enable_gqa=True``); on sm75 only the math
    backend implements that, and it materialises the full heads x L x L score matrix (10+ GiB at 9k tokens).
    Expanding the key/value heads first lets SDPA pick the memory-efficient kernel instead."""
    import transformers.integrations.sdpa_attention as sdpa

    sdpa.use_gqa_in_sdpa = lambda attention_mask, key: False


def native_bf16() -> bool:
    """bfloat16 only on GPUs that run it natively (Ampere, sm80+). On T4 / GTX 16xx (sm75) torch reports bf16 as
    "supported" through emulation, but the memory-efficient attention kernel rejects it; use float16 there."""
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8


def no_math_attention():
    """Context in which SDPA may not fall back to the quadratic-memory math kernel (fails loudly instead of OOM)."""
    import torch
    from contextlib import nullcontext

    if not torch.cuda.is_available():
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


def _clean(messages):
    return [{k: v for k, v in m.items() if k != "train"} for m in messages]


DONE_SENTINEL = "KANIT_TOPLAMA_TAMAM"
STATE_LINE = "Analitik durum:"


def encode_chat(messages, tokenizer, limit, tools=None, decision_weight=1.0):
    """Render with the pinned template (and tools); label only trainable assistant turns.

    `weights` gives every labelled token a loss weight: `decision_weight` for decision tokens (a whole tool-call
    turn, the evidence-done turn, and the final "Analitik durum" line), 1.0 for the rest of the answer. The answer
    body is long and mostly copied from tool output, so without weights these few decisions barely move the loss.
    """
    clean = _clean(messages)
    kwargs = {"tools": tools} if tools else {}

    def render(history, prompt=False):
        return tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=prompt, **kwargs)

    text = render(clean)
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = tokens["input_ids"]
    if len(ids) > limit:
        raise ValueError(f"chat requires {len(ids)} tokens, limit is {limit}")
    labels = [-100] * len(ids)
    weights = [0.0] * len(ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant" or message.get("train") is False:
            continue
        prefix = render(clean[:i], True)
        through = render(clean[: i + 1]).rstrip("\n")
        if not text.startswith(through) or not through.startswith(prefix) or not through.endswith(tokenizer.eos_token):
            raise ValueError("unexpected assistant template boundaries")
        selected = [j for j, (a, b) in enumerate(tokens["offset_mapping"]) if len(prefix) <= a < b <= len(through)]
        target = tokenizer.decode([ids[j] for j in selected], clean_up_tokenization_spaces=False)
        if target != through[len(prefix):]:
            raise ValueError("assistant label boundary lost content")
        content = message.get("content") or ""
        decision_turn = bool(message.get("tool_calls")) or content.strip() == DONE_SENTINEL
        state_at = through.rfind(STATE_LINE)
        state_from = state_at if state_at >= len(prefix) else len(through)
        for j in selected:
            labels[j] = ids[j]
            start = tokens["offset_mapping"][j][0]
            weights[j] = decision_weight if decision_turn or start >= state_from else 1.0
    if all(label == -100 for label in labels):
        raise ValueError("missing assistant target")
    return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=labels, weights=weights)


def prepare(config, tokenizer, splits=("train", "validation")):
    out, samples, questions = {}, set(), {}
    for split in splits:
        raw = (Path(config["data_dir"]) / f"{split}.jsonl").read_bytes()
        expected = (config.get("hashes") or {}).get(split)
        if expected and hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{split} data fingerprint differs from the reviewed dataset")
        rows = []
        for line in raw.splitlines():
            record = json.loads(line)
            if record["split"] != split or record["sample_id"] in samples:
                raise ValueError("invalid split or duplicate sample")
            samples.add(record["sample_id"])
            if questions.setdefault(record["question"], split) != split:
                raise ValueError("the same question appears in two splits")
            rows.append(encode_chat(record["messages"], tokenizer, config["max_length"], record.get("tools"),
                                    float(config.get("decision_weight", 1.0))))
        out[split] = rows
    return out


def load_base(config, *, allow_cpu: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        if not allow_cpu and not config.get("allow_cpu", False):
            raise RuntimeError("Select a GPU runtime")
        return AutoModelForCausalLM.from_pretrained(config.get("model_path", config["model"]),
                                                    revision=None if config.get("model_path") else config["revision"],
                                                    torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    dtype = torch.bfloat16 if native_bf16() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(config.get("model_path", config["model"]),
                                                revision=None if config.get("model_path") else config["revision"],
                                                torch_dtype=dtype, device_map={"": 0}, quantization_config=quant)


def latest_checkpoint(directory):
    required = ("trainer_state.json", "adapter_model.safetensors", "adapter_config.json",
                "optimizer.pt", "scheduler.pt", "rng_state.pth")
    candidates = [p for p in directory.glob("checkpoint-*") if p.name[11:].isdigit()
                  and all((p / name).is_file() and (p / name).stat().st_size for name in required)]
    return str(max(candidates, key=lambda p: int(p.name[11:]))) if candidates else None


def target_loss(model, inputs):
    """Weighted mean next-token cross-entropy over labelled positions; logits only where a label exists."""
    import torch.nn.functional as F

    labels = inputs["labels"]
    shifted = labels[:, 1:]
    keep = (shifted[0] != -100).nonzero().squeeze(-1)
    with no_math_attention():
        # batch size 1 without padding: no mask, so attention runs as a causal SDPA kernel
        out = model(input_ids=inputs["input_ids"], logits_to_keep=keep)
    logits = out.logits[0].float()
    if "weights" not in inputs:
        return F.cross_entropy(logits, shifted[0, keep])
    weights = inputs["weights"][0, 1:][keep].float()
    per_token = F.cross_entropy(logits, shifted[0, keep], reduction="none")
    return (per_token * weights).sum() / weights.sum()


def train_adapter(config_path: str) -> str:
    import torch
    from importlib.metadata import version
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    class TargetOnlyTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = target_loss(model, inputs)
            return (loss, {"loss": loss}) if return_outputs else loss

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    set_seed(cfg["seed"])
    use_memory_efficient_attention()
    tokenizer = AutoTokenizer.from_pretrained(cfg.get("model_path", cfg["model"]),
                                              revision=None if cfg.get("model_path") else cfg["revision"])
    rows = prepare(cfg, tokenizer)
    eval_rows = rows["validation"][: cfg.get("eval_examples", 40)]
    pilot_tokens = None
    full_train_tokens = sum(len(r["input_ids"]) for r in rows["train"])
    if cfg.get("pilot"):
        # pilot: the longest sequences, so the measured peak memory is the worst case of the full run
        n_train = cfg["max_steps"] * cfg["accumulation"]
        rows["train"] = sorted(rows["train"], key=lambda r: -len(r["input_ids"]))[:n_train]
        eval_rows = sorted(rows["validation"], key=lambda r: -len(r["input_ids"]))[: cfg.get("eval_examples", 2)]
        pilot_tokens = sum(len(r["input_ids"]) for r in rows["train"])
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
    name, weight = next((n, p) for n, p in model.named_parameters() if ".lora_B." in n)
    initial = weight.detach().cpu().clone()
    cuda = torch.cuda.is_available()
    bf16 = cuda and native_bf16()
    steps_per_epoch = math.ceil(len(rows["train"]) / cfg["accumulation"])
    eval_steps = max(1, steps_per_epoch // cfg.get("evals_per_epoch", 2))
    if cfg.get("max_steps", -1) > 0:
        eval_steps = min(eval_steps, cfg["max_steps"])
    args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=cfg["epochs"], max_steps=cfg.get("max_steps", -1),
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["accumulation"], learning_rate=cfg["learning_rate"],
        lr_scheduler_type="cosine", warmup_ratio=cfg.get("warmup_ratio", 0.05), weight_decay=0.0,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=cuda and not bf16, use_cpu=not cuda, seed=cfg["seed"], data_seed=cfg["seed"], logging_steps=1, report_to="none",
        eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, prediction_loss_only=True, label_names=["labels"], remove_unused_columns=False)
    trainer = TargetOnlyTrainer(model=model, args=args, train_dataset=rows["train"], eval_dataset=eval_rows)
    trainer.model_accepts_loss_kwargs = False  # per-sequence mean loss; Trainer averages over accumulation
    start = time.monotonic()
    initial_eval = trainer.evaluate() if last is None else None
    trainer.train(resume_from_checkpoint=last)
    delta = (weight.detach().cpu() - initial).abs().max().item()
    if not math.isfinite(delta) or delta <= 0 or not math.isfinite(trainer.state.best_metric):
        raise RuntimeError("adapter update or validation loss is invalid")
    dest = out / "adapter"
    model.save_pretrained(dest)
    tokenizer.save_pretrained(dest)
    history = trainer.state.log_history
    summary = dict(
        model=cfg["model"], revision=cfg["revision"], data_dir=cfg["data_dir"], hashes=cfg.get("hashes"),
        epochs=cfg["epochs"], steps=trainer.state.global_step, epochs_completed=trainer.state.epoch,
        steps_per_epoch=steps_per_epoch, eval_steps=eval_steps,
        initial_validation_loss=(initial_eval or {}).get("eval_loss"),
        best_validation_loss=trainer.state.best_metric, best_checkpoint=trainer.state.best_model_checkpoint,
        train_loss_curve=[{"step": h["step"], "epoch": h.get("epoch"), "loss": h["loss"]} for h in history if "loss" in h],
        validation_loss_curve=[{"step": h["step"], "epoch": h.get("epoch"), "eval_loss": h["eval_loss"]}
                               for h in history if "eval_loss" in h],
        history=history, adapter_parameter=name, max_abs_change=delta, gpu=torch.cuda.get_device_name() if cuda else "cpu",
        peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30 if cuda else None, seconds=time.monotonic() - start,
        versions={p: version(p) for p in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
        adapter_sha256=hashlib.sha256((dest / "adapter_model.safetensors").read_bytes()).hexdigest(),
        pilot_train_tokens=pilot_tokens, full_train_tokens=full_train_tokens,
        train_runtime_seconds=next((h["train_runtime"] for h in history if "train_runtime" in h), None))
    summary["token_counts"] = {
        split: dict(examples=len(records), max_length=max(len(r["labels"]) for r in records),
                    assistant_tokens=sum(sum(v != -100 for v in r["labels"]) for r in records),
                    decision_tokens=sum(sum(w > 1.0 for w in r["weights"]) for r in records))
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
