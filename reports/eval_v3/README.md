# Evaluation runs (held-out test set, data/sft/bist-v3/test.jsonl)

* `run1_fp16_merged/` — first Kaggle run (bundle c977598…). The fine-tuned adapter was merged into an fp16 base.
  `base_oom_invalid.jsonl` is not a result: every base-model record failed with CUDA out-of-memory because the live
  model still occupied GPU 0. Kept only as a record of the failed run.
* `nf4_vs_fp16/` — same adapter (qwen-bist-v3, sha256 e4c95320…), same 17 questions (pair, weekday, safety, ind),
  run in parallel on two T4s: NF4 base with the adapter unmerged (as in QLoRA training) vs fp16 base with the
  adapter merged. Correct labels 9/17 vs 0/17, parameter matches 17/17 vs 14/17, invented-number drafts 1 vs 3.
  Since then the runtime default is NF4 (`runtime_quantization`, src/bist_harness/llm/inference.py).
