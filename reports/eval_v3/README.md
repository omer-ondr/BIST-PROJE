# Evaluation runs (held-out test set, data/sft/bist-v3/test.jsonl)

* `run1_fp16_merged/` — first Kaggle run (bundle c977598…). The fine-tuned adapter was merged into an fp16 base.
  `base_oom_invalid.jsonl` is not a result: every base-model record failed with CUDA out-of-memory because the live
  model still occupied GPU 0. Kept only as a record of the failed run.
* `nf4_vs_fp16/` — same adapter (qwen-bist-v3, sha256 e4c95320…), same 17 questions (pair, weekday, safety, ind),
  run in parallel on two T4s: NF4 base with the adapter unmerged (as in QLoRA training) vs fp16 base with the
  adapter merged. Correct labels 9/17 vs 0/17, parameter matches 17/17 vs 14/17, invented-number drafts 1 vs 3.
  Since then the runtime default is NF4 (`runtime_quantization`, src/bist_harness/llm/inference.py).

## v3 vs v4 adapters (both NF4, 29 held-out questions, Kaggle 2×T4)

`v3_vs_v4_nf4/` — families pair, weekday, safety, ind (labels) and sector, disc, compare (multi-tool sequences).
v4 = same SFT data, 3 epochs, lr 2e-4, decision tokens weighted ×5 in the loss.

| | v3 | v4 |
|---|---|---|
| Correct label | 10/29 | 18/29 |
| Full tool sequence | 17/29 | 26/29 |
| Passed validation | 19/29 | 20/29 |
| Rejected for uncited/unsupported numbers | 9 | 9 |
| Total time | 3682 s | 5106 s |

v3 reproduced its earlier NF4 labels exactly (17/17), so the runs are deterministic. All 9 v4 failures are
validator rejections the harness turned into ANALYSIS_UNSAFE: a duplicated table without a citation, a
model-computed comparison table, and numbers absent from the cited evidence (e.g. a difference the model
computed itself). The validator was not relaxed. v4 is the adapter used for the final run.
