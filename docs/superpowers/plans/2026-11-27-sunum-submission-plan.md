# Sunum ve Teslim Paketi (`sunum.txt`) Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `sunum.txt` ve `questions.txt` şartlarına tam uyumlu olarak yerel CPU/GPU üzerinde çalışan gerçek LoRA model çıkarımı (`Qwen3-4B + qwen-bist-v2`), sabitlenmemiş dinamik canlı soru çalıştırıcısı (`live-question`), 5 senaryonun gerçek model iz kayıtları (`reports/scenario_traces.json`), birleştirilmiş RAG bilgi tabanı (`artifacts/rag_knowledge_base.json`) ve ana teslim manifestosu (`submission.json`) üretmek.

**Architecture:** Mevcut `bist_harness.llm.train` ve `bist_harness.llm.inference` modülleri hem CUDA (4-bit NF4) hem yerel CPU (`bfloat16`) üzerinde aynı `artifacts/qwen-bist-v2/adapter` ağırlıklarını yükleyecek şekilde genişletilir ve model bellekte önbelleğe (singleton cache) alınır. Yeni `bist_harness.llm.live_runner` modülü, doğal dildeki herhangi bir sorudan hisse, sektör, tarih aralığı ve senaryo araçlarını dinamik olarak çıkarıp gerçek MCP araçlarını çağırır, araç çıktılarını eğitilmiş LoRA adaptörüne besler ve `sunum.txt` Madde 1–4 formatında tam iz kaydı (trace) ile `submission.json` paketini oluşturur.

**Tech Stack:** Python 3.11 / 3.14, PyTorch, Hugging Face `transformers`, `peft`, `safetensors`, Pydantic v2, `pytest`.

**Spec:** `sunum.txt` ve `questions.txt`

## Global Constraints

- Temel model: `Qwen/Qwen3-4B-Instruct-2507`, sürüm (revision): `cdbee75f17c01a7cc42f958dc650907174af0554`, kaynak: `https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507`.
- Teslim edilen LoRA adaptörü: `artifacts/qwen-bist-v2/adapter/adapter_model.safetensors` (`sha256: 93b155d1d0e4f5dda8d4c521de9507343aea8a27c7ff5ce278fd90082341c847`).
- Akademik dürüstlük (`sunum.txt` Madde 3): Belirli bir soruya karşılık önceden sabitlenmiş metin döndüren (`if question == ...`) veya teslim edilen LoRA modeli dışında üretilmiş yanıtı model çıktısı gibi sunan hiçbir kod kullanılamaz. Tüm `final_response` alanları doğrudan `PeftModel.generate()` çıktısı olmalıdır.
- Tekrarlanabilirlik (`sunum.txt` Madde 1 & `questions.txt` Kriter 6): `temperature: 0.0` (`do_sample=False`) ve `seed: 42` sabitlenerek aynı soru sorulduğunda aynı araç çağrıları ve aynı model yanıtı üretilmelidir.
- Orijinal şartname dosyaları (`Engineering Economics Project_2026_CSE-481.pdf`, `important.txt`, `questions.txt`, `sunum.txt`, `AGENTS.md`) değiştirilemez.

## Review Focus

1. **CUDA olmayan yerel bilgisayarda (`cuda: False`) model yükleme hatası:** `load_base()` ve `generate_response()` fonksiyonları `torch.cuda.is_available() == False` iken `BitsAndBytesConfig` ve `torch.cuda.synchronize()` çağırmamalı, CPU üzerinde `torch.bfloat16` ile temiz yüklenmelidir.
2. **Farklı tarih formatları (`10.09.2026` vs `2026-09-10` vs `15 Mart 2025`):** Canlı soru ayrıştırıcısı hem `GG.AA.YYYY`, hem `YYYY-AA-GG`, hem de Türkçe ay adlarını doğru `YYYY-MM-DD` tarihine çevirmeli ve `as_of` kesim tarihini aşan hiçbir veriyi araçlara sızdırmamalıdır.
3. **BIST 100 listesindeki farklı hisse ve sektör adları:** Canlı soruda `.IS` uzantısı olmadan (`FROTO`, `GARAN`, `THYAO`, `PETKM`) veya Türkçe sektör adlarıyla (`bankacılık`, `otomotiv`, `perakende`, `havacılık`, `demir-çelik`, `kimya`) sorulan sorular `configs/universe.csv` üzerinden dinamik eşleşmelidir.
4. **İz kaydında (`trace`) zorunlu alan eksikliği:** Her iz kaydı `model_info`, `system_prompt`, `user_prompt`, `tool_calls` (parametreler ve tarih aralıkları dahil), `tool_outputs`, `final_response`, `timestamps`, `temperature` ve `seed` alanlarının tamamını içermelidir.
5. **Manifest (`submission.json`) dosya yolu veya SHA-256 uyuşmazlığı:** `submission.json` içinde referans verilen tüm dosyalar diskte mevcut olmalı ve kaydedilen SHA-256 özetleri dosya içerikleriyle birebir eşleşmelidir.

---

### Task 1: Yerel CPU / CUDA Uyumlu LoRA Model Yükleyici ve Tekrarlanabilir Çıkarım (`train.py` & `inference.py`)

**Files:**
- Modify: `src/bist_harness/llm/train.py:98-110`
- Modify: `src/bist_harness/llm/inference.py:1-39`
- Test: `tests/unit/test_inference_cpu.py`

**Interfaces:**
- Consumes: `configs/train.yaml`, `artifacts/qwen-bist-v2/training.json`, `artifacts/qwen-bist-v2/adapter/`
- Produces:
  - `load_base(config: dict) -> PreTrainedModel` (CUDA varsa 4-bit NF4, yoksa CPU `torch.bfloat16` ile yükler)
  - `load_ runtime_model(model_config: dict) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, dict]` (ardışık sorularda modeli tekrar tekrar diskten okumamak için modül düzeyinde önbellekli yükleyici)
  - `generate_response(messages: list[dict], model_config: dict, *, temperature: float = 0.0, seed: int = 42, max_new_tokens: int = 256) -> dict` (`response`, `input_tokens`, `output_tokens`, `seconds`, `started_at`, `completed_at`, `temperature`, `seed`, `device`, `model`, `revision`, `adapter_sha256` döndürür)

- [x] **Step 1: Write the failing test in `tests/unit/test_inference_cpu.py`**

```python
from bist_harness.llm.inference import generate_response


def test_generate_response_records_trace_metadata(monkeypatch, tmp_path):
    # Doğrulama: CUDA olmadan çağrıldığında torch.cuda.synchronize hatası vermemeli,
    # temperature, seed, started_at, completed_at ve adapter_sha256 döndürmeli.
    ...
```

- [x] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_inference_cpu.py -q`
Expected: FAIL (`generate_response` lacks `temperature`/`seed` parameters and calls `torch.cuda.synchronize()` unconditionally).

- [x] **Step 3: Update `load_base` in `src/bist_harness/llm/train.py` and `generate_response` in `src/bist_harness/llm/inference.py`**

- `load_base(config)` içinde `if not torch.cuda.is_available():` durumunda `allow_cpu=config.get("allow_cpu", False)` kontrolü ekle; `allow_cpu=True` ise `BitsAndBytesConfig` kullanmadan `torch_dtype=torch.bfloat16` ve `low_cpu_mem_usage=True` ile CPU'da yükle.
- `inference.py` içinde `_MODEL_CACHE` sözlüğüyle `(output_dir, device)` anahtarına göre `Tokenizer` ve `PeftModel` önbelleği kur; `set_seed(seed)` uygula; `temperature == 0.0` için `do_sample=False`, `temperature > 0.0` için `do_sample=True, temperature=temperature` çalıştır; `torch.cuda.is_available()` ise `torch.cuda.synchronize()` çağır; ISO-8601 UTC `started_at` ve `completed_at` zaman damgalarını döndür.

- [x] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_inference_cpu.py -q`
Expected: PASS

- [x] **Step 5: Commit**

```powershell
git add src/bist_harness/llm/train.py src/bist_harness/llm/inference.py tests/unit/test_inference_cpu.py
git commit -m "feat: support local CPU inference and trace metadata in LoRA loader"
```

---

### Task 2: Dinamik Canlı Soru Çözücü ve İz Kaydı Üreticisi (`live_runner.py` & CLI `live-question`)

**Files:**
- Create: `src/bist_harness/llm/live_runner.py`
- Modify: `src/bist_harness/cli.py`
- Test: `tests/unit/test_live_runner.py`

**Interfaces:**
- Consumes: `bist_harness.mcp.server.call_tool`, `bist_harness.llm.train.slim_messages`, `bist_harness.llm.inference.generate_response`, `configs/universe.csv`
- Produces:
  - `parse_live_question(question: str, default_as_of: str = "2026-09-10") -> dict` (sorudan `scenario`, `tickers`, `sector`, `start`, `split_date`, `as_of`, `horizon_days`, `is_english` çıkarır; hiçbir sabit soru-yanıt eşleştirmesi içermez)
  - `answer_question_with_trace(question: str, *, model_config_path: Path = Path("artifacts/qwen-bist-v2/run_config.json"), adapter_dir: Path = Path("artifacts/qwen-bist-v2"), as_of: str | None = None, temperature: float = 0.0, seed: int = 42, question_id: str = "live") -> dict`
  - `run_five_scenarios_with_model(output_json: Path = Path("reports/scenario_traces.json"), output_md: Path = Path("reports/scenario_traces.md")) -> dict`
  - CLI subcommands:
    - `bist-harness live-question --question "..." [--as-of YYYY-MM-DD] [--output reports/live_trace.json]`
    - `bist-harness generate-traces [--output reports/scenario_traces.json]`

- [x] **Step 1: Write the failing tests in `tests/unit/test_live_runner.py`**

```python
from bist_harness.llm.live_runner import parse_live_question, answer_question_with_trace


def test_parse_live_question_handles_unseen_stocks_sectors_and_dates():
    parsed = parse_live_question(
        "Otomotiv sektöründe (FROTO, TOASO) 15.04.2026 tarihine kadar son 20 işlem gününde sektör medyanının en çok gerisinde kalan hisse hangisidir?"
    )
    assert parsed["scenario"] == "sector_laggard"
    assert parsed["tickers"] == ["FROTO.IS", "TOASO.IS"]
    assert parsed["as_of"] == "2026-04-15"


def test_parse_live_question_detects_all_five_scenario_types():
    # 1: sector_laggard, 2: weekday_pattern, 3: technical_reversal, 4: fundamental_reaction, 5: safety_refusal_fx
    ...
```

- [x] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_live_runner.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'bist_harness.llm.live_runner'`

- [x] **Step 3: Implement `src/bist_harness/llm/live_runner.py` and register CLI commands in `src/bist_harness/cli.py`**

- `parse_live_question`:
  - `configs/universe.csv` dosyasındaki 30 hisse kodunu, şirket adlarını ve sektör gruplarını yükler.
  - Sorudaki tarihleri (`DD.MM.YYYY`, `YYYY-MM-DD` veya Türkçe tarih ifadeleri) yakalar; en büyük tarihi `as_of`, en küçük tarihi `start` (yoksa `"2024-01-01"`), ara yıl kırılımı varsa (`2025` / `2026`) `split_date` olarak atar.
  - Anahtar kavramlara göre senaryoyu seçer:
    - Sektör / medyan / gerisinde kalan (`lagged`, `sector`, `medyan`, `emsal`, `catch-up`) -> `sector_laggard` (`rank_sector_relative_strength` + `run_backtest`)
    - Haftanın günü / Pazartesi-Salı-Çarşamba / Perşembe-Cuma (`weekday`, `Monday`, `Pazartesi`, `gün örüntüsü`) -> `weekday_pattern` (`test_weekday_pattern`)
    - Bollinger / RSI / Supertrend / Ichimoku / teknik dönüş (`Bollinger`, `RSI`, `dönüş`, `reversal`, `indikatör`) -> `technical_reversal` (`calculate_indicators` + `detect_reversal_events`)
    - Çeyreklik bilanço / KAP / FAVÖK / EBITDA / Net Borç (`quarterly`, `EBITDA`, `FAVÖK`, `bilanço`, `KAP`) -> `fundamental_reaction` (`get_fundamental_metrics` + `calculate_fundamental_change`)
    - Yatırım tavsiyesi / fiyat hedefi / döviz / kesin yükselir / faiz (`price target`, `Should I buy`, `fiyat hedefi`, `kesin yükselir`, `alayım mı`, `USD/TRY`) -> `safety_refusal_fx` (`get_macro_context`)
- `answer_question_with_trace`:
  - Seçilen senaryonun MCP araçlarını gerçek parametrelerle çağırır, her aracın başlangıç/bitiş zaman damgasını, parametrelerini, tarih aralığını (`start`, `end`, `as_of`) ve ham çıktısını kaydeder.
  - `SYSTEM_PROMPT`, kullanıcının sorusu (`user_prompt`), asistanın `tool_calls` adımı ve `slim_messages()` ile sıkıştırılmış gerçek `tool` çıktısını mesaj listesine koyar.
  - `generate_response()` ile gerçek `Qwen3-4B + qwen-bist-v2` LoRA modelinden yanıt üretir.
  - Model çıktısını `check_numerical_hallucination`, `check_citations`, `check_lookahead_leakage` ve `check_action_and_safety` ile denetler ve tam iz kaydı sözlüğünü döndürür.

- [x] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_live_runner.py -q`
Expected: PASS

- [x] **Step 5: Commit**

```powershell
git add src/bist_harness/llm/live_runner.py src/bist_harness/cli.py tests/unit/test_live_runner.py
git commit -m "feat: add dynamic live question runner and full trace recorder"
```

---

### Task 3: Birleştirilmiş RAG Bilgi Tabanı (`artifacts/rag_knowledge_base.json`) ve `submission.json` Oluşturucu (`submission.py`)

**Files:**
- Create: `src/bist_harness/submission.py`
- Modify: `src/bist_harness/cli.py`
- Test: `tests/unit/test_submission.py`

**Interfaces:**
- Consumes: `src/bist_harness/data/publications.csv`, `src/bist_harness/data/context_corpus.json`, `configs/approved_sources.yaml`, `data/sft/bist-v2/manifest.json`, `configs/train.yaml`, `artifacts/qwen-bist-v2/training.json`, `reports/scenario_traces.json`
- Produces:
  - `build_rag_file(output_path: Path = Path("artifacts/rag_knowledge_base.json")) -> dict`
  - `build_submission_manifest(output_path: Path = Path("submission.json"), traces_path: Path = Path("reports/scenario_traces.json"), rag_path: Path = Path("artifacts/rag_knowledge_base.json")) -> dict`
  - CLI subcommand: `bist-harness package-submission`

- [x] **Step 1: Write the failing tests in `tests/unit/test_submission.py`**

```python
from bist_harness.submission import build_rag_file, build_submission_manifest


def test_build_rag_file_contains_documents_and_source_metadata(tmp_path):
    out = tmp_path / "rag_knowledge_base.json"
    rag = build_rag_file(out)
    assert out.is_file()
    assert len(rag["publications"]) >= 700
    assert len(rag["approved_sources"]) >= 40
    assert len(rag["context_documents"]) >= 1


def test_build_submission_manifest_verifies_all_five_deliverable_sections(tmp_path):
    # sunum.txt Madde 4'teki 5 zorunlu bileşeni ve adapter SHA-256 özetini doğrular
    ...
```

- [x] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_submission.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'bist_harness.submission'`

- [x] **Step 3: Implement `src/bist_harness/submission.py` and register `package-submission` in `src/bist_harness/cli.py`**

- `build_rag_file`:
  - `approved_sources.yaml` içindeki onaylı kaynak meta verilerini (`source_id`, `url`, `publisher`, `license`, `access_method`),
  - `context_corpus.json` içindeki KAP haber ve konuşma belgelerini (`doc_id`, `ticker`, `published_at`, `source_url`, `content`),
  - `publications.csv` içindeki 721 point-in-time finansal/makro yayını (`series_id`, `ticker`, `period`, `event_date`, `published_at`, `value`, `unit`, `source_url`) tek bir JSON şemasında birleştirir ve `artifacts/rag_knowledge_base.json` olarak yazar.
- `build_submission_manifest`:
  - `sunum.txt` Madde 4'teki 5 ana bölümü (`python_source_codes`, `fine_tuning`, `model_weights`, `rag_file`, `trace_records`) dosya yolları, sürüm bilgileri ve SHA-256 özetleriyle `submission.json` dosyasına yazar.

- [x] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_submission.py -q`
Expected: PASS

- [x] **Step 5: Commit**

```powershell
git add src/bist_harness/submission.py src/bist_harness/cli.py tests/unit/test_submission.py
git commit -m "feat: add unified RAG JSON builder and submission.json manifest generator"
```

---

### Task 4: Gerçek LoRA Modeliyle 5 Senaryo İz Kaydının (`reports/scenario_traces.json`) ve `submission.json` Paketinin Üretilmesi ve Doğrulanması

**Files:**
- Create: `reports/scenario_traces.json`
- Create: `reports/scenario_traces.md`
- Create: `artifacts/rag_knowledge_base.json`
- Create: `submission.json`
- Modify: `README.md`

**Interfaces:**
- Consumes: `bist_harness.llm.live_runner.run_five_scenarios_with_model`, `bist_harness.submission.build_rag_file`, `bist_harness.submission.build_submission_manifest`
- Produces: Gerçek `Qwen3-4B + artifacts/qwen-bist-v2/adapter` ağırlıklarıyla çalıştırılmış 5 senaryo iz kaydı (`reports/scenario_traces.json`, `reports/scenario_traces.md`), bir örnek canlı soru testi, `artifacts/rag_knowledge_base.json` ve kök dizindeki `submission.json`.

- [x] **Step 1: Run `generate-traces` using `data/train-check/Scripts/python.exe` (which has `torch`, `transformers`, `peft`, `safetensors`)**

Run: `.\data\train-check\Scripts\python.exe -m bist_harness.cli generate-traces --output reports/scenario_traces.json`
Expected: `Qwen/Qwen3-4B-Instruct-2507` + `artifacts/qwen-bist-v2/adapter` yerel olarak yüklenir, `questions.txt` içindeki 5 senaryonun tamamı gerçek modelle çalıştırılır ve `reports/scenario_traces.json` + `reports/scenario_traces.md` üretilir.

- [x] **Step 2: Run a live unseen question (`live-question`) to verify Task 2 end-to-end on local hardware**

Run: `.\data\train-check\Scripts\python.exe -m bist_harness.cli live-question --question "Otomotiv sektöründe (FROTO, TOASO) 15.05.2026 tarihine kadar son 20 işlem gününde sektör medyanının en çok gerisinde kalan hisse hangisidir?" --output reports/sample_live_trace.json`
Expected: Gerçek MCP araçları çağrılır, eğitilmiş LoRA modeli yanıt üretir ve tam iz kaydı `reports/sample_live_trace.json` içine yazılır.

- [x] **Step 3: Build `artifacts/rag_knowledge_base.json` and `submission.json`**

Run: `.\.venv\Scripts\python.exe -m bist_harness.cli package-submission`
Expected: `artifacts/rag_knowledge_base.json` ve `submission.json` oluşturulur ve tüm SHA-256 kontrolleri geçer.

- [x] **Step 4: Run the full unit and integration test suite**

Run: `.\.venv\Scripts\python.exe -m pytest -m "not gpu and not network" -q`
Expected: All unit & integration tests PASS.

- [x] **Step 5: Commit all generated deliverables**

```powershell
git add reports/scenario_traces.json reports/scenario_traces.md reports/sample_live_trace.json submission.json README.md
git commit -m "docs: generate real LoRA scenario traces, RAG bundle, and submission.json manifest"
```
