# Çalıştırma ve Colab Eğitim Kılavuzu

## 1. Yerel Kurulum ve Doğrulama

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not gpu and not network" -q
.\.venv\Scripts\python.exe -m bist_harness.cli exam-demo
.\.venv\Scripts\python.exe -m bist_harness.cli experiments
```

## 2. Veri Kümesi ve Sınav Provası

- 30 hisse + XU100 geçmişini güncellemek için: `.\.venv\Scripts\python.exe -c "from bist_harness.data.pilot import sync_universe_history; sync_universe_history()"`
- Çoklu senaryo SFT eğitim/doğrulama/test kümesini (`data/sft/bist-v2`) üretmek için: `.\.venv\Scripts\python.exe -m bist_harness.cli sft-v2`
- 17 durumlu Stateful Harness çalıştırma:
  ```powershell
  .\.venv\Scripts\python.exe -m bist_harness.cli analyze --id case-01 --tickers BIMAS.IS MGROS.IS MAVI.IS --as-of 2026-09-10 --scenario sector_laggard
  .\.venv\Scripts\python.exe -m bist_harness.cli review case-01 ACCEPT --reason "Doğrulandı"
  .\.venv\Scripts\python.exe -m bist_harness.cli replay case-01 --mode recorded
  ```

## 3. Google Colab QLoRA Eğitimi (`notebooks/02_colab_train.ipynb`)

1. [Colab](https://colab.research.google.com/) içinde `notebooks/02_colab_train.ipynb` defterini yükleyin ve **Çalışma zamanı türünü GPU** (T4/L4/A100) seçin.
2. Hücreleri sırayla çalıştırın. Google Drive bağlantısına izin verin.
3. Dosya seçici açıldığında `data/sft/bist-v2/train.jsonl` ve `data/sft/bist-v2/validation.jsonl` dosyalarını birlikte yükleyin. İçerikleri SHA-256 ile doğrulanır.
4. Kurulum ve eğitim hücreleri `Qwen/Qwen3-4B-Instruct-2507` üzerinde 4-bit NF4 QLoRA eğitimini çalıştırır, validation kaybına göre en iyi checkpoint'i seçer ve Drive'daki `BIST-Proje/qwen-bist-v2/` klasörüne (`adapter/`, `training.json`, `reload.json`) kaydeder.
5. Kesinti olursa aynı notebook ve Drive hesabıyla yeniden çalıştırıldığında en son tam checkpoint'ten devam eder.

## 4. Base vs Fine-Tuned Model Değerlendirmesi (`notebooks/03_model_eval.ipynb`)

1. Eğitim tamamlandıktan sonra `notebooks/03_model_eval.ipynb` defterini Colab'da açın.
2. `data/sft/bist-v2/test.jsonl` dosyasını yükleyin.
3. Notebook, Drive'daki `adapter/` ağırlıklarını base modelle aynı kilitli test kümesinde karşılaştırıp `eval_comparison.json` sonucunu üretir.
