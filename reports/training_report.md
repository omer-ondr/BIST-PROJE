# Colab QLoRA Eğitim ve Yeniden Yükleme Raporu (`qwen-bist-v2`)

Bu rapor, Google Colab Tesla T4 GPU üzerinde `data/sft/bist-v2` veri kümesiyle eğitilen `Qwen/Qwen3-4B-Instruct-2507` QLoRA adaptörünün (`artifacts/qwen-bist-v2/`) resmi eğitim ve doğrulama kayıtlarını içerir.

## 1. Eğitim Konfigürasyonu ve Donanım Özeti

| Parametre | Değer |
|---|---|
| **Base Model** | `Qwen/Qwen3-4B-Instruct-2507` |
| **Revision** | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| **GPU / Tepe VRAM** | NVIDIA Tesla T4 / **8.55 GiB** |
| **Colab Kredi Tüketimi** | **12.0 CU** (`380.0 → 368.0`) |
| **QLoRA Ayarları** | 4-bit NF4, double quant, `r=16`, `alpha=32`, `dropout=0.05`, `all-linear` |
| **Optimizasyon** | `steps=20`, `accumulation=8` (~0.95 epoch), `lr=1e-4`, `seed=42` |
| **En İyi Validation Loss** | **`0.9754`** (`checkpoint-10`) |
| **Adapter SHA-256** | `93b155d1d0e4f5dda8d4c521de9507343aea8a27c7ff5ce278fd90082341c847` |

## 2. Adım Bazında Loss Tablosu

| Adım (Step) | Epoch | Training Loss | Grad Norm | Validation Loss |
|---:|---:|---:|---:|---:|
| 1 | 0.047 | 1.8464 | 1.7375 | — |
| 2 | 0.095 | 1.6198 | 1.4545 | — |
| 3 | 0.142 | 1.4914 | 1.1297 | — |
| 4 | 0.189 | 1.4156 | 0.7961 | — |
| 5 | 0.237 | 1.1915 | 0.7061 | — |
| 8 | 0.379 | 1.0534 | 0.6238 | — |
| 10 | 0.473 | 1.0212 | 0.6058 | **0.9754** |
| 13 | 0.615 | 0.8808 | 0.6064 | — |
| 15 | 0.710 | 0.8556 | 0.5661 | — |
| 17 | 0.805 | **0.7108** | 0.6128 | — |
| 20 | 0.947 | 0.9819 | 0.5298 | 0.9997 |

## 3. Temiz Süreçte Yeniden Yükleme (`test_model_reload.py`)

Eğitim sonrasında ayrı bir Python sürecinde `pytest tests/integration/test_model_reload.py` çalıştırılmış ve `2 passed` elde edilmiştir:
1. `test_adapter_weights_change`: Kaydedilen `adapter_model.safetensors` ağırlıklarının sıfırdan farklı olduğu ve ölçülen değişimle (`max_abs_change = 0.0007823`) tutarlı olduğu doğrulandı.
2. `test_saved_adapter_loads_cleanly`: Base model + kaydedilen adapter temiz oturumda yüklendi ve `v2-sec-006` doğrulama örneği için `1368` giriş tokenından `192` çıkış tokenı (`31.86` sn) üreterek `reload.json` dosyasına kaydedildi.
