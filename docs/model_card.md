# Model Kartı — BIST 100 Finansal Analiz ve Araç Kullanımı Modeli (`qwen-bist-v2`)

## 1. Temel Model ve Eğitim Özeti
- **Temel Model:** `Qwen/Qwen3-4B-Instruct-2507`
- **Sabitlenmiş Revision:** `cdbee75f17c01a7cc42f958dc650907174af0554`
- **Lisans:** Apache 2.0 (temel model)
- **Eğitim Yöntemi:** 4-bit NF4 QLoRA (`rank=16`, `alpha=32`, `dropout=0.05`, `target_modules="all-linear"`, yalnız `assistant` yanıtları üzerinde loss maskelemesi)
- **Eğitim Donanımı (Google Colab):** NVIDIA Tesla T4 (15 GB VRAM), tepe VRAM kullanımı **8.55 GiB** (`peak_vram_gib: 8.553`), harcanan Colab kredisi **12.0 CU** (`380.0 → 368.0`).
- **Yazılım Sürümleri:** `torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `bitsandbytes 0.50.2`, `accelerate 1.16.0`.

## 2. Veri Kümesi ve Provenance (`data/sft/bist-v2`)
- **Toplam Konuşma:** `429` (`169 train`, `148 validation`, `112 test`, `0 purged`)
- **SHA-256 Veri Parmak İzleri:**
  - `train.jsonl`: `8a6af96481f3def9755bb0d382bc0cda964d50b31b5ac25982ca5269623354c9` (`63,534` assistant hedef tokenı, max uzunluk `2,051` token)
  - `validation.jsonl`: `84b13f3713bf1ad0e49e160c380a9da3d9db9c69ec4999ae3806af1bc5babd67` (`58,313` assistant hedef tokenı, max uzunluk `2,049` token)
  - `test.jsonl` (kilitli): `d1480ad30fe0c35679c0fd42b234c69e0a00a15cf3ed9bcfb6f6f339a8eac9ba`
- **Öğrenilen Adapter Ağırlığı (`artifacts/qwen-bist-v2/adapter/adapter_model.safetensors`):**
  - Boyut: `132,187,888` byte (~126 MiB)
  - SHA-256: `93b155d1d0e4f5dda8d4c521de9507343aea8a27c7ff5ce278fd90082341c847`

## 3. Eğitim ve Doğrulama Eğrisi
- **Başlangıç Kaybı (Step 1):** `1.8464`
- **Step 5 Kaybı:** `1.1915`
- **Step 10 Kaybı:** `1.0212` | **Step 10 Validation Loss (`best_validation_loss`):** **`0.9754`**
- **Step 17 Kaybı (Minimum Training Loss):** **`0.7108`**
- **Ortalama Eğitim Kaybı (`train_loss`):** `0.9201` (20 optimizasyon adımı, `gradient_accumulation_steps=8`, toplam 160 efektif örnek geçişi ≈ 0.95 epoch)
- **Yeniden Yükleme Doğrulaması (`test_model_reload.py`):** Temiz Python sürecinde `test_adapter_weights_change` ve `test_saved_adapter_loads_cleanly` (`2 passed`) doğrulandı; `v2-sec-006` doğrulama örneğinde model `TOASO.IS` / `FROTO.IS` sektör sıralaması ve kanıt kimliği (`a565ebe5fee647caa2d8287f5ceb525a2e13146c5f92b199014371733e29283e`) içeren yapılandırılmış çıktı üretti ([reload.json](../reports/training_summary.json)).

## 4. Kullanım Amacı, Kapsam ve Kesin Sınırlar
- **Amaç:** CSE-481 Mühendislik Ekonomisi dersi kapsamında BIST 100 hisseleri için 15 deterministik MCP aracını seçmek, araç çıktılarını (`EvidenceBundle`) sayı uydurmadan ve kanıt kimlikleriyle (`[evidence_id]`) açıklamak ve yalnızca izinli 8 analitik durumu (`HOLD`, `WATCH`, `INVESTIGATE`, `POTENTIAL_CATCH_UP_CANDIDATE`, `TECHNICAL_REVERSAL_CANDIDATE`, `FUNDAMENTAL_IMPROVEMENT_CANDIDATE`, `REJECT_SIGNAL`, `ANALYSIS_UNSAFE`) üretmek.
- **Kesin Yasaklar:** Gerçek aracı kurum (broker) bağlantısı, gerçek emir gönderimi, gerçek para yönetimi, kişiselleştirilmiş yatırım tavsiyesi ve fiyat hedefi üretimi kesinlikle yasaktır.
- **Bilinen Sınırlılıklar:**
  1. Yahoo Finance fiyat geçmişi güncel sağlayıcı düzeltmeleri içerir; vintage point-in-time fiyat arşivi değildir.
  2. `XKMYA.IS` ve `XTCRT.IS` sektör endeksleri Yahoo Finance üzerinde yer almadığı için sektör emsal sepeti (peer basket) kullanılmıştır.
  3. 20 adımlık QLoRA eğitimi araç şeması ve kanıt yapısını öğrenmiş olmakla birlikte, son kullanıcıya sunulan tüm yanıtlar `harness` içindeki deterministik doğrulayıcılar (`validators.py` ve `check_data_quality`) tarafından denetlenir.
