# Uygulama kaydı — plan: plan.md

## Görev 1: tamamlandı

- Kapsam: Kullanıcının ilk adımdan başlama isteği; iskelet, sözleşmeler ve CLI.
- Karar: Yeni, henüz Git deposu olmayan klasörde `feat/project-contracts`
  dalı oluşturuldu. Korunacak mevcut kod/dal olmadığından ayrı worktree yok.
- Karar: Yerelde yalnızca Python 3.14.7 mevcut. İlk adım izole `.venv`
  üzerinde doğrulanacak; Python 3.11 Colab hedefi korunuyor. GPU/eğitim
  bağımlılıkları yerel temel pakete eklenmiyor.
- Arayüz kontrolü: Görev 1'in sekiz ortak modeli sonraki veri, kanıt,
  backtest ve harness görevlerine temel olacak. Zamanlar UTC'ye normalize
  edilir; timezone'suz zamanlar ve bilinmeyen alanlar reddedilir.
- Ayrım: Alan/enum doğrulaması bu görevde; point-in-time birleştirme,
  kaynak ilişkileri ve kalite kapısının iş kuralları sonraki görevlerdedir.
- İlk paket kurulumunda henüz oluşturulmamış `src/` nedeniyle setuptools
  durdu. Kaynak dizini oluşturuldu; davranış kodu eklenmeden kurulum tekrarlandı.
- RED: Şema testleri eksik modül hatasıyla, iki CLI testi eksik giriş nedeniyle
  başarısız oldu. Uygulama sonrası tüm 11 test geçti.
- GREEN: `python -m pytest -q` 11 passed; modül ve kurulu konsol yardım girişleri
  çalıştı; `pip check` bağımlılık sorunu bulmadı. Yerel sürümler kaydedildi.
- Bağımsız inceleme: kritik/önemli bulgu yok; inceleyen de 11 testi çalıştırdı.
  Diğer sözleşmelerin round-trip ve gate enum testleri, ilgili tüketici görevleri
  geliştirilirken genişletilebilir (düşük öncelikli öneri).
- `AGENTS.md` ve iki kaynak belge değiştirilmedi. Model/veri indirilmedi;
  Colab kredisi kullanılmadı.

## Sonraki adım

Görev 2: fiyat kaynağı erişimi, üç hisselik pilot, seans takvimi ve veri manifesti.

## Görev 2: tamamlandı (24 Kasım 2026)

Sınav örnekleri üzerine pilot perakende grubuna taşındı. 1 Ocak 2024–10 Eylül
2026 aralığında BIMAS 673, MGROS 672, MAVI 673 ve XU100 671 fiyat satırı
kaydedildi. MGROS 9 Nisan 2024, XU100 ise 25 Aralık 2024 ve 25 Aralık 2025
seanslarında eksik. Ağ testi dahil 31 test geçti. Beş model sorusunun
uçtan uca değerlendirmesi Görev 10–13 kapsamındadır.

İlk uygulama kararları (12 Kasım):

- Scope: next requested milestone only; daily market adapter and audit pilot.
- Baseline: 11 tests passed before edits. Existing feature branch retained.
- RED: market module missing before implementation; CLI pilot help test failed before adding command.
- Ruling: FROTO/TOASO/DOAS automotive pilot; DOAS is an extra peer, not a change to the assignment universe.
- Ruling: universe membership dates remain unknown/unverified rather than inventing historical validity.
- Ruling: XIST daily labels only; intraday close phases require separate official verification in Task 3.
- Interface: ToolResult payload references a hash-checked Parquet snapshot rather than sending entire history through the LLM.
- Dependency install is isolated to .venv; no GPU/models or Colab credits used.
- Adjustment: retain provider prices; Adj Close / Close factor applied once to derived OHLC; no second split adjustment.
- Fixed .gitignore root anchors so src/bist_harness/data is tracked, while downloaded /data remains ignored.


## Görev 3–13: tamamlandı (27 Kasım 2026)

- **30 Hisse Evreni ve Noktasal (Point-in-Time) Makro/KAP Verileri:** `configs/universe.csv` içerisindeki 30 BIST 100 hissesi ve `XU100.IS` için 2023-07-01..2026-09-11 günlük piyasa verileri `data/market/` altına indirildi (`reports/universe_sync.json`: 31/31 başarılı). `src/bist_harness/data/publications.csv` 721 point-in-time satıra (137 resmi TCMB XML döviz bülteni, TCMB PPK faiz kararları, TÜİK TÜFE açıklamaları, Fed FOMC kararları ve KAP çeyreklik finansal tabloları) genişletildi.
- **4 Zorunlu Araştırma Senaryosu ve Backtest (`S-A..S-E`):** Sektör laggard/catch-up (delisted BIST sektör endeksleri için peer-basket fallback ile), haftanın günü / ardışık gün örüntüleri, nedensel teknik dönüş (RSI/MACD/Bollinger/Ichimoku/Support-Resistance) ve KAP çeyreklik finansal açıklama sonrası 1/5/20 seanslık fiyat tepkisi modülleri tamamlandı.
- **15 MCP Aracı ve 17 Durumlu Stateful Agent Harness (`H-A..H-E`):** JSON-RPC 2.0 stdio ve in-process MCP sunucu/istemcisi, durum bazlı araç izin matrisi, 6 uzman ajan rolü, SQLite tabanlı Episodic/Temporal/Procedural hafıza, insan incelemesi (`ACCEPT`/`MODIFY`/`REJECT`) ve `recorded`/`recompute` replay modları doğrulandı.
- **Çok Senaryolu SFT Veri Kümesi (`data/sft/bist-v2`) ve 5 Sınav Sorusu (`questions.txt`):** 429 örnekli (`169 train / 148 validation / 112 test`, `0 purged`) sızıntısız SFT veri kümesi üretildi. `reports/exam_evaluation.json` üzerinde 5 örnek sınav sorusunun tamamı (`all_passed: true`) doğrulandı.
- **Colab GPU QLoRA Eğitimi ve Yeniden Yükleme (`artifacts/qwen-bist-v2`):** `Qwen/Qwen3-4B-Instruct-2507` (`revision: cdbee75f17c01a7cc42f958dc650907174af0554`) modeli Google Colab Tesla T4 GPU üzerinde 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`) ile eğitildi (`steps: 20`, `best_validation_loss: 0.9753698` @ `checkpoint-10`, `peak_vram_gib: 8.55`, `12.0 CU`). Eğitilen `adapter_model.safetensors` (`sha256: 93b155d1d0e4f5dda8d4c521de9507343aea8a27c7ff5ce278fd90082341c847`) ve kanıt dosyaları `artifacts/qwen-bist-v2/` ve `reports/training_summary.json` altına kaydedildi.
