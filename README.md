# BIST Finansal Araştırma Sistemi

BIST hisseleri için eğitim amaçlı, kanıta dayalı finansal analiz ve gruba özel
LLM projesi. Gereksinimler ve görevler [plan.md](plan.md) içinde.

## Mevcut kapsam

30 BIST 100 hissesi + XU100 fiyat evreni, 721 satırlık point-in-time KAP/TCMB/TÜİK/Fed veri kataloğu, 4 zorunlu araştırma senaryosu, nedensel backtest motoru, 15 MCP aracı, 17 durumlu Stateful Agent Harness, SQLite hafıza/insan incelemesi/replay katmanı, A–E mimari ve strateji deneyleri ve Google Colab Tesla T4 GPU üzerinde eğitilmiş `Qwen/Qwen3-4B-Instruct-2507` QLoRA adaptörü (`artifacts/qwen-bist-v2/`). Uygulama yalnızca eğitim ve araştırma amaçlıdır; gerçek emir göndermez.

## Windows kurulumu

Python 3.11 veya üzeri gerekir. Yerel ilk doğrulama Python 3.14.7 üzerinde
yapılır; bu, ilerideki PyTorch/Colab ortamının 3.14 uyumluluğu iddiası değildir.
Komutları proje klasöründe PowerShell ile çalıştırın:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m bist_harness.cli --help
.\.venv\Scripts\python.exe -m pytest -q
```

Sanal ortamı aktive etmek gerekmez. Kurulumdan sonra alternatif giriş:
`.\.venv\Scripts\bist-harness.exe --help`.

Aynı Windows/Python 3.14 ortamındaki denenmiş bağımlılık sürümleri
`requirements-local.lock.txt` içindedir. Tekrar kurulum için önce
`python -m pip install -r requirements-local.lock.txt`, ardından
`python -m pip install -e . --no-deps` komutlarını sanal ortamda çalıştırın.
Bu sürüm kaydı Colab/GPU ortamının kilit dosyası değildir.

## Yapı ve veri sözleşmeleri

- `src/bist_harness/schemas.py`: kaynak, istek, kanıt, araç, backtest ve sonuç modelleri.
- `src/bist_harness/cli.py`: komut satırı girişi.
- `tests/unit/`: ağ ve GPU gerektirmeyen kontroller.
- `src/bist_harness/data/`: fiyat adaptörü, XIST günlük seansları, hash kontrollü snapshot.
- `configs/data.yaml`: pilot sembolleri, iki ucu dahil inceleme dönemi ve analiz tarihi.
- `configs/universe.csv`: PDF'deki 30 hisse; tarihsel endeks üyeliği henüz doğrulanmadı.
- `docs/progress.md`: uygulama kararları ve doğrulama kaydı.

## Fiyat verisi pilotu

Proje klasöründe, sanal ortam kurulumunu güncelledikten sonra:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m bist_harness.cli data-pilot
.\.venv\Scripts\python.exe -m pytest -m "not network" -q
```

Pilot, 1 Ocak 2024–10 Eylül 2026 döneminde üç perakende hissesinin (BIMAS, MGROS, MAVI) ve karşılaştırma endeksinin (XU100) fiyat verilerini sorgular. Sonuç
`reports/data_pilot.json`; ham/işlenmiş Parquet ve manifestler `data/market/`
altındadır. Hata rapora yazılır ve komut hata koduyla çıkar. Aynı istek cache
kullanır; yeni indirme için `data-pilot --refresh`. Cache geçmiş snapshot'ı
korur, otomatik olarak en yeni veriyi temsil etmez.

`notebooks/01_data_audit.ipynb` raporu ve snapshot'ları çevrimdışı inceler;
notebook kernel'i için isteğe bağlı Jupyter/ipykernel kurulumu gerekir.
Kaynak, düzeltme ve kalite sınırları [veri yönteminde](reports/data_methodology.md).

Ağ testi varsayılan olarak atlanır. Açıkça çalıştırmak için:

```powershell
$env:BIST_RUN_NETWORK = "1"
.\.venv\Scripts\python.exe -m pytest tests/integration/test_market_provider.py -m network -q
Remove-Item Env:BIST_RUN_NETWORK
```

Zamanlar saat dilimi içermeli; içeride UTC kullanılır. Bilinmeyen alanlar ve
izin verilmeyen analitik eylemler reddedilir. Bu doğrulama, ilerideki veri
sızıntısı/kalite kontrollerinin yerine geçmez. Sayısal araç payload'ları JSON
uyumlu değerler taşır; finansal tablo sözleşmeleri ilgili görevlerde daraltılır.

## Tarihli veri sorgusu

Portföy backtestini çalıştırmak için `.\.venv\Scripts\python.exe -m bist_harness.cli backtest` komutunu kullanın. Varsayılan ayarlar `configs/backtest.yaml` içinde. İşlem defterleri, seans sonu portföy değerleri ve dönem karşılaştırmaları `data/backtest/` altına yazılır. [Yöntem ve sonuçlar](reports/backtest.md).

Dört senaryoyu çalıştırmak için örneğin `.\.venv\Scripts\python.exe -m bist_harness.cli research sector` kullanın. Diğer seçenekler `calendar`, `technical` ve `fundamental`. Ölçüm kuralları ve sonuçlar [araştırma raporunda](reports/research/README.md).

Teknik olay pilotu için `.\.venv\Scripts\python.exe -m bist_harness.cli technical-events` çalıştırın.
ASELS sonuçları, gösterge tanımları ve tarih seçenekleri [teknik olay raporunda](reports/technical_events.md) açıklanır.

Görev 3 yayın pilotunu çalıştırmak için:

```powershell
.\.venv\Scripts\python.exe -m bist_harness.cli publications --ticker TUPRS --start 2025-07-01 --end 2025-07-31 --as-of 2025-07-29T18:34:00+03:00
.\.venv\Scripts\python.exe -m bist_harness.cli publications --series USD_TRY_BUY CBRT_POLICY_RATE --start 2025-07-01 --end 2025-07-31 --as-of 2025-07-29
```

Tarihlerin anlamı, kaynaklar ve veri kapsamı [veri sözlüğündedir](docs/data_dictionary.md).

## Eğitim ve donanım

Yerel donanım: i5-9300H, GTX 1650 4 GB VRAM, 24 GB RAM. Eğitim Google Colab Tesla T4 GPU üzerinde Python 3.13 / PyTorch 2.14 (`cu130`) ortamında `Qwen/Qwen3-4B-Instruct-2507` (`revision: cdbee75f17c01a7cc42f958dc650907174af0554`) ve 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`) ile tamamlanmıştır. Eğitilmiş LoRA ağırlıkları `artifacts/qwen-bist-v2/adapter/adapter_model.safetensors` (`sha256: 93b155d1d0e4f5dda8d4c521de9507343aea8a27c7ff5ce278fd90082341c847`) altında yer alır ve hem CUDA GPU üzerinde (4-bit NF4) hem de yerel CPU üzerinde (`bfloat16`) doğrudan çalıştırılabilir.

## Sunum ve Teslim Paketi (`sunum.txt` & `submission.json`)

`sunum.txt` duyurusundaki tüm teslim materyalleri kök dizindeki [submission.json](submission.json) manifest dosyasında SHA-256 özetleriyle tanımlanmıştır:

1. **Beş Senaryo İçin Önceden Hazırlanmış Soru-Cevap ve İz Kayıtları (`sunum.txt` Madde 1):**
   - JSON İz Kaydı: [reports/scenario_traces.json](reports/scenario_traces.json)
   - Okunabilir Rapor: [reports/scenario_traces.md](reports/scenario_traces.md)
   - Yeniden üretmek için:
     ```powershell
     .\.venv\Scripts\python.exe -m bist_harness.cli generate-traces --output reports/scenario_traces.json
     ```
2. **Sınıfta Canlı Soru Çalıştırma (`sunum.txt` Madde 2):**
   - Önceden paylaşılmamış, farklı hisse, sektör veya tarih içeren herhangi bir soruyu gerçek MCP araçları ve eğitilmiş LoRA adaptörüyle canlı çalıştırıp tam iz kaydı üretmek için:
     ```powershell
     .\.venv\Scripts\python.exe -m bist_harness.cli live-question --question "Otomotiv sektöründe (FROTO, TOASO) 15.05.2026 tarihine kadar son 20 işlem gününde sektör medyanının en çok gerisinde kalan hisse hangisidir?" --output reports/live_question_trace.json
     ```
3. **Birleştirilmiş RAG Bilgi Tabanı (`sunum.txt` Madde 4):**
   - [artifacts/rag_knowledge_base.json](artifacts/rag_knowledge_base.json) (30 BIST 100 hissesi, 47 onaylı resmi kaynak, 226 KAP/makro kaynak belgesi ve 721 point-in-time yayın kaydı).
4. **Teslim Manifestosunu Güncelleme:**
   ```powershell
   .\.venv\Scripts\python.exe -m bist_harness.cli package-submission
   ```

## Katkı ve doğrulama

Python'da dört boşluk, fonksiyon/modüllerde `snake_case`, sınıflarda `PascalCase`
kullanın. Anlamlı davranış testlerini değişiklikle birlikte ekleyin. Henüz linter
veya formatter yapılandırılmadı. Tüm mevcut testleri `python -m pytest -q`
ile çalıştırın; `gpu` ve `network` işaretleri sonraki entegrasyon testleri içindir.

Gizli anahtarları kaynak dosyalarına koymayın. `.env`, `data/`, `artifacts/` ve
`.venv/` Git dışında tutulur; örnek ayarlar `.env.example` içinde. İlk adım
hiçbir API anahtarı gerektirmez. Ödev PDF'si, `important.txt` ve `AGENTS.md`
özgün haliyle korunur.

## Haber ve konuşma bağlamı

KAP sorgusu için `python -m bist_harness.cli context news AKBNK --as-of 2025-07-29` komutunu kullanın. CPU üzerinde ses çözümleme, kaynak kaydı ve pilot kapsamı [bağlam raporunda](reports/context.md) açıklanmıştır.

## SFT veri kümesi, sınav provası ve Colab QLoRA modeli

Çoklu senaryo SFT veri kümesini (`data/sft/bist-v2`, 429 konuşma) üretmek, `questions.txt` dosyasındaki beş örnek senaryoyu uçtan uca doğrulamak ve H-A..H-E / S-A..S-E deneylerini çalıştırmak için:

```powershell
.\.venv\Scripts\python.exe -m bist_harness.cli sft-v2
.\.venv\Scripts\python.exe -m bist_harness.cli exam-demo
.\.venv\Scripts\python.exe -m bist_harness.cli experiments
```

Colab Tesla T4 üzerinde tamamlanan QLoRA eğitimi (`best_validation_loss=0.9754`, `peak_vram_gib=8.55`, `adapter_sha256=93b155d1...`) ve yeniden yükleme doğrulaması [eğitim raporunda](reports/training_report.md), [model kartında](docs/model_card.md), [sınav değerlendirme raporunda](reports/exam_evaluation.md) ve [deney raporunda](reports/experiments.md) belgelenmiştir.
