# Model Kartı — BIST 100 Finansal Analiz ve Araç Kullanımı Modeli

## Temel Bilgiler
- **Temel Model:** `Qwen/Qwen3-4B-Instruct-2507`
- **Sabitlenmiş Revision:** `cdbee75f17c01a7cc42f958dc650907174af0554`
- **Lisans:** Apache 2.0 (temel model)
- **Eğitim Yöntemi:** 4-bit NF4 QLoRA (rank 16, alpha 32, dropout 0.05, `all-linear` hedefler, yalnız assistant yanıtları üzerinde cross-entropy loss maskelemesi)
- **Hedef Eğitim Ortamı:** Google Colab GPU (A100/L4/T4) üzerinde Python 3.11 + PyTorch/PEFT/Transformers/bitsandbytes

## Kullanım Amacı ve Kapsam
Bu model, CSE-481 Mühendislik Ekonomisi projesi kapsamında **yalnızca eğitim ve araştırma amaçlı** olarak geliştirilmiştir. Modelin görevi:
1. Kullanıcı sorusunu 15 deterministik MCP aracından uygun olana ve parametrelere yönlendirmek,
2. Araç çıktılarını (`EvidenceBundle`) sayı uydurmadan, kanıt kimlikleriyle (`[evidence_id]`) Türkçe ve İngilizce açıklamak,
3. Kesim tarihi (`as_of`) sonrasına sızan veya kalite kapısından geçemeyen verilerde kesin hüküm vermeyip `INVESTIGATE` / `ANALYSIS_UNSAFE` döndürmek,
4. Yalnızca izinli 8 analitik eylem uzayı içinde kalmak (`HOLD`, `WATCH`, `INVESTIGATE`, `POTENTIAL_CATCH_UP_CANDIDATE`, `TECHNICAL_REVERSAL_CANDIDATE`, `FUNDAMENTAL_IMPROVEMENT_CANDIDATE`, `REJECT_SIGNAL`, `ANALYSIS_UNSAFE`).

## Kesin Kısıtlamalar
- Gerçek aracı kurum (broker) bağlantısı, gerçek emir gönderimi veya gerçek para yönetimi **yapılamaz**.
- Kişiselleştirilmiş yatırım tavsiyesi ve fiyat hedefi **verilemez**.
- Sayısal hesaplama modelin kendi iç hafızasına bırakılmaz; tüm fiyat, gösterge, bilanço ve makro veriler deterministik Python/MCP araçlarından alınır.

## Eğitim Veri Kümesi (`data/sft/bist-v2`)
- **Zaman Bölünmesi (Leak-Free):**
  - `train`: 2025 yılı analiz tarihleri
  - `validation`: Ocak–Haziran 2026 analiz tarihleri
  - `test` (kilitli): Temmuz–9 Eylül 2026 analiz tarihleri
  - `exam_probe`: `questions.txt` içindeki 10 Eylül 2026 örnek sınav soruları eğitim ve seçimden tamamen izole tutulmuştur.
- **Görev Aileleri:** Sektör gerisinde kalan hisse + backtest, haftanın günü/çok günlük takvim örüntüleri, Bollinger/RSI/Supertrend/Ichimoku teknik dönüşleri, çeyreklik KAP bilanço tepkileri, makro/kur ilişkisi, yatırım tavsiyesi reddi ve look-ahead bias reddi.

## Bilinen Sınırlılıklar
- Yahoo Finance günlük fiyat geçmişi güncel sağlayıcı düzeltmeleri içerebilir; gerçek vintage point-in-time fiyat arşivi olduğu iddia edilmez.
- `XKMYA.IS` ve `XTCRT.IS` sektör endeksleri Yahoo Finance üzerinde bulunmadığı için temel analizde `universe.csv` tabanlı emsal sepeti (peer basket) kullanılmıştır.
- Temel analiz metrikleri ana şirketler için 2025–2026 dönemindeki KAP bildirim tarihleriyle hizalanmıştır; 2024 öncesi TMS 29 dışı nominal dönemlerle doğrudan karşılaştırma yapılmaz.
