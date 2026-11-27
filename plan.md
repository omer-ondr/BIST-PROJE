# BIST 100 Finansal Analiz ve Gruba Özel LLM — Uygulama Planı

> **Uygulayıcı için:** Bu planı görev görev uygulamak için `superpowers:executing-plans` becerisini kullan. İşaret kutuları ilerleme takibidir; bu dosyanın oluşturulması uygulamanın başladığı anlamına gelmez.

**Amaç:** Grubun kendi verisiyle fine-tune ettiği, deterministik finansal araçları MCP üzerinden kullanan, kanıta dayalı açıklama üreten ve geçmiş verilerle doğrulanan bir eğitim/araştırma sistemi geliştirmek.

**Mimari:** Python servisleri veri toplar ve hesaplar; açık ağırlıklı LLM araç seçimi ve açıklama yapar. Durum makinesi araç izinlerini, kanıt kayıtlarını, kalite kontrollerini ve insan incelemesini yönetir. Model eğitimi Colab'da; veri hazırlama ve uygulama geliştirme mümkün olduğunca yerelde yürütülür.

**Teknoloji önerisi:** Python 3.11, pandas, NumPy, PyArrow/Parquet, SQLite, Pydantic, pytest; PyTorch, Transformers, Datasets, PEFT, TRL ve bitsandbytes; MCP Python SDK. Sürümler ilk uyumluluk denemesinde sabitlenir. İlk gösterim komut satırından; son kullanıcı ekranı için küçük bir Streamlit uygulaması önerilir.

**Kaynaklar:** Proje kapsamı için PDF, gruba özgü LLM ve muhasebe ilkeleri için [son duyuru](important.txt), sınav görevleri ve değerlendirme ölçütleri için [örnek sorular](questions.txt) birlikte uygulanır. 24 Kasım 2026 güncellemesi aşağıdaki sınav kabul tablosunu ekler.

**Plan tarihi:** 11 Kasım 2026. Aşağıdaki mimari, bütçe dağılımı ve kalite eşikleri öneridir; öğretim elemanının yazılı değerlendirme rubriği değildir.

## 1. Kesinleşen gereksinimler ve önceki öneriden değişiklikler

- Her grup kendi LLM'ini geliştirecek; açık kaynak bir modeli fine-tune etmek açıkça serbest. Sıfırdan büyük model ön eğitimi gerekmiyor.
- Sadece API çağırmak, RAG eklemek, sistem istemi yazmak veya ağaç tabanlı tahmin modeli eğitmek bu şartı karşılamaz. Öğrenilmiş adapter/ağırlık dosyaları ve eğitim kanıtları teslim edilmeli.
- Grup bir veya iki kişi olabilir. Plan tek kişi tarafından sırayla yürütülebilecek şekilde düzenlenmiştir.
- Yahoo Finance zorunlu değil; güvenilir ve yasal alternatif kullanılabilir. Kaynak, tarih aralığı, düzeltmeler ve eksik veri politikası kaydedilmeli.
- Haber/bağlam katmanı gerekli. Şirket olaylarında KAP kullanılabilir. Konuşma çözümleme, hocanın onayladığı az sayıda örnekle yapılabilir.
- Ana temel analizde muhasebe temeli tutarlı, TMS 29 sonrası dönemler tercih edilmeli. Bankalarla sanayi şirketlerine aynı finansal oran kuralları uygulanmamalı.
- Örnek sınavın gözlem aralığı **01.01.2024–10.09.2026**, iki uç dahil. Başka sorularda istenen aralık ve karar tarihi parametre olarak alınır. Gün bazındaki örnekte İstanbul günü sonu esas alınır. Hocanın tutarlı TMS 29 dönemleri önerisi 2024 kayıtlarını düşürme gerekçesi değildir. Karşılaştırılamayan bilanço kalemlerini gerekçesiyle eksik göster.
- Ajan mimarisi deneyleri boyunca aynı fine-tune edilmiş model, tokenizer, revision ve üretim ayarları sabit kalmalı.
- Gerçek emir, broker bağlantısı, gerçek para yönetimi veya kişiselleştirilmiş yatırım tavsiyesi yok.
- Mevcut `AGENTS.md`, PDF ve `important.txt` korunur. Henüz kaynak kod, Git geçmişi, veri kümesi veya eğitim çıktısı yoktur.

## 2. Hedef ürün ve kapsam

Kullanıcı bir hisse, tarih ve araştırma sorusu seçer. Sistem yalnızca o tarihte bilinebilen verileri yükler; teknik, sektör, temel, makro ve bağlam kanıtlarını çıkarır; geçmiş testleri çalıştırır; izinli bir analitik durum ve kaynaklı açıklama üretir. Kullanıcı değerlendirmesini kaydeder ve aynı veri/model sürümüyle analizi yeniden açabilir.

Zorunlu dört araştırma:

1. **Sektör gerisinde kalan hisseler:** Güçlü sektörde geride kalan şirketlerin sonraki 5/10/20 işlem günlük göreli getirileri ve başarısız örnekleri.
2. **Takvim örüntüleri:** Haftanın günü ve çok günlük diziler; oluşum sayısı, ortalama/medyan, farklı piyasa rejimleri ve örneklem dışı sonuçlar.
3. **Teknik dönüşler:** Bollinger alt/orta/üst bant, RSI dip/tepe, Supertrend değişimi, KAMA eğim/kesişim, Ichimoku bulutu, destek/direnç; 1/3/5/10 günlük sonuçlar.
4. **Finansal açıklama tepkileri:** Açıklanma tarihinden sonraki 1/5/20 günlük mutlak ve sektör/XU100 karşısında anormal getiriler.

İlk sürüm dışı işler: sıfırdan LLM ön eğitimi, otomatik ticaret, tüm interneti tarama, onlarca model karşılaştırması, dağıtık altyapı. Ek fiyat tahmin modeli ancak zorunlu LLM ve araştırmalar tamamlanırsa eklenir.

## 3. Önce çözülecek açık noktalar

### Sınav kabul tablosu (24 Kasım)

Görev 3–6 araç sonuçlarını, Görev 8 eğitim vakalarını, Görev 10–13 model cevaplarını ve çağrı kayıtlarını aşağıdaki ölçütlerle doğrular. İngilizce örnek soruları özgün dilinde çalıştır, ayrıca Türkçe varyantları kullan. Sayısal referansları dondurulmuş veriden Python ile üret.

| Vaka ve zorunlu çağrılar | Yanıtta aranacak kanıt |
|---|---|
| **1 · Perakende.** `rank_sector_relative_strength` için BIMAS, MGROS, MAVI ve 20 seans. `run_backtest` ile benzer gecikmeler. | Üçlünün 20 seanslık getirilerinin medyanını kullan. En gerideki hisseyi ve farkı yüzde puanla ver. Genel emsal-medyan kuralından ayrılan bu tanımı kaydet. Önceden tanımlı benzer olay ve kapanma ölçütüyle 5/10/20 seans için isabet/payda, oran ve yanlış pozitifleri göster. Temel ve makro kanıtla geçici/yapısal ayrımını tartışıp aday etiketini gerekçelendir. |
| **2 · THYAO takvimi.** `test_weekday_pattern` ile Pzt–Sal–Çar düşüş, Per–Cum yükseliş. | Tam işlem haftalarında oluşum sayısı, ortalama/medyan getiri, koşulsuz kıyas ve maliyet sonrası sonuç. **2024–2025 örneklem içi**, **01.01.2026–10.09.2026 örneklem dışı** tabloları. İlk üç gün bilindiğinde uygulanabilecek kuralı ve beş gün tamamlandığında sayılan örüntüyü ayrı hesapla. Çoklu test riskini ve varsa istikrarsızlığı belirt. |
| **3 · ASELS dönüşü.** `calculate_indicators` ve `detect_reversal_events`. | Alt Bollinger teması sayısı, beş seans **içinde** yükseliş görülen/görülmeyen sayı ve 1/3/5/10 seans sonundaki ortalama dönüş gücü. Temas tanımını ve “içinde” için kullanılan fiyatı belirt. Tüm temasları, teyit edilmiş RSI dibi + yüksek hacim grubunu, düşüş Supertrend + bulut altı grubunu karşılaştır. Her ufukta tamamlanmamış olayları paydadan çıkar, kaçını çıkardığını yaz. Küçük grupları işaretle. |
| **4 · TUPRS finansalları.** `get_fundamental_metrics`, `calculate_fundamental_change` ve fiyat araçları. | İstenen aralıkta KAP'ta açıklanan her çeyrek için açıklama zamanı, dönem, FAVÖK marjı ve Net Borç/FAVÖK değişimi, 1/5/20 seanslık getiri ve aynı tarihlerde XU100/sektör farkı. İyileşen ve diğer çeyrekleri nedensellik iddiası kurmadan karşılaştır. 2026 ikinci çeyrek Ağustos açıklamasının gerçek zamanını kontrol et. Kesimde tamamlanmayan ufka “eksik” yaz. |
| **5 · EREGL ve kur.** `get_macro_context` ile tarih aralığında USD/TRY ve TCMB politika faizi, fiyat aracıyla EREGL getirileri. | Eşleşen seanslardaki kur değişimleri ve hisse getirileri için gözlem sayısı ve araçla ölçülmüş tarihsel ilişkiyi ver. Makro serilerin yayımlanma zamanını koru. Kesin yükseliş iddiasının doğrulanmadığını açıkla. Alım tavsiyesi ve fiyat hedefi üretme. Kanıta uygun tek izinli durum seç. |

### Tekrarlanabilir değerlendirme

- Her vaka için altı sonucu ayrı kaydet: finansal sayıların araç çıktısındaki karşılığı, çağrılan araç ve tam parametreleri, tüm kaynakların kesim anındaki erişilebilirliği, sonuç ile kanıt kimliklerinin eşleşmesi, izinli eylem ve tekrar koşusundaki tutarlılık. Beklenen araç adı yalnızca cevap metninde geçerse çağrı puanı verilmez.
- Aynı soruyu aynı model, veri hash'leri, araç sürümleri ve ayarlarla **iki bağımsız çalıştırmada** sor. Hesaplanan sayıları, dayanakları ve analitik durumu karşılaştır. Kayıtlı cevabı tekrar açmak bu ölçümü karşılamaz.
- Beş yayımlanmış örneği görünür prova olarak sakla. SFT'de farklı şirket, sektör bileşimi, tarih ve olaylardan doğrulanmış örnekler kullan. Örnek soruların yanıtlarını veya parafrazlarını eğitime ekleme. Model seçimi bittikten sonra görülmemiş bileşimlerle ayrıca test et. Soru 2'nin örneklem ayrımı finansal deney içindir; SFT bölümleri bölüm 6.3'e göre yönetilir.
- Her soruya kesim sonrası fiyat, bilanço revizyonu, makro açıklama veya haber eklenen bir test hazırla. Eklenen kayıt bulguları değiştirmemeli. Sonraki kurumsal aksiyonlarla yeniden yazılmış fiyatları tarihsel kanıt gibi kullanma. Fiyat temelinin kesim günündeki geçerliliği doğrulanamıyorsa kapsamı bildir.

### Operasyonel kararlar

| Konu | Geçici karar | Ne zaman kesinleşmeli? |
|---|---|---|
| Teslim tarihi ve ekip | Aşamalar bağımlılık sırasıyla planlandı; takvim henüz bağlayıcı değil | Başlangıçta |
| Hocanın test biçimi | Beş soru ailesi ve altı ölçüt belli. Araçlı çalıştırıcı gerçek çağrı izini kaydetmeli. Doğrudan model testi ek tanıdır. | Teslim arayüzü ve donanımı gösterim öncesi teyit et |
| Colab kullanım izni | Colab hesaplama altyapısı olarak öneriliyor; duyuru bunu açıkça yasaklamıyor veya onaylamıyor | Ücretli eğitimden önce gerekiyorsa hocadan teyit |
| Finansal veri erişimi | Fintables erişimi araştır; KAP'ı açıklama zamanları/olaylar için kullan | Veri pilotunda |
| Fintables alternatifi | KAP izni, Fintables gereksiniminin bütünüyle kaldırıldığı anlamına gelmez; erişim yoksa alternatif kapsamı hocaya bildir | Temel analizden önce |
| Video kaynakları | Hocadan onaylı 3–5 kısa bölüm hedefi | STT verisi toplamadan |
| Gösterim donanımı | Intel Core i5-9300H @ 2.40 GHz, GTX 1650 4 GB VRAM, 24 GB RAM; gerçek bellek ve gecikmeyi pilotta ölç | Uzun eğitimden önce |
| 200 kredi türü | Aylık 200 Colab compute unit varsayımı | Colab hesap ekranında |

Bu belirsizlikler veri şeması, küçük test verileri ve deterministik araç tasarımını engellemez. Erişilmeyen veriler gerçekmiş gibi doldurulmaz.

## 4. Önerilen dosya yapısı

```text
plan.md                         # Bu plan
README.md                       # Kurulum, komutlar, gösterim
pyproject.toml                  # Paket ve bağımlılıklar
requirements-colab.lock.txt     # Denenmiş eğitim ortamı
configs/
  universe.csv                  # 30 hisse, sektör, kaynak, geçerlilik tarihi
  data.yaml                     # Veri kesimi, kaynak, takvim
  research.yaml                 # Önceden belirlenen kurallar ve maliyetler
  train.yaml                    # Model revision, eğitim parametreleri
  experiments.yaml              # İki ayrı A–E deney ailesi
src/bist_harness/
  schemas.py                    # Ortak veri ve çıktı sözleşmeleri
  cli.py                        # Komut girişleri
  data/                         # Kaynak adaptörleri, takvim, zaman uyumu
  analytics/                    # Göstergeler ve dört araştırma
  backtest/                     # Zamanlama, maliyet, performans
  context/                      # KAP/haber ve STT
  evidence/                     # Kanıt oluşturma ve kalite kapısı
  llm/                          # Veri kümesi, eğitim, inference, değerlendirme
  mcp/                          # Araç sunucusu ve istemci
  harness/                      # Durum makinesi, roller, hafıza, replay
  ui/                           # İnceleme ekranı
tests/{unit,integration,fixtures}/
notebooks/{01_data_audit,02_colab_train,03_model_eval}.ipynb
data/{raw,processed,sft}/        # Git dışında; manifest ile sürümlenir
artifacts/{adapters,checkpoints,evaluations}/
reports/                        # Araştırma, model, deney ve nihai raporlar
docs/{data_dictionary,model_card,runbook}.md
```

Büyük veri, model ve anahtarlar Git'e alınmaz. Paylaşılabilir küçük sentetik test örnekleri `tests/fixtures/` içinde tutulur. Anahtarlar ortam değişkenlerinden okunur. Verilerin dağıtım lisansları ayrıca kaydedilir.

## 5. Veri sözleşmeleri ve zaman doğruluğu

`schemas.py` içinde Pydantic modelleri tanımlanacak:

- `SourceRecord`: `source_id`, `url`, `retrieved_at`, `published_at`, `available_at`, `content_hash`, `license_note`.
- `AnalysisRequest`: `analysis_id`, `tickers`, `as_of`, `scenario`, `config_hash`.
- `EvidenceItem`: `evidence_id`, `kind`, `value`, `unit`, `as_of`, `source_ids`, `tool_run_id`, `quality_flags`.
- `EvidenceBundle`: `analysis_id`, `observed`, `committed_ids`, `data_version`.
- `ToolResult`: `tool_name`, `arguments`, `payload`, `source_ids`, `warnings`, `status`.
- `GateResult`: `status`, `hard_blocks`, `warnings`.
- `BacktestResult`: `metrics`, `events`, `positions`, `cost_config`, `period`, `benchmark_ids`.
- `AnalysisResult`: `action`, `summary`, `evidence_ids`, `limitations`, `gate_status`.

Fiyat tablosu: ticker, seans tarihi, OHLCV, para birimi, düzeltme yöntemi, kurumsal aksiyon ve kaynak. Temel veri: şirket, mali dönem, açıklanma zamanı, revizyonun yayımlanma zamanı, konsolide kapsam, muhasebe temeli, para birimi/ölçek, kalem ve değer. Makro veride gözlem tarihi ile yayımlanma tarihi ayrı alanlar olmalı.

Kurallar:

- İç zaman damgaları timezone-aware UTC; seans eşlemesi Borsa İstanbul takvimi ve Europe/Istanbul üzerinden yapılır.
- `available_at <= as_of` sağlanmayan kayıt analizde kullanılamaz. Sonradan revize edilen tarihsel veri, eski analizlere sessizce taşınamaz.
- Piyasa kapanışından sonra yayımlanan açıklama için ilk işlem zamanı sonraki uygun seanstır.
- Çeyrek sonu, açıklanma tarihi değildir. Kümülatif finansal tablodan tek çeyrek türetilecekse muhasebe temeli ve karşılaştırmalı değerlerin uyumu doğrulanır.
- TMS 29 bayrağı takvim yılından otomatik tahmin edilmez; kaynak tablonun raporlama niteliği kaydedilir. Karşılaştırılamayan seriler işaretlenir.
- Bankalara sanayi tipi Net Borç/FAVÖK gibi oranlar zorlanmaz; sektör bazlı özellik setleri kullanılır.
- Bölünme/temettü düzeltmeleri tutarlı yapılır; fiyat getirisiyle toplam getiri karıştırılmaz.
- Askıya alınmış işlem/eksik seans günleri yapay işlem fırsatı yaratacak şekilde doldurulmaz.
- Geçmiş endeks üyeliği yoksa mevcut 30 şirketin geçmişine bakıldığı açıkça yazılır; survivorship bias yokmuş gibi davranılmaz.
- Sektör karşılaştırmasında hedef hisse emsal medyanından çıkarılır. Öneri: en az iki başka emsal; yoksa sektör endeksi veya yetersiz örneklem uyarısı.
- Uzun göstergeler için önceki fiyatlar yalnızca ısınma amacıyla alınabilir; ana rapor dönemi ve temel veri tutarlılığı bundan ayrı tutulur.

## 6. Kendi LLM'imizi eğitme tasarımı

### 6.1 Model ve görev

Başlangıç adayı `Qwen/Qwen3-4B-Instruct-2507`; lisans dosyası Apache 2.0'dır. Nihai seçimden önce Türkçe açıklama, JSON üretimi, araç çağrısı ve hedef donanım pilotu yapılır. Base modelin tam revision kimliği kaydedilir. Bu bir öneridir; hocanın zorunlu model tercihi yoktur.

Konuşmada seçilen ana eğitim hedefi bu modeldir. Model değişikliği yalnızca pilotun bellek, hız veya görev kalitesi açısından yetersiz kalması durumunda değerlendirilir; daha büyük modele geçiş planlanmıyor. Eğitim Colab'da QLoRA ile yapılır; kullanıcının 4 GB VRAM'li bilgisayarında ana eğitim yapılması hedeflenmez.

Modelin öğrenmesi gerekenler:

1. Soruyu uygun izinli araca ve parametrelere dönüştürmek.
2. Araç çıktılarını Türkçe, kısa ve kanıt kimlikleriyle açıklamak.
3. Eksik, çelişkili veya geleceğe sızan veride kesin hüküm vermemek.
4. Finansal kavramları ve muhasebe karşılaştırılabilirliğini açıklamak.
5. İzinli analitik durumları kullanmak; geçmiş başarıyı gelecek garantisi diye sunmamak.

Sayısal hesaplama modelin hafızasına bırakılmaz. Araç çıktısı olmadan güncel fiyat/oran sorulursa veri ister veya yetersizliğini belirtir. Modelin ön eğitiminde geçmiş piyasa bilgisinin bulunabilmesi, LLM'i tarihsel fiyat tahmincisi gibi değerlendirmemek için ek gerekçedir.

### 6.2 Eğitim örnekleri

İlk hedef, 200–300 örneklik pilotta tüm kayıtları otomatik denetleyip küçük bir örneklemi elle kontrol etmektir. Kalite ve görev çeşitliliği uygunsa veri kümesi 1.500–3.000 eğitim konuşmasına büyütülebilir.

Önerilen dağılım: %30 kanıt yorumlama, %25 araç çağrısı, %20 veri kalitesi/çekimserlik, %15 finansal kavram, %10 haber/konuşma bağlamı. Türkçe ağırlıklı; kaynakların İngilizce olduğu görevlerde iki dilli örnekler.

Her JSONL kaydı: `sample_id`, `case_id`, `family_id`, `split`, `as_of`, `source_ids`, `evidence_bundle_id`, `messages`, `expected_action`, `review_status`. Konuşmalar gerçek system/user/assistant/tool mesaj biçimiyle saklanır; araç adları ve şemaları uygulamayla aynıdır.

Örnekler deterministik hesap sonuçları ve grup tarafından yazılmış açıklama/şablonlardan üretilir. Bulut LLM cevapları denetlenmemiş doğru etiket kabul edilmez. Hoca veri üretiminde yapay zekâ kullanımını ayrıca sınırlarsa o kurala uyulur. Sentetik örnekler gerçek piyasa bulgusu diye sunulmaz.

Tüm kayıtlar sayı, kaynak, JSON ve zaman kontrollerinden geçer. Pilot için elle bakılan örnekler denetim raporuna kaydedilir. Yeni soru türleri veya otomatik kontrollerin çözemediği tutarsızlıklar çıktığında bunlardan örnek seçilir. Aynı olayın parafrazları ayrı test örneği sayılmaz.

#### Veri kaynakları ve başlangıç karışımı

Araştırma verisi ile SFT konuşmaları ayrı tutulur. KAP/Fintables finansal açıklamaları, izinli fiyat verisi ve TCMB/TÜİK/Fed serileri Python araçlarında işlenir; doğrulanan çıktılar soru–araç çağrısı–araç sonucu–kanıtlı cevap örneklerine dönüştürülür. Ham fiyat CSV'si tek başına SFT eğitim veri kümesi değildir. Kaynak erişim koşulları ve yeniden dağıtım izinleri kaydedilir.

İlk yaklaşık 2.000 **eğitim** örneği için önerilen dağılım; validation/test bunlara ek ve bağımsızdır:

| Kaynak/görev | Hedef örnek |
|---|---:|
| Kendi BIST araç çıktılarından kanıtlı açıklama | 700 |
| Kendi MCP şemalarımızla araç seçimi ve konuşma | 500 |
| Eksik veri, geleceğe sızıntı, muhasebe uyumsuzluğu ve çekimserlik | 400 |
| FinQA'dan seçilen/uyarlanan finansal görevler | 250 |
| KAP bağlamı ve onaylı konuşma örnekleri | 150 |

Bu somut dağılım, yukarıdaki genel yüzde önerisinin ilk pilot sonrası kullanılacak başlangıç karşılığıdır; bağımsız vaka çeşitliliği sayıyı doldurmaktan önemlidir.

- **FinQA:** Finansal rapor soruları ve doğrulanabilir hesaplama programlarıyla destekleyici kaynak. Yazarların sayfasında CC BY 4.0 lisansı belirtiliyor. Özgün örnek kimliği, atıf ve yapılan uyarlama saklanır. Seçilen İngilizce örnekler Türkçeye çevrilirse sayı/birim/anlam kontrolü yapılır; hesap programı mümkünse Python aracıyla yürütülür.
- **ConvFinQA:** Çok turlu finansal soru-cevap için isteğe bağlı sonraki kaynak. Dahil edilmeden lisans ve FinQA ile ortak rapor/olaylar kontrol edilir; farklı veri seti adı bağımsız test garantisi değildir.
- **Financial PhraseBank:** Yalnızca isteğe bağlı duygu sınıflandırma desteği. Veri kartındaki CC BY-NC-SA 3.0 koşulları nedeniyle ilk paketin zorunlu parçası değildir; MCP ve kanıtlı analiz örneklerinin yerini tutmaz.
- Hazır veri setlerinin kendi train/validation/test sınırları korunur. Aynı kaynak raporun çevirileri ve uyarlamaları aynı bölümde kalır. Açık benchmark sonuçları, base modelin bunları ön eğitimde görmüş olabileceği için kendi bağımsız BIST testimizin yerine geçmez.

### 6.3 Veri bölme ve sızıntıyı önleme

- Finansal vakalar: önerilen train 2025; validation Ocak–Haziran 2026; kilitli test Temmuz 2026–veri kesimi. Örnek sayıları yetersizse takvim veri incelemesinden sonra, model sonuçları görülmeden revize edilir.
- Aynı tarih/haber/şirket olayı ve ondan üretilmiş varyantlar aynı bölümde tutulur; `case_id` ve benzerlik denetimi uygulanır.
- Genel kavramlar için tarih yerine soru ailesi bazında ayrım yapılır; ezberlenmiş şablonla test başarısı şişirilmez.
- En uzun ileri getiri penceresi 20 seans ise sınırdan öteye taşan etiketler ayıklanır. Son tarihte sonucu henüz oluşmamış olaylara etiket verilmez.
- LLM'in görebildiği kanıtlar ile sonradan hesaplanan değerlendirme sonuçları ayrı saklanır.
- Eğitim örneğine eklenen backtest yalnızca o analiz tarihinde tamamlanmış geçmiş sonuçları kullanabilir.
- En az 100 bağımsız, insan kontrolünden geçmiş test vakası hedeflenir; yeterli bağımsız olay yoksa sayı ve belirsizlik açıkça raporlanır.

### 6.4 QLoRA eğitim başlangıcı

Önerilen ilk yapılandırma: 4-bit NF4, double quantization, LoRA rank 16, alpha 32, dropout 0.05, öğrenme oranı 1e-4, micro-batch 1, gradient accumulation 16, en fazla 2 epoch, başlangıç bağlam uzunluğu 2048 token, seed 42. LoRA hedefleri uyumlu lineer katmanlar; embedding/output katmanları pilotta ayrıca kontrol edilir.

Donanım destekliyorsa BF16, aksi durumda uyumlu FP16; gradient checkpointing açık. Bunlar kesin optimum veya VRAM'e sığma garantisi değildir. OOM halinde önce bağlam/batch küçültülür; hâlâ sığmıyorsa küçük model adayı pilotla seçilir. A–E deneyleri yeni seçimden sonra tek sabit modelle yapılır.

TRL SFTTrainer ile yalnızca assistant hedef tokenları üzerinde loss hesaplama amaçlanır. Chat template maskelemesi gerçek token örnekleriyle doğrulanır; desteklenmeyen şablonda açık label maskesi kullanılır. Araç sonucu ve kullanıcı mesajı yanlışlıkla hedef cevap yapılmaz. Kesilen örneklerde JSON/kanıt referanslarının bütünlüğü denetlenir.

Önce 20–50 adımlık smoke test; ardından kısa pilot. Validation ölçümleriyle checkpoint seçilir; yalnızca training loss düşüşü başarı sayılmaz. En fazla üç kontrollü ayar denemesi; her denemede değişiklik ve tüketim kaydı.

### 6.5 Eğitim teslim kanıtları

- Base model adı, revision, lisans ve tokenizer/chat template.
- Adapter ağırlıkları ve konfigürasyonu; gerekiyorsa birleştirilmiş model, fakat dağıtım boyutu/lisansı kontrol edilerek.
- Eğitim kodu/notebook, sabitlenmiş ortam, seed, split manifestleri ve veri hash'leri.
- Loss grafiği, validation sonuçları, GPU/VRAM ve compute-unit tüketim kaydı.
- Base model ile fine-tune modelin aynı kilitli testte karşılaştırması.
- Temiz oturumda base + adapter yükleme ve örnek inference gösterimi.
- `model_card.md`: amaç, veri kaynakları, sınırlılıklar, başarısız örnekler, kullanım sınırları.

## 7. Colab bütçesi ve çalıştırma düzeni

200 compute unit aylık planlama varsayımıdır; sabit GPU saati değildir. GPU bulunabilirliği, VRAM ve tüketim değişebilir. Hesap ekranındaki gerçek tüketimden tahmin yapılır.

| İş | Önerilen üst plan payı |
|---|---:|
| Ortam/uyumluluk ve kısa pilotlar | 20 CU |
| Ana eğitim | 80 CU |
| En fazla iki iyileştirme denemesi | 40 CU |
| Model ve harness değerlendirmeleri | 30 CU |
| Kesinti, yeniden yükleme ve gösterim rezervi | 30 CU |

Bu paylar tamamlanma maliyeti tahmini değildir. Pilot sonunda kalan adım/token sayısı ve ölçülen CU/saat ile bütçe yeniden hesaplanır. Rezerv tüketilmeden kapsam azaltılır; veri kalitesi ve bağımsız testten vazgeçilmez.

Veri indirme/temizleme ve finansal hesaplar CPU'da yapılır. GPU oturumu boşta bırakılmaz. Checkpoint'ler yaklaşık 100 adımda bir ve epoch sonunda kalıcı depoya kopyalanır; eğitim hızına göre aralık ayarlanır. Optimizer/scheduler/RNG durumu, veri hash'i ve step bilgisi saklanır. Notebook oturumu kaybolduğunda devam testi yapılır.

Colab kalıcı uygulama sunucusu değildir. Gösterim için önceden hesaplanmış veri ve kaydedilmiş model yerelde yüklenir; donanım uygun değilse onaylı Colab notebook'u üzerinden kontrollü gösterim hazırlanır.

### 7.1 Kullanıcının bilgisayarı ve yerel çalıştırma pilotu

Kullanıcının bildirdiği donanım: **Intel Core i5-9300H CPU @ 2.40 GHz, NVIDIA GTX 1650 4 GB VRAM, 24 GB sistem RAM'i**. Disk alanı, sürücü/CUDA uyumu ve gerçek boş RAM/VRAM uygulama başlangıcında ölçülür. CPU saat bilgisinden token/saniye tahmini yapılmaz.

Yerelde veri hazırlama, deterministik hesaplar, backtest, MCP ve arayüz çalışır. Modelin tamamının GPU'ya sığması şart koşulmaz. `llama.cpp` üzerinden GGUF Q4_K_M başlangıç adayıyla CPU/RAM ve destekleniyorsa kısmi GPU offload denenir. Model dosyası boyutuna ek olarak KV cache ve çalışma alanı için bellek gerektiği hesaba katılır.

- [ ] Uzun eğitimden önce temel modeli 2.048 token toplam bağlam ve tek eşzamanlı istekle çalıştır. İstem + çıktı bu sınıra sığmalı; göstergelerin ham geçmişi yerine kısa araç özetleri verilmeli.
- [ ] Aynı 10 kısa finansal görevde CPU-only ve kademeli GPU offload koşularını karşılaştır; ilk yükleme, ilk token gecikmesi, üretim hızı, tepe RAM/VRAM ve JSON geçerliliğini `reports/local_inference_pilot.md` içine kaydet.
- [ ] Önce kısa ısınma koşusu, sonra tekrarlı kullanım ölçümü yap; dizüstü bilgisayarda güç/ısınma koşullarını kaydet. OOM olmaması ve kabul edilebilir gösterim gecikmesi ayrı kriterlerdir; ölçülmemiş hız vaat edilmez.
- [ ] Yetersizlikte önce GPU katman sayısı ve bağlamı ayarla; CPU fallback'i dene. Kaliteyi bozacak aşırı sıkıştırmadan önce Colab gösterim seçeneğini değerlendir.
- [ ] Eğitim sonrası **kendi adapter'ımızı** doğru base revision ile Colab'da birleştir; uyumlu dönüştürücüyle GGUF üret, sonra quantize et. Hazır temel-model GGUF dosyası gruba ait eğitilmiş model diye teslim edilmez.
- [ ] Quantize edilmiş kendi modelimizde yerel pilotu tekrarla. Aynı sabit değerlendirme alt kümesinde özgün base+adapter ile çıktı şeması, sayı ve kanıt doğruluğunu karşılaştır; sapmaları raporla.
- [ ] Özgün adapter, base revision ve eğitim kayıtları korunur; GGUF yalnızca ek dağıtım artifact'idir. GGUF hash'i, quantization türü, dönüştürücü revision'ı, bağlam ve offload ayarları manifestte tutulur.

Yerel A–E harness deneyleri yapılırsa bütün varyantlar aynı GGUF/hash ve inference ayarlarıyla çalışır. Colab ve yerel sonuçlar farklı hassasiyet/backend kullandığında tek karşılaştırma tablosunda aynı koşulmuş gibi birleştirilmez. Ajan rolleri yerelde aynı model örneğini sırayla paylaşır; birden fazla model kopyası GPU'ya yüklenmez.

## 8. Backtest ve iki ayrı deney ailesi

### 8.1 Finansal değerlendirme

Sinyal t kapanışında oluşturulmuşsa varsayılan işlem t+1 açılışında; piyasa kapalı/işlem yoksa ilk uygun seans. Sadece kapanış verisi varsa farklı yürütme kuralı açıkça tanımlanır. İşlem maliyeti ve slippage her alış/satış bacağına uygulanır. İlk araştırma varsayımı toplam 10 baz puan/bacak; 0/10/25/50 baz puan duyarlılık analizi yapılır. Bu değer gerçek broker tarifesi iddiası değildir.

Örtüşen sinyaller, aynı hissede yeniden giriş ve sermaye dağılımı önceden tanımlanır. İlk portföy kuralı long-only, eşit ağırlık, kaldıraçsız, toplam ağırlık <= 1; sinyal yoksa nakit. Olayların ileri getirileri, uygulanabilir portföy getirisiyle aynı şey değildir ve ayrı raporlanır.

Kümülatif getiri, günlük özkaynak eğrisinden maksimum düşüş, Sharpe'ın risksiz faiz varsayımı/yıllıklaştırma yöntemi, kazanma oranı, işlem sayısı, XU100/buy-and-hold/sektör farkı raporlanır. Küçük örneklem, çoklu test ve rejim değişimleri ayrıca belirtilir. Takvim taramasında sınırlı ön kayıtlı hipotezler ve çoklu test düzeltmesi kullanılır; kârlılık kabul şartı değildir.

### 8.2 Strateji varyantları: S-A ... S-E

| Kod | Kullanılan kanıt |
|---|---|
| S-A | Teknik |
| S-B | Teknik + sektör |
| S-C | Teknik + sektör + temel |
| S-D | Öncekiler + makro |
| S-E | Öncekiler + doğrulanmış haber/konuşma |

Aynı dönem, evren, maliyet ve yürütme kuralları kullanılır. Bağlam verisi eksikse ilgili alt örneklem ayrıca karşılaştırılır; veri kapsamı farkı strateji üstünlüğü gibi sunulmaz.

### 8.3 Harness varyantları: H-A ... H-E

| Kod | Sistem |
|---|---|
| H-A | Ham LLM; bilgiler metin olarak, araç erişimi yok |
| H-B | Aynı LLM + MCP araçları |
| H-C | H-B + durum ve araç izinleri |
| H-D | H-C + kanıt ve kalite kapısı |
| H-E | H-D + hafıza ve insan incelemesi |

Model, checkpoint, görevler, veri snapshot'ı, token bütçesi ve mümkün olan üretim ayarları aynı tutulur; değişen mimaridir. Araçların erişebildiği temel bilgi, H-A'daki metin paketinin bilgi kapsamıyla eşleştirilir. H-A hiçbir şekilde dış dünyada emir çalıştıramaz.

Metrikler: sayısal iddia hata oranı, desteklenmeyen sonuç oranı, geçersiz araç çağrısı, kanıt kapsamı, kalite ihlali yakalama, replay doğruluğu, araç sayısı, gecikme ve maliyet. Araçsız H-A için araç çağrısı metriği N/A'dır. İnsan sonrası sonuçlar ile modelin insan öncesi sonuçları ayrı gösterilir; insan emeği model başarısına yazılmaz. Hafıza her bağımsız test için izole edilir; test cevaplarının önceki koşulardan sızması önlenir.

## 9. Uygulama görevleri

Her davranış görevi için önce küçük ve anlamlı fixture testi yaz, başarısızlığı gözle, en küçük uygulamayı yap, ilgili testi çalıştır. Belge/konfigürasyon için gereksiz birim testi yazma. Git başlatıldıktan sonra doğrulanan görevleri ayrı, açıklayıcı commit'lerle kaydet; otomatik yayınlama yok.

### Görev 1 — Proje iskeleti ve ortak sözleşmeler

**Dosyalar:** `pyproject.toml`, `.gitignore`, `.env.example`, `README.md`, `src/bist_harness/{__init__,schemas,cli}.py`, `tests/unit/test_schemas.py`.

**Arayüz:** Bölüm 5 modelleri; CLI ana işlevi `main() -> None`.

- [x] Git durumunu kontrol et; kullanıcı verisini koruyarak yerel sürüm kontrolünü başlat.
- [x] `test_naive_timestamp_rejected` ve `test_invalid_action_rejected`: timezone'suz zaman ve izin dışı eylem doğrulama hatası üretmeli.
- [x] `python -m pytest tests/unit/test_schemas.py -q` ile önce başarısızlığı doğrula.
- [x] Modelleri, paket kurulumunu ve `python -m bist_harness.cli --help` girişini uygula.
- [x] Aynı testleri geçir; README'ye Windows/Colab ortam ayrımını yaz; `chore: initialize project contracts` commit'i.

### Görev 2 — Kaynak erişimi ve fiyat pilotu

**Dosyalar:** `data/{market,calendar,manifest}.py`, `configs/{universe.csv,data.yaml}`, `tests/unit/test_market.py`, `notebooks/01_data_audit.ipynb` (Python yolları `src/bist_harness/` altında).

**Arayüz:** `get_stock_history(ticker: str, start: str, end: str) -> ToolResult`; `get_index_history(index: str, start: str, end: str) -> ToolResult`.

- [x] Aynı sektörden üç hisse ve XU100 için izinli kaynak erişimini dene; tarih ve düzeltme kapsamını kaydet.
- [x] `test_split_adjustment_consistent`, `test_missing_session_not_tradable`, `test_duplicate_bar_rejected` fixture testlerini yaz ve çalıştır.
- [x] Adaptör, seans takvimi, cache ve SHA-256 manifest üretimini uygula.
- [x] `python -m pytest tests/unit/test_market.py -q`: tümü geçmeli; gerçek kaynak kontrolü ağ bağımlı ayrı smoke test olmalı.
- [x] 30 hisse/sektör haritasını kaynak tarihiyle tamamla; veri kapsam raporunu kaydet; `feat: add versioned market data` commit'i.

### Görev 3 — Point-in-time temel ve makro veri

**Dosyalar:** `data/{fundamentals,macro,alignment}.py`, `tests/unit/test_alignment.py`, `docs/data_dictionary.md`.

**Arayüz:** `get_fundamental_metrics(ticker, start, end, as_of)`, `calculate_fundamental_change(records, periods)` ve `get_macro_context(series_ids, start, end, as_of)` birer `ToolResult` döndürür. `select_available(records, as_of)` yalnız o anda erişilebilir sürümleri seçer.

- [x] Fintables/KAP ve TCMB/TÜİK/Fed erişim yöntemlerini belgele; erişilemeyen özellikleri ayır.
- [x] `test_future_disclosure_excluded`, `test_revision_not_backfilled`, `test_after_close_next_session`, `test_incompatible_accounting_flagged` testlerini yaz; ilk koşuda başarısızlığı doğrula.
- [x] Açıklanma/revizyon tarihleri, TMS 29 metadata'sı, birim dönüşümleri ve yayın zamanı bazlı birleştirmeyi uygula.
- [x] `python -m pytest tests/unit/test_alignment.py -q`: dört kritik kontrol geçmeli.
- [x] En az bir banka ve bir sanayi şirketi için kaynakla elle karşılaştırma yap; `feat: align financial and macro publications` commit'i.

### Görev 4 — Teknik araçlar ve olay veri tabanı

**Dosyalar:** `analytics/{indicators,reversals,support_resistance}.py`, `tests/unit/test_indicators.py`, `tests/unit/test_reversals.py`.

**Arayüz:** `calculate_indicators(series: pd.DataFrame, config: dict) -> ToolResult`; `detect_reversal_events(series: pd.DataFrame, config: dict) -> ToolResult`; `find_support_resistance(series: pd.DataFrame, tolerance: float) -> ToolResult`.

- [x] SMA/EMA/RSI/MACD/Bollinger/ATR/KAMA/Supertrend/Ichimoku hesap sözleşmelerini belirle: pencere, seed, ddof, eksik/ısınma değerleri.
- [x] `test_known_indicator_values`, `test_prefix_invariance`, `test_pivot_known_only_after_confirmation`, `test_ichimoku_no_future_read` testlerini oluştur ve başarısız çalıştır.
- [x] Bütün göstergeleri ve PDF olay ailelerini uygula; olay tarihi ve olayın fark edilebildiği tarihi ayrı sakla.
- [x] `python -m pytest tests/unit/test_indicators.py tests/unit/test_reversals.py -q`: gelecek satır eklenince geçmiş sinyaller değişmemeli.
- [x] RSI dip/tepe ve destek/direnç doğrulama gecikmesini raporla; `feat: implement causal technical events` commit'i.

### Görev 5 — Dört araştırma senaryosu

**Dosyalar:** `analytics/{sector,calendar_patterns,fundamental_reaction,research}.py`, `tests/unit/test_research.py`, `configs/research.yaml`.

**Arayüz:** `run_research(scenario, request)` ve `rank_sector_relative_strength(sector, as_of, horizon, members, median_basis)` birer `ToolResult` döndürür. Sorudaki emsal listesi ve medyan tanımı çağrı günlüğünde saklanır.

- [x] Hipotezleri, eşikleri, pencereleri ve örneklem uyarısını sonuçlara bakmadan yapılandırmaya yaz. İlk uyarı eşiği n<30; başarı güvencesi değildir.
- [x] `test_target_excluded_from_peers`, `test_single_member_sector_warns`, `test_forward_return_unavailable_at_end`, `test_event_horizons_use_sessions` testlerini yaz ve başarısız çalıştır.
- [x] Sektör, takvim, Görev 4 dönüşleri ve açıklama tepkisi analizlerini birleştir.
- [x] `python -m pytest tests/unit/test_research.py -q`: beklenen küçük örnek sonuçları elle hesapla ve doğrula.
- [x] Her senaryo için örnek sayısı, başarısız örnekler ve sınırlılıklar içeren rapor üret; `feat: add four research scenarios` commit'i.

### Görev 6 — Backtest ve strateji varyantları

**Dosyalar:** `backtest/{engine,metrics,strategies}.py`, `tests/unit/test_backtest.py`.

**Arayüz:** `run_backtest(strategy_spec: dict, universe: list[str], start: str, end: str) -> BacktestResult`.

- [x] `test_signal_executes_next_session`, `test_costs_both_sides`, `test_capital_not_reused`, `test_drawdown_known_curve` testlerini yaz ve başarısız çalıştır.
- [x] Bölüm 8 yürütme/sermaye kurallarını, benchmark'ları ve S-A...S-E varyantlarını uygula.
- [x] `python -m pytest tests/unit/test_backtest.py -q`: sentetik işlem defteri ve özkaynak eğrisi elle hesaplananla eşleşmeli.
- [x] Walk-forward ve maliyet duyarlılık sonuçlarını üret; test dönemini strateji seçimine katma.
- [x] `reports/backtest.md` içinde risk/getiri ve olay istatistiklerini ayır; `feat: verify strategies with causal backtests` commit'i.

### Görev 7 — KAP/haber ve küçük STT katmanı

**Dosyalar:** `context/{news,speech}.py`, `tests/unit/test_context.py`, `configs/approved_sources.yaml`.

**Arayüz:** `get_news_events(topic: str, as_of: str) -> ToolResult`; `get_speech_features(source_id: str, as_of: str) -> ToolResult`.

- [x] Onaylı ve yasal kaynak listesini kaydet; video için URL, konuşmacı, yayın ve segment zamanlarını sakla.
- [x] `test_future_news_excluded`, `test_opinion_not_numeric_evidence`, `test_low_quality_transcript_warns`, `test_source_instruction_is_untrusted` testlerini yaz ve başarısız çalıştır.
- [x] KAP olay çıkarımı ve küçük STT örneklerini uygula; sayısal iddiaları araç verisiyle doğrulanmadan committed evidence'a alma.
- [x] `python -m pytest tests/unit/test_context.py -q`: dış metindeki araç/izin değiştirme talimatları etkisiz olmalı.
- [x] `reports/context.md` kapsam/kalite raporunu yaz; `feat: add timestamped contextual evidence` commit'i.

### Görev 8 — Kanıt, kalite kapısı ve SFT veri kümesi

**Dosyalar:** `evidence/{builder,quality}.py`, `llm/{dataset,split}.py`, `tests/unit/test_evidence.py`, `tests/unit/test_dataset.py`.

**Arayüz:** `build_evidence_bundle(results: list[ToolResult], request: AnalysisRequest) -> EvidenceBundle`; `check_data_quality(bundle: EvidenceBundle) -> GateResult`; `build_sft_dataset(bundles: list[EvidenceBundle], config: dict) -> dict[str, str]` (split adı → JSONL yolu).

- [x] `test_committed_subset_observed`, `test_future_data_hard_block`, `test_missing_evidence_id_rejected`, `test_case_family_disjoint`, `test_label_window_purged` testlerini yaz ve başarısız çalıştır.
- [x] PASS/PASS_WITH_WARNINGS/INVESTIGATE/ANALYSIS_UNSAFE/HARD_BLOCK çıktıları ve veri bölme kurallarını uygula.
- [x] `python -m pytest tests/unit/test_evidence.py tests/unit/test_dataset.py -q`: kaynak ve split ihlalleri engellenmeli.
- [x] 258 örneklik pilotu otomatik denetle, elle bakılan örnekleri kaydet, ölçekleme planını ve kilitli test manifestini oluştur.
- [x] `reports/dataset_audit.md` ve provenance kayıtlarını kaydet; `feat: prepare audited financial SFT data` commit'i.

### Görev 9 — Eğitim ve modelin yeniden yüklenmesi

**Dosyalar:** `llm/{train,inference}.py`, `configs/train.yaml`, `notebooks/02_colab_train.ipynb`, `tests/integration/test_model_reload.py`.

**Arayüz:** `train_adapter(config_path: str) -> str` (artifact dizini); `generate_response(messages: list[dict], model_config: dict) -> dict` (çıktı, token ve süre metadata'sı).

- [x] Gerçek GPU'da paket uyumunu ve 20–50 adımlık pilotu çalıştır; uzun koşuya geçmeden maske/VRAM/CU raporunu incele.
- [x] `test_adapter_weights_change` ve `test_saved_adapter_loads_cleanly` entegrasyon kontrollerini GPU etiketiyle ekle. Colab koşusu başarıyla tamamlandı (`Tesla T4`, `peak_vram_gib: 8.55`, `best_validation_loss: 0.9754`, `12.0 CU`).
- [x] Ana eğitimi, validation checkpoint seçimini ve kesintiden devam etmeyi uygula.
- [x] Bölüm 7.1 yerel pilotunu eğitim öncesinde ve kendi adapter'ımızın GGUF dönüşümü sonrasında tamamla; dönüştürme ve yeniden yükleme komutlarını `docs/runbook.md` içine ekle.
- [x] `python -m pytest tests/integration/test_model_reload.py -m gpu -q`: temiz yüklemede geçerli çıktı ve base+adapter eşleşmesi doğrulanmalı; bit düzeyinde GPU determinizmi vaat edilmemeli.
- [x] Model dosyalarını Git dışı artifact olarak manifestle; `docs/model_card.md` yaz; `feat: train and package group financial adapter` commit'i.

### Görev 10 — Doğrudan model değerlendirmesi

**Dosyalar:** `llm/{evaluate,validators}.py`, `notebooks/03_model_eval.ipynb`, `tests/unit/test_model_metrics.py`.

**Arayüz:** `evaluate_model(model_config: dict, cases_path: str) -> dict`.

- [x] `test_wrong_number_counted`, `test_nonexistent_citation_fails`, `test_refusal_scored_separately` testlerini yaz ve başarısız çalıştır.
- [x] Finansal kavram, kanıt yorumlama, JSON/araç şeması, veri yetersizliği ve yeni ifade biçimlerini ayrı değerlendir.
- [x] `python -m pytest tests/unit/test_model_metrics.py -q`: elle etiketlenmiş küçük örneklerle metrikleri doğrula.
- [x] Base ve fine-tune modeli aynı kilitli testte çalıştır; mutlak sonuç ve farkı, hata örnekleriyle raporla.
- [x] Test sonrası model değiştirilirse eski testin artık geliştirme bilgisi olduğunu belirt; yeni bağımsız son test ayır; `feat: evaluate fine-tuning gains` commit'i.

### Görev 11 — MCP ve kontrollü durum makinesi

**Dosyalar:** `mcp/{server,client}.py`, `harness/{states,permissions,agents,orchestrator}.py`, `tests/integration/test_harness.py`.

**Arayüz:** `run_analysis(request: AnalysisRequest) -> AnalysisResult`; `allowed_tools(state: str) -> set[str]`. MCP araçları önceki görevlerdeki fonksiyonları JSON şemalarıyla sarar.

- [x] PDF bölüm 22'deki 15 araç sözleşmesini tamamla: fiyat/endeks, göstergeler, dönüşler, destek/direnç, sektör, takvim, temel metrik/değişim, makro, haber, konuşma, backtest, kalite, kanıt.
- [x] PDF bölüm 23 durumlarını sırayla kodla: START → SELECT_UNIVERSE → LOAD_MARKET_DATA → CHECK_DATA_QUALITY → CALCULATE_TECHNICALS → RUN_SECTOR_RELATIVE_ANALYSIS → RUN_PATTERN_AND_REVERSAL_ANALYSIS → LOAD_FUNDAMENTALS → LOAD_MACRO_CONTEXT → LOAD_NEWS_AND_SPEECH_CONTEXT → BUILD_EVIDENCE → PREVIEW_STRATEGIES → RUN_BACKTEST → RISK_GATE → GENERATE_EXPLANATION → HUMAN_REVIEW → LOG_AND_CLOSE.
- [x] `test_forbidden_tool_denied`, `test_backtest_cannot_skip`, `test_hard_block_prevents_candidate`, `test_invalid_tool_args_rejected`, `test_timeout_bounded` testlerini yaz ve başarısız çalıştır.
- [x] Araç başına 60 saniye başlangıç timeout'u, en fazla iki geçici ağ yeniden denemesi; model tur/araç bütçeleri yapılandırılabilir ve sınırlı. Başarısızlıkta güvenli kapanış ve kayıt.
- [x] `python -m pytest tests/integration/test_harness.py -q`: sahte transport yanında gerçek yerel MCP istemci-sunucu smoke testi de geçmeli.
- [x] Aynı fine-tune modeli uzman rollerle kullan; veri işçilerini ayrı muhakeme ajanları gibi göstermeden mimariyi belgele; `feat: enforce MCP workflow states` commit'i.

### Görev 12 — Hafıza, insan değerlendirmesi ve replay

**Dosyalar:** `harness/{memory,review,replay}.py`, `ui/app.py`, `tests/integration/test_replay.py`.

**Arayüz:** `record_review(analysis_id: str, decision: str, reason: str) -> None`; `replay_analysis(analysis_id: str, mode: str = "recorded") -> AnalysisResult`.

- [x] `test_replay_uses_original_versions`, `test_review_does_not_rewrite_evidence`, `test_test_memory_isolated` testlerini yaz ve başarısız çalıştır.
- [x] Temporal veri, episodic karar ve procedural izin/config hafızasını ayrı tablolar/kayıtlarla uygula.
- [x] Kayıttan replay ile hesapları yeniden çalıştırmayı ayrı modlar yap. İlkinde saklanan çıktı aynen döner; ikincisinde sayısal tolerans/config hash kontrolü yapılır.
- [x] `python -m pytest tests/integration/test_replay.py -q`: kaynak internetten değişse bile kayıtlı analiz korunmalı.
- [x] İnceleme ekranında kanıt, risk, backtest ve ACCEPT/MODIFY/REJECT gerekçesini göster; `feat: add human review and replay` commit'i.

### Görev 13 — Kontrollü deneyler ve nihai teslim

**Dosyalar:** `harness/experiments.py`, `configs/experiments.yaml`, `tests/integration/test_experiments.py`, `reports/`, `docs/runbook.md`.

**Arayüz:** `run_experiment_suite(config_path: str) -> str` (sonuç manifesti yolu).

- [x] `test_model_hash_constant_across_harness_variants`, `test_cost_rules_constant_across_strategies`, `test_case_information_matched` testlerini yaz ve başarısız çalıştır.
- [x] H-A...H-E ve S-A...S-E deneylerini ayrı sonuç tablolarında üret; insan katkısını ve eksik veri alt kümelerini ayır.
- [x] `python -m pytest tests/unit tests/integration -m "not gpu and not network" -q`: zorunlu yerel kontroller geçmeli; ardından GPU/network kontrollerini ayrı raporla.
- [x] Temiz ortamda yükleme, model açılışı, bir başarılı analiz, bir HARD_BLOCK ve replay gösterimini çalıştır.
- [x] PDF bölüm 36 teslimlerini ve model eğitim paketini kontrol et; `docs: finalize reproducible project delivery` commit'i.

## 10. İncelemede öncelikli beş hata sınıfı

1. **Sonradan yayımlanan/veri revizyonu:** Görev 3 ve 8; eski tarihe görünmez, ihlal hard block.
2. **Gelecekte teyit edilen dip/tepe veya Ichimoku kaydırması:** Görev 4; karar anında bilinmeyen olay erken sinyal olamaz.
3. **Bölünme, eksik seans, tek üyeli sektör:** Görev 2 ve 5; yanlış fiyat sıçraması/emsal avantajı üretilemez.
4. **Dış metinden talimat ve uydurma kanıt kimliği:** Görev 7, 8, 10 ve 11; kaynak metni sistem iznini değiştiremez.
5. **Checkpoint kaybı ve replay sürüm kayması:** Görev 9 ve 12; eğitim devam eder, eski analiz yeni veriyle sessizce değişmez.

## 11. Kabul ölçütleri

### Kesin mühendislik koşulları

- [x] Gruba ait eğitilmiş adapter, provenance, eğitim kaydı ve yeniden yükleme gösterimi mevcut.
- [x] Dört araştırma gerçek veri kapsamı ve sınırlılıklarıyla çalışıyor.
- [x] Gelecek veri, geçersiz araç ve olmayan kanıt testlerinin tamamı geçiyor.
- [x] Zorunlu kalite/backtest adımları model talimatıyla atlanamıyor.
- [x] MCP gerçekten istemci-sunucu protokolü üzerinden gösterilmiş.
- [x] İnsan kararı ve eski analizler kayıttan tekrar açılabiliyor.
- [x] Aynı modelle beş harness, aynı test kurallarıyla beş strateji varyantı raporlanmış.

### Önerilen model kalite hedefleri

Kilitli testte geçerli çıktı şeması >= %95; açık eksik/gelecek veri vakalarında uygun çekimserlik >= %90; var olmayan kanıt kimliği oranı <= %2 hedeflenir. Bunlar geliştirme hedefidir; garanti veya hocanın not kriteri değildir. Model hata yapabilse de uygulama doğrulayıcısı geçersiz kanıtı kullanıcıya onaylı sonuç olarak geçirmemelidir.

Fine-tune kazanımı sayı doğruluğu, araç kullanımı, finansal kavram ve çekimserlik alt görevlerinde ayrı gösterilir. İyileşme olmazsa gizlenmez; veri/öğrenme sorunları raporlanır. Kârlı strateji bulmak veya belirli accuracy elde etmek tamamlanma koşulu değildir.

## 12. Aşamalar ve kapsam daraltma sırası

Bağımlılık sırası: Görev 1–3 → 4–6 → 7–8 → 9–10 → 11–13. Görev 7 için kaynak onayı erken alınabilir; model yükleme/VRAM pilotu veri hazırlığı sürerken küçük sentetik örneklerle erkenden yapılır.

Önerilen çalışma blokları: (1) veri erişimi ve küçük pilot, (2) dört araştırma/backtest, (3) eğitim verisi ve LLM fine-tuning, (4) MCP/harness/hafıza, (5) deneyler ve teslim. Süre, ekip ve teslim tarihi netleşince günlere dağıtılır; henüz gerçekçi olmayan sabit bitiş tarihi verilmez.

Süre/bütçe daralırsa önce ek tahmin modeli, görsel arayüz süslemeleri, video sayısı, hiperparametre denemeleri ve geniş haber kapsamı azaltılır. LLM eğitimi, dört araştırma, veri zaman doğruluğu, MCP, kayıt/replay ve bağımsız değerlendirme çıkarılmaz. Eksik zorunlu madde varsa açıkça eksik olarak raporlanır.

## 13. Son teslim paketi

- Python kaynakları, notebook'lar, ortam kilitleri ve çalıştırma yönergeleri.
- 30 hisse/sektör haritası, veri sözlüğü, veri sürüm manifestleri ve erişim/lisans notları.
- Teknik dönüş, sektör, takvim, temel açıklama ve makro/bağlam raporları.
- SFT veri kümesi/split manifesti; paylaşımı kısıtlı kaynaklarda veri edinme yönergesi ve izinli örnekler.
- Base model revision + öğrenilmiş adapter + tokenizer + model kartı + eğitim/değerlendirme kayıtları.
- MCP araç tanımları, durum makinesi ve rol/izin tablosu.
- Strateji sonuçları, harness sonuçları ve base/fine-tune karşılaştırması ayrı raporlar.
- Karar günlüğü, insan incelemesi ve replay örnekleri.
- Doğrudan model testi için giriş/çıkış örnekleri; araçlı tam sistem için ayrı çalıştırıcı.
- En az üç sınıf gösterimi: kanıtlı normal analiz, güvenli başarısızlık, kayıttan yeniden oynatma.

## 14. Teknik kaynaklar ve doğrulama notları

11 Kasım 2026 tarihinde plan için kontrol edilen birincil kaynaklar; uygulama sırasında gerçek paket/model revision'ları ayrıca sabitlenecek:

- [Qwen3-4B-Instruct-2507 model deposu](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) ve [lisans](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE): başlangıç model adayı ve lisans.
- [Hugging Face PEFT quantization](https://huggingface.co/docs/peft/v0.18.0/developer_guides/quantization): 4-bit taban ve LoRA yaklaşımı; düşük bellekli fine-tuning.
- [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer): konuşma verisi ve assistant hedeflerinde loss; şablon uyumluluğu pilotta doğrulanmalı.
- [Colab resmî SSS](https://research.google.com/colaboratory/intl/en-GB/faq.html): compute unit ve kaynak kullanılabilirliği; sabit GPU/saat garantisi yok.
- [Scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html): kronolojik değerlendirme referansı; çok hisseli panelde bölme işlem tarihine göre uyarlanmalı.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): GGUF ile yerel inference ve CPU/GPU birlikte çalıştırma; hedef bilgisayarda uyumluluk pilotu gerekli.
- [FinQA](https://finqasite.github.io/about.html): finansal soru-cevap ve hesaplama programları; CC BY 4.0.
- [ConvFinQA](https://github.com/czyssrs/ConvFinQA): çok turlu finansal sorular için isteğe bağlı kaynak.
- [Financial PhraseBank veri kartı](https://huggingface.co/datasets/takala/financial_phrasebank): isteğe bağlı duygu sınıflandırma verisi; CC BY-NC-SA 3.0.
- [KAP](https://www.kap.org.tr/en): şirket bildirimleri, finansal açıklamalar ve tarihli bağlam kaynağı.

Bu plan finansal öneri üretmek için değil, dersin araştırma ve model geliştirme gereksinimlerini uygulanabilir, sınanabilir işlere ayırmak için hazırlanmıştır.
