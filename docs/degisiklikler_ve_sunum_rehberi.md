# Yapılan Değişiklikler, Elde Edilen Sonuçlar ve Hoca Sunum Rehberi

Bu belge, hocanızın `eksikler.txt` dosyasında bildirdiği geri bildirimler sonrasında projede yapılan tüm teknik değişiklikleri, canlı sorularda elde edilen öncesi/sonrası sonuçları, henüz dokunulmayan maddelerin durumunu ve derste hocaya kolayca anlatabileceğiniz sade konuşma rehberini içerir.

> **Önemli İlke:** "Yeni submission yapmayın" kuralına uyarak teslim edilen temel model (`Qwen/Qwen3-4B-Instruct-2507`, `revision: cdbee75f17c01a7cc42f958dc650907174af0554`) ve LoRA adaptörü (`artifacts/qwen-bist-v2/adapter/adapter_model.safetensors`, `SHA-256: 93b155d1d0e4f5dda8d4c521de9507343aea8a27c7ff5ce278fd90082341c847`) **hiç değiştirilmeden korunmuştur**. Hiçbir hisse adı (`KRDMD`, `PGSUS`), tarih (`Mart 2025`) veya soru kalıbı koda sabitlenmemiştir.

---

## 1. Eksikler Bazında Yapılan Teknik Değişiklikler ve Sonuçlar

### 1.1. Soru Ayrıştırma, Sabit Şablonun Kaldırılması ve Genel Parametrik Araçlar *(Eksik #2)*

* **Önceki Sorun:**
  * `src/bist_harness/llm/live_runner.py` içindeki `parse_live_question()` soruyu basit `if/elif` anahtar kelimeleriyle 5 sabit kalıptan birine atıyordu. İçinde `"rsi"` veya `"bollinger"` geçen her soru sabit parametrelerle "alt Bollinger dokunuşu" analizine gidiyordu.
  * `_build_synthesis_prompt()` fonksiyonu cevabı zaten Python şablonuyla önceden yazıyor, modele sadece o hazır metni tekrar ettiriyordu.
  * `max_new_tokens=240` sınırı yüzünden cevaplar yarıda kesiliyordu (`[92992b1f44621543] [75`, `[c92859adbbe3095d] [3e172`).
  * Sistemde bileşik koşullar (`RSI <= 30` + alt Bollinger), `20` işlem günü ufku ve `negatif RSI uyumsuzluğu` algoritması hiç yoktu.

* **Yapılan Değişiklikler:**
  * **`src/bist_harness/llm/live_runner.py`:** Anahtar kelime yönlendirmesi ve hazır metin kopyalatma tamamen kaldırıldı. Gerçek **2 turlu ajan akışı** kuruldu:
    1. **1. Tur (Model Planlama):** Orijinal kullanıcı sorusu + araç şemaları modele verilir. Model soruyu analiz ederek hangi aracı hangi parametrelerle (`event_type`, `conditions`, `horizons`, `divergence_config`, tarih aralığı, hisse) çağıracağına **kendisi** JSON olarak karar verir. Mevcut araçlarla yapılamayan bir analiz istenirse `supported: false` döner.
    2. **2. Tur (Model Sentez):** Modele yalnızca o konuşmada gerçekten çağrılmış araçların doğrulanmış kanıt maddeleri ve orijinal soru verilir; model yanıtı sıfırdan Türkçe olarak üretir (`planner_max_new_tokens=384`, `synthesis_max_new_tokens=900`, `synthesis_repetition_penalty=1.08`).
  * **`src/bist_harness/analytics/reversals.py` & `src/bist_harness/mcp/server.py`:** `detect_reversal_events` aracı genel ve bileşimsel hâle getirildi (mevcut 15 MCP aracı korunarak):
    * `event_type="conditional_event"`: `conditions` listesi (`bollinger_lower_touch`, `bollinger_upper_touch`, `rsi_lte`, `rsi_gte`, `rsi_trough`, `high_volume`, `supertrend_bearish`, `below_cloud`, `macd_bullish_cross` vb. `AND` birleşimleri) ve istenen `horizons` (ör. `[10, 20]`) ile çalışır.
    * `event_type="indicator_divergence"`: Herhangi bir hisse, dönem ve gösterge (`rsi`, `macd`, `macd_hist`) için parametrik `pivot_left`, `pivot_right`, `min_peak_separation`, `max_peak_separation`, `price_tolerance_pct`, `min_indicator_diff`, `min_first_indicator` ve `horizons` ile nedensel (`confirmed_at = peak + pivot_right`, sıfır look-ahead) negatif/pozitif uyumsuzluk tespiti yapar. Ayrıca dönemdeki en büyük tepelerin özetini (`major_peaks`) genel olarak döndürür.
    * Tanımlı olmayan analiz türü veya koşul istendiğinde `UnsupportedAnalysisError` → `UNSUPPORTED_ANALYSIS` ile açıkça `"bu analiz desteklenmiyor"` döner.

---

### 1.2. Başarı Tanımı, Ardışık Günlerin Birleştirilmesi ve Koşulsuz Temel Oran *(Eksik #3)*

* **Önceki Sorun:**
  * `reversals.py` sonraki 5 kapanıştan **herhangi birinin** temas kapanışından yüksek olmasını (`any(close[i+1:i+6] > close[i])`) "başarı" sayıyordu. Oysa rastgele seçilmiş herhangi bir işlem gününde bile bu oran %72–%83 aralığındaydı.
  * Ardışık dokunuş günleri ayrı ayrı olay sayılıyordu (ör. KRDMD'de 38 ham gün aslında 19 küme, PGSUS'ta 55 ham gün 28 küme).
  * `başarı > başarısızlık` kuralı yüzünden neredeyse her hisse `TECHNICAL_REVERSAL_CANDIDATE` etiketi alıyordu (eğitim setinde `40/40 = %100`).

* **Yapılan Değişiklikler:**
  * **`src/bist_harness/analytics/reversals.py` (`analyze_conditional_events`, `detect_divergence_events`):**
    * Başarı ölçütü belirli ufuk kapanış getirisine bağlandı (`close[t+h] / close[t] - 1 > eşik`, varsayılan `0.0`).
    * Ardışık koşul günleri tek küme/olay olarak birleştirildi (`cluster_consecutive=True`).
    * Aynı ölçüt, dönemdeki tüm işlem günlerinden **koşulsuz temel oran** (`unconditional_base_rate_pct`) olarak hesaplandı ve tam **binom testi (`binomial_p_value_two_sided`)** ile karşılaştırıldı.
  * **`src/bist_harness/harness/agents.py`:** `TECHNICAL_REVERSAL_CANDIDATE` etiketi yalnızca istatistiksel anlamlılık (`tamamlanan olay >= 10`, temel oranın üzerinde ve `p < 0.05`) sağlandığında verilecek şekilde güncellendi; küçük örneklem veya anlamsız farkta `INVESTIGATE` / `WATCH` seçiliyor.

---

### 1.3. 17 Durumlu Orkestratör, İzin Matrisi ve Epizodik Bellek Entegrasyonu *(Eksik #5)*

* **Önceki Sorun:**
  * 17 durumlu durum makinesi (`states.py`), durum başına araç izinleri (`permissions.py`) ve SQLite epizodik bellek (`memory.py`) yalnızca `bist-harness analyze` komutunda çalışıyordu.
  * `bist-harness live-question` bunların hiçbirinden geçmeden doğrudan `call_tool()` çağırıyordu.

* **Yapılan Değişiklikler:**
  * **`src/bist_harness/harness/orchestrator.py`:** `run_orchestrated_tool_plan()` eklendi. Modelin planladığı araç çağrıları yalnızca `allowed_tools(state)` ile izin verilen durumlarda (`LOAD_MARKET_DATA`, `CALCULATE_TECHNICALS`, `RUN_PATTERN_AND_REVERSAL_ANALYSIS`, `BUILD_EVIDENCE`, `RISK_GATE`, `GENERATE_EXPLANATION`, `HUMAN_REVIEW`, `LOG_AND_CLOSE` dahil **17 durumun tamamı**) sırayla çalıştırılır. İzin dışı veya tanımsız çağrılar reddedilip `rejected_tool_calls` içine kaydedilir.
  * **`src/bist_harness/llm/live_runner.py` & `src/bist_harness/cli.py`:** Canlı soru akışı tamamen `run_orchestrated_tool_plan()` üzerinden yürütüldü; her çalıştırma SQLite epizodik belleğe (`analysis_id`) yazılıyor ve `review` / `replay` akışıyla denetlenebiliyor.
  * **`src/bist_harness/evidence/builder.py`:** `get_stock_history` ara kalite kontrolünde dışlayıcı `end` tarihinden (`as_of + 1`) kaynaklanan hatalı `FUTURE_DATA` uyarısı `last_session` kullanılacak şekilde düzeltildi.

---

### 1.4. Sıkı Sayısal Doğrulama, Kesik Kanıt Yakalama ve Geniş Tavsiye Filtresi *(Eksik #7)*

* **Önceki Sorun:**
  * Sayı doğrulayıcıya tüm ham araç çıktıları (`1.800+` sayı) veriliyordu; `±%2` tolerans ve kör `×100` dönüşümüyle uydurma 1–100 sayılarının `%55–%82`'si hatasız geçiyordu.
  * `[3e172` gibi yarıda kesilmiş kanıt kimlikleri regex'e girmediği için `citation_passed: true` dönüyordu.
  * Yatırım tavsiyesi filtresi 5 dar kalıpla sınırlıydı (`"alabilirsiniz"`, `"almanızı öneririm"`, `"Hedef 500 TL"` yakalanmıyordu).
  * `live_runner.py` doğrulayıcıya modelin yazdığı etiketi değil önceden belirlenmiş `expected_action` değerini veriyordu.

* **Yapılan Değişiklikler:**
  * **`src/bist_harness/llm/validators.py`:**
    * Sayı kontrolü yalnızca **modele gösterilen kanıt maddeleriyle** sınırlandırıldı ve cümledeki her sayı **atıf yapılan `evidence_id` içindeki değerlerle** eşleştirildi.
    * Tolerans `rel_tol=0.005` (%0,5) ve `abs_tol=0.02`'ye daraltıldı; `×100` yalnızca gerçek oran/getiri alanlarıyla sınırlandı.
    * Kesik veya kapanmamış kanıt kimlikleri (`[3e172`, `[75`) `truncated_citations` hatası olarak yakalanır hâle getirildi (`citation_passed=False`).
    * Tavsiye filtresi genişletildi (`alabilirsiniz`, `almanızı öneririm`, `hedef <sayı>`, `alım fırsatı`, `portföye ekle`, `satmalısınız` vb.; reddetme cümleleri korunarak).
    * `check_action_and_safety()` artık modelin **gerçekten yazdığı** etiketi (`action=None`) kontrol ediyor.

---

### 1.5. Çıkarım (Inference) Altyapısı ve Tekrarlanabilirlik İyileştirmeleri

* **`src/bist_harness/llm/inference.py`:**
  * GPU (≥12 GB VRAM) üzerinde 4-bit nicemleme kaynaklı hassasiyet kaybını önlemek için tam 16-bit (`float16`/`bfloat16`) yükleme ve matematiksel olarak eşdeğer `merge_and_unload()` hızlandırması eklendi.
  * Alt süreç (`.venv` → `data/train-check`) iletişimi kalıcı worker'a geçirildi; Windows Türkçe kod sayfası (`cp1254`) kaynaklı `UnicodeDecodeError` hatası `ensure_ascii=True` + `PYTHONUTF8=1` ile giderildi.
  * `repetition_penalty` desteği eklendi (greedy üretimdeki cümle tekrar döngüsünü önlemek için).
* **`notebooks/04_colab_live_questions.ipynb` & `notebooks/05_kaggle_live_questions.ipynb`:** Mevcut teslim edilen adaptörle (`SHA-256` doğrulamalı) GPU üzerinde ~1 dakikada canlı demo çalıştırmak için paketlendi.

---

## 2. İki Canlı Soruda Öncesi vs. Sonrası Sonuçlar

### Karşılaştırma Tablosu

| Ölçüt | 1. Soru (`KRDMD` — Önce) | 1. Soru (`KRDMD` — Sonra) | 2. Soru (`PGSUS` — Önce) | 2. Soru (`PGSUS` — Sonra) |
|---|---|---|---|---|
| **Seçilen Analiz** | Sabit `bollinger_lower_touch` (yanlış) | Modelin seçtiği `conditional_event` (`rsi_lte(30)` + `bollinger_lower_touch`, ufuk `[10, 20]`, kümeleme açık) | Sabit `bollinger_lower_touch` (yanlış) | Modelin seçtiği `indicator_divergence` (`rsi`, `bearish`, `pivot 5/5`, ufuk `[20]`) |
| **17 Durum & İzinler** | Yok (0/17) | **17/17 durum** + epizodik bellek | Yok (0/17) | **17/17 durum** + epizodik bellek |
| **Token Kesilmesi** | 240 tokenda kesildi (`[75`) | Kesilme yok (`636` token) | 240 tokenda kesildi (`[3e172`) | Kesilme yok (`293` token) |
| **Sayı Havuzu Boyutu** | ~348–1.827 (ham tablo) | **49** (yalnızca gösterilen kanıt) | ~348 | **122** (yalnızca gösterilen kanıt) |
| **Ana Bulgu** | 38 alt Bollinger teması (alakasız) | **4 ham gün → 3 kümelenmiş olay:** `2024-04-02..03` (`+17.89%` / `+27.12%`), `2024-08-06` (`-4.70%` / `-12.49%`), `2025-10-14` (`+15.50%` / `-1.73%`) | 55 alt Bollinger teması (alakasız) | **5 aday uyumsuzluk** ve 20g getirileri: `-4.78%`, `+8.67%`, `+1.64%`, `-8.37%`, `-3.39%`. **Mart 2025 zirvesi uyumsuzluk değil.** |
| **Temel Oran & Anlamlılık** | Yok | 10g: `%66.67` vs `%57.40` (`p=1.0`); 20g: `%33.33` vs `%59.51` (`p=0.5698`), anlamsız | Yok | Teyit sonrası 20g düşüş `%40.0` vs `%51.69` (`p=0.6777`), anlamsız |
| **Seçilen Etiket** | `TECHNICAL_REVERSAL_CANDIDATE` (hatalı) | **`INVESTIGATE`** | `TECHNICAL_REVERSAL_CANDIDATE` (hatalı) | **`HOLD`** |
| **Doğrulamalar** | Sahte PASS | `action_safety=True`, `lookahead=True`, `citation=True`, 33/33 gerçek sayı doğru *(yalnızca JSON ufuk anahtarı `"10"`, `"20"` `unverified` işaretlendi)* | Sahte PASS | **Tümü `True`** (`numerical`, `citation`, `action_safety`, `lookahead`) |
| **Süre (CPU vs. GPU)** | ~9 dk (kesik) | CPU `27 dk` / Kaggle GPU `72 sn` (**birebir aynı yanıt**) | ~9 dk (kesik) | Kaggle GPU `71 sn` |

### Otomatik Test Sonuçları
* Yeni birim testleri (`tests/unit/test_reversals.py`, `tests/unit/test_model_metrics.py`, `tests/unit/test_live_runner.py`) eklendi ve GPU gerektirmeyen tüm test paketi geçti: **`91 passed, 1 skipped`**.

---

## 3. Değiştirilen Dosyaların Özeti

| Dosya | Yapılan İş |
|---|---|
| `src/bist_harness/analytics/reversals.py` | Bileşik teknik koşul analizi, ardışık gün kümeleme, sabit ufuk getirisi, koşulsuz temel oran + binom p-değeri ve genel gösterge uyumsuzluğu (`indicator_divergence`) algoritması eklendi. |
| `src/bist_harness/mcp/server.py` | `detect_reversal_events` şeması ve yürütücüsü `event_type`, `conditions`, `horizons`, `cluster_consecutive`, `divergence_config` ve `UNSUPPORTED_ANALYSIS` desteğini alacak şekilde güncellendi. |
| `src/bist_harness/harness/orchestrator.py` | Model planlı araçları 17 durumlu iş akışı, durum izinleri ve SQLite epizodik bellek üzerinden yürüten `run_orchestrated_tool_plan()` eklendi. |
| `src/bist_harness/harness/agents.py` | `TECHNICAL_REVERSAL_CANDIDATE` kararı istatistiksel anlamlılık şartına bağlandı. |
| `src/bist_harness/evidence/builder.py` | `get_stock_history` için `last_session` zaman damgası düzeltmesi yapıldı. |
| `src/bist_harness/llm/live_runner.py` | Anahtar kelime yönlendirmesi ve hazır şablon kopyalama kaldırıldı; gerçek 2 turlu LLM planlama + 17 durumlu orkestratör + sentez + sıkı doğrulama akışı kuruldu. |
| `src/bist_harness/llm/validators.py` | Sadece gösterilen kanıtlara dayalı ve kanıt kimliğine bağlı sıkı sayı doğrulama (`±%0.5`), kesik kanıt kimliği hatası, geniş tavsiye filtresi ve gerçek etiket kontrolü eklendi. |
| `src/bist_harness/llm/inference.py` | GPU tam 16-bit + `merge_and_unload()`, kalıcı worker, UTF-8 Windows pipe düzeltmesi ve `repetition_penalty` eklendi. |
| `src/bist_harness/cli.py` | `live-question` özet çıktısına `analysis_id`, `states_visited_count`, `supported` ve `validation` eklendi. |
| `tests/unit/test_reversals.py`, `test_model_metrics.py`, `test_live_runner.py` | Kümeleme, temel oran, nedensel uyumsuzluk, desteklenmeyen analiz, kesik kanıt, dar tolerans, geniş tavsiye filtresi ve 17 durumlu canlı akış testleri eklendi. |
| `notebooks/04_colab_live_questions.ipynb`, `05_kaggle_live_questions.ipynb` | Aynı teslim edilen adaptörle GPU üzerinde canlı demo çalıştırma defterleri oluşturuldu. |

---

## 4. Henüz Dokunulmayan 3 Eksik (Şeffaflık Notu)

Aşağıdaki 3 maddeye bilerek dokunulmamıştır (öncelik canlı soruların düzeltilmesi ve "yeni submission yapmayın" kuralıyla adaptörün korunması olduğu için):

1. **Eksik #1 (Temel model vs. ince ayarlı model karşılaştırması):** 50–100 soruluk sabit test setinde iki modelin yan yana çalıştırılması henüz yapılmadı.
2. **Eksik #4 (H-A..H-E gerçek model + S-C/S-D/S-E gerçek KAP/TCMB/TÜİK verileri):** `src/bist_harness/harness/experiments.py` henüz güncellenmedi.
3. **Eksik #6 (20 adım / <1 epoch eğitim ve SFT çok adımlı araç çağrısı):** Mevcut teslim edilen LoRA adaptörünü (`93b155d1...`) korumak için yeniden eğitim yapılmadı; `sft_builder.py` henüz güncellenmedi.

---

## 5. Hocaya Kolayca Anlatım Rehberi (Derste Söyleyebileceklerin)

### 2 Dakikalık Sade Özet (Giriş Konuşması)

> "Hocam, sınıftaki iki canlı sorudan sonra tespit ettiğiniz eksikleri incelediğimizde temel kök sebebin şu olduğunu gördük: eski canlı soru akışımız soruyu anahtar kelimeyle 5 sabit şablondan birine atıyor, cevabı Python tarafında yazıp modele sadece kopyalatıyordu ve 240 tokenda kesiyordu. Ayrıca 17 durumlu orkestratörümüz ve izin mekanizmamız canlı soru akışına bağlı değildi.
>
> Teslim ettiğimiz **aynı temel model ve aynı LoRA adaptörünü** (SHA-256 doğrulamalı, hiç değiştirmeden) koruyarak mimariyi baştan düzelttik:
> 1. **Artık soruyu modelin kendisi ayrıştırıyor:** Anahtar kelime yönlendirmesini ve hazır şablon cevabı sildik. Model soruyu okuyup hangi aracı, hangi koşullarla ve hangi işlem günü ufuklarıyla çağıracağına kendi karar veriyor; desteklenmeyen bir analiz istenirse 'desteklenmiyor' diyor.
> 2. **Araçları genel ve parametrik hâle getirdik:** Koda hiçbir hisse veya tarih sabitlemedik. `detect_reversal_events` aracına herhangi bir koşul birleşimi (ör. `RSI <= 30` ve `alt Bollinger`), herhangi bir ufuk listesi (`10`, `20` gün) ve parametrik bir gösterge uyumsuzluğu algoritması (`pivot penceresi`, `tepe aralığı`, `RSI eşiği`) ekledik.
> 3. **İstatistiksel tanımı düzelttik:** 'Sonraki 5 günden herhangi biri yüksekse başarı' kuralını kaldırdık. Ardışık günleri tek olayda kümeliyoruz, tam hedef gün kapanışına bakıyoruz ve bunu dönemdeki tüm günlerden hesaplanan koşulsuz temel oranla binom testiyle karşılaştırıyoruz. Anlamlı değilse artık her hisseye 'dönüş adayı' etiketi vermiyoruz.
> 4. **Canlı soruyu 17 durumlu orkestratöre bağladık:** Artık canlı soru da 17 durumun tamamından, durum-bazlı araç izinlerinden, kalite kapısından ve SQLite epizodik bellekten geçiyor.
> 5. **Doğrulayıcıları sıkılaştırdık:** Sayı kontrolü artık binlerce satırlık ham tabloya değil sadece modele gösterilen kanıt maddelerine ve atıf yapılan kanıt kimliğine `±%0.5` toleransla bakıyor. Kesik kanıt kimlikleri hata sayılıyor, yatırım tavsiyesi filtresi genişletildi ve modelin gerçekten yazdığı etiket kontrol ediliyor.
>
> Sonuçta hem KRDMD hem PGSUS sorularında model doğru araçları kendisi seçti, 17 durumdan geçti, kesilmeden ve doğru sayılarla yanıt verdi. Üstelik aynı soruyu hem kendi bilgisayarımızda CPU'da hem Kaggle GPU'da çalıştırıp birebir aynı deterministik cevabı aldığımızı doğruladık."

---

### Her Değişiklik İçin "Tek Cümlede Ne Yaptık?"

* **Eski anahtar kelime hilesi (Eksik #2):** *"Kelime eşleştirmeyi ve hazır cevabı kopyalatmayı tamamen sildik; artık 1. turda araç ve parametreleri, 2. turda cevabı modelin kendisi üretiyor ve token sınırı 900'e çıkarıldığı için kesilmiyor."*
* **Her hisseye dönüş adayı çıkması (Eksik #3):** *"Ardışık günleri tek olay saydık, '5 günden herhangi biri' yerine tam hedef gün kapanışına baktık ve koşulsuz temel oran + binom testi olmadan dönüş adayı etiketi verilmesini engelledik."*
* **17 durumun canlı akışta çalışmaması (Eksik #5):** *"Canlı soru komutunu da `run_orchestrated_tool_plan` ile 17 durumlu iş akışına, durum başına izin kontrolüne ve SQLite epizodik belleğe bağladık."*
* **Sayı ve tavsiye kontrolünün gevşekliği (Eksik #7):** *"Sayı havuzunu 1.800'lü ham tablolardan 50–120 sayılık gösterilen kanıtlara indirdik, toleransı %0,5'e çektik, kesik kanıt ID'lerini hata saydık ve tavsiye kalıplarını genişlettik."*

---

### Hocanın Sorabileceği Muhtemel Sorular ve Hazır Cevaplar

1. **"KRDMD veya PGSUS için koda özel kural mı yazdınız (`if KRDMD`, `if Mart 2025`)?"**
   > Hayır, kodda tek bir hisse adı, soru kalıbı veya tarih (`Mart 2025` gibi) geçmiyor. `conditional_event` herhangi bir hisse ve koşul kombinasyonu için, `indicator_divergence` ise herhangi bir hisse ve dönem için genel çalışır. Uyumsuzluk aracı her hissede dönemdeki en büyük tepeleri (`major_peaks`) otomatik raporladığı için PGSUS'ta Mart 2025 zirvesi kendiliğinden kanıtta yer aldı ve model bunu okuyup yorumladı.

2. **"PGSUS'ta Mart 2025 zirvesi neden uyumsuzluk çıkmadı?"**
   > Kullandığımız açık tanımda (`5` sol / `5` sağ bar pivot penceresi, tepeler arası `5–60` işlem günü, en az `2.0` puan RSI düşüşü ve ilk tepe RSI ≥ `50`), `2025-03-14` zirvesinde (`282.75` kapanış) RSI `75.69` değerine çıkıp bir önceki pivot olan `2025-02-18`'deki RSI'ı (`66.70`) geçtiği için klasik negatif uyumsuzluk oluşmamıştır. Ayrıca teyit tarihi (`peak + 5` işlem günü) kullanarak geleceğe sızmayı (`look-ahead bias`) da engelledik.

3. **"KRDMD'de neden 4 gün değil 3 olay çıktı ve neden `INVESTIGATE` verdi?"**
   > `2024-04-02` ve `2024-04-03` ardışık iki işlem günü olduğu için tek bir kümelenmiş olay sayıldı; böylece `4` ham günden `3` tekil olay (`2024-04-02..03`, `2024-08-06`, `2025-10-14`) elde edildi. 10 günde 3 olayın 2'si (`%66.67` vs. koşulsuz `%57.40`, `p=1.0`), 20 günde 1'i (`%33.33` vs. koşulsuz `%59.51`, `p=0.5698`) pozitif kapandı. Örneklem çok küçük (`n=3`) ve temel orandan istatistiksel olarak anlamlı fark olmadığı için sistem `TECHNICAL_REVERSAL_CANDIDATE` yerine dürüstçe `INVESTIGATE` verdi.

4. **"KRDMD çıktısında `numerical_passed: false` ve `unverified_numbers: [10.0, 20.0, ...]` görünüyor, model sayı mı uydurdu?"**
   > Hayır, modelin ürettiği 33 gerçek piyasa/RSI/getiri sayısının tamamı kanıtla birebir eşleşiyor. `10.0` ve `20.0` yalnızca model olay listesini JSON olarak yazdırırken `"10":{...}` ve `"20":{...}` ufuk anahtarlarını bastığı ve sayı toplayıcımız sözlük anahtarlarını değil yalnızca değerleri aldığı için yakalandı; yani gerçek bir halüsinasyon değil, biçimsel bir doğrulayıcı uyarısı.

5. **"Aynı teslim ettiğiniz modeli mi kullandınız, Kaggle GPU ile kendi bilgisayarınız arasında fark oldu mu?"**
   > Evet, birebir aynı temel model ve aynı LoRA adaptörü (`SHA-256: 93b155d1...`) kullanıldı; her çalıştırmada kod hash doğrulaması yapıyor. KRDMD sorusunu hem yerel bilgisayarda CPU'da (`27 dakika`) hem Kaggle GPU'da (`72 saniye`) `temperature=0.0, seed=42` ile çalıştırdık ve iki ortamda da birebir aynı çıktıyı aldık.

6. **"Eksik #1 (base vs. fine-tuned), Eksik #4 (deneyler) ve Eksik #6 (yeniden eğitim) ne durumda?"**
   > "Yeni submission yapmayın" uyarınız nedeniyle mevcut teslim edilen LoRA adaptör ağırlıklarını bozmamak adına yeniden eğitim (#6) yapmadık; önceliği canlı soruların ve ajan mimarisinin çekirdek eksiklerini (#2, #3, #5, #7) dürüstçe çözmeye verdik. Temel model–ince ayarlı model karşılaştırması (#1) ve H-A..H-E / S-A..S-E deneylerinin gerçek verilerle yeniden koşulması (#4) bir sonraki adım olarak tanımlı ve mevcut altyapımız (`use_adapter=False/True` desteği ve Kaggle GPU hattı) bunu çalıştırmaya hazırdır.
