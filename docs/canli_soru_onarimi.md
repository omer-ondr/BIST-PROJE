# Canlı sorularda argüman onarımı ve soru–analiz uyumu (14.12.2026)

## Neden

v4 adaptörüyle Kaggle'da 29 serbest canlı soru çalıştırıldı. 14'ü dersteki örnek sorulardı.
Uydurma sayı yoktu ve tavsiye verilmedi. Ancak soruların çoğu cevapsız kaldı ya da yanlış analize bağlandı:

| Hata | Sayı | Örnek |
|---|---|---|
| Araç çağrısında `ticker` eksik (hisse soruda yazılı) | 10 | "SASA'da …", "PETKM'de …" |
| Koşul adı/biçimi bozuk | 3 | `rsi_upper_touch`, `["rsi_lte","threshold",30]` |
| Dönem yanlış: `periods`/`split` yok, yanlış başlangıç | 4+ | "2026'da 2024–2025'e göre", "2024-2025'te … 2026'da", "son bir yıl" |
| Boş argüman nedeniyle araç hatası | 2 | `"split": null` |
| Ret cevabında model gerekçe uyduruyor | 3 | "ASELS için veri yok" |
| Yapılan analiz sorudaki kavramı ölçmüyor | 9 | bant daralması, sahte kırılım, iki hisse göreli geride kalma, korelasyon, zirveden düşüş, bant dışında kapanış |

Kök neden: SFT verisi şablonlardan üretildi (`llm/sft_v3.py`). Dönem karşılaştırmalı 57 örneğin hepsi
"GG.AA.YYYY – GG.AA.YYYY" biçimindeydi. Model "iki dönemi karşılaştır" anlamını öğrenmedi; bu yüzeysel
kalıbı öğrendi. Sistem istemindeki "dönem verilmemişse başlangıç 2024-01-01" kuralı da yalnızca yıl
yazan soruları tek döneme itti.

## Ne değişti (H-C ve üstü katmanlar)

Analizi yine model seçer: araç, koşullar ve ufuklar modelindir. eksikler.txt'deki "soru türü anahtar
kelimeyle belirleniyor" eleştirisine geri dönülmedi. Harness yalnızca modelin seçtiği çağrının
argümanlarını, sorunun **açıkça yazdığı** bilgiyle tutarlı hâle getirir. Her değişiklik izde
`ARGUMENT_REPAIR` olayı olarak kaydedilir. Modelin kendi argümanları `arguments_raw` alanında kalır.

1. **`llm/question_parse.py`** sorudaki şu bilgileri deterministik olarak okur:
   - evrendeki hisse kodlarını ("SASA'da", "TUPRS’ün" gibi eklerle);
   - dönem ifadelerini: gün aralığı, yıl, yıl aralığı, yarıyıl, çeyrek, ay, "geçen yıl", "son bir yıl", "son N ay", "bu yıl";
   - kesim tarihinden sonraki tarihleri.
2. **`llm/repair.py`**:
   - Eksik `ticker` doldurulur, ama yalnızca soru tek hisse adlandırıyorsa (çift hisse aracı için iki).
     Soruda birden fazla hisse varsa çağrı gerekçesiyle reddedilir ve model seçer.
   - Koşul listesi aracın biçimine getirilir. Tanımsız bir koşul, yalnızca aynı göstergeden geçerli bir
     koşul listede zaten varsa çıkarılır. Aksi hâlde araç onu "desteklenmiyor" diye raporlar.
   - Boş (`null`) ve araçta tanımsız argümanlar çıkarılır. Metin olarak yazılmış eşikler (`["rsi_lte","30"]`) sayıya çevrilir.
   - Sektör kıyasında üyeler, adı verilen sabit grubun üyelerine eşitlenir. Evrende çok hisseli grubu
     olmayan bir sektör (ör. "bankacılık": yalnızca AKBNK) gerekçesiyle reddedilir. Kaggle'da model
     AKBNK + KCHOL (holding) + TUPRS (rafineri) ile hayali bir "bankacılık sektörü" kurmuştu.
   - Dönemler şöyle uygulanır:
     - iki veya daha fazla dönem: olay aracına `periods`, hafta günü aracına `start` + `split`;
     - tek dönem: modelin tarihi dönemin içindeyse dokunulmaz, dışına taşıyorsa döneme çekilir.
   - Olay aracına isteğe bağlı `end` eklendi: olay tarihinin üst sınırı. İleri getiriler yine kesim
     tarihine kadarki fiyatlarla hesaplanır.
3. **Kanıt yoksa cevabı harness yazar** (`NO_EVIDENCE`). Araç hataları ve kesim sonrası tarihler olduğu
   gibi listelenir. Model gerekçe veya sayı üretemez.
4. **Soru–analiz uyumu** (`coverage_gaps`):
   - Soru bir kavram içeriyor ama başarılı araç çağrılarından hiçbiri onu ölçmüyorsa cevaba
     "Harness uyarısı" eklenir ve etiket INVESTIGATE'e çekilir (ANALYSIS_UNSAFE korunur).
   - Kapsanan kavramlar: bant daralması, kırılım, iki hisse göreli geride kalma, hisse–hisse korelasyonu,
     zirveden düşüş, bant dışında kapanış.
   - Böylece "düzgün görünen ama başka bir şeyi ölçen" cevaplar işaretlenir.

### 15.12.2026 eklemeleri

- **Uyumsuz analiz gösterilmez:** Uyumsuzluk uyarısı tetiklendiğinde modelin cevabı kullanıcıya verilmez
  (`NOT_COVERED_BY_TOOLS`, etiket ANALYSIS_UNSAFE). Harness, sorunun istediği kavramı ve modelin hangi analizi
  çalıştırdığını yazar. Modelin cevabı izde `withheld_answer` alanında saklanır. Neden: Kaggle'da FROTO–TOASO
  göreli geride kalma sorusunda, uyarıya rağmen ilgisiz "RSI ≤ 30 + alt bant" tablosu ekranda kalıyordu.
- **İkinci denemede tekrar cezası:** İlk cevap tekrar döngüsü veya token sınırı yüzünden reddedilirse,
  ikinci deneme `repetition_penalty=1.15` ile üretilir (ilki 1,05). Neden: THYAO "Eylül 2025 ve Şubat 2026
  tepeleri" sorusunda sıcaklık 0 olduğu için iki deneme aynı döngüyü tekrarladı.

## Doğrulama (GPU gerektirmeden)

| Kontrol | Sonuç |
|---|---|
| SFT train/val/test'teki 567 oracle (doğru) araç çağrısı onarım katmanından geçirildi | 0 değişiklik |
| Oracle ile 53 test sorusu tam agent döngüsünde yeniden üretildi (`scripts/verify_test_references.py`) | 53/53 birebir aynı: çağrılar, etiket, cevap metni, kanıt kimlikleri |
| Oracle cevaplarında uyumsuzluk uyarısı | 0 (yalnızca analiz yapılan sorularda çalışır) |
| Birim ve entegrasyon testleri | 113 geçti, 3 atlandı (`test_submission.py` hariç, eski v2 beklentisi) |
| Kaggle'daki 29 sorunun modelce üretilmiş ham çağrıları yeni katmandan yerelde geçirildi | aşağıda |

Ham çağrıların yeniden oynatılması:
- **Araç hatası:** 12 sorudan 11'i başarılı kanıta dönüştü. Kalan tek hata (`gap_pp_lte_medyan`, perakende
  sorusu) "desteklenmiyor" olarak raporlanıyor.
- **Dönem düzeltmeleri:**
  - EREGL ve SASA "2026'da 2024–2025'e göre" sorularında iki dönem ayrı hesaplanıyor.
  - THYAO hafta günü sorusunda bölme tarihi 2025-01-01'den 2026-01-01'e çekildi.
  - "2025 yılında EREGL–KRDMD" sorusunda pencere 31.12.2025'te bitiyor; önceden 2026 ayları da dahildi.
  - "Son bir yılda" sorusunda başlangıç 01.12.2025 oldu.
- **Uyumsuzluk uyarısı:** 9 sorunun hepsinde doğru tetiklendi. Bunlar bant daralması/kırılım (2),
  göreli geride kalma (2), korelasyon, zirveden düşüş ve bant dışında kapanış (2) soruları.

Yapım sırasında bulunup düzeltilen hata: sunucudaki `end` adı, veri yükleme bitişiyle çakışıp
harness'in verdiği olay sınırının üzerine yazıyordu. Test referanslarının kanıt kimlikleri değişince
yakalandı.

## Sınırlamalar

- Modelin son cevap metni GPU olmadan sınanamadı. Yeni katmanla canlı çalıştırma Kaggle'da yapılmalı.
- Uyarı verilen kavramlar için mevcut araçlarda tanımlı bir analiz yok. Bunları cevaplamak yeni
  deterministik analizler ve modelin bunlarla yeniden eğitilmesini (v5) gerektirir.
- Dönem ayrıştırıcı kural tabanlıdır. Tanımadığı bir ifade varsa modelin argümanları olduğu gibi kalır.
- "son bir ay" gibi göreli ifadeler bazen analiz dönemini değil ölçüm penceresini anlatır. Bu
  ifadeler yalnızca olay, hafta günü, karşılaştırma, makro ve temel araçlarının tarihlerine uygulanır;
  sektör aracına uygulanmaz.

## Geri dönüş

Değişiklik öncesi çalışan hâl `sunum-yedek-v4` git etiketinde. 15.12 eklemelerinden önceki sınıf hâli
`sunum-yedek-sinif` etiketinde; bundle'ı `yedek/kaggle_bundle_sinif_yedek.zip` (sha256 `18078a12…`). Kaggle bundle'ı
`yedek/kaggle_bundle_v4_yedek.zip` olarak saklanıyor (sha256 `21d9b976…`).
