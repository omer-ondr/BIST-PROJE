# Perakende stratejilerinin geçmiş dönem testi

1 Ocak 2024–10 Eylül 2026 döneminde BIMAS, MGROS ve MAVI için 100.000 TL başlangıç sermayesi kullanıldı. S-A kapanış 20 seanslık basit ortalamanın üzerindeyken sinyal üretir. S-B ayrıca üç hissenin 20 seanslık medyan getirisinin pozitif, hissenin getirisinin bu medyanın altında olmasını ister.

## Yürütme ve risk

Karar kapanıştan sonra verilir. Bekleyen sinyaller açılışta nakdi eşit paylaşır. İşlem yapılabilir fiyatı bulunmayan hisse bekler, payı o gün nakitte kalır. Alım ilk uygun açılışta, satış aynı gün kapanışta modellenir. Kesirli adet kullanılabilir. Günlük fiyat ve hacim, bu fiyatlardan gerçekleşebilecek miktarı doğrulamaz. Ana koşuda alış ve satışın her birinde maliyet ve kayma için toplam 10 baz puan kesilir.

| Strateji | Net getiri | En büyük düşüş | Sharpe | Kârlı / kapanan işlem |
|---|---:|---:|---:|---:|
| S-A | −%79,51 | −%81,79 | −2,29 | 462 / 1.066 |
| S-B | −%26,07 | −%35,43 | −0,67 | 102 / 205 |

Aynı dönemde eşit ağırlıklı al-tut sepetinin fiyat getirisi %89,02, XU100 karşılığının getirisi %90,46 oldu. Karşılaştırmalarda da giriş ve çıkış maliyeti uygulanır. Temettüler hariçtir. XTCRT.IS verisi alınamadığı için sektör endeksi farkı hesaplanamadı.

## Maliyet ve dönem duyarlılığı

| Her yönde maliyet | S-A net getiri | S-B net getiri |
|---|---:|---:|
| 0 baz puan | −%42,36 | %11,40 |
| 10 baz puan | −%79,51 | −%26,07 |
| 25 baz puan | −%95,65 | −%60,03 |
| 50 baz puan | −%99,67 | −%85,66 |

Kurallar sabit tutuldu. Her değerlendirme bloğu yeni sermayeyle başlar ve göstergeler önceki seanslardan hesaplanır. Aşağıdaki blok getirileri ayrı koşulara aittir.

| Değerlendirme bloğu | S-A | S-B |
|---|---:|---:|
| 2025 ilk yarı | −%19,82 | −%11,07 |
| 2025 ikinci yarı | −%30,44 | −%12,76 |
| 2026 ilk yarı | −%34,06 | −%1,11 |
| 1 Temmuz–10 Eylül 2026 | −%10,60 | %0,00 |

## Sinyaller ve kanıt kapsamı

S-A toplam 1.067 sinyal üretti, son sinyal dönem sonunda bekliyordu. S-B'nin 205 sinyali gerçekleşti. Tablodaki kârlı işlem sayısı maliyet sonrası pozitif kapanan işlemleri sayar. Araştırma sorusundaki 5/10/20 seanslık gecikme kapanma oranları ayrı bir olay ölçümüdür.

S-C temel veri, S-D ek olarak makro veri, S-E ayrıca doğrulanmış bağlam gerektirir. Bu koşuda tarih ve kaynak bilgisiyle eşleşen kanıt kapsamı her üçü için 0/2.019 hisse-seanstı. Portföyler nakitte kaldı. Bu katmanların katkısını ölçmek için aynı tarihlerde kanıt bulunan ortak bir örneklem gerekir.

Yeniden çalıştırmak için proje ortamında `python -m bist_harness.cli backtest` komutunu kullanın. [Sonuçların sayısal dökümü](backtest_results.json) ve [deney ayarları](../configs/backtest.yaml).
