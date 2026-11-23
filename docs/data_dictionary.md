# Açıklama ve makro veri sözlüğü

Görev 3 pilotunun girdisi paketle gelen `publications.csv` dosyasıdır. Her satır tek bir yayıma ve gözleme karşılık gelir. 24 Kasım 2026 tarihinde kontrol edilen sayılar elle aktarılmıştır. CSV sürümü Git ile izlenir. CLI sorguları çevrimdışı çalışır.

| Alan | Anlamı |
|---|---|
| entity, metric, period | Şirket veya MACRO, ölçü adı, gözlemin ait olduğu tarih. Bilançoda stok kaleminin dönem sonudur. |
| value_reported, scale, unit | Kaynağın yazdığı değer, çarpan ve sonuç birimi. Araç `value` alanını bunlardan hesaplar. Faiz ve yıllık enflasyon yüzde, kurlar bir birim yabancı para karşılığı TL'dir. |
| basis, scope | Muhasebe/seri tanımı ve konsolidasyon kapsamı. Tüpraş'ın iki sütunu Haziran 2025 satın alma gücündedir. Bankada konsolide BDDK bilançosunun toplam sütunu kullanılır. |
| published_at, available_at | Kaynak açıklama zamanı ve analiz için ilk kullanım zamanı. Tarih tek başına verilirse İstanbul günü sonunda kullanılabilir. Açık zaman damgaları saat dilimi içermelidir. |
| source_url | Satırın geldiği bildirim veya bülten. Araç cevabındaki kaynak kimlikleri bu adreslerdir. |

Finansal sorguda başlangıç ve bitiş açıklamanın İstanbul tarihini, makro sorguda gözlem tarihini sınırlar. İki uç dahildir. Her iki sorgu ayrıca `as_of` kesimini uygular. Aynı gözlemin kesime kadar yayımlanmış sürümlerinden en sonuncusu seçilir. Fark hesabına aynı şirket, ölçü, baz, kapsam ve birimde iki gözlem verilir. Karşılaştırmalı Aralık sütunu Temmuz raporundan geldiği için bu sürüm Temmuzdan önce görünmez.

Günlük açılışla işlem varsayımında ilk uygun XIST açılışı seçilir. Seans içindeki açıklamalar da sonraki açılışa kalır. Veri yoksa sonuçta kapsam uyarısı bulunur. Kur, faiz ve enflasyon serilerindeki boşluklar ileri doldurulmaz.

## Elle doğrulanan kayıtlar

| Kaynak | Kontrol |
|---|---|
| [Tüpraş KAP](https://www.kap.org.tr/tr/Bildirim/1467923) ve [şirket raporu](https://2023tupraswebprod.tupras.com.tr/assets/uploads/finansal-rapor/tupras-konsolide-spk-30.06.2025.pdf) | 29 Temmuz 2025 18:33:39. Toplam varlıklar cari 545.630.257, karşılaştırmalı 529.848.729 bin TL. |
| [Akbank KAP](https://www.kap.org.tr/tr/Bildirim/1467846) | 29 Temmuz 2025 18:15:09. Konsolide toplam varlıklar cari 2.984.029.975, karşılaştırmalı 2.653.105.361 bin TL. |
| [TCMB kur arşivi](https://www.tcmb.gov.tr/kurlar/202507/29072025.xml) | 29 Temmuz USD ve EUR döviz alış alanları. Saat alanı TCMB'nin 15:30 gösterge kuru yayım düzenine dayanır. |
| [TCMB karar 2025-41](https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB+TR/PPK/PPK+Toplanti+Kararlari/DUY2025-41) | 24 Temmuz kararı, bir hafta vadeli repo %43. Duyuruda gün hassasiyeti kullanıldı. |
| [TÜİK bülten 54181](https://veriportali.tuik.gov.tr/Bulten/Index?p=54181) | Haziran TÜFE yıllık değişimi %35,05. 3 Temmuz saat 10:00 yayımlandı. |
| [Fed FOMC](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250730a.htm) | 30 Temmuz saat 14:00 EDT, hedef aralığın iki sınırı %4,25 ve %4,50. |

[Fintables bilanço sayfasına](https://fintables.com/sirketler/TUPRS/finansal-tablolar/bilanco) erişildi. Sürümlü toplu aktarım ve kullanım yetkisi doğrulanmadığı için pilotun finansal kaynağı KAP'tır. Genişletmede izinli Fintables dışa aktarımı KAP açıklamalarıyla eşleştirilmeli. Makro seriler için TCMB tarihli XML/PPK duyuruları, TÜİK ilk yayım bültenleri ve Fed karar arşivi kullanılabilir. EVDS erişimi ayrı kaynak seçeneğidir. Tam sınav dönemi, TUPRS FAVÖK marjı ve Net Borç/FAVÖK için ek kaynak satırları gereklidir.
