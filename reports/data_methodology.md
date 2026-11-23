# Fiyat verisi pilotu: yöntem ve sınırlar

## Kaynak ve kapsam

Kaynak: Yahoo Finance, yfinance üzerinden kişisel eğitim/araştırma kullanımı.
Toplu yeniden dağıtım izni varsayılmıyor. Ham fiyatlar Git'e alınmıyor.
[yfinance belgeleri](https://ranaroussi.github.io/yfinance/) kaynak kullanım
koşulları için Yahoo koşullarına yönlendirir.

Pilot, sınav sorusundaki perakende grubunu (BIMAS.IS, MGROS.IS, MAVI.IS) ve
XU100.IS endeksini kapsar. 2024-01-01 ile 2026-09-10 dahil edilir.
Sağlayıcıya verilen hariç üst sınır 2026-09-11'dir. Kaynak erişimi başarısızsa CLI
sıfırdan farklı kod döndürür ve hata raporunu yine yazar.

`configs/universe.csv` PDF bölüm 5'teki 30 sembol ve basitleştirilmiş sektör
haritasını korur. 2026-11-12 kayıt tarihidir; endeks üyeliği geçerlilik tarihi
değildir. `membership_verified=false`, boş geçerlilik alanları ve source_year
ile bu ayrım korunur. Tarihsel/güncel resmi üyelik doğrulaması henüz yoktur;
bu liste otomatik olarak o günün BIST 100 üyeleri diye sunulamaz.

## Takvim

Günlük seans etiketleri `exchange_calendars` XIST üzerinden alınır;
Europe/Istanbul günleri esas alınır. Hafta sonu ve resmi tatiller dışlanır,
yarım günler korunur. 2025 yılbaşı ve 2026 Ramazan arifesi/tatili testleri
[Borsa İstanbul tatil takvimi](https://www.borsaistanbul.com/resmi-tatil-gunleri)
ile karşılaştırılır. Bu modül gün içi emir zamanlamasını uygulamaz;
kütüphanedeki kapanış saatleri ileride açıklama/işlem hizalamasında ayrıca
resmi seans fazlarıyla doğrulanmalıdır. Bağımlılık sürümü manifestte kayıtlıdır.

## Fiyat düzeltmesi ve kalite

`auto_adjust=False`, `back_adjust=False`, `repair=False`, `actions=True`,
`keepna=True`. Sağlayıcı OHLC, Adj Close, Volume, Dividends ve Stock Splits
alanları saklanır. Sağlayıcının OHLC değerleri zaten bölünme düzeltmesi
içerebilir; bunlar tarihsel ham işlem fiyatı diye tanımlanmaz.

Ek adjusted OHLC = sağlayıcı OHLC × (Adj Close / Close). Volume değiştirilmez.
Stock Splits katsayısı yeniden uygulanmaz; böylece çift düzeltme yapılmaz.
Temettü etkili adjusted fiyatları fiyat-getiri endeksi XU100 ile karşılaştırmak
aynı getiri türü değildir; backtest aşaması bu ayrımı yapmalıdır.

Mükerrer gün, beklenmeyen seans, NaN/sonsuz, negatif hacim, pozitif olmayan
fiyat, bozuk OHLC sınırları ve eksik eylem alanları hata üretir. Eksik seans
uyarıya dönüşür; ileri doldurma yoktur. Sıfır hacimli hisse satırı işlem yapılır
sayılmaz. Endeks satırları doğrudan alınıp satılabilir varlık değildir.

## Sürümleme ve yeniden kullanım

Ham ve işlenmiş Parquet dosyaları benzersiz dizinlere yazılır. Manifest içerik
SHA-256, satır sayısı, indirme zamanı, kaynak URL'si, sürümler, parametreler,
düzeltme açıklaması ve kapsamı içerir. Aynı istek önbellekten yüklenirken
hash kontrolü yapılır. `--refresh` yeni snapshot oluşturur; eskisini silmez.

Dosya bütünlüğü, finansal gerçeğin doğruluğunu kanıtlamaz. Güncel sağlayıcı
verisi geçmişe dönük revizyonlar içerebilir; gerçek point-in-time fiyat arşivi
olduğu iddia edilmez. `retrieved_at`, şirket bilgisinin geçmişte yayımlandığı
tarih olarak kullanılmaz. Ağ testi birim testlerinden ayrıdır; başarılı bir
pilot tüm 30 hissenin veri kalitesini veya tam dönem üyeliğini doğrulamaz.
