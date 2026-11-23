# ASELS teknik olay pilotu

1 Ocak 2024–10 Eylül 2026 dönemi için 35 alt Bollinger bandı teması ölçüldü. Temas, günün en düşüğü ile en yükseği arasında alt bandın bulunmasıdır. Ardışık temas günleri ayrı gözlemdir. Başarı, sonraki beş seansın en az birinde kapanışın temas gününün kapanışından yüksek olmasıdır.

| Temas grubu | Toplam | 5 seansta yükseldi / yükselmedi | Eksik 5 seans | Ortalama 1 / 3 / 5 / 10 seans getirisi |
|---|---:|---:|---:|---|
| Tümü | 35 | 29 / 4 | 2 | %1,36 / %2,66 / %2,46 / %2,39 |
| O gün teyit edilen RSI dibi ve yüksek hacim | 0 | 0 / 0 | 0 | Ölçülemedi |
| Düşüş Supertrend ve bulut altı | 11 | 8 / 1 | 2 | %2,06 / %4,32 / %2,64 / %2,92 |

Tüm temaslar için dört ufuktaki kullanılabilir gözlem sayıları 35, 35, 33 ve 31. Düşüş grubunda 11, 11, 9 ve 9. RSI alt grubunda çıkarım yapılamaz. Dokuz tamamlanmış gözlem içeren düşüş grubunun sonucu da küçük örneklemle sınırlıdır. İşlem maliyeti ve portföy performansı sonraki backtest görevinin konusudur.

## Hesap sözleşmesi

- Giriş tek hisseye ait kronolojik günlük OHLCV. Varsayılan fiyat temeli sağlayıcının OHLC serisi. Araçlara `basis=adjusted` ile düzeltilmiş fiyat da verilebilir. Pilot 184 takvim günü önceden ısınmaya başlar. Eksik XIST seansı veya işlem yapılamayan satırda seriyi böler. Ayrı parçalar arasında gösterge veya ileri getiri taşınmaz. Düşük seviyeli araçlar tek kesintisiz parça bekler.
- SMA ve EMA 20 seans. EMA ilk fiyatla başlar ve 20. gözlemden sonra gösterilir. Bollinger SMA ± 2 standart sapma, ddof=0. RSI ve ATR 14 seanslık Wilder ortalamasıyla başlar. RSI düz seride 50. İlk gerçek aralık gün içi yüksek–düşük farkıdır. MACD 12/26 EMA farkı ve 9 EMA sinyalidir.
- KAMA verimlilik penceresi 10, hızlı/yavaş dönemler 2/30, ilk değer 10 kapanışın ortalaması. Supertrend ATR(10) × 3, ilk geçerli yön aşağı. Ichimoku 9/26/52, bugünkü görünür bulut için iki sınır 26 gözlem ileri kaydırılır. Isınma süresinde bilinmeyen sayısal değerler JSON'da null olur.
- RSI ve fiyat pivotu için merkez iki komşudan her iki yönde de kesin düşük/yüksek olmalıdır. `event_date` merkezin günü, `known_at` iki seans sonraki teyit kapanışıdır. RSI alt grubuna teyit günü temas edenler alınır. Yüksek hacim, önceki 20 seans ortalamasının 1,5 katını aşmalıdır.
- Destek/dirençte aynı tür teyitli pivotlar ilk seviye etrafında %1 toleransla kümelenir. Seviye sabit kalır. Sonraki fiyat aralığı bölgeyle kesiştiğinde temas sayılır. Pivot ve temas sayıları yalnız o ana kadarki gözlemlerden gelir.
- Kaydedilen 2.064 olay bant temaslarını, RSI ve fiyat pivotlarını, destek/direnç temaslarını, KAMA eğim/yön kesişimlerini, Supertrend değişimlerini ve bulut olaylarını içerir. Olay tablosunda ileri getiri yoktur. Sonradan ölçülen sonuçlar ayrı JSON dosyasındadır; oranlar dosyada ondalık kesir olarak saklanır.
- Güncel Yahoo fiyat kopyası geçmiş revizyonları içerebilir. Kaynak SHA-256: `9ef36d433f61c47b0f3e06fe4e960195670d59f1a08b839684b4073806acc3e9`. 9 Nisan 2024 eksik seanstır. İleri getiriler için son gözlem 10 Eylül 2026'dır.

## Tekrar çalıştırma

Proje klasöründe `.\.venv\Scripts\python.exe -m bist_harness.cli technical-events` komutu, kaynak kopyasını doğrular ve `data/technical/ASELS.IS_2024-01-01_2026-09-10/` içinde `events.parquet` ve `summary.json` üretir. Diğer sorular için `--ticker`, `--start` ve `--as-of` kullanılır.
