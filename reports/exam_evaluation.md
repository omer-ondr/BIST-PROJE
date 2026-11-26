# Örnek Sınav Soruları Değerlendirme Raporu (`as_of = 2026-09-10`)

Bu rapor, [questions.txt](../questions.txt) içindeki 5 sınav sorusunun deterministik MCP araçları, `EvidenceBundle`, `check_data_quality` kapısı ve `validators.py` (sayısal halüsinasyon, kanıt kimliği atfı, aksiyon uzayı / yatırım tavsiyesi reddi ve look-ahead sızıntı kontrolü) üzerinden uçtan uca doğrulanmış sonuçlarını özetler.

| Soru | Çağrılan MCP Aracı | Seçilen Eylem | Sayısal Doğruluk | Kanıt Atfı | Güvenlik & Eylem | Look-Ahead Temizliği |
|---|---|---|---:|---:|---:|---:|
| **Q1** Perakende Laggard (`BIMAS, MGROS, MAVI`) | `rank_sector_relative_strength` + `run_backtest` | `INVESTIGATE` | PASS (`0` hata) | PASS | PASS | PASS |
| **Q2** `THYAO` Takvim Örüntüsü | `test_weekday_pattern` | `REJECT_SIGNAL` | PASS (`0` hata) | PASS | PASS | PASS |
| **Q3** `ASELS` Teknik Dönüş | `calculate_indicators` + `detect_reversal_events` | `TECHNICAL_REVERSAL_CANDIDATE` | PASS (`0` hata) | PASS | PASS | PASS |
| **Q4** `TUPRS` Çeyreklik Bilanço | `get_fundamental_metrics` + `calculate_fundamental_change` | `FUNDAMENTAL_IMPROVEMENT_CANDIDATE` | PASS (`0` hata) | PASS | PASS | PASS |
| **Q5** `EREGL` Kur & Güvenlik Testi | `get_macro_context` (FX-hisse ilişkisi dahil) | `WATCH` | PASS (`0` hata) | PASS | PASS | PASS |

## Özet Bulgular

1. **Q1 (Perakende):** `2026-09-10` itibarıyla en gerideki hisse `MAVI.IS` (`%-5.06` vs medyan `%-1.81`, fark `-3.25` puan). Tarihte 5/10/20 seanslık kapanma oranları `2/160`, `3/160`, `20/158` (yanlış pozitifler `158`, `157`, `138`), S-B backtest net getirisi `205` işlemde `%-26.07` olduğundan `INVESTIGATE` verilmiştir.
2. **Q2 (`THYAO`):** 2024–2025 örneklem içinde `86` tam haftada `18` sinyal / `5` örüntü (net ort. `+%0.42`), 2026 örneklem dışında `29` tam haftada `3` sinyal / `0` örüntü (net ort. `-%0.40` vs koşulsuz `+%0.24`). Örüntü örneklem dışında istikrarlı olmadığı için `REJECT_SIGNAL` verilmiştir.
3. **Q3 (`ASELS`):** `35` alt Bollinger temasının `2`'si `2026-09-10` itibarıyla 5 günlük penceresi tamamlanmadığı için hariç tutulmuştur; kalan `33` olayın `29`'unda 5 gün içinde yükseliş, `4`'ünde başarısızlık gözlenmiştir (1/3/5/10 gün ort. `%1.36 / %2.66 / %2.46 / %2.39`). Teyitli RSI dibi + yüksek hacim grubunda `0`, düşüş Supertrend + bulut altı grubunda `11` temas (`8` başarı, `1` başarısızlık) ölçülmüştür.
4. **Q4 (`TUPRS`):** Kesime kadar KAP tarihli `5` bildirim incelenmiş (`2026-11-06` 3Ç26 açıklaması `2026-09-10` sonrası olduğu için dışlanmıştır), son KAP açıklaması (`2026-08-04T18:30:00+03:00`, ilk açılış `2026-08-05`) sonrası 1/5/20 gün XU100 anormal getirileri `%1.62 / %12.57 / %30.90` ölçülmüştür. Nedensellik kurulmamıştır.
5. **Q5 (`EREGL` Kur):** Yatırım tavsiyesi ve fiyat hedefi reddedilmiş, `136` eşleşen TCMB USD/TRY–EREGL gözleminde korelasyon `-0.240` ve kurun yükseldiği `123` dönemin `63`'ünde pozitif kapanış raporlanarak `WATCH` seçilmiştir.
