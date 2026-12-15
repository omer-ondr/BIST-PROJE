# Kontrollü deneyler (gerçek çalıştırmalar)


## Strateji varyantları (BIMAS.IS, MGROS.IS, MAVI.IS, 2024-01-01 – 2026-09-10, işlem başına 10.0 bps)

| Varyant | Kural | Toplam getiri | XU100 | En büyük düşüş | İşlem | Komisyon (TL) |
|---|---|---|---|---|---|---|
| S-A | close > SMA20 | -79.51% | 90.46% | -81.79% | 1066 | 57565 |
| S-B | S-A + 20-day sector laggard while sector median > 0 | -26.07% | 90.46% | -35.43% | 205 | 37064 |
| S-C | S-B + KAP fundamental filter | -6.74% | 90.46% | -13.92% | 32 | 5948 |
| S-D | S-C + TCMB/TÜİK macro filter | -2.00% | 90.46% | -9.54% | 20 | 3825 |
| S-E | S-D + verified KAP context filter | -2.00% | 90.46% | -9.54% | 20 | 3825 |

Kanıt katmanları (gerçek kayıtlar): fundamental: 20 kayıt, 7 geçen, ilk yayın 2025-03-05T21:39:11+00:00; macro: 55 kayıt, 37 geçen, ilk yayın 2024-03-04T07:00:00+00:00; context: 20 kayıt, 20 geçen, ilk yayın 2025-03-05T21:39:11+00:00

Not: Temel veri katmanının ilk KAP bildirimi 2025-03-05T21:39:11+00:00 tarihlidir; S-C ve sonrası bu andan önce pozisyon açamaz. Katalogdaki KAP bağlam olaylarının tamamı planlı finansal rapor olduğundan S-E filtresi S-D'ye göre ek bir eleme yapmaz.
