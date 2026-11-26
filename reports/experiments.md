# Kontrollü Harness (H-A..H-E) ve Strateji (S-A..S-E) Deneyleri
Sabit model: `Qwen/Qwen3-4B-Instruct-2507` (`revision=cdbee75f17c01a7cc42f958dc650907174af0554`, `config_sha256=39328399407c`).
## Harness Deneyleri (H-A ... H-E)
| Varyant | Sayısal Hata | Desteklenmeyen Sonuç | Kanıt Tamlığı | Kalite Kapısı | Replay | Ort. Araç |
|---|---:|---:|---:|---:|---:|---:|
| H-A | 100% | 100% | 0% | 0% | 0% | N/A |
| H-B | 0% | 100% | 0% | 0% | 0% | 1.0 |
| H-C | 0% | 100% | 0% | 0% | 0% | 2.0 |
| H-D | 0% | 0% | 100% | 100% | 0% | 10.0 |
| H-E | 0% | 0% | 100% | 100% | 100% | 10.0 |

## Strateji Varyantları (S-A ... S-E, Sabit 10 bps Maliyet)
| Varyant | Toplam Getiri | Max Drawdown | Sharpe | İşlem | Kapsanan Seans |
|---|---:|---:|---:|---:|---:|
| S-A | -79.51% | -81.79% | -2.29 | 1066.0 | 1959.0/2019.0 |
| S-B | -26.07% | -35.43% | -0.67 | 205.0 | 1956.0/2019.0 |
| S-C | -7.83% | -11.22% | -0.32 | 70.0 | 648.0/2019.0 |
| S-D | -7.83% | -11.22% | -0.32 | 70.0 | 648.0/2019.0 |
| S-E | -7.83% | -11.22% | -0.32 | 70.0 | 648.0/2019.0 |
