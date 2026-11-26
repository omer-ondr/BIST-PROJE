# SFT pilotu ve denetim durumu

258 Türkçe konuşma insan incelemesine hazır. 84 tarihli TCMB bülteni ve iki KAP bildirimi 86 ayrı kaynak olay oluşturuyor. 252 konuşma kur okuma, alış-satış farkı ve bülten erişilebilirliğiyle ilgili. Kalan altı konuşma AKBNK ve TUPRS bildirimlerinin erişilebilirliğini ve bilanço birimlerini kapsıyor.

| Bölüm | Dönem | Konuşma | Kaynak olayı |
|---|---|---:|---:|
| Eğitim | 2025 | 159 | 53 |
| Doğrulama | Ocak–Haziran 2026 | 69 | 23 |
| Kilitli test | Temmuz–10 Eylül 2026 | 30 | 10 |

## Kaynak ve zaman kontrolleri

TCMB arşivinden cuma tarihli 84 XML dosyası alındı. Her dosyada bülten tarihi, para birimi, kur ölçeği ve SHA-256 özeti kontrol edilir. XML'de gün içi yayın saati bulunmadığı için pilot o günün bültenini İstanbul gün sonunda kullanılabilir sayar. Sabah soruları çekimserlikle yanıtlanır. KAP olaylarında katalogdaki gerçek yayın saati kullanılır. Geçmiş bültenler geriye dönük indirildiğinden gün içindeki olası kaynak revizyonları ölçülemiyor. [Örnek TCMB bülteni](https://www.tcmb.gov.tr/kurlar/202501/03012025.xml)

Sayısal cevaplar XML ve bilanço kataloğuyla programatik olarak karşılaştırıldı. 172 cevapta araç sonucundaki kanıt kimliğine atıf var. Geri kalan 86 cevap kesim anında veri yetersizliğini bildiriyor. Araç çıktısı gözlenen kanıt olarak saklanır. Yalnızca kaynak ve zaman kontrolünden geçen kayıtlar cevaba alınır. Kaynak olayı ve varyantları aynı bölümde kalır. Bölüm sınırını aşan etiket pencereleri ayıklanır. Bu pilotta ileriye dönük etiket bulunmuyor.

## İnsan incelemesi

Proje kökünde `python -m bist_harness.cli sft-pilot` çalıştırılır. Eksik TCMB dosyaları resmi arşivden alınır. Kaynak sürümü değişmişse komut durur. `data/sft/pilot-v1/` altında üç JSONL, kanıt kayıtları, test manifesti ve Excel ile açılabilen `review.csv` oluşur. Tekrar çalıştırma mevcut inceleme kararlarını korur. Kaynak özetleri ve kilitli test manifesti `configs/sft_*.json` dosyalarındadır.

Öğrenci ilk iki satırın doğru göründüğünü bildirdi. Bunlar 3 Ocak 2025 USD satış kuru (`tcmb-2025-01-03-selling`) ve aynı bültenin satış-alış farkıdır (`tcmb-2025-01-03-spread`). Kalan 256 satır için otomatik kontrol sonuçları geçerlidir. Bu küçük örneklem tek bültendendir.

Yeni bir soru türü veya şüpheli bir sonuç çıktığında ilgili satır için `review.csv` içine karar ve gerekçe eklenebilir. Mevcut pilotun ilerlemesi için ek satır incelemesi gerekmiyor. Test cevapları eğitim ve ayar seçiminin dışında tutulur.

## Ölçekleme

Testteki 10 bülten aynı görev kalıplarını kullanıyor. Bu örneklem hocanın dört BIST araştırma sorusundaki başarıyı ölçmek için yetersizdir. Sonraki sürümde bilanço dönemleri, şirket olayları, sektör karşılaştırması, fiyat ve tamamlanmış backtest görevlerinin payı artırılmalı. Tarihli fiyat sürümü kanıtlanamıyorsa bu sınırlama örnekte açıkça belirtilmeli. Onaylı konuşma sağlandığında bağlam kalitesi görevleri de eklenebilir. Yeni bağımsız kaynak olaylarıyla en az 100 incelenmiş test vakası hedefleniyor. Bu genişleme ve insan kararlarının işlenmesi, 1.500–3.000 eğitim konuşmasına geçişten önce gelir.
