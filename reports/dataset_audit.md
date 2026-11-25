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

Her satırda kaynağı, tarihteki erişilebilirliği, sayı/birim eşleşmesini ve sorunun cevabını kontrol edin. `reviewer` alanına adınızı, `decision` alanına ACCEPT, MODIFY veya REJECT, `note` alanına düzeltme gerekçesini yazın. Kararlar ayrı tutulur. JSONL kayıtları insan incelemesine kadar `pending_human_review` durumundadır. Test gözden geçirmesi doğruluk denetimi içindir. Test cevapları model eğitimi veya ayar seçimine katılmamalıdır.

## Ölçekleme

Testteki 10 bülten aynı görev kalıplarını kullanıyor. Bu örneklem hocanın dört BIST araştırma sorusundaki başarıyı ölçmek için yetersizdir. Sonraki sürümde bilanço dönemleri, şirket olayları, sektör karşılaştırması, fiyat ve tamamlanmış backtest görevlerinin payı artırılmalı. Tarihli fiyat sürümü kanıtlanamıyorsa bu sınırlama örnekte açıkça belirtilmeli. Onaylı konuşma sağlandığında bağlam kalitesi görevleri de eklenebilir. Yeni bağımsız kaynak olaylarıyla en az 100 incelenmiş test vakası hedefleniyor. Bu genişleme ve insan kararlarının işlenmesi, 1.500–3.000 eğitim konuşmasına geçişten önce gelir.
