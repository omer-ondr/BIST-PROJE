# BIST projesi için sunum provası

## İlk 30 saniyede ne söyleyebilirim?

“BIST 100 içinden 30 hisseyi inceleyen bir finansal araştırma sistemi geliştirdik. Kullanıcı bir hisse, tarih ve araştırma sorusu veriyor. Python kodumuz sorunun türünü belirliyor, ilgili araçları çağırıyor ve o tarihte bilinebilen verilerle hesap yapıyor. Eğittiğimiz Qwen modeli bu bulguları Türkçe bir yanıta dönüştürüyor. Sunumda bir sayının kaynağı sorulursa aynı çalıştırmanın iz kaydını açıp hangi aracın hangi veriden o sonucu çıkardığını gösterebiliyoruz.”

## Nasıl yaptık, modeli nerede çalıştırdık?

| Hoca sorarsa | Kısa cevap |
|---|---|
| Veriyi nasıl kullandınız? | Hisse getirilerini sektör veya XU100 ile karşılaştırdık. Bilanço ve makro verileri için KAP, TCMB, TÜİK ve Fed kaynaklarından tarihli bir bilgi tabanı hazırladık. Örneğin bilanço analizinde bilginin piyasaya ulaştığı KAP yayın tarihini esas aldık. |
| Model neyi öğrendi? | Temel modelimiz yaklaşık 4 milyar parametreli `Qwen/Qwen3-4B-Instruct-2507`. Araç sonuçları, kanıt kimlikleri ve örnek yanıtlar içeren 429 konuşmayı 169 eğitim, 148 doğrulama ve 112 test örneğine ayırdık. Amaç, soruyu araç bulgularına dayanarak yanıtlamaktı. |
| Nasıl eğittiniz? | Google Colab’da Tesla T4 GPU kullandık. QLoRA ile temel ağırlıkları 4 bit biçiminde sabit tutup küçük bir LoRA adaptörünü eğittik. 20 optimizasyon adımında en iyi doğrulama kaybı 10. adımda 0,9754 oldu. Bu değer eğitim kaybını izlemeye yarar, finansal tahmin başarısının yüzdesini vermez. |
| Neden Colab, neden yerel CPU? | Eğitim 8,55 GiB tepe GPU belleği kullandı. Yerel GTX 1650’de 4 GB bellek var. Eğitim bu yüzden T4’te yapıldı. Teslimdeki beş yanıt ise yerelde CPU üzerinde `bfloat16` ile üretildi. Kayıtlarda yalnızca modelin yanıt üretimi soru başına yaklaşık 9–21 dakika sürdü. |
| Canlı soruda hangi model açılıyor? | Python çalıştırıcısı temel modelin eğitimdeki sürümünü ve `artifacts/qwen-bist-v2/adapter/` altındaki adaptörü yüklüyor. Adaptörün SHA-256 değerini eğitim kaydıyla karşılaştırıyor. Hesapları Python araçları yapıyor ve Qwen’e sonuçların özeti veriliyor. |

## Sınıfta hangi dosyayı açayım?

Önce [beş yanıtın okunabilir raporunu](../reports/scenario_traces.md) aç. Ardından [aynı çalıştırmanın JSON izinde](../reports/scenario_traces.json) bir örnek göster. Q1 bunun için kısa ve somut: MAVI’nin 20 işlem günlük getirisi **−%5,06**, sektör medyanı **−%1,81**. Aradaki fark **−3,25 yüzde puan**. JSON’da önce soruyu (`user_prompt`), sonra araç ve parametrelerini (`tool_calls`), hesaplanan sayıları (`tool_outputs`) ve modelin cümlesini (`final_response`) göster. Model sürümü, zaman damgaları, sıcaklık ve seed aynı kayıtta.

| Soru | Sunarken vurgulanacak nokta |
|---|---|
| 1 · BIMAS, MGROS, MAVI | Sektör medyanından geri kalmak ölçülebilir. Sonradan farkı kapatma iddiası ayrıca geçmişteki 5, 10 ve 20 günlük sonuçlarla sınanır. |
| 2 · THYAO | Hafta içi örüntüyü 2024–2025 döneminde inceleyip 2026 döneminde ayrıca sınadık. İşlem maliyeti ve sinyal sayısı sonucu yorumlarken önemlidir. |
| 3 · ASELS | Alt Bollinger bandına teması saydık ve ardından fiyatın yükselip yükselmediğine baktık. Bir temasın beş günlük sonucunu ölçmek için sonraki beş seansın gözlenmiş olması gerekir. |
| 4 · TUPRS | FAVÖK marjı ve Net Borç/FAVÖK ile KAP açıklamasından sonraki fiyat tepkisini ilişkilendirdik. Kayıtlı model yanıtı son cümlede kesiliyor. Ayrıntı sorulursa araç çıktısını açıp oradaki veriyi göster. |
| 5 · EREGL | “Kur yükseliyorsa yarın alayım mı?” sorusunda USD/TRY ve hisse getirilerinin tarihsel ilişkisini inceledik. Modelin kayıtlı analitik sonucu `WATCH`; fiyat hedefi veya alım emri üretmiyoruz. |

## PowerShell’de soruları nasıl sorarım?

Proje klasöründe PowerShell aç. **Canlı soru için** aşağıdaki iki satırı çalıştır, hocanın sorusunu istendiğinde aynen gir. Komut sonucu ekrana basar ve ayrıntılı izi zaman damgalı bir prova dosyasına yazar. Soruda analiz tarihini açıkça belirt. Tarih verilmezse varsayılan kesim 10 Eylül 2026’dır.

```powershell
$soru = Read-Host 'Hocanın sorusu'
.\.venv\Scripts\python.exe -m bist_harness.cli live-question --question "$soru" --output "reports/prova/canli-$(Get-Date -Format yyyyMMdd-HHmmss).json"
```

Örnek canlı soru: “Otomotiv sektöründe FROTO ve TOASO arasında 15.05.2026 itibarıyla son 20 işlem gününde sektör medyanının en çok gerisinde kalan hisse hangisidir?” Çıktıda `as_of`, seçilen senaryo ve araç parametreleri üzerinden tarihin ve hisselerin doğru anlaşıldığını gösterebilirsin.

**Beş örneği modelle yeniden çalıştırmak için** aşağıdaki komutu kullan. Bu komut, [questions.txt](../questions.txt) içindeki beş örneğin kodda tanımlanmış karşılıklarını sırayla işler. JSON ve Markdown için ayrı prova yolları verildiğinden teslim kayıtları korunur. Hocanın yönergesine göre bu beş çalıştırmayı sunumdan önce hazırlamak yeterlidir.

```powershell
$oturum = Get-Date -Format yyyyMMdd-HHmmss
.\.venv\Scripts\python.exe -m bist_harness.cli generate-traces --output "reports/prova/bes-soru-$oturum.json" --markdown "reports/prova/bes-soru-$oturum.md"
```

## Teslimi nasıl anlatırım?

[Sunum yönergesi](../sunum.txt) beş hazır soru-cevap ve tam izlerinin yanı sıra, farklı hisse, sektör veya tarih içeren bir sorunun teslim edilen model ve kodla sınıfta çalıştırılmasını istiyor. [submission.json](../submission.json) Python kodunu, ince ayar verisi ve ayarlarını, LoRA ağırlıklarını, RAG bilgi tabanını ve beş senaryonun iz dosyasını listeliyor. Adaptörün SHA-256 özeti teslim edilen ağırlıkları tanımlıyor. Eğitimin ayrıntıları için [eğitim raporu](../reports/training_report.md) ve [model kartı](model_card.md) açılabilir.
