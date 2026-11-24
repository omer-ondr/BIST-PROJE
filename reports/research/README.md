# Dört araştırma senaryosu

Varsayılan dönem 1 Ocak 2024–10 Eylül 2026. Her JSON dosyasında istek parametreleri, yapılandırmanın ve fiyat kopyalarının SHA-256 özeti, kaynak uyarıları ve hesap sonuçları bulunur. Getiriler JSON içinde ondalık kesir, `gap_pp` alanı yüzde puandır. Kaynaklar güncel sağlayıcı kopyalarıdır. Tarihsel revizyonlar sonuçları etkileyebilir.

| Senaryo | Gözlem | Yorum |
|---|---|---|
| [Perakende](sector.json) | Son 20 seansta MAVI −%5,06, grup medyanı −%1,81. Tarihte eşiklere uyan 162 hisse-gün olayı. 5/10/20 seans sonunda sırasıyla 2/160, 3/160, 20/158 isabet. | 10 Eylül'de sektör medyanı negatif ve en büyük açık 3,25 puan. Adaylık eşiği karşılanmadı. 16 Ocak 2024 BIMAS olayı beş seansta açığı kapatamadı. Temel ve makro nedenlere dair çıkarım için ek kanıt gerekir. |
| [THYAO](calendar.json) | 2024–2025'te 86 tam haftada üç düşüşle başlayan 18 hafta, iki yükselişle biten 5 örüntü. 2026 testinde 29 tam haftada 3 sinyal, 0 tamamlanan örüntü. | Maliyet sonrası ortalama sinyal getirisi eğitim döneminde +%0,42, testte −%0,40. Test dönemi koşulsuz ortalaması +%0,24. 27 Şubat, 15 Mayıs ve 4 Eylül 2026 ile biten haftalarda örüntü gerçekleşmedi. Test örneklemi küçük; istikrarlı örüntü gösterilemedi. |
| [ASELS](technical.json) | 35 alt bant temasından 33'ünün beş seanslık sonucu mevcut. 29 yükseliş ve 4 başarısızlık. | 2 Ağustos 2024 başarısız temas örneği. Düşüş Supertrend ve bulut altı alt grubunda 8/9 başarı, RSI teyidi ve yüksek hacim alt grubunda 0 gözlem. Ufuk bazında paydalar ve dışlamalar JSON'da. |
| [TUPRS](fundamental.json) | Pilot katalogda tek açıklama var. 29 Temmuz 2025 kapanış sonrası KAP açıklamasının ardından ilk açılış 30 Temmuz. XU100'e göre fark 1/5/20 seansta −1,08 / −2,86 / −5,76 puan. | Yirmi seansta hisse yaklaşık %4,13 yükseldi, endeks %9,88 yükseldi. Sektör endeksi XKMYA için kullanılabilir seri bulunamadı. FAVÖK marjı ve Net Borç/FAVÖK kapsam dışı kaldığı için iyileşen çeyrek karşılaştırmasının paydası sıfır. Tam sınav dönemi için ek KAP kayıtları ve sektör verisi gerekir. |

## Hesapları yeniden üretme

Proje kökünde PowerShell kullanarak dört dosyayı üretin:

```powershell
foreach ($s in 'sector','calendar','technical','fundamental') {
    .\.venv\Scripts\python.exe -m bist_harness.cli research $s --output "reports/research/$s.json"
}
```

Ayarlar [araştırma yapılandırmasında](../../configs/research.yaml). CLI'da `--start`, `--as-of` ve `--params <dosya.json>` ile soru değiştirilebilir. Örneğin sektör için parametre dosyası `{"members":["BIMAS.IS","MGROS.IS","MAVI.IS"],"horizon":20,"median_basis":"peers"}` olabilir.

- Sektör örneği üç hissenin tamamının medyanını kullanır. Alternatif `peers` hesabında hedef hisse dışarıda bırakılır ve en az iki başka emsal gerekir. Tarihsel olay için sektör medyan getirisi pozitif, en gerideki hissenin açığı en az 5 puan olmalı. Eşit en düşük değerdeki hisseler dahil edilir. Kapanma, ufuk sonunda ileri göreli getirinin başlangıçtaki puan açığını karşılaması olarak tanımlandı. Bir hissenin ardışık sinyalleri örtüşebilir. Sayılar bağımsız işlem veya portföy kârı değildir.
- Takvim araştırmasında günlük işaretler önceki kapanışa göre belirlenir. İlk üç düşüş bilindiğinde giriş perşembe açılışı, çıkış cuma kapanışıdır. Getiriler üç düşüşle başlayan tüm haftalarda ölçülür. Koşulsuz kıyas aynı dönemdeki uygun tam haftalardır. Tatilli/eksik haftalar dışlanır. Alış ve satışta ayrı ayrı 10 baz puan maliyet uygulanır. Önceden seçilmiş tek hipotez incelendi; daha fazla örüntü taranırsa çoklu test düzeltmesi gerekir.
- Bilanço tepkisi giriş seansının açılışından sayılır. İlk seansın kapanışı 1 günlük ufuktur. Hisse ve endeks aynı tarihlerde karşılaştırılır. Eksik uç, eksik ara seans veya henüz tamamlanmamış pencere için değer null olur. Ölçülen ilişki nedensellik göstermez.
