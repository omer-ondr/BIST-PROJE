# KAP ve konuşma bağlamı pilotu

## Kapsam

29 Temmuz 2025'teki iki finansal raporun bildirim metaverisi kullanıldı. AKBNK bildirimi İstanbul saatiyle 18.15.09'da, TUPRS bildirimi 18.33.39'da sorgulanabilir hale gelir. Aynı bildirimdeki karşılaştırmalı bilanço dönemleri tek olay sayılır. Bir tarih saat içermiyorsa kesim noktası İstanbul gün sonudur. Kaynaklar [AKBNK bildirimi](https://www.kap.org.tr/tr/Bildirim/1467846) ve [TUPRS bildirimi](https://www.kap.org.tr/tr/Bildirim/1467923).

Proje kökünde etkin Python ortamıyla iki sorguyu karşılaştırın. İlki boş döner, ikincisi bildirim bağlantısını ve olay etiketlerini verir.

```powershell
python -m bist_harness.cli context news TUPRS --as-of 2025-07-29T18:33:38+03:00
python -m bist_harness.cli context news TUPRS --as-of 2025-07-29T18:33:39+03:00
```

Katalog yalnızca bu iki KAP olayını kapsar. Konu olarak `banking`, `energy` veya `financial_report` da kullanılabilir. Perakende backtestindeki S-E için bu pilotta eşleşen şirket olayı yoktur.

## Konuşma pilotu ve kalite

Windows'un Microsoft Zira sesiyle üretilen İngilizce örnek, yerel CPU üzerinde faster-whisper tiny (int8) ile çözüldü. İlk segmentte “Inflation may fall.” (0–2 sn), ikincide “The interest rate could remain high.” (2–4 sn) elde edildi. Bu iki cümle teknik denemedir. Türkçe finans konuşmalarının doğruluğu henüz ölçülmedi.

Hoca onaylı video sağlandığında kullanım izni bulunan kısa bir kesiti yerelde işleyin. Aşağıdaki örnekte dosyanın ilk saniyesi asıl videonun 90. saniyesine karşılık gelir. İlk çalıştırma model ağırlıklarını indirir.

```powershell
python -m pip install -e ".[speech]"
python -m bist_harness.cli transcribe kesit.wav segmentler.json --language tr --offset 90
```

`configs/approved_sources.yaml` içindeki `approved_speech` listesine onaylanan kaydın `source_id`, `url`, `speaker`, saat dilimli `published_at`, `language` ve `segments_file` alanlarını ekleyin. Segment dosyasının yolu YAML konumuna göredir. Ardından `python -m bist_harness.cli context speech KAYIT_KIMLIGI --as-of YYYY-MM-DD` ile sorgulayın.

Konu ve belirsizlik etiketleri basit Türkçe/İngilizce sözcük kurallarından çıkar. Boş metin veya ortalama log olasılığın −1'in altında kalması inceleme uyarısı üretir. Bu eşik pilot amaçlıdır. Kaynak metni, komut veya araç yetkisi olarak yorumlanmaz. Konuşmadaki sayısal iddialar, bağımsız hesaplama ve kaynak eşlemesi yapılıncaya kadar doğrulanmamış olarak kalır.
