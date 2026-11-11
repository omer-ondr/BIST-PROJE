# Uygulama kaydı — plan: plan.md

## Görev 1: tamamlandı

- Kapsam: Kullanıcının ilk adımdan başlama isteği; iskelet, sözleşmeler ve CLI.
- Karar: Yeni, henüz Git deposu olmayan klasörde `feat/project-contracts`
  dalı oluşturuldu. Korunacak mevcut kod/dal olmadığından ayrı worktree yok.
- Karar: Yerelde yalnızca Python 3.14.7 mevcut. İlk adım izole `.venv`
  üzerinde doğrulanacak; Python 3.11 Colab hedefi korunuyor. GPU/eğitim
  bağımlılıkları yerel temel pakete eklenmiyor.
- Arayüz kontrolü: Görev 1'in sekiz ortak modeli sonraki veri, kanıt,
  backtest ve harness görevlerine temel olacak. Zamanlar UTC'ye normalize
  edilir; timezone'suz zamanlar ve bilinmeyen alanlar reddedilir.
- Ayrım: Alan/enum doğrulaması bu görevde; point-in-time birleştirme,
  kaynak ilişkileri ve kalite kapısının iş kuralları sonraki görevlerdedir.
- İlk paket kurulumunda henüz oluşturulmamış `src/` nedeniyle setuptools
  durdu. Kaynak dizini oluşturuldu; davranış kodu eklenmeden kurulum tekrarlandı.
- RED: Şema testleri eksik modül hatasıyla, iki CLI testi eksik giriş nedeniyle
  başarısız oldu. Uygulama sonrası tüm 11 test geçti.
- GREEN: `python -m pytest -q` 11 passed; modül ve kurulu konsol yardım girişleri
  çalıştı; `pip check` bağımlılık sorunu bulmadı. Yerel sürümler kaydedildi.
- Bağımsız inceleme: kritik/önemli bulgu yok; inceleyen de 11 testi çalıştırdı.
  Diğer sözleşmelerin round-trip ve gate enum testleri, ilgili tüketici görevleri
  geliştirilirken genişletilebilir (düşük öncelikli öneri).
- `AGENTS.md` ve iki kaynak belge değiştirilmedi. Model/veri indirilmedi;
  Colab kredisi kullanılmadı.

## Sonraki adım

Görev 2: fiyat kaynağı erişimi, üç hisselik pilot, seans takvimi ve veri manifesti.
