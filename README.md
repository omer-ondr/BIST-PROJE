# BIST Finansal Araştırma Sistemi

BIST hisseleri için eğitim amaçlı, kanıta dayalı finansal analiz ve gruba özel
LLM projesi. Gereksinimler ve görevler [plan.md](plan.md) içinde.

## Mevcut kapsam

İlk adım: Python paketi, ortak veri sözleşmeleri, CLI yardım ekranı ve testler.
Henüz veri indirme, finansal analiz, MCP sunucusu veya eğitilmiş model yoktur.
Uygulama gerçek emir göndermez.

## Windows kurulumu

Python 3.11 veya üzeri gerekir. Yerel ilk doğrulama Python 3.14.7 üzerinde
yapılır; bu, ilerideki PyTorch/Colab ortamının 3.14 uyumluluğu iddiası değildir.
Komutları proje klasöründe PowerShell ile çalıştırın:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m bist_harness.cli --help
.\.venv\Scripts\python.exe -m pytest -q
```

Sanal ortamı aktive etmek gerekmez. Kurulumdan sonra alternatif giriş:
`.\.venv\Scripts\bist-harness.exe --help`.

Aynı Windows/Python 3.14 ortamındaki denenmiş bağımlılık sürümleri
`requirements-local.lock.txt` içindedir. Tekrar kurulum için önce
`python -m pip install -r requirements-local.lock.txt`, ardından
`python -m pip install -e . --no-deps` komutlarını sanal ortamda çalıştırın.
Bu sürüm kaydı Colab/GPU ortamının kilit dosyası değildir.

## Yapı ve veri sözleşmeleri

- `src/bist_harness/schemas.py`: kaynak, istek, kanıt, araç, backtest ve sonuç modelleri.
- `src/bist_harness/cli.py`: komut satırı girişi.
- `tests/unit/`: ağ ve GPU gerektirmeyen kontroller.
- `docs/progress.md`: uygulama kararları ve doğrulama kaydı.

Zamanlar saat dilimi içermeli; içeride UTC kullanılır. Bilinmeyen alanlar ve
izin verilmeyen analitik eylemler reddedilir. Bu doğrulama, ilerideki veri
sızıntısı/kalite kontrollerinin yerine geçmez. Sayısal araç payload'ları JSON
uyumlu değerler taşır; finansal tablo sözleşmeleri ilgili görevlerde daraltılır.

## Eğitim ve donanım

Yerel donanım: i5-9300H, GTX 1650 4 GB VRAM, 24 GB RAM. Eğitim Colab'da,
Python 3.11 hedefli ayrı ortamda Qwen3-4B-Instruct-2507 ve QLoRA ile planlandı.
Eğitim kütüphaneleri, model dosyaları ve Colab kilit dosyası henüz eklenmedi.

## Katkı ve doğrulama

Python'da dört boşluk, fonksiyon/modüllerde `snake_case`, sınıflarda `PascalCase`
kullanın. Anlamlı davranış testlerini değişiklikle birlikte ekleyin. Henüz linter
veya formatter yapılandırılmadı. Tüm mevcut testleri `python -m pytest -q`
ile çalıştırın; `gpu` ve `network` işaretleri sonraki entegrasyon testleri içindir.

Gizli anahtarları kaynak dosyalarına koymayın. `.env`, `data/`, `artifacts/` ve
`.venv/` Git dışında tutulur; örnek ayarlar `.env.example` içinde. İlk adım
hiçbir API anahtarı gerektirmez. Ödev PDF'si, `important.txt` ve `AGENTS.md`
özgün haliyle korunur.
