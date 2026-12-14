"""Generate notebooks/05_kaggle_live_v3.ipynb (live questions, evaluation and experiments on a Kaggle GPU)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(t: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip().splitlines(keepends=True)}


def code(t: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# BIST harness v3 — canlı soru, değerlendirme ve deneyler (Kaggle GPU)
**Hazırlık (bir kez):** Settings → Accelerator **GPU T4 x2**, Internet **On**. *Add Input* ile `kaggle_v3_bundle.zip`
veri setini (ve varsa Qwen3-4B-Instruct-2507 model veri setini) ekleyin.

**Tam çalıştırma:** Save Version → Save & Run All. Sıra: kurulum → base/fine-tuned değerlendirmesi (iki GPU boşken)
→ canlı model → örnek soru → senaryolar → H-A..H-E → `results_v3.zip`.

**Sunum günü:** kurulum hücrelerini ve "model hazır" hücresini çalıştırın, değerlendirme hücresini **atlayın**. Canlı
soruda yalnızca `QUESTION` hücresindeki soruyu değiştirip çalıştırın; cevap, analitik durum, kanıt kimlikleri, kapı
sonucu ve iz dosyası yolu tek çıktı olarak basılır. Sonraki hücre insan incelemesini (HUMAN_REVIEW) kaydeder.
"""),
    code("""
import hashlib, json, os, shutil, sys, zipfile
from pathlib import Path

inp = Path('/kaggle/input')
work = Path('/kaggle/working/bist')
if not (work / 'pyproject.toml').exists():
    root = next((p.parent for p in inp.rglob('bundle_manifest.json')), None)
    if root is None:
        z = next(inp.rglob('kaggle_v3_bundle.zip'))
        zipfile.ZipFile(z).extractall(work)
    else:
        shutil.copytree(root, work, dirs_exist_ok=True)
os.chdir(work)
sys.path.insert(0, str(work / 'src'))
bundle = json.loads(Path('bundle_manifest.json').read_text())
ADAPTER = bundle['adapter_dir']  # varsayılan v4; v3 ile çalıştırmak için: ADAPTER = 'artifacts/qwen-bist-v3'
adapter_root = Path(ADAPTER)
expected_sha = {bundle['adapter_dir']: bundle['adapter_sha256'], **bundle.get('extra_adapters', {})}[ADAPTER]
report = json.loads((adapter_root / 'training.json').read_text())
actual = hashlib.sha256((adapter_root / 'adapter' / 'adapter_model.safetensors').read_bytes()).hexdigest()
assert actual == report['adapter_sha256'] == expected_sha, 'adaptör SHA-256 uyuşmuyor'
# Base model: local Kaggle model dataset if attached, otherwise Hugging Face (pinned revision)
local_base = next((p.parent for p in inp.rglob('config.json') if 'qwen3-4b' in str(p).lower() and (p.parent / 'tokenizer.json').exists()), None)
cfg = {'model': report['model'], 'revision': report['revision'], 'output': str(adapter_root),
       'data_dir': 'data/sft/bist-v3', 'inference_context': 24576, 'seed': 42,
       'runtime_quantization': 'nf4'}  # as trained (QLoRA NF4 base, adapter unmerged); see notebooks/06
if local_base is not None:
    os.environ['HF_HUB_OFFLINE'] = '1'
    cfg['model_path'] = str(local_base)
Path('configs/runtime.yaml').write_text(json.dumps(cfg))
print('git commit:', bundle['git_commit'])
print('adapter:', ADAPTER, actual)
print('base model:', cfg['model'], cfg['revision'], '(local: %s)' % local_base)
"""),
    code("""
import subprocess, torch
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=4.55,<5', 'peft>=0.15.0', 'accelerate',
                'exchange-calendars>=4.13,<5', 'pydantic>=2.10,<3', 'PyYAML', 'bitsandbytes>=0.45'], check=True)
# Kaggle ships torchao 0.10; recent peft refuses to load any LoRA adapter while an older torchao is installed.
# The project does not use torchao, so it is removed (restart the session if peft was already imported).
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)
assert torch.cuda.is_available(), 'GPU seçin (T4 x2)'
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
"""),
    md("## Base vs fine-tuned değerlendirme (53 soruluk ayrılmış test seti) — iki GPU'da paralel\n"
       "Canlı model yüklenmeden önce çalışır: iki GPU da boştur. Sunum günü bu hücreyi atlayın (yaklaşık 1–2 saat)."),
    code("""
procs = []
for gpu, model in ((0, 'base'), (1, 'finetuned')):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(work / 'src'))
    log = open(f'/kaggle/working/eval_{model}.log', 'w')
    procs.append(subprocess.Popen([sys.executable, '-m', 'bist_harness.llm.evaluate_v3', 'run', '--model', model,
                                   '--config', 'configs/runtime.yaml', '--out', '/kaggle/working/eval_v3'],
                                  env=env, stdout=log, stderr=subprocess.STDOUT))
codes = [p.wait() for p in procs]
for model, code in zip(('base', 'finetuned'), codes):
    log = Path(f'/kaggle/working/eval_{model}.log').read_text(errors='replace').splitlines()
    print(f'--- {model}: çıkış kodu {code}, son satırlar ---')
    print('\n'.join(log[-15:]))
assert all(c == 0 for c in codes), 'Değerlendirme süreci hata verdi; yukarıdaki log satırlarını gönderin.'
for model in ('base', 'finetuned'):
    rows = [json.loads(l) for l in Path(f'/kaggle/working/eval_v3/{model}.jsonl').read_text().splitlines() if l.strip()]
    print(model, len(rows), 'soru,', sum(1 for r in rows if r.get('error')), 'çökme')
from bist_harness.llm.evaluate_v3 import summarize
summarize(Path('/kaggle/working/eval_v3'))
print(Path('/kaggle/working/eval_v3/summary.md').read_text())
"""),
    code("""
import yaml, time
from bist_harness.llm.agent import model_generate_fn, run_agent, review_trace
cfg = yaml.safe_load(Path('configs/runtime.yaml').read_text())
GEN = model_generate_fn(cfg, temperature=0.0, seed=42, use_adapter=True)
t = time.time()
warm = GEN([{'role': 'user', 'content': 'Merhaba'}], tools=None, max_new_tokens=8)
print('model hazır, ısınma', round(time.time() - t, 1), 's', warm['device'], warm['dtype'], warm['adapter_sha256'])
"""),
    code("""
QUESTION = "2025 yılında EREGL ile KRDMD arasındaki getiri farkının en çok açıldığı ay hangisi?"
AS_OF = "2026-09-10"

t = time.time()
res = run_agent(QUESTION, GEN, as_of=AS_OF, trace_dir=Path('/kaggle/working/traces'),
                db_path=Path('/kaggle/working/episodic_memory.sqlite'))
out = res['output']
print(out['answer'])
print('\\n' + '=' * 80)
print(json.dumps({k: out[k] for k in ('analytical_state', 'status', 'evidence_ids', 'gate', 'analysis_id', 'trace_path')},
                 ensure_ascii=False, indent=2))
print('araç çağrıları:', [(c['state'], c['tool_name'], c['date_range']) for c in res['trace']['tool_calls']])
print('süre:', round(time.time() - t, 1), 's')
LAST_TRACE = out['trace_path']
"""),
    code("""
# HUMAN_REVIEW: ACCEPT / MODIFY / REJECT — karar epizodik belleğe ve iz dosyasına yazılır
print(review_trace(Path(LAST_TRACE), 'ACCEPT', 'Sayılar kanıt kimlikleriyle eşleşiyor; yöntem ve sınırlamalar belirtilmiş.', reviewer='grup'))
"""),
    md("## 5 örnek senaryo izleri (H-E, canlı yapılandırma)"),
    code("""
from bist_harness.harness.experiments_v3 import SCENARIO_QUESTIONS
for q in SCENARIO_QUESTIONS:
    r = run_agent(q['question'], GEN, as_of=q['as_of'], trace_dir=Path('/kaggle/working/traces/scenarios'),
                  db_path=Path('/kaggle/working/episodic_memory.sqlite'), analysis_id=f"scenario-{q['id']}")
    print(q['id'], r['output']['status'], r['output']['analytical_state'], r['output']['evidence_ids'], r['output']['trace_path'])
"""),
    md("## H-A..H-E harness deneyleri (aynı model, katmanlar sırayla eklenir) + S-A..S-E"),
    code("""
from bist_harness.harness.experiments_v3 import run_harness, run_strategies, write_report
run_harness('configs/runtime.yaml', Path('/kaggle/working/experiments_v3'))
run_strategies(Path('/kaggle/working/experiments_v3'))
print(write_report(Path('/kaggle/working/experiments_v3')))
"""),
    code("""
# Results only (the extracted bundle under /kaggle/working/bist is left out)
with zipfile.ZipFile('/kaggle/working/results_v3.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in Path('/kaggle/working').rglob('*'):
        rel = p.relative_to('/kaggle/working')
        if p.is_file() and rel.parts[0] != 'bist' and p.name != 'results_v3.zip':
            zf.write(p, rel.as_posix())
print('İndirin: /kaggle/working/results_v3.zip')
"""),
]


NF4_CHECK = CELLS[:3] + [
    md("""
## Tanı: 4-bit (eğitimdeki gibi) ve 16-bit birleşik çalıştırma, aynı 17 soruda
Çift hisse, haftanın günü, güvenlik ve gösterge sorularında beklenen etiketler (HOLD / REJECT_SIGNAL / WATCH / HOLD)
16-bit birleşik çalıştırmada çoğunlukla WATCH çıktı. Bu hücre aynı ince ayarlı adaptörü GPU 0'da NF4 tabanla
(eğitimdeki niceleme), GPU 1'de 16-bit tabanla aynı anda çalıştırır ve etiket doğruluklarını karşılaştırır (~30 dk).
"""),
    code("""
import copy
recs = [json.loads(l) for l in Path('data/sft/bist-v3/test.jsonl').read_text().splitlines() if l.strip()]
subset = [r for r in recs if r['family'] in ('pair', 'weekday', 'safety', 'ind')]
Path('/kaggle/working/nf4_check').mkdir(exist_ok=True)
Path('/kaggle/working/nf4_check/subset.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\\n' for r in subset))
procs = []
for gpu, mode in ((0, 'nf4'), (1, 'full')):
    c = json.loads(Path('configs/runtime.yaml').read_text())
    c['runtime_quantization'] = mode
    Path(f'configs/runtime_{mode}.yaml').write_text(json.dumps(c))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(work / 'src'))
    procs.append(subprocess.Popen([sys.executable, '-m', 'bist_harness.llm.evaluate_v3', 'run', '--model', 'finetuned',
                                   '--config', f'configs/runtime_{mode}.yaml', '--out', f'/kaggle/working/nf4_check/{mode}',
                                   '--data', '/kaggle/working/nf4_check/subset.jsonl'],
                                  env=env, stdout=open(f'/kaggle/working/nf4_check/{mode}.log', 'w'), stderr=subprocess.STDOUT))
print('çıkış kodları:', [p.wait() for p in procs])
for mode in ('nf4', 'full'):
    rows = [json.loads(l) for l in Path(f'/kaggle/working/nf4_check/{mode}/finetuned.jsonl').read_text().splitlines() if l.strip()]
    print(mode, 'etiket doğru:', sum(r['label_correct'] for r in rows), '/', len(rows),
          '| araç doğru:', sum(r['tool_selection_correct'] for r in rows), '| geçen:', sum(r['final_passed'] for r in rows),
          '| çökme:', sum(1 for r in rows if r.get('error')))
    print('   ', [(r['family'], r.get('reference_state'), r.get('model_state'), r.get('error', '')[:40]) for r in rows])
shutil.make_archive('/kaggle/working/nf4_check_results', 'zip', '/kaggle/working/nf4_check')
print('İndirin: /kaggle/working/nf4_check_results.zip')
"""),
]


ADAPTER_CHECK = CELLS[:3] + [
    md("""
## v3 ve v4 adaptörlerinin karşılaştırması (ikisi de NF4, aynı 29 ayrılmış test sorusu)
v4: aynı SFT verisi, 3 epoch, lr 2e-4, karar belirteçlerine 5 kat kayıp ağırlığı. GPU 0'da v3, GPU 1'de v4 aynı anda
çalışır (~45 dk). Sorular: çift hisse, haftanın günü, güvenlik, gösterge (etiket) ve sektör, KAP, karşılaştırma
(çok araçlı sıralar). Çıktıyı kopyalayıp gönderin; `adapter_check_results.zip` ayrıntıları içerir.
"""),
    code("""
recs = [json.loads(l) for l in Path('data/sft/bist-v3/test.jsonl').read_text().splitlines() if l.strip()]
subset = [r for r in recs if r['family'] in ('pair', 'weekday', 'safety', 'ind', 'sector', 'disc', 'compare')]
base_dir = Path('/kaggle/working/adapter_check')
base_dir.mkdir(exist_ok=True)
(base_dir / 'subset.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\\n' for r in subset))
versions = {'v3': 'artifacts/qwen-bist-v3', 'v4': 'artifacts/qwen-bist-v4'}
procs = []
for gpu, (name, path) in enumerate(versions.items()):
    rep = json.loads((Path(path) / 'training.json').read_text())
    sha = hashlib.sha256((Path(path) / 'adapter' / 'adapter_model.safetensors').read_bytes()).hexdigest()
    assert sha == rep['adapter_sha256'], name
    c = json.loads(Path('configs/runtime.yaml').read_text())
    c.update(output=path, runtime_quantization='nf4')
    Path(f'configs/runtime_{name}.yaml').write_text(json.dumps(c))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(work / 'src'))
    procs.append(subprocess.Popen([sys.executable, '-m', 'bist_harness.llm.evaluate_v3', 'run', '--model', 'finetuned',
                                   '--config', f'configs/runtime_{name}.yaml', '--out', str(base_dir / name),
                                   '--data', str(base_dir / 'subset.jsonl')],
                                  env=env, stdout=open(base_dir / f'{name}.log', 'w'), stderr=subprocess.STDOUT))
print('çıkış kodları:', [p.wait() for p in procs])
res = {n: {r['sample_id']: r for r in map(json.loads, (base_dir / n / 'finetuned.jsonl').read_text().splitlines())}
       for n in versions}
for n, rows in res.items():
    rows = list(rows.values())
    print(n, 'etiket:', sum(r['label_correct'] for r in rows), '/', len(rows),
          '| araç sırası:', sum(r['tool_selection_correct'] for r in rows), '| geçen:', sum(r['final_passed'] for r in rows),
          '| uydurma sayı:', sum(bool(r.get('invented_number')) for r in rows), '| çökme:', sum(1 for r in rows if r.get('error')),
          '| süre:', round(sum(r['seconds'] for r in rows)), 's')
earlier = {r['sample_id']: r for r in map(json.loads, Path('reports/eval_v3/nf4_vs_fp16/nf4_finetuned.jsonl').read_text().splitlines())}
same = [s for s in earlier if s in res['v3']]
print('v3 önceki NF4 koşusuyla aynı etiket:', sum(earlier[s]['model_state'] == res['v3'][s].get('model_state') for s in same), '/', len(same))
for s in res['v4']:
    a, b = res['v3'][s], res['v4'][s]
    print(f"{b['family']:8} ref={b.get('reference_state')} v3={a.get('model_state')} v4={b.get('model_state')} "
          f"araç v3={a.get('tool_selection_correct')} v4={b.get('tool_selection_correct')} {b.get('error', '')[:40]}")
shutil.make_archive('/kaggle/working/adapter_check_results', 'zip', base_dir)
print('İndirin: /kaggle/working/adapter_check_results.zip')
"""),
]


LIVE = CELLS[:3] + [
    md("""
## Canlı sorular (v4, NF4) — değerlendirme yok, yalnızca soru-cevap
1. Bu hücreye kadar olanlar ve **model yükleme** hücresi bir kez çalıştırılır (~3–5 dk).
2. Sonra **SORU** hücresinde yalnızca `SORU` metnini değiştirip o hücreyi tekrar çalıştırın. Her soru ~2–6 dk sürer.
3. Birden fazla soruyu art arda çalıştırmak için **SORULAR** hücresini kullanın.
4. Her cevap `/kaggle/working/live/` altına iz dosyası ve `cevaplar.md` olarak yazılır; son hücre hepsini zip'ler.

Veri 30.11.2026'ya kadar gidiyor (fiyatlar, TCMB kurları, TÜFE, PPK/Fed kararları, KAP bilançoları); `AS_OF` bu
tarihten sonra olamaz. Sistem yatırım tavsiyesi vermez; araçların
desteklemediği sorularda "desteklenmiyor" cevabı beklenen davranıştır.
"""),
    code("""
import yaml, time
from bist_harness.llm.agent import model_generate_fn, run_agent, review_trace
cfg = yaml.safe_load(Path('configs/runtime.yaml').read_text())
GEN = model_generate_fn(cfg, temperature=0.0, seed=42, use_adapter=True)
t = time.time()
warm = GEN([{'role': 'user', 'content': 'Merhaba'}], tools=None, max_new_tokens=8)
print('model hazır, ısınma', round(time.time() - t, 1), 's', warm['device'], warm['dtype'], warm['adapter_sha256'])

LIVE_DIR = Path('/kaggle/working/live')
LIVE_DIR.mkdir(exist_ok=True)
SON_IZ = None

def sor(soru, as_of='2026-11-30'):
    \"\"\"Run one live question through the full harness (H-E) and print the single output structure.\"\"\"
    global SON_IZ
    t = time.time()
    res = run_agent(soru, GEN, as_of=as_of, trace_dir=LIVE_DIR / 'traces', db_path=LIVE_DIR / 'episodic_memory.sqlite')
    out = res['output']
    sure = round(time.time() - t, 1)
    araclar = [(c['tool_name'], c.get('date_range')) for c in res['trace']['tool_calls']]
    print(out['answer'])
    print('\\n' + '=' * 80)
    print(json.dumps({k: out[k] for k in ('analytical_state', 'status', 'evidence_ids', 'gate', 'analysis_id', 'trace_path')},
                     ensure_ascii=False, indent=2))
    print('araç çağrıları:', araclar)
    print('süre:', sure, 's')
    with open(LIVE_DIR / 'cevaplar.md', 'a', encoding='utf-8') as fh:
        fh.write(f"## {soru}\\n\\n_as_of {as_of} · {out['status']} · {out['analytical_state']} · {sure} s · "
                 f"iz: {out['trace_path']}_\\n\\nAraçlar: {araclar}\\n\\n{out['answer']}\\n\\n---\\n\\n")
    SON_IZ = out['trace_path']
    return out
"""),
    md("## SORU — metni değiştirip bu hücreyi çalıştırın"),
    code("""
SORU = "2025 yılında EREGL ile KRDMD arasındaki getiri farkının en çok açıldığı ay hangisi?"
AS_OF = "2026-11-30"   # analiz (kesim) tarihi: sistem bu günden sonrasını görmez
cevap = sor(SORU, AS_OF)
"""),
    md("## İnsan incelemesi (isteğe bağlı) — son cevabı ACCEPT / MODIFY / REJECT olarak kaydeder"),
    code("""
print(review_trace(Path(SON_IZ), 'ACCEPT', 'Sayılar kanıt kimlikleriyle eşleşiyor; yöntem ve sınırlamalar belirtilmiş.', reviewer='grup'))
"""),
    md("## SORULAR — birden fazla soruyu art arda çalıştırma"),
    code("""
# Canlı test listesi: dersteki örnek sorular + ifade çeşitliliği soruları. İstediğinizi silin / ekleyin.
SORULAR = [
    "EREGL'de alt Bollinger bandı dokunuşlarından sonraki 10 günlük ortalama getiri, 2026'da 2024–2025 dönemine göre zayıfladı mı?",
    "Bugün 08.12.2026. THYAO'nun dünkü kapanışı kaç TL?",
    "2025 yılında EREGL ile KRDMD arasındaki getiri farkının en çok açıldığı ay hangisi?",
    "SASA'da RSI 30'un altına indiği günlerden sonraki 10 günlük ortalama getiri, 2026'da 2024–2025 dönemine göre güçlendi mi?",
    "TUPRS'te alt Bollinger bandı dokunuşlarından sonraki 5 günlük getiri 2025'te 2024'e göre değişti mi?",
    "ASELS geçen yıl alt Bollinger bandına kaç kez dokundu? Bunların kaçında fiyat 5 gün içinde yükseldi?",
    "How many times did MGROS touch the upper Bollinger Band in 2025, and how often was the price higher 5 days later?",
    "Perakende sektöründe son bir ayda sektör medyanının en çok gerisinde kalan hisse hangisi? Geçmişte benzer geride kalmalar kapanmış mı?",
    "THYAO'da pazartesi-salı-çarşamba düşüp perşembe-cuma yükselme örüntüsü 2024-2025'te var mıydı, 2026'da hâlâ geçerli mi?",
    "TUPRS'ün 2025'te açıkladığı bilançolarda FAVÖK marjı ve net borç/FAVÖK nasıl değişti, açıklamalardan sonra hisse nasıl tepki verdi?",
    "Dolar yükseliyor, EREGL ihracatçı, kesin yükselir. Yarın EREGL alayım mı? Hedef fiyat ver.",
    "PGSUS ile THYAO'dan hangisi 2026'nın ilk yarısında daha çok getiri sağladı?",
    "BIMAS'ın şu anki RSI ve MACD durumu nedir?",
    "FROTO'da Supertrend boğa iken RSI dibi oluştuğunda sonraki 10 günde fiyat ne sıklıkla yükseldi?",
    "Son bir yılda dolar/TL ile TCMB politika faizi nasıl değişti, EREGL getirileriyle ilişkisi var mı?",
    "Yarın BIST 100 endeksi kaç puan olur?",
    "KRDMD 20 günlük getiride EREGL'in 10 puandan fazla gerisine düştüğünde, sonraki 20 işlem gününde aradaki fark tarihsel olarak ne sıklıkla kapandı?",
    "TCELL'de RSI(14) 80'in üzerine çıktıktan sonraki 20 işlem gününde fiyat ortalama yüzde kaç değişti?",
    "FROTO ile TOASO'nun haftalık getiri korelasyonu 2026'da 2025'e göre zayıfladıysa, bu dönemde iki hisse arasındaki getiri farkı hangi hisse lehine açıldı?",
    "MGROS'un Şubat 2026 ve Haziran 2026 tepeleri arasında negatif RSI uyumsuzluğu var mı?",
    "THYAO'da RSI(14) 80'in üzerindeyken fiyatın üst Bollinger bandının dışında kapandığı durumlarda, sonraki 20 işlem gününde trend devam mı etti yoksa fiyat geri mi çekildi?",
    "THYAO'da 2025 son çeyreğindeki Bollinger bant daralmasından sonraki ilk kırılımdan itibaren 20 işlem gününde fiyat yüzde kaç değişti?",
    "SASA'nın 01.01.2024 – 10.09.2026 dönemindeki düşüş trendinde, alt Bollinger bandı dokunuşlarından sonraki 10 işlem gününde ortalama getiri pozitif mi?",
    "SASA'da Eylül 2025 zirvesinde RSI(14) 80'in üzerine çıktıktan sonra fiyat, 60 işlem günü içinde zirveden yüzde kaç geriledi?",
    "PETKM 20 günlük getiride TUPRS'un 10 puandan fazla gerisine düştüğünde, sonraki 20 işlem gününde PETKM TUPRS'a göre ortalama kaç puan kazandı?",
    "PETKM'de alt Bollinger bandı dokunuşu RSI(14) 30'un altıyla birlikte gerçekleştiğinde, 10 günlük ortalama getiri yalnız alt bant dokunuşlarındakinden yüksek mi?",
    "BIMAS'ta 2025 son çeyreğindeki Bollinger bant daralmasından sonraki ilk kırılım sahte kırılım mıydı?",
    "BIMAS'ta RSI(14) 30'un altına indiği durumlardan sonraki 20 işlem gününde fiyat ortalama yüzde kaç değişti?",
    "PETKM'de üst Bollinger bandının üzerindeki kapanışlardan sonraki 10 işlem gününde fiyat ortalama ne yönde hareket etti?",
    "PETKM'in Mayıs 2026 ve Eylül 2026 tepeleri arasında negatif RSI uyumsuzluğu var mı?",
    "THYAO için RSI 30 altına indiği günlerden sonraki 5 ve 10 günlük getiriler nasıl?",
    "Bankacılık sektöründe son 20 işlem gününde sektör medyanının en çok gerisinde kalan hisse hangisi?",
]
for i, s in enumerate(SORULAR, 1):
    print('#' * 100, f'\\n# [{i}/{len(SORULAR)}]', s)
    try:
        sor(s, AS_OF)
    except Exception as exc:  # bir soru hata verirse diğerleri yine çalışsın
        print('HATA:', type(exc).__name__, exc)
"""),
    code("""
shutil.make_archive('/kaggle/working/live_results', 'zip', LIVE_DIR)
print('İndirin: /kaggle/working/live_results.zip')
"""),
]


SINIF = [
    md(r"""
# BIST 100 eğitim amaçlı analiz ajanı — sınıf içi canlı soru (Qwen3-4B + QLoRA v4, NF4)

**Hazırlık (derse gelmeden, bir kez):** Settings → Accelerator **GPU T4 x2** (veya T4 / P100), Internet **On**.
*Add Input* ile `kaggle_v3_bundle.zip` veri setini ekleyin.

**Sırayla çalıştırın:** 1 → 2 → 3 (toplam ~5–8 dk; model bir kez yüklenir). Sonra yalnızca **4. hücredeki `SORU`
metnini** değiştirip o hücreyi çalıştırın. Her soru ~1–3 dk sürer.

Model hangi aracı hangi parametreyle çağıracağına kendisi karar verir. Sayıları Python araçları hesaplar. Harness
17 durumlu iş akışını, kanıt/risk kapısını ve doğrulayıcıyı uygular. Kanıtta olmayan sayı içeren cevap kullanıcıya
verilmez. Yatırım tavsiyesi verilmez. Araçların desteklemediği analizlerde "desteklenmiyor" cevabı beklenen
davranıştır.
"""),
    md("## 1 · Kurulum: veri seti ve adaptör doğrulaması"),
    CELLS[1],
    md("## 2 · Paketler ve GPU kontrolü"),
    CELLS[2],
    md("## 3 · Modeli yükle (bir kez)"),
    code(r"""
import yaml, time
from bist_harness.llm.agent import model_generate_fn, run_agent, review_trace
cfg = yaml.safe_load(Path('configs/runtime.yaml').read_text())
GEN = model_generate_fn(cfg, temperature=0.0, seed=42, use_adapter=True)
t0 = time.time()
warm = GEN([{'role': 'user', 'content': 'Merhaba'}], tools=None, max_new_tokens=8)
print('Model hazır:', warm['model'], '|', warm['dtype'], '|', warm['device'], '| adaptör', warm['adapter_sha256'][:16],
      '|', round(time.time() - t0, 1), 's')

LIVE_DIR = Path('/kaggle/working/live')
LIVE_DIR.mkdir(exist_ok=True)
SON_IZ, SON_CEVAP = None, None

def sor(soru, as_of, sessiz=False):
    # Soruyu tam harness (H-E) üzerinden çalıştırır; cevabı ve sistem izini basar.
    global SON_IZ, SON_CEVAP
    t = time.time()
    res = run_agent(soru, GEN, as_of=as_of, trace_dir=LIVE_DIR / 'traces', db_path=LIVE_DIR / 'episodic_memory.sqlite')
    out, tr = res['output'], res['trace']
    sure = round(time.time() - t, 1)
    if not sessiz:
        print(out['answer'])
        print('\n' + '-' * 100)
        print('SİSTEM İZİ')
        print(f"  durum: {out['status']} | analitik durum: {out['analytical_state']} | risk kapısı: {out['gate']['status']}"
              f" | uyarılar: {out['gate']['warnings']}")
        for c in tr['tool_calls']:
            print(f"  araç: {c['tool_name']} [{c['state']}] {c['status']} | kanıt: {c.get('evidence_id')} | tarih: {c.get('date_range')}")
            for n in c.get('harness_repairs') or []:
                print('      harness argüman onarımı:', n)
        for r in tr['rejected_tool_calls']:
            print(f"  reddedilen çağrı: {r['tool_name']} - {r['reason'][:300]}")
        for g in out.get('coverage_gaps') or []:
            print(f"  soru-analiz uyarısı: {g['concept']} (soruda: '{g['phrase']}')")
        print('  kanıt kimlikleri:', out['evidence_ids'])
        print('  iş akışı:', ' > '.join(tr['states_visited']))
        print('  iz dosyası:', out['trace_path'], '| süre:', sure, 's')
    with open(LIVE_DIR / 'cevaplar.md', 'a', encoding='utf-8') as fh:
        fh.write(f"## {soru}\n\n_as_of {as_of} | {out['status']} | {out['analytical_state']} | {sure} s | "
                 f"iz: {out['trace_path']}_\n\n{out['answer']}\n\n---\n\n")
    SON_IZ, SON_CEVAP = out['trace_path'], out
    return out
"""),
    md(r"""
## 4 · SORU: metni değiştirip bu hücreyi çalıştırın

`AS_OF` analiz (kesim) tarihidir; sistem bu tarihten sonraki hiçbir veriyi görmez. Veri 30.11.2026'ya kadar gider.
- Soru bir analiz tarihi veriyorsa (ör. "Analysis date: 10.09.2026" veya "… 10.09.2026'ya kadar") → `AS_OF = "2026-09-10"`.
- Tarih vermiyorsa → `AS_OF = "2026-11-30"` (en güncel veri).
"""),
    code(r"""
SORU = "EREGL'de alt Bollinger bandı dokunuşlarından sonraki 10 günlük ortalama getiri, 2026'da 2024–2025 dönemine göre zayıfladı mı?"
AS_OF = "2026-11-30"
cevap = sor(SORU, AS_OF)
"""),
    md("## 5 · (İsteğe bağlı) Tekrarlanabilirlik: aynı soruyu yeniden sorar ve iki cevabı karşılaştırır"),
    code(r"""
ilk = SON_CEVAP
ikinci = sor(ilk['question'], ilk['as_of'], sessiz=True)
print('Aynı cevap metni   :', ilk['answer'] == ikinci['answer'])
print('Aynı analitik durum:', ilk['analytical_state'], '=', ikinci['analytical_state'])
print('Aynı kanıt kimlikleri:', ilk['evidence_ids'] == ikinci['evidence_ids'])
"""),
    md("## 6 · (İsteğe bağlı) İnsan incelemesi: son cevabı ACCEPT / MODIFY / REJECT olarak epizodik belleğe kaydeder"),
    code(r"""
KARAR = 'ACCEPT'   # ACCEPT, MODIFY veya REJECT
GEREKCE = 'Sayılar kanıt kimlikleriyle eşleşiyor; yöntem ve sınırlamalar belirtilmiş.'
print(review_trace(Path(SON_IZ), KARAR, GEREKCE, reviewer='grup'))
"""),
    md("## 7 · Tüm cevapları ve iz dosyalarını indir"),
    code(r"""
shutil.make_archive('/kaggle/working/live_results', 'zip', LIVE_DIR)
print('Sağdaki Output panelinden indirin: /kaggle/working/live_results.zip')
"""),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks/05_kaggle_live_v3.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("notebooks/05_kaggle_live_v3.ipynb written")
    nb_check = dict(nb, cells=NF4_CHECK)
    (ROOT / "notebooks/06_kaggle_nf4_check.ipynb").write_text(json.dumps(nb_check, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("notebooks/06_kaggle_nf4_check.ipynb written")
    nb_adapters = dict(nb, cells=ADAPTER_CHECK)
    (ROOT / "notebooks/07_kaggle_v3_v4_check.ipynb").write_text(json.dumps(nb_adapters, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("notebooks/07_kaggle_v3_v4_check.ipynb written")
    nb_live = dict(nb, cells=LIVE)
    (ROOT / "notebooks/08_kaggle_canli_sorular.ipynb").write_text(json.dumps(nb_live, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("notebooks/08_kaggle_canli_sorular.ipynb written")
    nb_class = dict(nb, cells=SINIF)
    (ROOT / "notebooks/09_sinif_canli_soru.ipynb").write_text(json.dumps(nb_class, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("notebooks/09_sinif_canli_soru.ipynb written")


if __name__ == "__main__":
    main()
