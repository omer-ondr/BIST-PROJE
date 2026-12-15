"""Regenerate notebooks/02_colab_train.ipynb from the repository sources (keeps notebook == repo, checked by tests)."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DRIVE_ROOT = "/content/drive/MyDrive/BIST-Proje"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(target: str, source: Path | str) -> dict:
    body = source if isinstance(source, str) else source.read_text(encoding="utf-8")
    return code(f"%%writefile {target}\n{body.rstrip()}\n")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))
    hashes = cfg["hashes"]
    name = Path(cfg["output"]).name  # e.g. qwen-bist-v4
    DRIVE_OUT = f"{DRIVE_ROOT}/{name}"
    colab_cfg = dict(cfg, output=DRIVE_OUT)
    cells = [
        md(f"""
# BIST projesi — Qwen3-4B QLoRA eğitimi ({name}: SFT v3 verisi, {cfg['epochs']} epoch, karar ağırlığı {cfg.get('decision_weight', 1.0)})
1. **Çalışma zamanı → GPU** seçin (T4 yeterli; L4/A100 daha hızlı).
2. İlk hücre Drive'ı bağlar ve `train.jsonl` + `validation.jsonl` dosyalarını ister (SHA-256 kontrol edilir).
3. *Pilot* hücresi 3 adımlık kısa bir deneme yapar (bellek ve süre ölçümü). Sorun yoksa *Tam eğitim* hücresini çalıştırın.
4. Kontrol noktaları Drive'a yazılır; kesinti olursa defteri yeniden çalıştırmak eğitime kaldığı yerden devam eder.
5. Son hücre adaptörü zip'leyip indirir; adaptörün SHA-256 özeti `training.json` içindedir.
"""),
        code(f"""
from pathlib import Path
import hashlib, json, os, subprocess, sys
from google.colab import drive, files

subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=True)
drive.mount("/content/drive")
work = Path("/content/bist-train")
work.mkdir(exist_ok=True)
os.chdir(work)
out = Path("{DRIVE_OUT}")
out.mkdir(parents=True, exist_ok=True)
for folder in ["bist_harness/llm", "tests/integration", "configs", "{cfg['data_dir']}"]:
    Path(folder).mkdir(parents=True, exist_ok=True)
(Path("bist_harness") / "__init__.py").touch()
(Path("bist_harness/llm") / "__init__.py").touch()
expected = {json.dumps({f"{k}.jsonl": v for k, v in hashes.items()}, indent=4)}
data_dir = Path("{cfg['data_dir']}")
drive_data = out / "data"
drive_data.mkdir(exist_ok=True)
def valid(p, name):
    return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == expected[name]
# the data files may already be on Drive from an earlier run with the same dataset
earlier = [drive_data] + sorted(Path("{DRIVE_ROOT}").glob("*/data"))
for name in expected:
    for folder in earlier:
        if not valid(data_dir / name, name) and valid(folder / name, name):
            (data_dir / name).write_bytes((folder / name).read_bytes())
if not all(valid(data_dir / n, n) for n in expected):
    print("train.jsonl ve validation.jsonl dosyalarını birlikte seçin.")
    upload = files.upload()
    for name, digest in expected.items():
        raw = next((v for v in upload.values() if hashlib.sha256(v).hexdigest() == digest), None)
        if raw is None:
            raise ValueError(f"Eksik veya farklı veri dosyası: {{name}}")
        (data_dir / name).write_bytes(raw)
        (drive_data / name).write_bytes(raw)
print("Veri dosyalarının SHA-256 özetleri doğrulandı.")
"""),
        md("## Ortam ve proje kodu\nPaketler kurulur; eğitim/çıkarım kodu depodaki dosyaların birebir kopyasıdır."),
        code("""
py = sys.executable
def run(*args):
    # stream the child's output into the cell so errors are visible
    proc = subprocess.Popen([py, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in proc.stdout:
        print(line, end="")
        tail = (tail + [line])[-60:]
    if proc.wait():
        raise RuntimeError("Komut başarısız oldu; hatanın ayrıntısı yukarıdaki çıktıda:\\n" + "".join(tail[-25:]))
run("-m", "pip", "install", "-q", "-U", "transformers>=4.55,<5", "peft>=0.15.0",
    "accelerate>=1.4.0", "bitsandbytes>=0.45.0", "PyYAML>=6.0", "pytest>=8.0", "jinja2>=3.1")
run("-c", "import torch,bitsandbytes,transformers,peft; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(), transformers.__version__)")
os.environ["PYTHONPATH"] = str(work)
os.environ["BIST_PILOT_OUTPUT"] = str(out)
"""),
        writefile("bist_harness/llm/train.py", ROOT / "src/bist_harness/llm/train.py"),
        writefile("bist_harness/llm/inference.py", ROOT / "src/bist_harness/llm/inference.py"),
        writefile("tests/integration/test_model_reload.py", ROOT / "tests/integration/test_model_reload.py"),
        writefile("configs/train.yaml", yaml.safe_dump(colab_cfg, sort_keys=False, allow_unicode=True)),
        md("## Pilot (2 adım, en uzun örneklerle)\nEn uzun örneklerle bellek tepe noktasını ve hızı ölçer; tam eğitimi etkilemez (ayrı klasöre yazar)."),
        code("""
import yaml, time
pilot = yaml.safe_load(Path("configs/train.yaml").read_text())
pilot.update(max_steps=2, pilot=True, output="/content/pilot-run", evals_per_epoch=1, eval_examples=2)
Path("configs/pilot.yaml").write_text(yaml.safe_dump(pilot, sort_keys=False))
t = time.time()
run("-m", "bist_harness.llm.train", "configs/pilot.yaml")
rep = json.loads(Path("/content/pilot-run/training.json").read_text())
print({k: rep[k] for k in ["steps", "peak_vram_gib", "train_runtime_seconds", "pilot_train_tokens"]})
sec_per_token = rep["train_runtime_seconds"] / rep["pilot_train_tokens"]
print("Tepe bellek (GiB, en uzun örneklerle):", round(rep["peak_vram_gib"], 2))
print("Kaba tahmini tam eğitim süresi (dk, iyimser değil):", round(sec_per_token * rep["full_train_tokens"] * pilot["epochs"] / 60))
"""),
        md("## Tam eğitim\nKesinti olursa bu hücreyi yeniden çalıştırın: son kontrol noktasından devam eder."),
        code("""
if not (out / "training.json").is_file():
    run("-m", "bist_harness.llm.train", "configs/train.yaml")
report = json.loads((out / "training.json").read_text())
print({key: report[key] for key in ["steps", "epochs_completed", "initial_validation_loss", "best_validation_loss",
                                    "gpu", "peak_vram_gib", "seconds", "adapter_sha256"]})
for row in report["validation_loss_curve"]:
    print(row)
"""),
        md("## Kaydedilen adaptörü yeniden açma\nAyrı bir Python işleminde adaptör ağırlıkları ve tek bir doğrulama örneği kontrol edilir."),
        code("""
run("-m", "pytest", "tests/integration/test_model_reload.py", "-q", "--disable-warnings")
result = json.loads((out / "reload.json").read_text())
print("Model:", result["response"][:1500])
"""),
        code("""
import shutil
archive = shutil.make_archive("/content/" + out.name, "zip", out, ".")
print(archive, hashlib.sha256(Path(archive).read_bytes()).hexdigest())
files.download(archive)
"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "notebooks/02_colab_train.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("notebooks/02_colab_train.ipynb written")


if __name__ == "__main__":
    main()
