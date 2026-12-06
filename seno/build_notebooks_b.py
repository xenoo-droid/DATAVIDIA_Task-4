import ast
import json
import os

SENO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SENO_DIR)
NB_DIR = os.path.join(SENO_DIR, "notebooks")
MODUL_BERSAMA = ("kode_inti_task4.py", "korupsi.py")


def kode_bersih(path, buang_main=False):
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            pertama = node.body[0]
            if isinstance(pertama, ast.Expr) and isinstance(pertama.value, ast.Constant) and isinstance(pertama.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    if buang_main:
        tree.body = [
            n for n in tree.body
            if not (isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and getattr(n.test.left, "id", "") == "__name__")
        ]
    return ast.unparse(tree)


def sel_md(teks):
    return {"cell_type": "markdown", "metadata": {}, "source": teks.strip("\n").splitlines(True)}


def sel_kode(teks):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": teks.strip("\n").splitlines(True)}


def sel_modul(nama_file, path, buang_main=False):
    return sel_kode(f"%%writefile {nama_file}\n" + kode_bersih(path, buang_main))


def simpan_nb(cells, nama):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"sel-{i:02d}"
    os.makedirs(NB_DIR, exist_ok=True)
    path = os.path.join(NB_DIR, nama)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    return path


SEL_SETUP_MODEL = '''
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import PIL
import torch
import transformers

cv2.setNumThreads(1)
T_MULAI_SESI = time.time()
MODE_SESI = "sesi_1"
BATAS_DETIK_SESI = 36000
JUMLAH_SESI = 2
TOTAL_STEPS_MAKS = 10000
NUM_WORKERS = 2
if MODE_SESI not in ("sesi_1", "sesi_2"):
    raise ValueError(f"MODE_SESI tidak valid: {MODE_SESI}")
if MODE_SESI == "sesi_2":
    state_input = [str(p) for p in Path("/kaggle/input").rglob("state_full.pt")] if Path("/kaggle/input").exists() else []
    if not state_input:
        raise FileNotFoundError("MODE_SESI sesi_2 butuh state_full.pt dari output Commit sesi_1 yang ditambahkan sebagai input")
    print("State sesi sebelumnya:", state_input, flush=True)

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTHONHASHSEED"] = "42"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

info_lingkungan = {
    "mode_sesi": MODE_SESI,
    "batas_detik_sesi": BATAS_DETIK_SESI,
    "jumlah_sesi": JUMLAH_SESI,
    "total_steps_maks": TOTAL_STEPS_MAKS,
    "t_mulai_sesi": T_MULAI_SESI,
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu_count": torch.cuda.device_count(),
    "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines() if shutil.which("nvidia-smi") else [],
    "cpu_count": os.cpu_count(),
    "transformers": transformers.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "opencv": cv2.__version__,
    "pillow": PIL.__version__,
    "model_id": "facebook/mask2former-swin-base-coco-panoptic",
    "repo_lisensi": "MIT",
    "seed": 42,
}
print(json.dumps(info_lingkungan, indent=2), flush=True)
'''

SEL_CACHE = '''
import json
import os
import sys
import time
import numpy as np
import config_dan_seed as cfg

cfg.atur_seed()
paths = cfg.cari_direktori()
cfg.siapkan_impor(paths)
print(json.dumps(paths, indent=2), flush=True)

import kode_inti_task4 as ki
import korupsi
from dataset_b import DatasetPanopticB, bangun_cache_train

manifest = bangun_cache_train(paths["train_ann"], paths["train_images"], paths["cache_dir"], n_proses=max(1, min(4, os.cpu_count() or 1)), sisi_cache=cfg.SISI_CACHE)
print(f"cache: {len(manifest['info'])} gambar, {manifest['total_mb']} MB, dibangun {manifest['detik_bangun']} s", flush=True)

profil_data = {}
for nama, cache_dir, n_item in (("tanpa_cache", None, 6), ("dengan_cache", paths["cache_dir"], 24)):
    ds = DatasetPanopticB(paths["train_ann"], paths["train_images"], ki, korupsi, split_name="all", crop_size=cfg.CROP_SIZE, cache_dir=cache_dir)
    waktu = []
    for i in range(n_item):
        t0 = time.time()
        ds[(i * 37) % len(ds)]
        waktu.append(time.time() - t0)
    profil_data[nama] = {"n": n_item, "rata_detik_per_item": round(float(np.mean(waktu)), 3), "maks": round(float(np.max(waktu)), 3)}
print("PROFIL_DATA", json.dumps(profil_data), flush=True)
print(f"Elapsed sesi sampai cache selesai: {time.time() - T_MULAI_SESI:.0f} s", flush=True)
'''

SEL_SMOKE = '''
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import torch


def perintah_train(argumen):
    if torch.cuda.device_count() >= 2:
        return ["torchrun", "--nproc_per_node=2", "train_b.py"] + argumen
    return [sys.executable, "train_b.py"] + argumen


def hentikan_grup(proses):
    for sinyal in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proses.pid, sinyal)
        except ProcessLookupError:
            return
        try:
            proses.wait(timeout=60)
            return
        except subprocess.TimeoutExpired:
            continue


def jalankan_dengan_batas(cmd, batas_detik, path_detak=None, batas_diam=1200):
    print("Menjalankan:", " ".join(cmd), f"(batas {int(batas_detik)} s, batas tanpa detak {int(batas_diam)} s)", flush=True)
    t_mulai = time.time()
    proses = subprocess.Popen(cmd, env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=True)
    while True:
        try:
            return proses.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass
        sekarang = time.time()
        alasan = None
        if sekarang - t_mulai > batas_detik:
            alasan = f"melewati batas {int(batas_detik)} s"
        elif path_detak is not None:
            t_detak = t_mulai
            if os.path.exists(path_detak):
                t_detak = max(t_mulai, os.path.getmtime(path_detak))
            if sekarang - t_detak > batas_diam:
                alasan = f"tidak ada detak selama {int(sekarang - t_detak)} s"
        if alasan is not None:
            print(f"PROSES DIHENTIKAN PAKSA: {alasan}", flush=True)
            hentikan_grup(proses)
            return -9


PAKAI_NO_SYNC = True
if MODE_SESI == "sesi_1":
    t0 = time.time()
    dasar = ["--mode", "full", "--auto-crop", "--smoke-steps", "8", "--batas-detik-sesi", "0", "--resume", "auto", "--save-state-every", "0", "--cache-dir", paths["cache_dir"], "--num-workers", str(NUM_WORKERS), "--timeout-loader", "300", "--output-dir", "output_b_smoke"]
    detak_smoke = os.path.join("output_b_smoke", "detak.json")
    lulus = False
    for percobaan, tambahan in enumerate(([], ["--tanpa-no-sync"])):
        shutil.rmtree("output_b_smoke", ignore_errors=True)
        rc1 = jalankan_dengan_batas(perintah_train(dasar + tambahan + ["--max-steps-sesi", "4"]), 900, detak_smoke, 600)
        rc2 = jalankan_dengan_batas(perintah_train(dasar + tambahan), 900, detak_smoke, 600) if rc1 == 0 else rc1
        if rc2 == 0 and os.path.exists(os.path.join("output_b_smoke", "model_B_full.pt")):
            lulus = True
            PAKAI_NO_SYNC = len(tambahan) == 0
            break
        print(f"Smoke test percobaan {percobaan + 1} gagal, kode {rc1} dan {rc2}", flush=True)
    shutil.rmtree("output_b_smoke", ignore_errors=True)
    if not lulus:
        raise RuntimeError("Smoke test gagal dua kali, training dibatalkan supaya kuota tidak terbuang")
    print(f"Smoke test 8 step dengan resume lulus dalam {time.time() - t0:.0f} s, no_sync {'aktif' if PAKAI_NO_SYNC else 'nonaktif'}", flush=True)
else:
    print("Lewati smoke test karena MODE_SESI=" + MODE_SESI, flush=True)
'''

SEL_TRAIN = '''
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if MODE_SESI == "sesi_2" and Path("/kaggle/input").exists():
    pengaturan_lama = sorted(Path("/kaggle/input").rglob("pengaturan_sesi.json"))
    if pengaturan_lama:
        PAKAI_NO_SYNC = bool(json.load(open(pengaturan_lama[-1], encoding="utf-8"))["pakai_no_sync"])
os.makedirs("output_b", exist_ok=True)
with open(os.path.join("output_b", "pengaturan_sesi.json"), "w", encoding="utf-8") as f:
    json.dump({"pakai_no_sync": PAKAI_NO_SYNC, "batas_detik_sesi": BATAS_DETIK_SESI, "jumlah_sesi": JUMLAH_SESI}, f, indent=2)

argumen_train = [
    "--mode", "full",
    "--auto-crop",
    "--total-steps", str(TOTAL_STEPS_MAKS),
    "--resume", "auto",
    "--cache-dir", paths["cache_dir"],
    "--num-workers", str(NUM_WORKERS),
    "--timeout-loader", "600",
    "--t-mulai-sesi", str(T_MULAI_SESI),
    "--batas-detik-sesi", str(BATAS_DETIK_SESI),
    "--jumlah-sesi", str(JUMLAH_SESI),
    "--output-dir", "output_b",
]
MAKS_ULANG = 2
tambahan = [] if PAKAI_NO_SYNC else ["--tanpa-no-sync"]
percobaan = 0
while True:
    sisa_sesi = BATAS_DETIK_SESI - (time.time() - T_MULAI_SESI)
    print(f"Sisa waktu sesi sebelum training: {sisa_sesi:.0f} s, argumen tambahan {tambahan}", flush=True)
    rc_train = jalankan_dengan_batas(perintah_train(argumen_train + tambahan), sisa_sesi, os.path.join("output_b", "detak.json"), 1200)
    print(f"Training berakhir dengan kode {rc_train}", flush=True)
    if rc_train == 0:
        break
    percobaan += 1
    sisa_sesi = BATAS_DETIK_SESI - (time.time() - T_MULAI_SESI)
    if percobaan > MAKS_ULANG or sisa_sesi < 2400:
        print(f"PERINGATAN: training gagal dan tidak diulang lagi (percobaan {percobaan}, sisa {sisa_sesi:.0f} s)", flush=True)
        break
    tambahan = ["--tanpa-no-sync"]
    if os.path.exists(os.path.join("output_b", "state_full.pt")):
        tambahan.append("--ulang-dalam-sesi")
    penanda_oom = os.path.join("output_b", "gagal_oom.json")
    if os.path.exists(penanda_oom):
        os.replace(penanda_oom, os.path.join("output_b", f"gagal_oom_{percobaan}.json"))
        tambahan += ["--paksa-crop", "896"]
    print(f"Mengulang training dari state terakhir, percobaan {percobaan}, argumen tambahan {tambahan}", flush=True)

path_state = os.path.join("output_b", "state_full.pt")
path_ckpt = os.path.join("output_b", "model_B_full.pt")
if os.path.exists(path_state) and (not os.path.exists(path_ckpt) or os.path.getmtime(path_ckpt) < os.path.getmtime(path_state)):
    print("Checkpoint akhir tidak ada atau lebih lama dari state, mengekspor checkpoint dari state terakhir", flush=True)
    subprocess.run([sys.executable, "train_b.py", "--ekspor-dari-state", path_state, "--output-dir", "output_b"], check=True, env=dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=""))
'''

SEL_RINGKASAN = '''
import json
import os
import time
from pathlib import Path

batas_gb = 19.5
total_byte = 0
for p in sorted(Path("/kaggle/working" if Path("/kaggle/working").exists() else ".").rglob("*")):
    if p.is_file():
        ukuran = p.stat().st_size
        total_byte += ukuran
        if ukuran > 1024 * 1024:
            print(f"{ukuran / (1024 ** 2):10.1f} MB  {p}", flush=True)
print(f"Total output {total_byte / (1024 ** 3):.2f} GB dari batas {batas_gb} GB", flush=True)
if total_byte / (1024 ** 3) > batas_gb:
    print("PERINGATAN: output melebihi batas Kaggle", flush=True)

for nama in ("model_B_full_meta.json", "ambang.json"):
    fp = os.path.join("output_b", nama)
    if os.path.exists(fp):
        print(nama, json.dumps(json.load(open(fp, encoding="utf-8")), indent=2), flush=True)
for fp in sorted(Path("output_b").glob("profil_full_sesi*.json")):
    profil = json.load(open(fp, encoding="utf-8"))
    ringkas = {k: v for k, v in profil.items() if k != "log"}
    ringkas["log_terakhir"] = profil["log"][-3:]
    print(fp.name, json.dumps(ringkas, indent=2), flush=True)
print(f"Total waktu sesi: {(time.time() - T_MULAI_SESI) / 3600:.2f} jam", flush=True)
'''

SEL_SETUP_SUB = '''
import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd
import cv2
import PIL
import torch
import transformers

T_MULAI_SUB = time.time()
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTHONHASHSEED"] = "42"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

info_sub = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu_count": torch.cuda.device_count(),
    "transformers": transformers.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "opencv": cv2.__version__,
    "pillow": PIL.__version__,
    "model_id": "facebook/mask2former-swin-base-coco-panoptic",
    "repo_lisensi": "MIT",
    "seed": 42,
}
print(json.dumps(info_sub, indent=2), flush=True)
'''

SEL_PATH_SUB = """
import json
import os
from pathlib import Path

AMBANG_DEFAULT = {
    "ambang_skor": {"1": 0.5, "2": 0.35, "3": 0.4, "4": 0.3},
    "ambang_sisa": 0.45,
    "luas_minimum": {"1": 100, "2": 16, "3": 16, "4": 12},
    "sumber": "default_tanpa_tuning",
    "meta_infer": {"scales": [2048], "pakai_flip": True, "pakai_kolase": False, "pakai_restorasi": False, "mask_thresh": 0.5},
}


def _cari_dir_test(akar_list):
    for akar in akar_list:
        p = Path(akar)
        if not p.exists():
            continue
        for cocok in sorted(p.rglob("sample_submission.csv")):
            for rel in (("test", "images"), ("test", "test", "images")):
                d_uji = cocok.parent.joinpath(*rel)
                if d_uji.exists():
                    return str(d_uji), str(cocok)
            d_test = cocok.parent / "test"
            if d_test.exists():
                for sub_img in sorted(d_test.rglob("images")):
                    if sub_img.is_dir():
                        return str(sub_img), str(cocok)
    return None, None


def _pilih_ckpt(akar_list):
    kandidat = []
    for akar in akar_list:
        p = Path(akar)
        if not p.exists():
            continue
        for nama in ("model_B_full.pt", "model_B_holdout_best.pt", "model_B_holdout_last.pt"):
            for cocok in p.rglob(nama):
                if not cocok.is_file():
                    continue
                meta_path = cocok.with_name(cocok.stem + "_meta.json")
                meta = json.load(open(meta_path, encoding="utf-8")) if meta_path.exists() else {}
                prioritas = 1 if nama == "model_B_full.pt" else 0
                kandidat.append((prioritas, int(meta.get("step", -1)), str(cocok), meta))
    if not kandidat:
        return None, {}
    kandidat.sort(key=lambda k: (k[0], k[1]), reverse=True)
    for k in kandidat:
        print("kandidat checkpoint:", k[2], "step", k[1], flush=True)
    return kandidat[0][2], kandidat[0][3]


akar_pencarian = ["/kaggle/input", "/kaggle/working", os.getcwd(), str(Path(os.getcwd()).parent)]
TEST_IMAGES_DIR, SAMPLE_SUB_CSV = _cari_dir_test(akar_pencarian)
CKPT_PATH, CKPT_META = _pilih_ckpt(akar_pencarian)

if Path("/kaggle/working").exists():
    OUT_DIR = "/kaggle/working/output_sub_b"
    OUT_CSV = "/kaggle/working/submission.csv"
else:
    OUT_DIR = os.path.join(os.getcwd(), "output_sub_b")
    OUT_CSV = os.path.join(os.getcwd(), "submission.csv")
os.makedirs(OUT_DIR, exist_ok=True)

AMBANG_PATH = None
if CKPT_PATH is not None:
    dekat = Path(CKPT_PATH).with_name("ambang.json")
    if dekat.exists():
        AMBANG_PATH = str(dekat)
if AMBANG_PATH is None:
    AMBANG_PATH = os.path.join(OUT_DIR, "ambang.json")
    with open(AMBANG_PATH, "w", encoding="utf-8") as f:
        json.dump(AMBANG_DEFAULT, f, indent=2)

cfg_paths = {
    "test_images": TEST_IMAGES_DIR,
    "sample_sub": SAMPLE_SUB_CSV,
    "ckpt": CKPT_PATH,
    "ckpt_meta": CKPT_META,
    "ambang_json": AMBANG_PATH,
    "out_dir": OUT_DIR,
    "out_csv": OUT_CSV,
}
for k in ("test_images", "sample_sub", "ckpt", "ambang_json"):
    if cfg_paths[k] is None:
        raise FileNotFoundError(f"Path wajib tidak ditemukan: {k}")
with open("sub_paths.json", "w", encoding="utf-8") as f:
    json.dump(cfg_paths, f, indent=2)
print(json.dumps(cfg_paths, indent=2), flush=True)
print("ambang dipakai:", json.dumps(json.load(open(AMBANG_PATH, encoding="utf-8"))), flush=True)
"""

SEL_INFER_SUB = '''
import json
import os
import signal
import subprocess
import sys
import time
import torch

BATAS_DETIK_INFER = 4500
with open("sub_paths.json", "r", encoding="utf-8") as f:
    sub_paths = json.load(f)

t0 = time.time()
umum = ["--ckpt", sub_paths["ckpt"], "--ambang-json", sub_paths["ambang_json"], "--sample-sub", sub_paths["sample_sub"], "--test-images", sub_paths["test_images"], "--out-dir", sub_paths["out_dir"]]
env_anak = dict(os.environ, PYTHONUNBUFFERED="1")
n_shard = 2 if torch.cuda.device_count() >= 2 else 1
procs = []
for s_idx in range(n_shard):
    cmd_s = [sys.executable, "infer_sub_b.py", "--aksi", "infer_test"] + umum + ["--shard-idx", str(s_idx), "--num-shards", str(n_shard), "--gpu-id", str(s_idx), "--batas-detik", str(BATAS_DETIK_INFER)]
    procs.append(subprocess.Popen(cmd_s, env=env_anak, start_new_session=True))
while any(pr.poll() is None for pr in procs):
    if time.time() - t0 > 2 * BATAS_DETIK_INFER:
        for pr in procs:
            if pr.poll() is None:
                for sinyal in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(pr.pid, sinyal)
                    except ProcessLookupError:
                        break
                    time.sleep(10)
        raise RuntimeError(f"Inferensi melewati {2 * BATAS_DETIK_INFER} s dan dihentikan paksa")
    time.sleep(15)
for pr in procs:
    if pr.returncode != 0:
        raise RuntimeError(f"Shard infer_test gagal dengan kode {pr.returncode}")
if n_shard > 1:
    subprocess.run([sys.executable, "infer_sub_b.py", "--aksi", "merge_shards"] + umum + ["--num-shards", str(n_shard)], check=True, env=env_anak)
print(f"Inferensi gambar uji selesai dalam {time.time() - t0:.0f} s", flush=True)
'''


MD_CSV_SUB = '## 6. Perakitan Submission CSV dan Verifikasi Format\n\nSel ini membaca ambang.json untuk merakit baris submission.csv sesuai urutan sample_submission.csv lalu memverifikasinya dengan cek_submission.\n'

SEL_CSV_SUB = '''
import csv
import json
import os
import sys
import time
import pandas as pd

cwd = os.getcwd()
if cwd not in sys.path:
    sys.path.insert(0, cwd)

import kode_inti_task4 as ki

with open("sub_paths.json", "r", encoding="utf-8") as f:
    sub_paths = json.load(f)
with open(sub_paths["ambang_json"], "r", encoding="utf-8") as fa:
    cfg_amb = json.load(fa)

ambang_skor = {int(k): float(v) for k, v in cfg_amb["ambang_skor"].items()}
ambang_sisa = float(cfg_amb["ambang_sisa"])
luas_minimum = {int(k): int(v) for k, v in cfg_amb["luas_minimum"].items()}

jsonl_test = os.path.join(sub_paths["out_dir"], "kandidat_B_test.jsonl")
alfa_dir = os.path.join(sub_paths["out_dir"], "alfa_B_test")

baris_per_gambar = {}
with open(jsonl_test, "r", encoding="utf-8") as fj:
    for baris in fj:
        baris = baris.strip()
        if baris:
            baris_per_gambar[json.loads(baris)["image_id"]] = baris

df_sample = pd.read_csv(sub_paths["sample_sub"])
daftar_iid = df_sample["image_id"].tolist()
t_csv = time.time()
with open(sub_paths["out_csv"], "w", encoding="utf-8", newline="") as fcsv:
    writer = csv.writer(fcsv)
    writer.writerow(["image_id", "segments"])
    for nomor, iid in enumerate(daftar_iid, start=1):
        img = ki.baca_gambar(ki.cari_path_gambar(sub_paths["test_images"], iid))
        h, w = img.shape[:2]
        del img
        kand = ki.json_ke_kandidat(baris_per_gambar[iid])[1] if iid in baris_per_gambar else []
        p_alfa = os.path.join(alfa_dir, f"{iid}.png")
        alfa = ki.muat_alfa_png(p_alfa) if os.path.exists(p_alfa) else None
        peta, info = ki.rakit_panoptic(
            kand,
            alfa,
            h,
            w,
            ambang_skor=ambang_skor,
            ambang_sisa=ambang_sisa,
            luas_minimum=luas_minimum,
        )
        segs = ki.peta_ke_segmen(peta, info)
        writer.writerow([iid, json.dumps(segs, separators=(",", ":"))])
        del kand, alfa, peta, info, segs
        if nomor % 50 == 0 or nomor == len(daftar_iid):
            print(f"rakit {nomor}/{len(daftar_iid)} gambar, elapsed {time.time() - t_csv:.0f} s", flush=True)

ok, laporan = ki.cek_submission(sub_paths["out_csv"], sub_paths["sample_sub"], sub_paths["test_images"])
print("cek_submission:", ok, laporan[:5], flush=True)
if "T_MULAI_SUB" in globals():
    print(f"Total waktu notebook submission: {(time.time() - T_MULAI_SUB) / 60:.1f} menit", flush=True)
if not ok:
    raise RuntimeError(f"Submission gagal validasi: {laporan[:10]}")
'''

MD_STAT_SUB = '## 7. Ringkasan Statistik Hasil Submission\n\nSel ini memeriksa distribusi jumlah segmen per gambar dan total segmen tiap kelas pada submission.csv sebelum diunggah ke Kaggle.\n'

SEL_STAT_SUB = 'import csv\nimport json\nfrom collections import Counter\nimport numpy as np\n\ncsv.field_size_limit(10 ** 9)\nwith open("sub_paths.json", "r", encoding="utf-8") as f:\n    sub_paths = json.load(f)\n\nnama_kelas = {1: "Alfa", 2: "Beta", 3: "Gama", 4: "Delta"}\njumlah_seg = []\nkosong = 0\nper_kelas = Counter()\n\nwith open(sub_paths["out_csv"], "r", encoding="utf-8") as fcsv:\n    for row in csv.DictReader(fcsv):\n        segs = json.loads(row["segments"])\n        jumlah_seg.append(len(segs))\n        if not segs:\n            kosong += 1\n        for s in segs:\n            per_kelas[nama_kelas[int(s["category_id"])]] += 1\n\nringkasan = {\n    "total_baris": len(jumlah_seg),\n    "gambar_kosong": kosong,\n    "rata_rata_segmen": round(float(np.mean(jumlah_seg)), 2) if jumlah_seg else 0.0,\n    "maks_segmen": int(max(jumlah_seg)) if jumlah_seg else 0,\n    "total_per_kelas": dict(per_kelas),\n}\nprint(json.dumps(ringkasan, indent=2))'


def bangun_notebook_model():
    cells = [
        sel_md("""
## 1. Pengaturan Sesi, Seed, dan Lingkungan GPU

Pipeline B dilatih di 302 gambar (mode full) dalam 2 Commit. Sesi 1: `MODE_SESI = "sesi_1"`. Sesi 2: tambahkan output Commit sesi 1 sebagai input notebook, lalu ubah ke `MODE_SESI = "sesi_2"`. `BATAS_DETIK_SESI` adalah batas waktu satu Commit sejak sel ini dijalankan. Pagar waktu menghentikan training dan menyimpan state 15 menit sebelum batas itu.
"""),
        sel_kode(SEL_SETUP_MODEL),
        sel_md("""
## 2. Modul Inti RLE, Panoptic, dan Evaluasi PQ

Sel ini menulis kode_inti_task4.py ke direktori kerja agar notebook berjalan mandiri.
"""),
        sel_modul("kode_inti_task4.py", os.path.join(REPO_DIR, "kode_inti_task4.py"), True),
        sel_md("""
## 3. Modul Augmentasi Pengrusakan

Sel ini menulis korupsi.py: tint, gelap, kontras rendah, blur, noise, kompresi JPEG, rotasi, CutMix, dan kolase 2x2.
"""),
        sel_modul("korupsi.py", os.path.join(REPO_DIR, "korupsi.py"), True),
        sel_md("""
## 4. Modul Konfigurasi dan Seed Tetap

Sel ini menulis config_dan_seed.py berisi hyperparameter, batas waktu, ukuran cache, dan deteksi direktori.
"""),
        sel_modul("config_dan_seed.py", os.path.join(SENO_DIR, "config_dan_seed.py")),
        sel_md("""
## 5. Modul Dataset dan Cache

Sel ini menulis dataset_b.py: cache gambar dan peta segmen di sisi panjang maksimal 2048, sampler yang bisa melanjutkan posisi di tengah epoch, dan crop berpusat objek.
"""),
        sel_modul("dataset_b.py", os.path.join(SENO_DIR, "dataset_b.py")),
        sel_md("""
## 6. Modul Arsitektur Mask2Former dan Ekstraksi F5

Sel ini menulis model_dan_ekstrak_b.py untuk warm-start query dari 100 ke 300 dan ekstraksi kandidat F5 serta peta Alfa.
"""),
        sel_modul("model_dan_ekstrak_b.py", os.path.join(SENO_DIR, "model_dan_ekstrak_b.py")),
        sel_md("""
## 7. Modul Training DDP, EMA, dan Pagar Waktu

Sel ini menulis train_b.py: no_sync antar micro-step, deteksi update yang dilewati GradScaler, kalibrasi jumlah step dari hasil ukur, pagar waktu, resume di tengah epoch, dan checkpoint EMA saja.
"""),
        sel_modul("train_b.py", os.path.join(SENO_DIR, "train_b.py")),
        sel_md("""
## 8. Cache Data Latih dan Profil Loader

Sel ini membangun cache di /tmp/cache_b (tidak ikut output Commit) lalu mengukur detik per item dengan dan tanpa cache.
"""),
        sel_kode(SEL_CACHE),
        sel_md("""
## 9. Smoke Test 8 Step dengan Resume

Hanya di sesi 1. Training 4 step, berhenti, lalu dilanjutkan sampai 8 step untuk menguji simpan state, resume, dan simpan checkpoint. Tiap tahap dibatasi 15 menit dan DataLoader dibatasi 5 menit per batch, jadi proses yang macet dihentikan paksa. Bila gagal, smoke test diulang sekali tanpa no_sync. Bila tetap gagal, notebook berhenti sebelum training. Folder hasilnya dihapus.
"""),
        sel_kode(SEL_SMOKE),
        sel_md("""
## 10. Training Full 302 Gambar

Perintah yang sama dipakai di kedua sesi. Proses dihentikan paksa bila tidak ada detak 20 menit. Bila training gagal, training diulang otomatis maksimal 2 kali dari state terakhir (disimpan tiap 250 step) tanpa no_sync, dengan crop 896 bila gagal karena memori. Checkpoint diekspor dari state terakhir bila checkpoint akhir tidak sempat ditulis. Sesi 1 mengukur detik per step pada step 10 sampai 30 lalu menetapkan total step untuk kedua sesi (maksimal 10.000, sesuai rentang 6.000 sampai 10.000 iterasi di strategi v4). Warmup 500 step tetap, EMA decay 0,9995. Sesi 2 melanjutkan dari state_full.pt dan memangkas total step bila waktunya tidak cukup. Proses training dihentikan paksa bila melewati BATAS_DETIK_SESI, sebagai pengaman kedua selain pagar waktu.
"""),
        sel_kode(SEL_TRAIN),
        sel_md("""
## 11. Ringkasan Artefak, Profil Waktu, dan Cek Disk

Sel ini mencetak ukuran berkas output dibanding batas 19,5 GB, meta checkpoint, ambang yang dipakai, dan profil waktu tiap sesi.
"""),
        sel_kode(SEL_RINGKASAN),
    ]
    return simpan_nb(cells, "Notebook_Model_B.ipynb")


def bangun_notebook_submission():
    cells = [
        sel_md("""
## 1. Pengaturan Seed dan Informasi Lingkungan

Notebook ini hanya memprediksi, tanpa training ulang. Tambahkan output Commit training terbaru sebagai input.
"""),
        sel_kode(SEL_SETUP_SUB),
        sel_md("""
## 2. Konfigurasi Path Data Uji, Bobot Model, dan Ambang

Sel ini memilih model_B_full.pt dengan step tertinggi bila ada lebih dari satu input, lalu memakai ambang.json di sebelahnya atau ambang default.
"""),
        sel_kode(SEL_PATH_SUB),
        sel_md("""
## 3. Modul Inti RLE, Panoptic, dan Pemeriksa CSV

Sel ini menulis kode_inti_task4.py ke direktori kerja.
"""),
        sel_modul("kode_inti_task4.py", os.path.join(REPO_DIR, "kode_inti_task4.py"), True),
        sel_md("""
## 4. Modul Inferensi Offline Pipeline B

Sel ini menulis infer_sub_b.py untuk memuat bobot EMA, menjalankan TTA, dan mengekspor kandidat F5 serta peta Alfa. Waktu per gambar dicetak tiap 20 gambar.
"""),
        sel_modul("infer_sub_b.py", os.path.join(SENO_DIR, "infer_sub_b.py")),
        sel_md("""
## 5. Eksekusi Inferensi Paralel Gambar Uji

Gambar uji dibagi ke dua GPU bila tersedia, lalu shard digabung menjadi kandidat_B_test.jsonl. Bila proyeksi waktu satu shard melewati BATAS_DETIK_INFER, flip TTA dimatikan untuk sisa gambar. Proses dihentikan paksa bila melewati dua kali batas itu.
"""),
        sel_kode(SEL_INFER_SUB),
    ]
    cells += [sel_md(MD_CSV_SUB), sel_kode(SEL_CSV_SUB), sel_md(MD_STAT_SUB), sel_kode(SEL_STAT_SUB)]
    return simpan_nb(cells, "Notebook_Submission_B.ipynb")


def audit_notebook(path):
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    masalah = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        badan = src.split("\n", 1)[1] if src.startswith("%%writefile") else src
        tree = ast.parse(badan)
        for baris in badan.splitlines():
            if baris.lstrip().startswith("#"):
                masalah.append(f"sel {i}: komentar pagar")
        import io
        import tokenize
        for tok in tokenize.generate_tokens(io.StringIO(badan).readline):
            if tok.type == tokenize.COMMENT:
                masalah.append(f"sel {i}: komentar baris {tok.start[0]}")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
                n0 = node.body[0]
                if isinstance(n0, ast.Expr) and isinstance(n0.value, ast.Constant) and isinstance(n0.value.value, str):
                    masalah.append(f"sel {i}: docstring")
    return sorted(set(masalah))


if __name__ == "__main__":
    for p in (bangun_notebook_model(), bangun_notebook_submission()):
        hasil = audit_notebook(p)
        print(p, "audit:", "bersih" if not hasil else hasil)
