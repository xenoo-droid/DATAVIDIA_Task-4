"""Gabung ensemble tim lintas-pipeline (Format F5) menjadi submission_ensemble_tim.csv."""
import csv
import json
import os
import sys
import pandas as pd
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand_src in (
    os.path.abspath(os.path.join(ROOT_DIR, "..", "..")),
    os.path.abspath(os.path.join(ROOT_DIR, "..", "..", "src")),
):
    if os.path.isfile(os.path.join(_cand_src, "kode_inti_task4.py")):
        sys.path.insert(0, _cand_src)
        break

from kode_inti_task4 import (
    cari_path_gambar,
    cek_submission,
    gabung_alfa,
    gabung_kandidat,
    json_ke_kandidat,
    muat_alfa_png,
    peta_ke_segmen,
    rakit_panoptic,
)

# Sesuaikan bobot & threshold jika perlu (default seimbang untuk model ~0.40+)
MODEL_WEIGHTS = {
    "hafizh": 1.0,
    "seno": 1.0,
    "fahmi": 1.0,
}
AMBANG_SKOR = {1: 0.55, 2: 0.38, 3: 0.40, 4: 0.38}
AMBANG_SISA = 0.40
LUAS_MIN = {1: 100, 2: 16, 3: 16, 4: 10}


def find_file_or_dir(name, roots=("/kaggle/input", "/content", ROOT_DIR, os.path.join(ROOT_DIR, "..", ".."), ".")):
    for r in roots:
        if not os.path.exists(r):
            continue
        for dp, dns, fns in os.walk(r):
            if name in fns or name in dns:
                return os.path.join(dp, name)
    return None


def main():
    sample_sub = find_file_or_dir("sample_submission.csv")
    assert sample_sub is not None, "sample_submission.csv tidak ditemukan!"
    test_img_dir = os.path.join(os.path.dirname(sample_sub), "test", "images")
    image_ids = [r["image_id"] for r in csv.DictReader(open(sample_sub, encoding="utf-8"))]

    # Deteksi semua kandidat_<nama>.jsonl di Bahan_ensamble/
    k_files = sorted(f for f in os.listdir(ROOT_DIR) if f.startswith("kandidat_") and f.endswith(".jsonl"))
    assert k_files, f"Belum ada file kandidat_<nama>.jsonl di {ROOT_DIR}"

    names = [f[len("kandidat_"):-len(".jsonl")] for f in k_files]
    print("Model ditemukan:", names)

    kand_by_model = {}
    alfa_dirs = {}
    for nm, fn in zip(names, k_files):
        path_j = os.path.join(ROOT_DIR, fn)
        k_map = {}
        with open(path_j, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    iid, kd = json_ke_kandidat(line)
                    k_map[iid] = kd
        kand_by_model[nm] = k_map
        ad = os.path.join(ROOT_DIR, f"alfa_{nm}")
        if os.path.isdir(ad):
            alfa_dirs[nm] = ad

    weights = [MODEL_WEIGHTS.get(nm, 1.0) for nm in names]
    rows = []
    for idx, iid in enumerate(image_ids, 1):
        W, H = Image.open(cari_path_gambar(test_img_dir, iid)).size
        k_list = [kand_by_model[nm].get(iid, []) for nm in names]
        k_merged = gabung_kandidat(k_list, bobot=weights, iou_min=0.55) if len(names) > 1 else k_list[0]

        a_probs, a_weights = [], []
        for nm, w in zip(names, weights):
            if nm in alfa_dirs:
                ap = os.path.join(alfa_dirs[nm], f"{iid}.png")
                if os.path.exists(ap):
                    a_probs.append(muat_alfa_png(ap))
                    a_weights.append(w)
        a_merged = gabung_alfa(a_probs, H, W, bobot=a_weights) if a_probs else None

        peta, info = rakit_panoptic(k_merged, a_merged, H, W, AMBANG_SKOR, ambang_sisa=AMBANG_SISA, luas_minimum=LUAS_MIN)
        segs = peta_ke_segmen(peta, info)
        rows.append({"image_id": iid, "segments": json.dumps(segs, separators=(",", ":"))})
        if idx % 50 == 0 or idx == len(image_ids):
            print(f"Ensembled {idx}/{len(image_ids)}", flush=True)

    out_csv = os.path.join(ROOT_DIR, "submission_ensemble_tim.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    ok, laporan = cek_submission(out_csv, sample_sub, test_img_dir)
    print("cek_submission:", ok, "| masalah:", len(laporan), laporan[:5])
    assert ok, "Submission ensemble gagal validasi!"
    print("[OK] BERHASIL:", out_csv)


if __name__ == "__main__":
    main()
