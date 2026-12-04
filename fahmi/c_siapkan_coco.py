"""
Pipeline C, langkah 1: dataset COCO poligon untuk RF-DETR-Seg (rfdetr), hanya kelas benda Beta, Gama, Delta.

Keluaran (format Roboflow COCO yang dibaca rfdetr):
  Task4/coco_c/train/  gambar JPEG + _annotations.coco.json  (split train bersih + JUMLAH_SALINAN_KORUP salinan rusak)
  Task4/coco_c/valid/  gambar JPEG + _annotations.coco.json  (60 holdout bersih)
  Task4/coco_c/cek_coco.png                                  (6 contoh dengan poligon digambar)

category_id: rfdetr 1.13 (dataset_file="roboflow") selalu me-remap category_id ke label 0..N-1 menurut urutan
`categories` (datasets/coco.py: remap_category_ids=True, cat2label diambil dari split train). Supaya label model
SAMA dengan category_id di file ini, dipakai id 0-based: 0 = Beta, 1 = Gama, 2 = Delta (kelas kompetisi = id + 2).
supercategory diisi "none" agar tidak ada kategori yang dianggap induk dan dibuang (filter_parent_categories).

Jalankan:  python c_siapkan_coco.py          -> semua gambar, keluaran coco_c/
           python c_siapkan_coco.py --uji 5  -> 5 gambar train + 5 holdout, keluaran coco_c_uji/
"""
import csv
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2
import numpy as np

from kode_inti_task4 import baca_gambar, cari_path_gambar, segmen_ke_peta, ALFA
from korupsi import korupsi_acak, rapikan_peta, ubah_ukuran_gambar, ubah_ukuran_peta

# ================================================================ pengaturan
SEED = 42
SISI_PANJANG = 1536                 # gambar lebih besar diperkecil ke sisi panjang ini (peta: nearest)
KUALITAS_JPEG = 95
EPSILON_POLY = 0.7                  # toleransi approxPolyDP, dalam piksel gambar (setelah diperkecil)
SKALA_KONTUR = 4                    # kontur dicari pada crop mask yang diperbesar x4 (nearest) agar poligon
                                    # menempel ke tepi luar piksel; 1 = kontur lewat pusat piksel tepi
                                    # (uji 4 gambar: IoU raster pycocotools rata-rata 0,90 -> 0,96, objek < 200 px 0,57 -> 0,73)
JUMLAH_SALINAN_KORUP = 2            # salinan rusak per gambar train
MAKS_ULANG_KORUP = 20               # korupsi_acak bisa mengembalikan versi bersih (20%); ulangi sampai rusak
JUMLAH_DONOR = 3                    # sampel_lain untuk kolase (3) dan CutMix (1)
JUMLAH_CONTOH_CEK = 6
HAPUS_CACHE = True                  # cache .npy gambar yang sudah diperkecil (dipakai ulang untuk korupsi dan donor)

KELAS_COCO = {2: 0, 3: 1, 4: 2}     # category_id kompetisi -> category_id COCO (0-based, lihat docstring)
NAMA_KELAS = {0: "Beta", 1: "Gama", 2: "Delta"}
WARNA_KELAS = {0: (0, 200, 255), 1: (255, 60, 200), 2: (60, 255, 60)}   # RGB, untuk cek_coco.png

FOLDER_INI = os.path.dirname(os.path.abspath(__file__))
AKAR_REPO = os.path.join(FOLDER_INI, "..")
AKAR_TASK4 = os.path.join(AKAR_REPO, "..")
PATH_ANOTASI = os.path.join(AKAR_TASK4, "dataset", "train", "annotation.csv")
FOLDER_GAMBAR = os.path.join(AKAR_TASK4, "dataset", "train", "images")
PATH_SPLIT = os.path.join(AKAR_REPO, "split_holdout.csv")
FOLDER_KELUARAN = os.path.join(AKAR_TASK4, "coco_c")
NAMA_JSON = "_annotations.coco.json"


# ================================================================ fungsi
def muat_sampel(image_id, teks_segmen):
    """Baca gambar + peta label, perkecil ke SISI_PANJANG. Hasil (img, peta int32, info, jumlah benda hilang saat diperkecil)."""
    img = baca_gambar(cari_path_gambar(FOLDER_GAMBAR, image_id))
    H, W = img.shape[:2]
    segs = json.loads(teks_segmen)
    peta, kelas = segmen_ke_peta(segs, H, W) if segs else (np.zeros((H, W), np.int32), np.array([0]))
    info = {k: int(kelas[k]) for k in range(1, len(kelas))}
    peta, info = rapikan_peta(peta, info)
    n_awal = sum(c != ALFA for c in info.values())
    if max(H, W) > SISI_PANJANG:
        s = SISI_PANJANG / max(H, W)
        h, w = max(1, round(H * s)), max(1, round(W * s))
        img = ubah_ukuran_gambar(img, h, w)
        peta, info = rapikan_peta(ubah_ukuran_peta(peta, h, w), info)
    n_akhir = sum(c != ALFA for c in info.values())
    return np.ascontiguousarray(img), peta.astype(np.int32), info, n_awal - n_akhir


def kotak_per_id(peta):
    """Kotak (y0, y1, x0, x1) eksklusif untuk setiap id > 0, dihitung sekali untuk seluruh peta."""
    H, W = peta.shape
    n = int(peta.max()) + 1
    flat = peta.ravel()
    idx = np.flatnonzero(flat)
    lab, y, x = flat[idx], idx // W, idx % W
    y0 = np.full(n, H); y1 = np.full(n, -1); x0 = np.full(n, W); x1 = np.full(n, -1)
    np.minimum.at(y0, lab, y); np.maximum.at(y1, lab, y)
    np.minimum.at(x0, lab, x); np.maximum.at(x1, lab, x)
    return {k: (int(y0[k]), int(y1[k]) + 1, int(x0[k]), int(x1[k]) + 1) for k in range(1, n) if y1[k] >= 0}


def mask_ke_poligon(m, oy, ox):
    """Mask uint8 (crop dengan bingkai 1 piksel) -> list poligon [x1, y1, x2, y2, ...] dalam koordinat gambar.
    Titik kontur pada crop yang diperbesar ada di pusat sub-piksel; (p + 0,5) / skala mengembalikannya ke
    koordinat kontinu (piksel i menempati [i, i+1)), sama dengan cara pycocotools meraster poligon."""
    s = SKALA_KONTUR
    up = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) if s > 1 else m
    kontur, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hasil = []
    for c in kontur:
        p = cv2.approxPolyDP(c, EPSILON_POLY * s, True).reshape(-1, 2).astype(np.float64)
        if len(p) < 3:
            continue
        p = (p + 0.5) / s + np.array([ox, oy])
        hasil.append([round(float(v), 2) for v in p.ravel()])
    return hasil


def peta_ke_anotasi(peta, info, image_id_coco, stat):
    """Peta label -> list anotasi COCO (hanya kelas 2..4). stat diperbarui: hilang_kecil, berlubang."""
    H, W = peta.shape
    anotasi = []
    for k, (y0, y1, x0, x1) in kotak_per_id(peta).items():
        c = info[k]
        if c not in KELAS_COCO:
            continue
        a0, a1, b0, b1 = max(0, y0 - 1), min(H, y1 + 1), max(0, x0 - 1), min(W, x1 + 1)
        m = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)          # bingkai 1 piksel agar kontur tidak terpotong
        m[1:-1, 1:-1] = peta[y0:y1, x0:x1] == k
        _, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None and (hier[0][:, 3] >= 0).any():
            stat["berlubang"] += 1
        poli = mask_ke_poligon(m, y0 - 1, x0 - 1)
        if not poli:
            stat["hilang_kecil"] += 1
            continue
        anotasi.append({"image_id": image_id_coco, "category_id": KELAS_COCO[c], "segmentation": poli,
                        "area": int(m.sum()), "bbox": [x0, y0, x1 - x0, y1 - y0], "iscrowd": 0})
    return anotasi


def simpan_jpeg(path, img):
    """JPEG RGB kualitas KUALITAS_JPEG; cv2.imwrite tidak menulis EXIF."""
    ok = cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, KUALITAS_JPEG])
    assert ok, path


def tulis_coco(path, images, annotations):
    for i, a in enumerate(annotations, 1):
        a["id"] = i
    data = {"info": {"description": "Datavidia Task-4, Pipeline C (Beta, Gama, Delta)"}, "licenses": [],
            "categories": [{"id": i, "name": n, "supercategory": "none"} for i, n in NAMA_KELAS.items()],
            "images": images, "annotations": annotations}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))


def simpan_cache(folder, image_id, img, peta, info):
    np.save(os.path.join(folder, f"{image_id}_img.npy"), img)
    np.save(os.path.join(folder, f"{image_id}_peta.npy"), peta.astype(np.uint16))
    with open(os.path.join(folder, f"{image_id}_info.json"), "w") as f:
        json.dump(info, f)


def muat_cache(folder, image_id):
    img = np.load(os.path.join(folder, f"{image_id}_img.npy"))
    peta = np.load(os.path.join(folder, f"{image_id}_peta.npy")).astype(np.int32)
    with open(os.path.join(folder, f"{image_id}_info.json")) as f:
        info = {int(k): v for k, v in json.load(f).items()}
    return img, peta, info


def ukuran_folder(folder):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(folder) for f in fs)


def ringkas_split(nama, path_json):
    d = json.load(open(path_json, encoding="utf-8"))
    n_ann = {i: 0 for i in NAMA_KELAS}
    gambar_kelas = {i: set() for i in NAMA_KELAS}
    for a in d["annotations"]:
        n_ann[a["category_id"]] += 1
        gambar_kelas[a["category_id"]].add(a["image_id"])
    maks = max(np.bincount([a["image_id"] for a in d["annotations"]]).max(), 0) if d["annotations"] else 0
    print(f"  {nama}: {len(d['images'])} gambar, {len(d['annotations'])} anotasi, maks {maks} anotasi/gambar")
    for i, n in NAMA_KELAS.items():
        print(f"    {n:6s} (id {i}): {n_ann[i]:6d} anotasi di {len(gambar_kelas[i]):4d} gambar")


def gambar_cek(folder_keluaran, rng):
    """6 contoh (setengah bersih, setengah rusak) dengan poligon dari _annotations.coco.json di disk."""
    d = json.load(open(os.path.join(folder_keluaran, "train", NAMA_JSON), encoding="utf-8"))
    per_gambar = {}
    for a in d["annotations"]:
        per_gambar.setdefault(a["image_id"], []).append(a)
    bersih = [im for im in d["images"] if not im["korupsi"]]
    rusak = [im for im in d["images"] if im["korupsi"]]
    kolase = [im for im in rusak if "kolase" in im["korupsi"]]
    n_b = JUMLAH_CONTOH_CEK // 2
    pilih = [bersih[i] for i in rng.choice(len(bersih), min(n_b, len(bersih)), replace=False)]
    if kolase:
        pilih.append(kolase[int(rng.integers(len(kolase)))])
    sisa = [im for im in rusak if im not in pilih]
    pilih += [sisa[i] for i in rng.choice(len(sisa), min(JUMLAH_CONTOH_CEK - len(pilih), len(sisa)), replace=False)]

    TINGGI = 520
    ubin = []
    for im in pilih:
        img = baca_gambar(os.path.join(folder_keluaran, "train", im["file_name"])).copy()
        lapis = img.copy()
        for a in per_gambar.get(im["id"], []):
            warna = WARNA_KELAS[a["category_id"]]
            pts = [np.round(np.array(p).reshape(-1, 2)).astype(np.int32) for p in a["segmentation"]]
            cv2.fillPoly(lapis, pts, warna)
            cv2.polylines(img, pts, True, warna, max(1, round(img.shape[0] / TINGGI)))
        img = cv2.addWeighted(lapis, 0.35, img, 0.65, 0)
        s = TINGGI / img.shape[0]
        img = cv2.resize(img, (max(1, round(img.shape[1] * s)), TINGGI), interpolation=cv2.INTER_AREA)
        teks = f"{im['file_name'][:18]}..  n={len(per_gambar.get(im['id'], []))}  {'+'.join(im['korupsi']) or 'bersih'}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, teks, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        ubin.append(img)
    LEBAR = 760                                          # tiap ubin dipotong/diisi ke lebar tetap agar grid rapi
    ubin = [np.pad(u[:, :LEBAR], ((0, 0), (0, max(0, LEBAR - u.shape[1])), (0, 0))) for u in ubin]
    while len(ubin) % 3:
        ubin.append(np.zeros_like(ubin[0]))
    baris = [np.hstack(ubin[i:i + 3]) for i in range(0, len(ubin), 3)]
    legenda = np.zeros((30, baris[0].shape[1], 3), np.uint8)
    for j, (i, n) in enumerate(NAMA_KELAS.items()):
        cv2.putText(legenda, n, (10 + 120 * j, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WARNA_KELAS[i], 2, cv2.LINE_AA)
    path = os.path.join(folder_keluaran, "cek_coco.png")
    cv2.imwrite(path, cv2.cvtColor(np.vstack(baris + [legenda]), cv2.COLOR_RGB2BGR))
    return path


# ================================================================ utama
def main(jumlah_uji=None):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    keluaran = FOLDER_KELUARAN + ("_uji" if jumlah_uji else "")
    cache = keluaran + "_cache"
    if os.path.exists(keluaran):
        shutil.rmtree(keluaran)
    for sub in ("train", "valid"):
        os.makedirs(os.path.join(keluaran, sub))
    os.makedirs(cache, exist_ok=True)

    csv.field_size_limit(10 ** 9)
    anotasi_csv = {r["image_id"]: r["segments"] for r in csv.DictReader(open(PATH_ANOTASI, encoding="utf-8"))}
    split = list(csv.DictReader(open(PATH_SPLIT, encoding="utf-8")))
    id_train = sorted(r["image_id"] for r in split if r["split"] == "train")
    id_holdout = sorted(r["image_id"] for r in split if r["split"] == "holdout")
    assert not set(id_train) & set(id_holdout), "split train dan holdout tumpang tindih"
    assert set(id_train) | set(id_holdout) == set(anotasi_csv), "split tidak mencakup semua gambar latih"
    if jumlah_uji:
        id_train, id_holdout = id_train[:jumlah_uji], id_holdout[:jumlah_uji]
    print(f"train {len(id_train)} gambar, holdout {len(id_holdout)} gambar -> {keluaran}")

    stat = {"hilang_perkecil": 0, "hilang_kecil": 0, "berlubang": 0, "segmen": 0}
    gambar_tr, anotasi_tr, gambar_va, anotasi_va = [], [], [], []

    def tambah(daftar_gambar, daftar_anotasi, folder, nama_file, img, peta, info, asal, korupsi, donor):
        image_id_coco = len(daftar_gambar) + 1
        simpan_jpeg(os.path.join(keluaran, folder, nama_file), img)
        daftar_gambar.append({"id": image_id_coco, "file_name": nama_file, "height": int(img.shape[0]),
                              "width": int(img.shape[1]), "asal": asal, "korupsi": korupsi, "donor": donor})
        stat["segmen"] += sum(c in KELAS_COCO for c in info.values())
        daftar_anotasi += peta_ke_anotasi(peta, info, image_id_coco, stat)

    # 1) train bersih + cache gambar yang sudah diperkecil
    for i, iid in enumerate(id_train, 1):
        img, peta, info, hilang = muat_sampel(iid, anotasi_csv[iid])
        stat["hilang_perkecil"] += hilang
        simpan_cache(cache, iid, img, peta, info)
        tambah(gambar_tr, anotasi_tr, "train", f"{iid}.jpg", img, peta, info, iid, [], [])
        if i % 25 == 0 or i == len(id_train):
            print(f"  train bersih {i}/{len(id_train)}  ({time.time() - t0:.0f} dtk)")

    # 2) salinan rusak; korupsi dipanggil SETELAH diperkecil, donor hanya dari split train
    hitung_korupsi = {}
    for i, iid in enumerate(id_train, 1):
        lain = [d for d in id_train if d != iid]
        for j in range(JUMLAH_SALINAN_KORUP):
            donor = [lain[t] for t in rng.choice(len(lain), min(JUMLAH_DONOR, len(lain)), replace=False)]
            sampel_lain = [muat_cache(cache, d) for d in donor]
            img0, peta0, info0 = muat_cache(cache, iid)
            for _ in range(MAKS_ULANG_KORUP):
                img, peta, info, nama = korupsi_acak(img0, peta0, info0, rng=rng, sampel_lain=sampel_lain)
                if nama:
                    break
            pakai_donor = donor if ("kolase" in nama or "cutmix" in nama) else []
            for n in nama:
                hitung_korupsi[n] = hitung_korupsi.get(n, 0) + 1
            tambah(gambar_tr, anotasi_tr, "train", f"{iid}_k{j + 1}.jpg", img, peta, info, iid, nama, pakai_donor)
        if i % 25 == 0 or i == len(id_train):
            print(f"  train rusak {i}/{len(id_train)}  ({time.time() - t0:.0f} dtk)")

    # 3) valid = holdout bersih, diperkecil sama
    for iid in id_holdout:
        img, peta, info, hilang = muat_sampel(iid, anotasi_csv[iid])
        stat["hilang_perkecil"] += hilang
        tambah(gambar_va, anotasi_va, "valid", f"{iid}.jpg", img, peta, info, iid, [], [])
    print(f"  valid {len(id_holdout)} gambar  ({time.time() - t0:.0f} dtk)")

    tulis_coco(os.path.join(keluaran, "train", NAMA_JSON), gambar_tr, anotasi_tr)
    tulis_coco(os.path.join(keluaran, "valid", NAMA_JSON), gambar_va, anotasi_va)

    # 4) cek kebocoran: tidak ada holdout (atau turunannya, atau donornya) di train
    set_holdout = set(id_holdout)
    asal_train = {im["asal"] for im in gambar_tr} | {d for im in gambar_tr for d in im["donor"]}
    assert not asal_train & set_holdout, "ADA HOLDOUT DI TRAIN"
    assert asal_train <= set(id_train)
    file_train = set(os.listdir(os.path.join(keluaran, "train"))) - {NAMA_JSON}
    file_valid = set(os.listdir(os.path.join(keluaran, "valid"))) - {NAMA_JSON}
    assert file_train == {im["file_name"] for im in gambar_tr} and file_valid == {im["file_name"] for im in gambar_va}
    assert not any(f.split("_k")[0].replace(".jpg", "") in set_holdout for f in file_train)
    print("cek kebocoran: OK (tidak ada holdout, turunannya, atau donor holdout di train)")

    # 5) laporan
    print(f"segmen benda total (sebelum poligon): {stat['segmen']}")
    print(f"segmen hilang saat gambar diperkecil      : {stat['hilang_perkecil']}")
    print(f"segmen hilang karena poligon < 3 titik    : {stat['hilang_kecil']}")
    print(f"segmen berlubang (lubang hilang, EXTERNAL): {stat['berlubang']}")
    print("frekuensi korupsi pada salinan rusak:", dict(sorted(hitung_korupsi.items())))
    ringkas_split("train", os.path.join(keluaran, "train", NAMA_JSON))
    ringkas_split("valid", os.path.join(keluaran, "valid", NAMA_JSON))
    print(f"cek gambar: {gambar_cek(keluaran, rng)}")
    if HAPUS_CACHE:
        shutil.rmtree(cache)
    print(f"ukuran folder {keluaran}: {ukuran_folder(keluaran) / 2 ** 20:.1f} MB  (total {time.time() - t0:.0f} dtk)")


if __name__ == "__main__":
    uji = int(sys.argv[sys.argv.index("--uji") + 1]) if "--uji" in sys.argv else None
    main(uji)
