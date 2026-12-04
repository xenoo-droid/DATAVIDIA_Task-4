"""
F2: val_mirip_uji/ dari 60 gambar HOLDOUT saja (split_holdout.csv), seed tetap.

Isi (image_id diberi awalan jenis):
  bersih_<id asli>   : salinan 60 holdout apa adanya (byte file sama, segmen asli disalin utuh)
  rusak_XX_<id8>     : 60 holdout dirusak (korupsi_acak tanpa kolase/CutMix, dipaksa minimal 1 korupsi)
  kolase_XX          : 15 kolase 2x2 (1024 x 1024) dari 4 holdout acak
  cutmix_XX_<id8>    : 6 CutMix (target + donor holdout)
  kecil_XX_<id8>     : gambar diperkecil, sisi panjang <= 800 (meniru 53 gambar uji kecil), lalu dirusak ringan
  lebar_XX_<id8>     : crop panorama rasio W/H 2,5-4,6 (meniru gambar uji sangat lebar), lalu dirusak ringan

Keluaran di Task4/val_mirip_uji/:
  images/                 : gambar (PNG seperti data uji; salinan bersih memakai ekstensi asli)
  annotation_val.csv      : image_id,segments (format sama dengan annotation.csv)
  info_val.csv            : image_id, jenis, sumber, korupsi, tinggi, lebar
  cek_val.png             : grid 12 contoh dengan overlay mask berwarna
Di akhir: anotasi dibaca ulang dari disk dan skor_pq(annotation_val vs dirinya sendiri) harus 1.0.
"""
import json
import os
import random
import shutil
import sys

import cv2
import numpy as np
import pandas as pd

FOLDER_INI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FOLDER_INI)
from kode_inti_task4 import (ALFA, KELAS, baca_gambar, cari_path_gambar, peta_ke_segmen, segmen_ke_peta,
                             skor_pq, statistik_pq_gambar)
import korupsi

# ================================================================ pengaturan
SEED = 42
PATH_SPLIT = os.path.join(FOLDER_INI, "split_holdout.csv")
PATH_ANOTASI = os.path.join(FOLDER_INI, "..", "dataset", "train", "annotation.csv")
FOLDER_GAMBAR = os.path.join(FOLDER_INI, "..", "dataset", "train", "images")
FOLDER_HASIL = os.path.join(FOLDER_INI, "..", "val_mirip_uji")

JUMLAH_RUSAK = 60                    # satu per gambar holdout
JUMLAH_KOLASE = 15
JUMLAH_CUTMIX = 6
JUMLAH_KECIL = 8
JUMLAH_LEBAR = 6

SISI_KECIL = (400, 800)              # sisi panjang gambar kecil
RASIO_LEBAR = (2.5, 4.6)             # W/H crop panorama
SISI_PENDEK_LEBAR_MIN = 300          # crop panorama yang terlalu tipis dilewati
KORUPSI_TAMBAHAN = ["tint", "gelap", "blur", "noise", "downscale_jpeg"]   # untuk kolase/CutMix/kecil/lebar
PELUANG_KORUPSI_TAMBAHAN = 0.6       # peluang kolase/CutMix/kecil/lebar ikut dirusak ringan
KOMPRESI_PNG = 3

JUMLAH_CEK = 12                      # contoh di cek_val.png
SISI_CEK = 480                       # ukuran sel grid
ALPHA_OVERLAY = 0.5


# ================================================================ fungsi
def atur_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def rng_untuk(jenis, i):
    """Generator per item: hasil satu item tidak bergantung pada urutan item lain."""
    kode = {"rusak": 1, "kolase": 2, "cutmix": 3, "kecil": 4, "lebar": 5, "pilih": 6}[jenis]
    return np.random.default_rng([SEED, kode, i])


def muat_sampel(image_id, anotasi):
    """(img, peta, info) dengan id rapi 1..n dan Alfa satu segmen."""
    img = baca_gambar(cari_path_gambar(FOLDER_GAMBAR, image_id))
    h, w = img.shape[:2]
    peta, kelas = segmen_ke_peta(anotasi[image_id], h, w)
    info = {k: int(kelas[k]) for k in range(1, len(kelas))}
    peta, info = korupsi.rapikan_peta(peta, info)
    return img, peta.astype(np.int32), info


def rusak_ringan(img, rng, paksa=False):
    """0-2 korupsi fotometrik (minimal 1 jika paksa)."""
    if not paksa and rng.random() > PELUANG_KORUPSI_TAMBAHAN:
        return img, []
    n = int(rng.integers(1, 3))
    nama = [KORUPSI_TAMBAHAN[i] for i in sorted(rng.choice(len(KORUPSI_TAMBAHAN), n, replace=False))]
    fungsi = {"tint": korupsi.tint_saturasi, "gelap": korupsi.gelap_kontras, "blur": korupsi.blur,
              "noise": korupsi.noise_gaussian, "downscale_jpeg": korupsi.downscale_jpeg}
    for n_ in nama:
        img = fungsi[n_](img, rng)
    return img, nama


def simpan(image_id, img, peta, info, jenis, sumber, nama_korupsi, baris_anotasi, baris_info):
    path = os.path.join(FOLDER_HASIL, "images", f"{image_id}.png")
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, KOMPRESI_PNG])
    segs = peta_ke_segmen(peta, info)
    baris_anotasi.append({"image_id": image_id, "segments": json.dumps(segs, separators=(",", ":"))})
    baris_info.append({"image_id": image_id, "jenis": jenis, "sumber": ";".join(sumber),
                       "korupsi": ";".join(nama_korupsi), "tinggi": img.shape[0], "lebar": img.shape[1],
                       "n_segmen": len(segs)})
    print(f"  {image_id:<40} {img.shape[1]}x{img.shape[0]}  segmen {len(segs):>3}  {';'.join(nama_korupsi)}")


def buat_overlay(img, peta, info, sisi):
    """Overlay warna acak per segmen (Alfa selalu biru), diperkecil ke sisi panjang `sisi`."""
    H, W = peta.shape
    s = sisi / max(H, W)
    h, w = max(1, round(H * s)), max(1, round(W * s))
    img = korupsi.ubah_ukuran_gambar(img, h, w).astype(np.float32)
    peta = korupsi.ubah_ukuran_peta(peta, h, w)
    warna = np.random.default_rng(0).integers(60, 256, (int(peta.max()) + 1, 3)).astype(np.float32)
    for k, c in info.items():
        if c == ALFA:
            warna[k] = (40, 90, 255)
    ada = peta > 0
    img[ada] = (1 - ALPHA_OVERLAY) * img[ada] + ALPHA_OVERLAY * warna[peta[ada]]
    # garis tepi antar segmen
    tepi = np.zeros_like(ada)
    tepi[:-1] |= peta[:-1] != peta[1:]
    tepi[:, :-1] |= peta[:, :-1] != peta[:, 1:]
    img[tepi] = 255
    return img.astype(np.uint8)


def buat_cek_val(df_anotasi, df_info, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # contoh tersebar ke semua jenis
    urutan_jenis = ["bersih", "rusak", "kolase", "cutmix", "kecil", "lebar"]
    jatah = {"bersih": 1, "rusak": 4, "kolase": 2, "cutmix": 2, "kecil": 1, "lebar": 2}
    rng = rng_untuk("pilih", 0)
    pilih = []
    for j in urutan_jenis:
        ids = df_info.loc[df_info["jenis"] == j, "image_id"].tolist()
        pilih += [ids[i] for i in sorted(rng.choice(len(ids), min(jatah[j], len(ids)), replace=False))]
    pilih = pilih[:JUMLAH_CEK]

    segmen = dict(zip(df_anotasi["image_id"], df_anotasi["segments"]))
    fig, ax = plt.subplots(3, 4, figsize=(20, 15))
    for a, image_id in zip(ax.ravel(), pilih):
        img = baca_gambar(cari_path_gambar(os.path.join(FOLDER_HASIL, "images"), image_id))
        segs = json.loads(segmen[image_id])
        peta, kelas = segmen_ke_peta(segs, img.shape[0], img.shape[1])
        info = {k: int(kelas[k]) for k in range(1, len(kelas))}
        a.imshow(buat_overlay(img, peta, info, SISI_CEK))
        jml = {KELAS[c]: int((kelas[1:] == c).sum()) for c in KELAS}
        kor = df_info.set_index("image_id").loc[image_id, "korupsi"]
        a.set_title(f"{image_id[:28]}\n{img.shape[1]}x{img.shape[0]} | {jml}\n{kor if isinstance(kor, str) else ''}",
                    fontsize=8)
        a.axis("off")
    for a in ax.ravel()[len(pilih):]:
        a.axis("off")
    fig.suptitle("val_mirip_uji: overlay mask (Alfa = biru, benda = warna acak, tepi putih)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ================================================================ utama
if __name__ == "__main__":
    import matplotlib
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | "
          f"opencv {cv2.__version__} | matplotlib {matplotlib.__version__}\n")
    atur_seed()

    split = pd.read_csv(PATH_SPLIT)
    holdout = sorted(split.loc[split["split"] == "holdout", "image_id"])
    assert len(holdout) == 60
    df = pd.read_csv(PATH_ANOTASI)
    anotasi_teks = dict(zip(df["image_id"], df["segments"]))
    anotasi = {i: json.loads(anotasi_teks[i]) for i in holdout}     # HANYA holdout yang dipakai

    if os.path.isdir(FOLDER_HASIL):
        shutil.rmtree(FOLDER_HASIL)
    os.makedirs(os.path.join(FOLDER_HASIL, "images"))
    baris_anotasi, baris_info = [], []

    # 1) salinan holdout bersih: file dan segmen asli disalin utuh
    print("bersih")
    for image_id in holdout:
        asal = cari_path_gambar(FOLDER_GAMBAR, image_id)
        id_baru = f"bersih_{image_id}"
        shutil.copyfile(asal, os.path.join(FOLDER_HASIL, "images", id_baru + os.path.splitext(asal)[1]))
        h, w = anotasi[image_id][0]["segmentation"]["size"] if anotasi[image_id] else baca_gambar(asal).shape[:2]
        baris_anotasi.append({"image_id": id_baru, "segments": anotasi_teks[image_id]})
        baris_info.append({"image_id": id_baru, "jenis": "bersih", "sumber": image_id, "korupsi": "",
                           "tinggi": h, "lebar": w, "n_segmen": len(anotasi[image_id])})

    # 2) holdout dirusak: rotasi + fotometrik dari korupsi_acak, diulang sampai minimal 1 korupsi
    print("rusak")
    for i, image_id in enumerate(holdout[:JUMLAH_RUSAK]):
        rng = rng_untuk("rusak", i)
        img, peta, info = muat_sampel(image_id, anotasi)
        nama = []
        while not nama:
            img2, peta2, info2, nama = korupsi.korupsi_acak(img, peta, info, rng=rng, sampel_lain=None)
        simpan(f"rusak_{i:02d}_{image_id[6:14]}", img2, peta2, info2, "rusak", [image_id], nama,
               baris_anotasi, baris_info)

    # 3) kolase 2x2 dari 4 holdout acak
    print("kolase")
    for i in range(JUMLAH_KOLASE):
        rng = rng_untuk("kolase", i)
        hasil = None
        while hasil is None:                                        # ulang jika total segmen > 250
            sumber = [holdout[j] for j in rng.choice(len(holdout), 4, replace=False)]
            hasil = korupsi.kolase_2x2([muat_sampel(s, anotasi) for s in sumber], rng)
        img, peta, info = hasil
        img, nama = rusak_ringan(img, rng)
        simpan(f"kolase_{i:02d}", img, peta, info, "kolase", sumber, ["kolase"] + nama, baris_anotasi, baris_info)

    # 4) CutMix: target + donor holdout berbeda
    print("cutmix")
    for i in range(JUMLAH_CUTMIX):
        rng = rng_untuk("cutmix", i)
        a, b = [holdout[j] for j in rng.choice(len(holdout), 2, replace=False)]
        img, peta, info = korupsi.cutmix(*muat_sampel(a, anotasi), muat_sampel(b, anotasi), rng)
        img, nama = rusak_ringan(img, rng)
        simpan(f"cutmix_{i:02d}_{a[6:14]}", img, peta, info, "cutmix", [a, b], ["cutmix"] + nama,
               baris_anotasi, baris_info)

    # 5) gambar kecil: sisi panjang 400-800
    print("kecil")
    for i, j in enumerate(rng_untuk("kecil", 999).choice(len(holdout), JUMLAH_KECIL, replace=False)):
        rng = rng_untuk("kecil", i)
        image_id = holdout[j]
        img, peta, info = muat_sampel(image_id, anotasi)
        H, W = peta.shape
        sisi = int(rng.integers(SISI_KECIL[0], SISI_KECIL[1] + 1))
        s = sisi / max(H, W)
        h, w = max(1, round(H * s)), max(1, round(W * s))
        img = korupsi.ubah_ukuran_gambar(img, h, w)
        peta, info = korupsi.rapikan_peta(korupsi.ubah_ukuran_peta(peta, h, w), info)   # segmen hilang dibuang
        img, nama = rusak_ringan(img, rng)
        simpan(f"kecil_{i:02d}_{image_id[6:14]}", img, peta.astype(np.int32), info, "kecil", [image_id],
               [f"kecil{sisi}"] + nama, baris_anotasi, baris_info)

    # 6) crop panorama: pita horizontal selebar gambar (gambar potret diputar dulu)
    print("lebar")
    urut = rng_untuk("lebar", 999).permutation(len(holdout))
    i = 0
    for j in urut:
        if i == JUMLAH_LEBAR:
            break
        rng = rng_untuk("lebar", i * 1000 + int(j))
        image_id = holdout[j]
        img, peta, info = muat_sampel(image_id, anotasi)
        nama = []
        if peta.shape[0] > peta.shape[1]:
            img, peta, info = korupsi.rotasi(img, peta, info, int(rng.choice([1, 3])))
            nama.append("rotasi")
        H, W = peta.shape
        r = korupsi._seragam(rng, RASIO_LEBAR)
        h = int(round(W / r))
        if h < SISI_PENDEK_LEBAR_MIN or h > H:
            continue
        y0 = int(rng.integers(0, H - h + 1))
        img = np.ascontiguousarray(img[y0:y0 + h])
        peta, info = korupsi.rapikan_peta(peta[y0:y0 + h], info)
        if not info:
            continue
        img, tambah = rusak_ringan(img, rng)
        simpan(f"lebar_{i:02d}_{image_id[6:14]}", img, peta.astype(np.int32), info, "lebar", [image_id],
               nama + [f"panorama{r:.1f}"] + tambah, baris_anotasi, baris_info)
        i += 1
    assert i == JUMLAH_LEBAR, "crop panorama kurang"

    df_anotasi = pd.DataFrame(baris_anotasi)
    df_info = pd.DataFrame(baris_info)
    df_anotasi.to_csv(os.path.join(FOLDER_HASIL, "annotation_val.csv"), index=False)
    df_info.to_csv(os.path.join(FOLDER_HASIL, "info_val.csv"), index=False)

    # ---------------- cek: baca ulang dari disk
    df_anotasi = pd.read_csv(os.path.join(FOLDER_HASIL, "annotation_val.csv"))
    df_info = pd.read_csv(os.path.join(FOLDER_HASIL, "info_val.csv"))
    assert df_anotasi["image_id"].is_unique
    sumber_semua = set(";".join(df_info["sumber"]).split(";"))
    assert sumber_semua <= set(holdout), "ada gambar non-holdout yang terpakai"
    statistik = []
    for image_id, teks in zip(df_anotasi["image_id"], df_anotasi["segments"]):
        segs = json.loads(teks)
        img = baca_gambar(cari_path_gambar(os.path.join(FOLDER_HASIL, "images"), image_id))
        h, w = img.shape[:2]
        assert all(s["segmentation"]["size"] == [h, w] for s in segs), f"ukuran tidak cocok: {image_id}"
        assert all(sum(s["segmentation"]["counts"]) == h * w for s in segs), f"panjang RLE salah: {image_id}"
        assert sum(s["category_id"] == ALFA for s in segs) <= 1, f"Alfa lebih dari satu: {image_id}"
        statistik.append(statistik_pq_gambar(segs, segs, h, w))
    pq = skor_pq(statistik)

    buat_cek_val(df_anotasi, df_info, os.path.join(FOLDER_HASIL, "cek_val.png"))

    print(f"\nDisimpan di {os.path.normpath(FOLDER_HASIL)}")
    print("Jumlah gambar per jenis:")
    print(df_info["jenis"].value_counts().reindex(["bersih", "rusak", "kolase", "cutmix", "kecil", "lebar"]).to_string())
    print(f"Total: {len(df_info)} (tanpa salinan bersih: {(df_info['jenis'] != 'bersih').sum()})")
    rasio = df_info["lebar"] / df_info["tinggi"]
    print(f"Sisi panjang <= 800: {(df_info[['tinggi', 'lebar']].max(axis=1) <= 800).sum()} | rasio W/H > 2,5: {(rasio > 2.5).sum()}")
    print(f"skor_pq(annotation_val vs dirinya sendiri): {pq}")
    assert pq["pq_dataset"] == 1.0 and pq["pq_per_gambar"] == 1.0
    print("semua cek lulus")
