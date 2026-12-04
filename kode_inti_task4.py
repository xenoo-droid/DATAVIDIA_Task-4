"""
Kode inti Task-4 Datavidia (Blind Segmentation), versi 2 (4 Des 2026).
Antarmuka mengikuti strategi_task4_v4.md. Jalankan file ini langsung untuk menjalankan semua uji.

Isi:
  baca_gambar, cari_path_gambar   : baca gambar persis seperti anotasi (RGB, TANPA rotasi EXIF)
  encode_rle_cepat, decode_rle     : RLE (identik dengan encode_rle resmi, jauh lebih cepat)
  segmen_ke_peta, peta_ke_segmen   : daftar segmen <-> peta label H x W
  alfa_dari_mask2former            : peta probabilitas Alfa dari SEMUA query Mask2Former
  rakit_panoptic                   : kandidat benda + peta probabilitas Alfa -> peta panoptic tanpa tumpang tindih
  gabung_kandidat, gabung_alfa     : ensemble / TTA beberapa model
  kandidat_ke_json, json_ke_kandidat, simpan_alfa_png, muat_alfa_png : format kandidat bersama (F5)
  statistik_pq_gambar, skor_pq     : PQ lokal (versi dataset dan per gambar)
  cek_submission                   : pemeriksa CSV sebelum submit -> (ok, laporan)
"""
import csv
import json
import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None    # ada gambar sampai 6016 px dan PNG ~85 MB
KELAS = {1: "Alfa", 2: "Beta", 3: "Gama", 4: "Delta"}
ALFA = 1                          # satu-satunya kelas stuff
THING = (2, 3, 4)


# ================================================================ baca gambar
def baca_gambar(path):
    """RGB uint8 (H, W, 3), orientasi piksel MENTAH (sama dengan anotasi).
    Jangan pakai ImageOps.exif_transpose dan jangan cv2.imread biasa (memutar foto ber-EXIF).
    Kalau terpaksa OpenCV: cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) lalu BGR->RGB."""
    return np.asarray(Image.open(path).convert("RGB"))


def cari_path_gambar(folder, image_id):
    """Ekstensi data latih campuran (jpg/png/webp), jadi cari berdasarkan image_id."""
    for ext in ("jpg", "png", "webp", "jpeg"):
        p = os.path.join(folder, f"{image_id}.{ext}")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(image_id)


# ================================================================ RLE
def encode_rle_cepat(mask):
    """Sama persis dengan encode_rle resmi: kolom demi kolom, dimulai dari piksel di luar mask."""
    p = (np.asarray(mask) > 0).T.reshape(-1).astype(np.int8)
    if p.size == 0:
        return [0]
    ganti = np.flatnonzero(p[1:] != p[:-1]) + 1
    runs = np.diff(np.concatenate(([0], ganti, [p.size]))).tolist()
    if p[0] == 1:
        runs = [0] + runs
    return runs


def decode_rle(seg):
    """seg = {"size": [h, w], "counts": [...]} -> mask bool (h, w)."""
    h, w = seg["size"]
    c = np.asarray(seg["counts"], np.int64)
    return np.repeat(np.arange(len(c)) % 2, c).astype(bool).reshape(w, h).T


def segmen_ke_peta(segments, h, w):
    """Daftar segmen -> (peta int32 (h, w) dengan 0 = tanpa label, array kelas per id; indeks 0 = tanpa label)."""
    lab = np.zeros(h * w, np.int32)
    kelas = [0]
    for k, s in enumerate(segments, 1):
        c = np.asarray(s["segmentation"]["counts"], np.int64)
        ujung = np.cumsum(c)
        mulai = ujung - c
        for a, b in zip(mulai[1::2], ujung[1::2]):
            lab[a:b] = k
        kelas.append(int(s["category_id"]))
    return lab.reshape(w, h).T, np.array(kelas)


def peta_ke_segmen(peta, info_kelas):
    """Peta panoptic (H, W) berisi id segmen (0 = tanpa label) -> daftar segmen format kompetisi.
    info_kelas: dict id -> category_id (1..4)."""
    H, W = peta.shape
    flat = np.ascontiguousarray(peta.T).reshape(-1)
    b = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    awal = np.concatenate(([0], b))
    akhir = np.concatenate((b, [flat.size]))
    lab = flat[awal]
    hasil = []
    for k in np.unique(lab):
        if k == 0:
            continue
        m = lab == k
        s, e = awal[m], akhir[m]
        celah = s - np.concatenate(([0], e[:-1]))
        counts = np.empty(2 * len(s) + 1, np.int64)
        counts[0:-1:2] = celah
        counts[1::2] = e - s
        counts[-1] = flat.size - e[-1]
        counts = counts.tolist()
        if counts[-1] == 0:
            counts.pop()
        hasil.append({"category_id": int(info_kelas[int(k)]), "segmentation": {"size": [H, W], "counts": counts}})
    return hasil


# ================================================================ peta probabilitas Alfa
def _ke_float01(prob):
    prob = np.asarray(prob)
    if prob.dtype == np.uint8:
        return prob.astype(np.float32) / 255.0
    return prob.astype(np.float32)


def ubah_ukuran_prob(prob, H, W):
    """Peta probabilitas (uint8 0..255 atau float 0..1) ukuran apa pun -> float32 (H, W) 0..1, interpolasi bilinear."""
    prob = _ke_float01(prob)
    if prob.shape == (H, W):
        return prob
    return np.asarray(Image.fromarray(prob.astype(np.float32)).resize((W, H), Image.BILINEAR), np.float32)


def alfa_dari_mask2former(class_logits, mask_logits, idx_alfa=0):
    """Peta probabilitas Alfa dari SEMUA query (bukan satu query terbaik), cara inferensi semantik Mask2Former.
    class_logits: (Q, K+1) numpy/torch, kolom terakhir = no-object. mask_logits: (Q, h, w).
    Hasil float32 (h, w) 0..1 pada resolusi mask_logits (ubah ukurannya dengan ubah_ukuran_prob)."""
    cl = np.asarray(class_logits, np.float32)
    ml = np.asarray(mask_logits, np.float32)
    p = np.exp(cl - cl.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p = p[:, :-1]                                       # buang no-object
    m = 1.0 / (1.0 + np.exp(-ml))
    sem = np.einsum("qk,qhw->khw", p, m)                # skor semantik per kelas
    total = sem.sum(0) + 1e-6
    return np.clip(sem[idx_alfa] / np.maximum(total, 1.0), 0, 1).astype(np.float32)


# ================================================================ rakit panoptic
def rakit_panoptic(kandidat_thing, peta_alfa_prob, H, W, ambang_skor, ambang_sisa=0.5, luas_minimum=None):
    """kandidat_thing : list dict {category_id 2..4, score, mask bool (H, W)}; boleh tumpang tindih, boleh dari beberapa model.
                        (Kandidat category_id 1 juga diterima: mask-nya digabung ke Alfa.)
    peta_alfa_prob : None, atau peta probabilitas Alfa (uint8 0..255 / float 0..1) ukuran apa pun; diubah ke (H, W).
    ambang_skor    : dict kelas -> ambang. Untuk 2..4 = skor minimum kandidat; untuk 1 = probabilitas piksel minimum Alfa.
    ambang_sisa    : segmen benda dibuang jika bagian yang masih terlihat < porsi ini dari mask aslinya.
    luas_minimum   : dict kelas -> luas minimum (piksel) setelah tumpang tindih dibuang.
    Benda dipasang dulu dari skor tertinggi, lalu Alfa mengisi piksel yang masih kosong sebagai SATU segmen.
    Hasil: (peta int32 (H, W) dengan 0 = tanpa label, info_kelas dict id -> category_id)."""
    luas_minimum = luas_minimum or {}
    peta = np.zeros((H, W), np.int32)
    info_kelas = {}
    nid = 0
    benda = [k for k in kandidat_thing if k["category_id"] != ALFA
             and k["score"] >= ambang_skor.get(k["category_id"], 0.5) and k["mask"].any()]
    for k in sorted(benda, key=lambda d: -d["score"]):
        m = k["mask"]
        bebas = m & (peta == 0)
        sisa = int(bebas.sum())
        if sisa < luas_minimum.get(k["category_id"], 1) or sisa / int(m.sum()) < ambang_sisa:
            continue
        nid += 1
        peta[bebas] = nid
        info_kelas[nid] = int(k["category_id"])
    alfa = np.zeros((H, W), bool)
    if peta_alfa_prob is not None:
        alfa |= ubah_ukuran_prob(peta_alfa_prob, H, W) >= ambang_skor.get(ALFA, 0.5)
    for k in kandidat_thing:                            # kandidat Alfa berbentuk mask (mis. dari RF-DETR lama)
        if k["category_id"] == ALFA and k["score"] >= ambang_skor.get(ALFA, 0.5):
            alfa |= k["mask"]
    alfa &= peta == 0
    if alfa.sum() >= luas_minimum.get(ALFA, 1):
        nid += 1
        peta[alfa] = nid
        info_kelas[nid] = ALFA
    return peta, info_kelas


# ================================================================ ensemble / TTA
def _kotak(m):
    ys = np.flatnonzero(m.any(1)); xs = np.flatnonzero(m.any(0))
    return ys[0], ys[-1] + 1, xs[0], xs[-1] + 1


def gabung_kandidat(daftar_per_model, bobot=None, iou_min=0.55):
    """Gabungkan kandidat benda dari beberapa model (atau beberapa versi TTA) untuk SATU gambar.
    daftar_per_model: list (per model) dari list kandidat {category_id, score, mask bool (H, W)} pada ukuran yang sama.
    Per kelas, kandidat yang IoU-nya >= iou_min dengan kandidat terkuat dikelompokkan (maks. satu per model).
    Mask gabungan = piksel yang didukung >= 50% bobot model dalam kelompok.
    Skor gabungan = rata-rata skor berbobot x akar(jumlah bobot model dalam kelompok / total bobot)."""
    n = len(daftar_per_model)
    bobot = list(bobot) if bobot is not None else [1.0] * n
    total_bobot = float(sum(bobot))
    semua = []
    for mi, daftar in enumerate(daftar_per_model):
        for k in daftar:
            if k["category_id"] == ALFA or not k["mask"].any():
                continue
            semua.append(dict(k, model=mi, kotak=_kotak(k["mask"]), luas=int(k["mask"].sum())))
    hasil = []
    for c in sorted({k["category_id"] for k in semua}):
        sisa = sorted([k for k in semua if k["category_id"] == c], key=lambda d: -d["score"] * bobot[d["model"]])
        dipakai = [False] * len(sisa)
        for i, seed in enumerate(sisa):
            if dipakai[i]:
                continue
            dipakai[i] = True
            grup = [seed]
            y0, y1, x0, x1 = seed["kotak"]
            for j in range(i + 1, len(sisa)):
                k = sisa[j]
                if dipakai[j] or k["model"] in {g["model"] for g in grup}:
                    continue
                a0, a1, b0, b1 = k["kotak"]
                if a0 >= y1 or a1 <= y0 or b0 >= x1 or b1 <= x0:
                    continue
                r0, r1, s0, s1 = min(y0, a0), max(y1, a1), min(x0, b0), max(x1, b1)
                inter = int((seed["mask"][r0:r1, s0:s1] & k["mask"][r0:r1, s0:s1]).sum())
                if inter / (seed["luas"] + k["luas"] - inter) >= iou_min:
                    dipakai[j] = True
                    grup.append(k)
            w = np.array([bobot[g["model"]] for g in grup], np.float32)
            if len(grup) == 1:
                mask = seed["mask"]
            else:
                suara = np.zeros(seed["mask"].shape, np.float32)
                for g, wi in zip(grup, w):
                    suara += wi * g["mask"]
                mask = suara >= 0.5 * w.sum()
            if not mask.any():
                continue
            skor = float((w * np.array([g["score"] for g in grup])).sum() / w.sum()) * float(np.sqrt(w.sum() / total_bobot))
            hasil.append({"category_id": c, "score": skor, "mask": mask})
    return hasil


def gabung_alfa(daftar_prob, H, W, bobot=None):
    """Rata-rata berbobot peta probabilitas Alfa dari beberapa model (ukuran boleh berbeda) -> float32 (H, W) 0..1."""
    bobot = list(bobot) if bobot is not None else [1.0] * len(daftar_prob)
    acc = np.zeros((H, W), np.float32)
    for p, w in zip(daftar_prob, bobot):
        acc += w * ubah_ukuran_prob(p, H, W)
    return acc / float(sum(bobot))


# ================================================================ format kandidat bersama (F5)
def kandidat_ke_json(image_id, kandidat):
    """Satu baris JSONL per gambar: {"image_id", "kandidat": [{"category_id", "score", "segmentation": RLE}]}."""
    out = []
    for k in kandidat:
        m = k["mask"]
        out.append({"category_id": int(k["category_id"]), "score": round(float(k["score"]), 5),
                    "segmentation": {"size": [int(m.shape[0]), int(m.shape[1])], "counts": encode_rle_cepat(m)}})
    return json.dumps({"image_id": image_id, "kandidat": out}, separators=(",", ":"))


def json_ke_kandidat(baris):
    """Kebalikan kandidat_ke_json -> (image_id, list kandidat dengan mask bool)."""
    d = json.loads(baris)
    return d["image_id"], [{"category_id": k["category_id"], "score": k["score"], "mask": decode_rle(k["segmentation"])}
                           for k in d["kandidat"]]


def simpan_alfa_png(path, prob, sisi_panjang=1536):
    """Simpan peta probabilitas Alfa sebagai PNG uint8, diperkecil ke sisi panjang tertentu agar hemat disk."""
    p = (np.clip(_ke_float01(prob), 0, 1) * 255).round().astype(np.uint8)
    img = Image.fromarray(p)
    s = sisi_panjang / max(p.shape)
    if s < 1:
        img = img.resize((max(1, round(p.shape[1] * s)), max(1, round(p.shape[0] * s))), Image.BILINEAR)
    img.save(path)


def muat_alfa_png(path):
    """PNG uint8 -> array uint8; ubah ke ukuran asli lewat rakit_panoptic / ubah_ukuran_prob."""
    return np.asarray(Image.open(path))


# ================================================================ PQ lokal
def statistik_pq_gambar(gt_segs, pr_segs, h, w):
    """Untuk satu gambar: dict kelas -> (TP, FP, FN, jumlah IoU pasangan cocok).
    Cocok jika kelas sama dan IoU > 0,5 (sesuai halaman Evaluation)."""
    g, gk = segmen_ke_peta(gt_segs, h, w)
    p, pk = segmen_ke_peta(pr_segs, h, w)
    ng = len(gk)
    luas_g = np.bincount(g.ravel(), minlength=ng)
    luas_p = np.bincount(p.ravel(), minlength=len(pk))
    u, irisan = np.unique(p.ravel().astype(np.int64) * ng + g.ravel(), return_counts=True)
    pi, gi = u // ng, u % ng
    ok = (pi > 0) & (gi > 0)
    pi, gi, irisan = pi[ok], gi[ok], irisan[ok]
    ok = pk[pi] == gk[gi]
    pi, gi, irisan = pi[ok], gi[ok], irisan[ok]
    iou = irisan / (luas_p[pi] + luas_g[gi] - irisan)
    cocok = iou > 0.5
    st = {}
    for c in KELAS:
        n_g = int((gk[1:] == c).sum())
        n_p = int((pk[1:] == c).sum())
        m = cocok & (pk[pi] == c)
        tp = int(m.sum())
        st[c] = (tp, n_p - tp, n_g - tp, float(iou[m].sum()))
    return st


def skor_pq(daftar_statistik):
    """pq_dataset   : TP/FP/FN dijumlah semua gambar per kelas, lalu rata-rata kelas (cara PQ standar).
    pq_per_gambar: PQ dihitung per gambar lalu dirata-rata (skor 1 jika acuan & prediksi kosong).
    Cara resmi belum dipastikan, jadi pantau keduanya."""
    total = {c: [0, 0, 0, 0.0] for c in KELAS}
    per_gambar = []
    for st in daftar_statistik:
        nilai = []
        for c, (tp, fp, fn, s) in st.items():
            t = total[c]
            t[0] += tp; t[1] += fp; t[2] += fn; t[3] += s
            if tp + fp + fn > 0:
                nilai.append(s / (tp + 0.5 * fp + 0.5 * fn))
        per_gambar.append(float(np.mean(nilai)) if nilai else 1.0)
    pq_c = {}
    for c, (tp, fp, fn, s) in total.items():
        pq_c[KELAS[c]] = s / (tp + 0.5 * fp + 0.5 * fn) if tp + fp + fn > 0 else None
    ada = [v for v in pq_c.values() if v is not None]
    return {"pq_dataset": float(np.mean(ada)) if ada else 1.0,
            "pq_per_kelas": pq_c,
            "pq_per_gambar": float(np.mean(per_gambar)) if per_gambar else 1.0}


# ================================================================ pemeriksa CSV
def cek_submission(path_csv, path_sample, folder_test):
    """Hasil: (ok, laporan). ok = True jika tidak ada masalah; laporan = daftar masalah."""
    csv.field_size_limit(10 ** 9)
    masalah = []
    sub = list(csv.DictReader(open(path_csv, encoding="utf-8")))
    contoh = [r["image_id"] for r in csv.DictReader(open(path_sample, encoding="utf-8"))]
    if not sub or list(sub[0].keys()) != ["image_id", "segments"]:
        return False, ["kolom harus persis: image_id,segments"]
    if [r["image_id"] for r in sub] != contoh:
        masalah.append("image_id atau urutannya berbeda dari sample_submission.csv")
    for r in sub:
        iid = r["image_id"]
        try:
            segs = json.loads(r["segments"])
        except Exception:
            masalah.append(f"{iid}: segments bukan JSON")
            continue
        if not segs:
            continue
        W, H = Image.open(cari_path_gambar(folder_test, iid)).size
        luas_total = 0
        for s in segs:
            if s.get("category_id") not in KELAS:
                masalah.append(f"{iid}: category_id tidak valid {s.get('category_id')}")
            if s["segmentation"]["size"] != [H, W]:
                masalah.append(f"{iid}: size {s['segmentation']['size']} != [{H}, {W}]")
            c = s["segmentation"]["counts"]
            if sum(c) != H * W or min(c) < 0:
                masalah.append(f"{iid}: jumlah counts tidak sama dengan H*W")
            luas = sum(c[1::2])
            if luas == 0:
                masalah.append(f"{iid}: ada mask kosong")
            luas_total += luas
        peta, _ = segmen_ke_peta(segs, H, W)
        if int((peta > 0).sum()) != luas_total:
            masalah.append(f"{iid}: ada mask yang tumpang tindih")
        if sum(1 for s in segs if s["category_id"] == ALFA) > 1:
            masalah.append(f"{iid}: Alfa (stuff) lebih dari satu segmen")
    return len(masalah) == 0, masalah


# ================================================================ uji
if __name__ == "__main__":
    def encode_rle_resmi(mask):
        pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
        counts, previous, run_length = [], 0, 0
        for pixel in pixels:
            if pixel == previous:
                run_length += 1
            else:
                counts.append(run_length); run_length = 1; previous = int(pixel)
        counts.append(run_length)
        return counts

    rng = np.random.default_rng(0)
    # RLE identik dengan fungsi resmi
    for t in range(300):
        h, w = (int(v) for v in rng.integers(1, 40, 2))
        m = rng.random((h, w)) < rng.random()
        if t % 7 == 0: m[:] = True
        if t % 11 == 0: m[:] = False
        assert encode_rle_cepat(m) == encode_rle_resmi(m)
        assert (decode_rle({"size": [h, w], "counts": encode_rle_cepat(m)}) == m).all()
    for t in range(200):
        h, w = (int(v) for v in rng.integers(1, 30, 2))
        peta = rng.integers(0, 5, (h, w)) * (rng.random((h, w)) < 0.7)
        segs = peta_ke_segmen(peta, {k: (k % 4) + 1 for k in range(1, 5)})
        ids = [k for k in range(1, 5) if (peta == k).any()]
        assert [s["segmentation"]["counts"] for s in segs] == [encode_rle_resmi(peta == k) for k in ids]
        st = statistik_pq_gambar(segs, segs, h, w)
        assert all(fp == 0 and fn == 0 for tp, fp, fn, s in st.values())
    gt = peta_ke_segmen(np.array([[1, 1, 2], [1, 1, 2]]), {1: 1, 2: 2})
    assert abs(skor_pq([statistik_pq_gambar(gt, gt, 2, 3)])["pq_dataset"] - 1) < 1e-9
    assert skor_pq([statistik_pq_gambar(gt, [], 2, 3)])["pq_dataset"] == 0

    # rakit_panoptic: Alfa dari peta probabilitas beresolusi lebih kecil, benda menang atas Alfa, duplikat dibuang
    H, W = 40, 60
    prob_kecil = np.full((20, 30), 230, np.uint8)            # Alfa hampir di seluruh gambar, resolusi setengah
    b1 = np.zeros((H, W), bool); b1[10:20, 10:25] = True
    b2 = np.zeros((H, W), bool); b2[11:20, 12:25] = True     # duplikat b1 (skor lebih rendah)
    d1 = np.zeros((H, W), bool); d1[0:2, 40:50] = True       # Delta kecil
    peta, info = rakit_panoptic([dict(category_id=2, score=0.9, mask=b1), dict(category_id=2, score=0.8, mask=b2),
                                 dict(category_id=4, score=0.2, mask=d1)], prob_kecil, H, W,
                                ambang_skor={1: 0.5, 2: 0.35, 3: 0.4, 4: 0.3}, ambang_sisa=0.4,
                                luas_minimum={1: 100, 2: 16, 3: 16, 4: 16})
    assert sorted(info.values()) == [1, 2]                   # Beta + Alfa; duplikat & Delta skor rendah dibuang
    id_beta = [k for k, v in info.items() if v == 2][0]
    assert (peta[b1] == id_beta).all()
    segs = peta_ke_segmen(peta, info)
    assert sum(s["category_id"] == 1 for s in segs) == 1

    # alfa_dari_mask2former: query Alfa yang terpecah di dua sisi ruangan tetap tergabung
    cl = np.array([[5, -5, -5, -5, -5], [5, -5, -5, -5, -5], [-5, 5, -5, -5, -5], [-5, -5, -5, -5, 5]], np.float32)
    ml = np.full((4, 10, 10), -8, np.float32)
    ml[0, :, :4] = 8; ml[1, :, 6:] = 8; ml[2, :, 4:6] = 8
    pa = alfa_dari_mask2former(cl, ml)
    assert pa[:, :4].min() > 0.9 and pa[:, 6:].min() > 0.9 and pa[:, 4:6].max() < 0.1

    # gabung_kandidat: dua model menemukan objek yang sama -> satu kandidat; objek hanya di satu model -> skor turun
    m1 = np.zeros((H, W), bool); m1[5:15, 5:15] = True
    m2 = np.zeros((H, W), bool); m2[6:15, 5:15] = True
    m3 = np.zeros((H, W), bool); m3[30:35, 40:45] = True
    g = gabung_kandidat([[dict(category_id=2, score=0.8, mask=m1), dict(category_id=4, score=0.6, mask=m3)],
                         [dict(category_id=2, score=0.6, mask=m2)]])
    beta = [k for k in g if k["category_id"] == 2]; delta = [k for k in g if k["category_id"] == 4]
    assert len(beta) == 1 and abs(beta[0]["score"] - 0.7) < 1e-6
    assert len(delta) == 1 and abs(delta[0]["score"] - 0.6 * np.sqrt(0.5)) < 1e-6
    ga = gabung_alfa([prob_kecil, np.zeros((H, W), np.float32)], H, W)
    assert abs(float(ga.mean()) - 230 / 255 / 2) < 1e-3

    # format kandidat F5 bolak-balik
    iid, kk = json_ke_kandidat(kandidat_ke_json("x", [dict(category_id=3, score=0.5, mask=m1)]))
    assert iid == "x" and (kk[0]["mask"] == m1).all() and kk[0]["category_id"] == 3
    print("semua uji lulus")
