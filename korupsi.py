"""
Augmentasi pengrusakan bersama (F3), mengikuti tabel bagian 5 strategi_task4_v4.md.
Hanya numpy, PIL, cv2. Jalankan file ini langsung untuk menjalankan uji.

Satu sampel = (img, peta, info):
  img  : uint8 (H, W, 3) RGB (dari baca_gambar)
  peta : int32 (H, W), id segmen, 0 = tanpa label (dari segmen_ke_peta, kolom pertama hasilnya)
  info : dict id -> category_id (1 = Alfa, 2..4 = benda)

Fungsi fotometrik hanya mengubah gambar. Fungsi geometris (rotasi, kolase, CutMix) ikut mengubah peta
(interpolasi nearest) dan merapikan id: Alfa selalu SATU segmen, segmen kosong dibuang, id berurutan 1..n.

Pemakaian di Dataset:
  img, peta, info, nama = korupsi_acak(img, peta, info, rng, sampel_lain=[(img2, peta2, info2), ...])
  sampel_lain minimal 3 untuk kolase, minimal 1 untuk CutMix (kalau kurang, korupsi itu dilewati).
"""
import cv2
import numpy as np

# ================================================================ pengaturan
SEED = 42
ALFA = 1                                  # satu-satunya kelas stuff (sama dengan kode_inti_task4.py)

PELUANG_BERSIH = 0.2                      # 20% sampel dibiarkan bersih
JUMLAH_KORUPSI = (1, 3)                   # sisanya terkena 1-3 pengrusakan
PELUANG = {                               # peluang latih dari tabel v4 bagian 5
    "kolase": 0.2,
    "cutmix": 0.1,
    "rotasi": 0.35,
    "tint": 0.7,
    "gelap": 0.5,
    "blur": 0.4,
    "noise": 0.45,
    "downscale_jpeg": 0.2,
}

# tint, saturasi, hue
HUE_GESER = 30                            # derajat, +-
SATURASI_TAMBAH = (20, 80)                # skala 0..255
PELUANG_TINT_SATU_WARNA = 0.5             # sisanya: geser hue + naikkan saturasi
CAMPUR_TINT = (0.6, 1.0)                  # 1 = grayscale x warna penuh
# gelap, kontras rendah, bagian terang terpotong
KECERAHAN = (-0.45, 0.1)
KONTRAS = (-0.5, 0.0)
GAMMA = (1.0, 2.0)
# noise
SIGMA_NOISE = (5, 50)                     # skala 0..255
# blur
KERNEL_BLUR = (7, 41)                     # Gaussian dan defocus (diameter)
PANJANG_GERAK = (15, 60)
ZOOM_MAKS = (1.03, 1.15)
LANGKAH_ZOOM = 8
# downscale + JPEG
SKALA_DOWNSCALE = (0.3, 0.6)
KUALITAS_JPEG = (20, 60)
# kolase dan CutMix
UKURAN_KOLASE = 1024
POTONG_KOLASE = (0.25, 0.75)
MAKS_SEGMEN_KOLASE = 250
LUAS_CUTMIX = (0.10, 0.35)
RASIO_CUTMIX = (0.5, 2.0)                 # W/H kotak tempelan

URUTAN = ["kolase", "cutmix", "rotasi", "tint", "gelap", "blur", "noise", "downscale_jpeg"]


# ================================================================ bantuan peta
def rapikan_peta(peta, info):
    """Id berurutan 1..n, segmen kosong dibuang, semua id Alfa digabung jadi satu segmen."""
    ids = np.unique(peta)
    ids = ids[ids > 0]
    lut = np.zeros(int(peta.max()) + 1, np.int32)
    info_baru, nid, id_alfa = {}, 0, None
    for k in ids:
        c = int(info[int(k)])
        if c == ALFA and id_alfa is not None:
            lut[k] = id_alfa
            continue
        nid += 1
        lut[k] = nid
        info_baru[nid] = c
        if c == ALFA:
            id_alfa = nid
    return lut[peta], info_baru


def ubah_ukuran_peta(peta, h, w):
    """Nearest neighbor dengan indeks numpy (cv2.resize tidak menerima int32)."""
    H, W = peta.shape
    yi = np.minimum(((np.arange(h) + 0.5) * H / h).astype(np.int64), H - 1)
    xi = np.minimum(((np.arange(w) + 0.5) * W / w).astype(np.int64), W - 1)
    return peta[yi[:, None], xi[None, :]]


def ubah_ukuran_gambar(img, h, w):
    kecil = h * w < img.shape[0] * img.shape[1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if kecil else cv2.INTER_LINEAR)


def isi_kotak(img, peta, h, w, rng):
    """Perbesar/perkecil sampel sampai menutup kotak h x w (rasio aspek dijaga), lalu crop acak."""
    H, W = peta.shape
    s = max(h / H, w / W)
    nh, nw = max(h, round(H * s)), max(w, round(W * s))
    img2, peta2 = ubah_ukuran_gambar(img, nh, nw), ubah_ukuran_peta(peta, nh, nw)
    y0, x0 = int(rng.integers(0, nh - h + 1)), int(rng.integers(0, nw - w + 1))
    return img2[y0:y0 + h, x0:x0 + w], peta2[y0:y0 + h, x0:x0 + w]


def _seragam(rng, rentang):
    return float(rng.uniform(*rentang))


def _ganjil(rng, rentang):
    k = int(rng.integers(rentang[0], rentang[1] + 1))
    return k if k % 2 == 1 else k + 1


# ================================================================ fotometrik (peta tidak berubah)
def tint_saturasi(img, rng):
    """Tint satu warna (grayscale x warna acak) atau geser hue + saturasi naik."""
    if rng.random() < PELUANG_TINT_SATU_WARNA:
        abu = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        warna = rng.uniform(0.2, 1.0, 3).astype(np.float32)
        warna /= warna.max()
        tint = abu[..., None] * warna
        a = _seragam(rng, CAMPUR_TINT)
        out = a * tint + (1 - a) * img.astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.int32)       # hue OpenCV 0..179 (derajat / 2)
    hsv[..., 0] = (hsv[..., 0] + int(round(rng.uniform(-HUE_GESER, HUE_GESER) / 2))) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] + int(rng.integers(SATURASI_TAMBAH[0], SATURASI_TAMBAH[1] + 1)), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def gelap_kontras(img, rng):
    """Gamma 1-2 (menggelapkan), kontras turun, kecerahan -0,45..+0,1 (bagian terang terpotong di 255)."""
    x = img.astype(np.float32) / 255.0
    x = x ** _seragam(rng, GAMMA)
    rata = x.mean()
    x = (x - rata) * (1 + _seragam(rng, KONTRAS)) + rata
    x = x + _seragam(rng, KECERAHAN)
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def noise_gaussian(img, rng):
    sigma = _seragam(rng, SIGMA_NOISE)
    n = rng.standard_normal(img.shape, dtype=np.float32) * sigma
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def blur(img, rng, jenis=None):
    """Satu dari: gaussian, gerak, zoom, defocus."""
    jenis = jenis or rng.choice(["gaussian", "gerak", "zoom", "defocus"])
    if jenis == "gaussian":
        k = _ganjil(rng, KERNEL_BLUR)
        return cv2.GaussianBlur(img, (k, k), 0)
    if jenis == "gerak":
        L = _ganjil(rng, PANJANG_GERAK)
        sudut = np.deg2rad(rng.uniform(0, 180))
        c, dx, dy = L // 2, np.cos(sudut) * (L // 2), np.sin(sudut) * (L // 2)
        ker = np.zeros((L, L), np.float32)
        cv2.line(ker, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
        return cv2.filter2D(img, -1, ker / ker.sum(), borderType=cv2.BORDER_REFLECT)
    if jenis == "defocus":
        k = _ganjil(rng, KERNEL_BLUR)
        ker = np.zeros((k, k), np.float32)
        cv2.circle(ker, (k // 2, k // 2), k // 2, 1.0, -1)
        return cv2.filter2D(img, -1, ker / ker.sum(), borderType=cv2.BORDER_REFLECT)
    # zoom: rata-rata beberapa versi yang diperbesar dari titik tengah acak
    H, W = img.shape[:2]
    z = _seragam(rng, ZOOM_MAKS)
    cy, cx = rng.uniform(0.3, 0.7) * H, rng.uniform(0.3, 0.7) * W
    acc = np.zeros(img.shape, np.float32)
    for f in np.linspace(1.0, z, LANGKAH_ZOOM):
        M = np.float32([[f, 0, cx * (1 - f)], [0, f, cy * (1 - f)]])
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.clip(acc / LANGKAH_ZOOM, 0, 255).astype(np.uint8)


def downscale_jpeg(img, rng):
    """Perkecil lalu perbesar kembali ke ukuran asli (peta tetap cocok), lalu kompresi JPEG."""
    H, W = img.shape[:2]
    s = _seragam(rng, SKALA_DOWNSCALE)
    kecil = cv2.resize(img, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
    img = cv2.resize(kecil, (W, H), interpolation=cv2.INTER_LINEAR)
    q = int(rng.integers(KUALITAS_JPEG[0], KUALITAS_JPEG[1] + 1))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# ================================================================ geometris (peta ikut berubah)
def rotasi(img, peta, info, k):
    """Rotasi k x 90 derajat berlawanan jarum jam (k = 1, 2, 3)."""
    return np.ascontiguousarray(np.rot90(img, k)), np.ascontiguousarray(np.rot90(peta, k)), dict(info)


def kolase_2x2(sampel4, rng):
    """4 sampel -> kolase UKURAN_KOLASE x UKURAN_KOLASE dengan titik potong acak.
    Benda tiap kuadran tetap segmen sendiri, Alfa keempat kuadran jadi satu segmen.
    Hasil None jika total segmen > MAKS_SEGMEN_KOLASE (pemanggil sebaiknya memakai sampel lain)."""
    S = UKURAN_KOLASE
    cy, cx = int(S * _seragam(rng, POTONG_KOLASE)), int(S * _seragam(rng, POTONG_KOLASE))
    kotak = [(0, cy, 0, cx), (0, cy, cx, S), (cy, S, 0, cx), (cy, S, cx, S)]
    img = np.zeros((S, S, 3), np.uint8)
    peta = np.zeros((S, S), np.int64)
    info, offset = {}, 0
    for (y0, y1, x0, x1), (im, pt, inf) in zip(kotak, sampel4):
        im2, pt2 = isi_kotak(im, pt, y1 - y0, x1 - x0, rng)
        img[y0:y1, x0:x1] = im2
        peta[y0:y1, x0:x1] = np.where(pt2 > 0, pt2.astype(np.int64) + offset, 0)
        info.update({k + offset: c for k, c in inf.items()})
        offset += max(inf.keys(), default=0)
    peta, info = rapikan_peta(peta, info)
    if len(info) > MAKS_SEGMEN_KOLASE:
        return None
    return img, peta.astype(np.int32), info


def cutmix(img, peta, info, donor, rng):
    """Tempel kotak dari sampel donor (10-35% luas). Label di area tempelan diganti label donor,
    segmen yang habis dibuang, Alfa tetap satu segmen."""
    H, W = peta.shape
    luas = _seragam(rng, LUAS_CUTMIX) * H * W
    r = float(np.exp(rng.uniform(np.log(RASIO_CUTMIX[0]), np.log(RASIO_CUTMIX[1]))))
    w = int(np.clip(round(np.sqrt(luas * r)), 1, W))
    h = int(np.clip(round(luas / w), 1, H))
    y0, x0 = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
    im_d, pt_d = isi_kotak(donor[0], donor[1], H, W, rng)          # donor disesuaikan ke ukuran target
    img, peta = img.copy(), peta.astype(np.int64)
    offset = max(info.keys(), default=0)
    img[y0:y0 + h, x0:x0 + w] = im_d[y0:y0 + h, x0:x0 + w]
    tempel = pt_d[y0:y0 + h, x0:x0 + w].astype(np.int64)
    peta[y0:y0 + h, x0:x0 + w] = np.where(tempel > 0, tempel + offset, 0)
    info = dict(info)
    info.update({k + offset: c for k, c in donor[2].items()})
    peta, info = rapikan_peta(peta, info)
    return img, peta.astype(np.int32), info


# ================================================================ pemilih acak
def korupsi_acak(img, peta, info, rng=None, sampel_lain=None):
    """20% bersih; sisanya 1-3 pengrusakan yang dipilih dengan peluang PELUANG.
    Hasil: (img, peta, info, daftar nama korupsi yang dipakai)."""
    if rng is None:                                   # ikut seed global (worker_init di DataLoader)
        rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
    sampel_lain = sampel_lain or []
    if rng.random() < PELUANG_BERSIH:
        return img, peta, info, []

    boleh = [n for n in URUTAN if not (n == "kolase" and len(sampel_lain) < 3)
             and not (n == "cutmix" and len(sampel_lain) < 1)]
    pilih = [n for n in boleh if rng.random() < PELUANG[n]]
    if len(pilih) < JUMLAH_KORUPSI[0]:
        p = np.array([PELUANG[n] for n in boleh])
        pilih = [boleh[int(rng.choice(len(boleh), p=p / p.sum()))]]
    if len(pilih) > JUMLAH_KORUPSI[1]:
        idx = rng.choice(len(pilih), JUMLAH_KORUPSI[1], replace=False)
        pilih = [pilih[i] for i in sorted(idx)]

    dipakai = []
    for n in pilih:                                   # urutan tetap: geometris dulu, JPEG terakhir
        if n == "kolase":
            urut = rng.permutation(4)
            semua = [(img, peta, info)] + list(sampel_lain[:3])
            hasil = kolase_2x2([semua[i] for i in urut], rng)
            if hasil is None:
                continue
            img, peta, info = hasil
        elif n == "cutmix":
            img, peta, info = cutmix(img, peta, info, sampel_lain[int(rng.integers(len(sampel_lain)))], rng)
        elif n == "rotasi":
            img, peta, info = rotasi(img, peta, info, int(rng.integers(1, 4)))
        elif n == "tint":
            img = tint_saturasi(img, rng)
        elif n == "gelap":
            img = gelap_kontras(img, rng)
        elif n == "blur":
            img = blur(img, rng)
        elif n == "noise":
            img = noise_gaussian(img, rng)
        elif n == "downscale_jpeg":
            img = downscale_jpeg(img, rng)
        dipakai.append(n)
    return img, peta, info, dipakai


# ================================================================ uji
if __name__ == "__main__":
    rng = np.random.default_rng(SEED)

    def buat_sampel(H, W, n_benda, rng):
        """Sampel sintetis: Alfa terpecah dua (atas dan bawah), benda persegi, sebagian piksel tanpa label."""
        img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
        peta = np.zeros((H, W), np.int32)
        peta[: H // 4] = 1
        peta[3 * H // 4:] = 2                                  # dua id Alfa -> harus jadi satu setelah dirapikan
        info = {1: ALFA, 2: ALFA}
        for k in range(3, 3 + n_benda):
            h, w = int(rng.integers(3, max(4, H // 5))), int(rng.integers(3, max(4, W // 5)))
            y, x = int(rng.integers(0, H - h)), int(rng.integers(0, W - w))
            peta[y:y + h, x:x + w] = k
            info[k] = int(rng.integers(2, 5))
        return img, rapikan_peta(peta, info)[0].astype(np.int32), rapikan_peta(peta, info)[1]

    def cek_konsisten(img, peta, info):
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[:2] == peta.shape
        ids = np.unique(peta)
        ids = ids[ids > 0]
        assert sorted(info) == list(ids) == list(range(1, len(ids) + 1)), "id harus berurutan dan cocok dengan info"
        assert sum(c == ALFA for c in info.values()) <= 1, "Alfa harus satu segmen"
        luas = np.bincount(peta.ravel(), minlength=len(ids) + 1)
        assert (luas[1:] > 0).all(), "ada segmen kosong"

    # rotasi: jumlah segmen, kelas, dan luas tiap segmen tetap; rotasi balik = asli
    img, peta, info = buat_sampel(120, 200, 15, rng)
    luas_asli = np.bincount(peta.ravel())
    for k in (1, 2, 3):
        im_r, pt_r, inf_r = rotasi(img, peta, info, k)
        cek_konsisten(im_r, pt_r, inf_r)
        assert pt_r.shape == ((200, 120) if k % 2 else (120, 200))
        assert inf_r == info
        assert (np.bincount(pt_r.ravel(), minlength=len(luas_asli)) == luas_asli).all()
        assert (np.rot90(pt_r, -k) == peta).all() and (np.rot90(im_r, -k) == img).all()

    # kolase: 1024 x 1024, Alfa satu, jumlah segmen <= jumlah masukan, luas masuk akal
    for t in range(20):
        sampel = [buat_sampel(int(rng.integers(150, 900)), int(rng.integers(150, 900)), int(rng.integers(1, 40)), rng)
                  for _ in range(4)]
        hasil = kolase_2x2(sampel, rng)
        assert hasil is not None
        im_k, pt_k, inf_k = hasil
        cek_konsisten(im_k, pt_k, inf_k)
        assert pt_k.shape == (UKURAN_KOLASE, UKURAN_KOLASE)
        n_benda_masuk = sum(sum(c != ALFA for c in s[2].values()) for s in sampel)
        n_benda_keluar = sum(c != ALFA for c in inf_k.values())
        assert 1 <= n_benda_keluar <= n_benda_masuk
        assert sum(c == ALFA for c in inf_k.values()) == 1
        luas = np.bincount(pt_k.ravel())
        porsi_label = 1 - luas[0] / pt_k.size
        assert 0.4 < porsi_label <= 1.0, porsi_label           # Alfa sintetis menutup +-50% tiap sumber
        kuadran_terbesar = (UKURAN_KOLASE * POTONG_KOLASE[1]) ** 2
        id_alfa = [k for k, c in inf_k.items() if c == ALFA][0]
        assert all(luas[k] <= kuadran_terbesar for k in inf_k if k != id_alfa), "benda lebih besar dari kuadran"
    # batas total segmen: 4 x 100 benda yang tetap utuh setelah crop -> ditolak
    padat = []
    for _ in range(4):
        pt = np.zeros((512, 512), np.int32)
        for k in range(100):
            y, x = divmod(k, 10)
            pt[y * 50 + 10:y * 50 + 30, x * 50 + 10:x * 50 + 30] = k + 1
        padat.append((np.zeros((512, 512, 3), np.uint8), pt, {k: 2 for k in range(1, 101)}))
    assert kolase_2x2(padat, rng) is None

    # CutMix: Alfa satu, id rapi, piksel di luar tempelan tidak berubah kelas
    for t in range(20):
        a, b = buat_sampel(200, 300, 20, rng), buat_sampel(400, 250, 20, rng)
        im_c, pt_c, inf_c = cutmix(*a, b, rng)
        cek_konsisten(im_c, pt_c, inf_c)
        beda = (im_c != a[0]).any(2)
        lut_a = np.array([0] + [a[2][k] for k in range(1, len(a[2]) + 1)])
        lut_c = np.array([0] + [inf_c[k] for k in range(1, len(inf_c) + 1)])
        assert (lut_a[a[1]][~beda] == lut_c[pt_c][~beda]).all()
        assert beda.mean() <= LUAS_CUTMIX[1] + 0.02

    # fotometrik: ukuran dan dtype tetap
    img, peta, info = buat_sampel(100, 150, 10, rng)
    for f in (tint_saturasi, gelap_kontras, noise_gaussian, downscale_jpeg):
        out = f(img, rng)
        assert out.shape == img.shape and out.dtype == np.uint8
    for j in ("gaussian", "gerak", "zoom", "defocus"):
        out = blur(img, rng, j)
        assert out.shape == img.shape and out.dtype == np.uint8

    # korupsi_acak: selalu konsisten; cetak frekuensi efektif (lebih rendah dari tabel karena batas 3)
    hitung = {n: 0 for n in URUTAN}
    bersih, N = 0, 400
    for t in range(N):
        s = buat_sampel(int(rng.integers(60, 200)), int(rng.integers(60, 200)), int(rng.integers(0, 15)), rng)
        lain = [buat_sampel(100, 120, 5, rng) for _ in range(3)]
        im2, pt2, inf2, nama = korupsi_acak(*s, rng=rng, sampel_lain=lain)
        cek_konsisten(im2, pt2, inf2)
        assert len(nama) <= JUMLAH_KORUPSI[1]
        bersih += len(nama) == 0
        for n in nama:
            hitung[n] += 1
    print(f"bersih: {bersih / N:.2f}")
    print("frekuensi efektif:", {n: round(v / N, 2) for n, v in hitung.items()})
    print("semua uji lulus")
