"""
Pipeline C: model Alfa bersama (strategi bagian 7.3). Segmentasi semantik biner Alfa vs bukan-Alfa.

Model : UPerNet (segmentation_models_pytorch) + encoder ConvNeXt-Tiny, bobot ImageNet-1k dari timm
        (timm/convnext_tiny.fb_in1k). Bukan varian CLIP/SAM.
Target: piksel Alfa = 1; benda (Beta/Gama/Delta) dan piksel tanpa label = 0; padding = diabaikan.
Latih : split train dari split_holdout.csv. Gambar diperkecil ke sisi panjang 1024 (disimpan sebagai cache .npy),
        lalu korupsi_acak (korupsi.py, donor hanya dari split train), crop acak 640-768, flip horizontal,
        padding ke UKURAN_PAD. fp16 (autocast + GradScaler), EMA, checkpoint berkala + resume persis per iterasi
        (augmentasi ditentukan oleh (SEED, epoch, indeks), urutan data oleh (SEED, epoch)).
Akhir : model EMA memprediksi holdout, val_mirip_uji, dan test (sisi panjang <= 1024, TTA flip),
        IoU Alfa dihitung di resolusi asli, peta probabilitas disimpan dengan simpan_alfa_png ke
        Task4/alfa_C_<split>/<image_id>.png.

Jalankan:  python c_alfa.py             -> MODE sesuai pengaturan di bawah
           python c_alfa.py --uji       -> uji 50 iterasi (detik/iterasi, VRAM), keluaran ckpt_alfa_uji/
           python c_alfa.py --prediksi  -> lewati latihan, langsung evaluasi + simpan PNG dari checkpoint terakhir
"""
import csv
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset

import segmentation_models_pytorch as smp

from kode_inti_task4 import ALFA, baca_gambar, cari_path_gambar, segmen_ke_peta, simpan_alfa_png, ubah_ukuran_prob
from korupsi import korupsi_acak, rapikan_peta, ubah_ukuran_gambar, ubah_ukuran_peta

# ================================================================ pengaturan
SEED = 42
MODE_UJI = "--uji" in sys.argv          # True: hanya ITERASI_UJI iterasi lalu lapor kecepatan dan VRAM
HANYA_PREDIKSI = "--prediksi" in sys.argv
RESUME = True                           # lanjutkan dari FOLDER_CKPT/terakhir.pt jika ada

# model
ARSITEKTUR = "upernet"                  # "upernet" atau "deeplabv3plus"
ENCODER = "tu-convnext_tiny.fb_in1k"    # cadangan: "resnet50" (bobot ImageNet torchvision)
BOBOT_ENCODER = "imagenet"

# data dan augmentasi
SISI_LATIH = 1024                       # gambar latih diperkecil ke sisi panjang ini SEBELUM korupsi
CROP = (640, 768)                       # tinggi dan lebar crop acak (masing-masing diundi dalam rentang ini)
UKURAN_PAD = 768                        # crop dipad ke UKURAN_PAD x UKURAN_PAD (padding diabaikan di loss)
PELUANG_FLIP = 0.5
JUMLAH_DONOR = 3                        # sampel_lain untuk kolase (3) dan CutMix (1)
ABAIKAN = 255                           # nilai target piksel padding

# optimisasi
BATCH = 4
GRAD_ACCUM = 2                          # batch efektif BATCH x GRAD_ACCUM
ITERASI = 6000                          # langkah optimizer (bukan batch) untuk latihan penuh (±2,1 jam di RTX 4060 8 GB)
ITERASI_UJI = 50
JUMLAH_PREDIKSI_UJI = 3                 # mode uji + --prediksi: hanya beberapa gambar per split
WARMUP = 300
LR_ENCODER = 1e-4
LR_DECODER = 5e-4
WEIGHT_DECAY = 0.01
BOBOT_DICE = 1.0                        # loss = BCE + BOBOT_DICE x Dice
EMA_DECAY = 0.999
NUM_WORKERS = 4
CLIP_GRAD = 1.0

# checkpoint dan evaluasi
SIMPAN_TIAP = 250                       # iterasi
EVAL_TIAP = 1000                        # IoU holdout cepat (resolusi 1024) dengan model EMA
LOG_TIAP = 25

# inferensi
SISI_INFERENSI = 1024                   # gambar lebih besar diperkecil ke sisi ini; yang lebih kecil dibiarkan
KELIPATAN = 32                          # sisi input dipad ke kelipatan ini
TTA_FLIP = True
AMBANG_IOU = 0.5
SISI_PNG = 1536                         # argumen simpan_alfa_png

# path
FOLDER_INI = os.path.dirname(os.path.abspath(__file__))
AKAR_REPO = os.path.join(FOLDER_INI, "..")
AKAR_TASK4 = os.path.abspath(os.path.join(AKAR_REPO, ".."))
PATH_SPLIT = os.path.join(AKAR_REPO, "split_holdout.csv")
PATH_ANOTASI = os.path.join(AKAR_TASK4, "dataset", "train", "annotation.csv")
FOLDER_GAMBAR_LATIH = os.path.join(AKAR_TASK4, "dataset", "train", "images")
FOLDER_TEST = os.path.join(AKAR_TASK4, "dataset", "test", "images")
FOLDER_VAL = os.path.join(AKAR_TASK4, "val_mirip_uji")
FOLDER_CACHE = os.path.join(AKAR_TASK4, f"cache_alfa_{SISI_LATIH}")
FOLDER_CKPT = os.path.join(AKAR_TASK4, "ckpt_alfa_uji" if MODE_UJI else "ckpt_alfa")
FOLDER_ALFA = os.path.join(AKAR_TASK4, "alfa_C_uji_{}" if MODE_UJI else "alfa_C_{}")   # .format(split)

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

TABEL_BOBOT = [  # nama, URL, versi, lisensi, modifikasi
    ("convnext_tiny.fb_in1k (timm)", "https://huggingface.co/timm/convnext_tiny.fb_in1k", "timm 1.0.x",
     "Apache-2.0", "encoder UPerNet; dilatih ulang penuh untuk biner Alfa"),
]


# ================================================================ seed
def atur_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    g = torch.Generator(); g.manual_seed(seed)
    return g


def worker_init(i):   # fungsi bernama di tingkat modul (lambda tidak bisa di-pickle di Windows/spawn)
    np.random.seed(SEED + i); random.seed(SEED + i)


def cetak_versi():
    import platform
    import timm
    import torchvision
    print(f"python {platform.python_version()} | torch {torch.__version__} | torchvision {torchvision.__version__} | smp {smp.__version__} | "
          f"timm {timm.__version__} | numpy {np.__version__} | cv2 {cv2.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU {p.name}, {p.total_memory / 2 ** 30:.1f} GB")
    print("bobot pretrained:")
    for baris in TABEL_BOBOT:
        print("  " + " | ".join(baris))


# ================================================================ data
def baca_csv_anotasi(path):
    csv.field_size_limit(10 ** 9)
    return {r["image_id"]: r["segments"] for r in csv.DictReader(open(path, encoding="utf-8"))}


def peta_dari_teks(teks, H, W):
    """Teks segmen (JSON) -> (peta int32, info dict id -> category_id), Alfa sudah satu segmen."""
    segs = json.loads(teks)
    if not segs:
        return np.zeros((H, W), np.int32), {}
    peta, kelas = segmen_ke_peta(segs, H, W)
    return rapikan_peta(peta, {k: int(kelas[k]) for k in range(1, len(kelas))})


def siapkan_cache(daftar_id, anotasi):
    """Simpan gambar latih yang sudah diperkecil ke SISI_LATIH (img .npy, peta uint16 .npy, info .json)."""
    os.makedirs(FOLDER_CACHE, exist_ok=True)
    baru = 0
    for iid in daftar_id:
        if os.path.exists(os.path.join(FOLDER_CACHE, f"{iid}_info.json")):
            continue
        img = baca_gambar(cari_path_gambar(FOLDER_GAMBAR_LATIH, iid))
        H, W = img.shape[:2]
        peta, info = peta_dari_teks(anotasi[iid], H, W)
        if max(H, W) > SISI_LATIH:
            s = SISI_LATIH / max(H, W)
            h, w = max(1, round(H * s)), max(1, round(W * s))
            img = ubah_ukuran_gambar(img, h, w)
            peta, info = rapikan_peta(ubah_ukuran_peta(peta, h, w), info)
        np.save(os.path.join(FOLDER_CACHE, f"{iid}_img.npy"), np.ascontiguousarray(img))
        np.save(os.path.join(FOLDER_CACHE, f"{iid}_peta.npy"), peta.astype(np.uint16))
        with open(os.path.join(FOLDER_CACHE, f"{iid}_info.json"), "w") as f:
            json.dump(info, f)
        baru += 1
    print(f"cache {FOLDER_CACHE}: {baru} gambar baru, {len(daftar_id)} total")


def muat_cache(iid):
    img = np.load(os.path.join(FOLDER_CACHE, f"{iid}_img.npy"))
    peta = np.load(os.path.join(FOLDER_CACHE, f"{iid}_peta.npy")).astype(np.int32)
    with open(os.path.join(FOLDER_CACHE, f"{iid}_info.json")) as f:
        info = {int(k): v for k, v in json.load(f).items()}
    return img, peta, info


def target_alfa(peta, info):
    """Peta id segmen -> mask uint8 (1 = Alfa)."""
    lut = np.zeros(int(peta.max()) + 1, np.uint8)
    for k, c in info.items():
        if c == ALFA and k < len(lut):
            lut[k] = 1
    return lut[peta]


def ke_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


class DataAlfa(Dataset):
    """Kunci sampel = (epoch, indeks), jadi augmentasi sama persis saat resume."""

    def __init__(self, daftar_id):
        self.daftar_id = list(daftar_id)

    def __len__(self):
        return len(self.daftar_id)

    def __getitem__(self, kunci):
        epoch, i = kunci
        rng = np.random.default_rng([SEED, epoch, i])
        iid = self.daftar_id[i]
        lain = [d for d in self.daftar_id if d != iid]
        donor = [lain[t] for t in rng.choice(len(lain), JUMLAH_DONOR, replace=False)]
        img, peta, info = muat_cache(iid)
        img, peta, info, _ = korupsi_acak(img, peta, info, rng=rng, sampel_lain=[muat_cache(d) for d in donor])
        y = target_alfa(peta, info)

        H, W = y.shape
        ch, cw = int(rng.integers(CROP[0], CROP[1] + 1)), int(rng.integers(CROP[0], CROP[1] + 1))
        ch, cw = min(ch, H), min(cw, W)
        y0, x0 = int(rng.integers(0, H - ch + 1)), int(rng.integers(0, W - cw + 1))
        img, y = img[y0:y0 + ch, x0:x0 + cw], y[y0:y0 + ch, x0:x0 + cw]
        if rng.random() < PELUANG_FLIP:
            img, y = img[:, ::-1], y[:, ::-1]

        x_pad = np.zeros((UKURAN_PAD, UKURAN_PAD, 3), np.float32)
        y_pad = np.full((UKURAN_PAD, UKURAN_PAD), ABAIKAN, np.uint8)
        x_pad[:ch, :cw] = (img.astype(np.float32) - MEAN) / STD
        y_pad[:ch, :cw] = y
        return torch.from_numpy(x_pad.transpose(2, 0, 1).copy()), torch.from_numpy(y_pad)


def buat_loader(data, epoch, mulai, g):
    """Urutan data epoch ini (ditentukan SEED dan epoch), dimulai dari batch ke-`mulai` (untuk resume)."""
    urut = np.random.default_rng([SEED, epoch, 999]).permutation(len(data))
    kunci = [(epoch, int(i)) for i in urut[mulai * BATCH:]]
    return DataLoader(data, batch_size=BATCH, sampler=kunci, num_workers=NUM_WORKERS, drop_last=True,
                      pin_memory=True, generator=g, worker_init_fn=worker_init, persistent_workers=False)


# ================================================================ model
def buat_model(bobot=BOBOT_ENCODER):
    kelas = {"upernet": smp.UPerNet, "deeplabv3plus": smp.DeepLabV3Plus}[ARSITEKTUR]
    return kelas(encoder_name=ENCODER, encoder_weights=bobot, classes=1)


def hitung_loss(logit, y):
    """BCE + Dice biner, piksel ABAIKAN tidak dihitung."""
    logit = logit[:, 0].float()
    sah = (y != ABAIKAN).float()
    t = (y == 1).float()
    bce = (F.binary_cross_entropy_with_logits(logit, t, reduction="none") * sah).sum() / sah.sum().clamp(min=1)
    p = torch.sigmoid(logit) * sah
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * sah).sum() + 1)
    return bce + BOBOT_DICE * dice


def jadwal_lr(it):
    if it < WARMUP:
        return (it + 1) / WARMUP
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (it - WARMUP) / max(1, ITERASI - WARMUP))))


@torch.no_grad()
def prediksi_prob(model, img):
    """img RGB uint8 (H, W, 3) ukuran asli -> prob Alfa float32 pada ukuran setelah diperkecil ke SISI_INFERENSI."""
    H, W = img.shape[:2]
    if max(H, W) > SISI_INFERENSI:
        s = SISI_INFERENSI / max(H, W)
        img = ubah_ukuran_gambar(img, max(1, round(H * s)), max(1, round(W * s)))
    h, w = img.shape[:2]
    ph, pw = math.ceil(h / KELIPATAN) * KELIPATAN, math.ceil(w / KELIPATAN) * KELIPATAN
    x = F.pad(ke_tensor(img)[None], (0, pw - w, 0, ph - h)).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        logit = model(x)[:, 0, :h, :w].float()
        if TTA_FLIP:
            xf = F.pad(ke_tensor(np.ascontiguousarray(img[:, ::-1]))[None], (0, pw - w, 0, ph - h)).cuda()
            logit_f = model(xf)[:, 0, :h, :w].float().flip(-1)
            logit = (logit + logit_f) / 2
    return torch.sigmoid(logit)[0].cpu().numpy()


# ================================================================ checkpoint
def simpan_ckpt(path, it, model, ema, opt, scaler, sched):
    data = {"iterasi": it, "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
            "scaler": scaler.state_dict(), "sched": sched.state_dict(),
            "rng": (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()),
            "pengaturan": {"ARSITEKTUR": ARSITEKTUR, "ENCODER": ENCODER, "SISI_LATIH": SISI_LATIH, "CROP": CROP,
                           "BATCH": BATCH, "GRAD_ACCUM": GRAD_ACCUM, "ITERASI": ITERASI, "SEED": SEED}}
    torch.save(data, path + ".tmp")
    os.replace(path + ".tmp", path)          # tulis atomik: checkpoint lama tidak rusak jika proses terputus


def muat_ckpt(path, model, ema, opt, scaler, sched):
    d = torch.load(path, map_location="cpu", weights_only=False)   # cpu: status RNG harus ByteTensor di CPU
    lama = d["pengaturan"]
    beda = {k: (lama[k], v) for k, v in [("ARSITEKTUR", ARSITEKTUR), ("ENCODER", ENCODER), ("SISI_LATIH", SISI_LATIH),
                                        ("CROP", CROP), ("BATCH", BATCH), ("GRAD_ACCUM", GRAD_ACCUM),
                                        ("ITERASI", ITERASI), ("SEED", SEED)] if tuple(np.atleast_1d(lama[k])) != tuple(np.atleast_1d(v))}
    if beda and not MODE_UJI:
        raise SystemExit(f"pengaturan berbeda dari checkpoint {path} (lama, baru): {beda}. "
                         "Jadwal LR/augmentasi tidak akan sama. Kembalikan pengaturannya, atau pindahkan checkpoint lama.")
    model.load_state_dict(d["model"]); ema.load_state_dict(d["ema"]); opt.load_state_dict(d["opt"])
    scaler.load_state_dict(d["scaler"]); sched.load_state_dict(d["sched"])
    random.setstate(d["rng"][0]); np.random.set_state(d["rng"][1])
    torch.set_rng_state(d["rng"][2]); torch.cuda.set_rng_state_all(d["rng"][3])
    return d["iterasi"]


# ================================================================ evaluasi
def iou_holdout_cepat(model, id_holdout):
    """IoU Alfa holdout di resolusi cache (sisi 1024), untuk memantau latihan."""
    inter = union = 0
    for iid in id_holdout:
        img, peta, info = muat_cache(iid)
        p = prediksi_prob(model, img) >= AMBANG_IOU
        g = target_alfa(peta, info).astype(bool)
        inter += int((p & g).sum()); union += int((p | g).sum())
    return inter / max(union, 1)


def prediksi_split(model, nama_split, daftar_id, folder_gambar, anotasi=None):
    """Simpan PNG probabilitas Alfa tiap gambar. Jika anotasi ada: IoU Alfa di resolusi asli
    (dataset = jumlah irisan / jumlah gabungan; per gambar = rata-rata, gambar tanpa Alfa & prediksi kosong = 1)."""
    folder = FOLDER_ALFA.format(nama_split)
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    inter = union = 0
    per_gambar = []
    for n, iid in enumerate(daftar_id, 1):
        img = baca_gambar(cari_path_gambar(folder_gambar, iid))
        H, W = img.shape[:2]
        prob = prediksi_prob(model, img)
        simpan_alfa_png(os.path.join(folder, f"{iid}.png"), prob, sisi_panjang=SISI_PNG)
        if anotasi is not None:
            peta, info = peta_dari_teks(anotasi[iid], H, W)
            g = target_alfa(peta, info).astype(bool) if info else np.zeros((H, W), bool)
            p = ubah_ukuran_prob(prob, H, W) >= AMBANG_IOU
            a, b = int((p & g).sum()), int((p | g).sum())
            inter += a; union += b
            per_gambar.append(a / b if b else 1.0)
        if n % 50 == 0 or n == len(daftar_id):
            print(f"  {nama_split} {n}/{len(daftar_id)}  ({time.time() - t0:.0f} dtk)")
    if anotasi is None:
        return None
    hasil = {"iou_dataset": inter / max(union, 1), "iou_per_gambar": float(np.mean(per_gambar))}
    print(f"  IoU Alfa {nama_split}: dataset {hasil['iou_dataset']:.4f} | per gambar {hasil['iou_per_gambar']:.4f}")
    return hasil


# ================================================================ latihan
def latih(model, data, id_holdout, g):
    os.makedirs(FOLDER_CKPT, exist_ok=True)
    path_ckpt = os.path.join(FOLDER_CKPT, "terakhir.pt")
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    param_enc = list(model.encoder.parameters())
    id_enc = {id(p) for p in param_enc}
    param_dec = [p for p in model.parameters() if id(p) not in id_enc]
    opt = torch.optim.AdamW([{"params": param_enc, "lr": LR_ENCODER}, {"params": param_dec, "lr": LR_DECODER}],
                            weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, jadwal_lr)
    scaler = torch.amp.GradScaler("cuda")

    it = 0
    if RESUME and os.path.exists(path_ckpt):
        it = muat_ckpt(path_ckpt, model, ema, opt, scaler, sched)
        print(f"resume dari {path_ckpt}: iterasi {it}")

    total = ITERASI_UJI if MODE_UJI else ITERASI
    batch_per_epoch = len(data) // BATCH
    batch_ke = it * GRAD_ACCUM                          # batch yang sudah dipakai
    model.train()
    torch.cuda.reset_peak_memory_stats()
    catat, t_iter, t_data, rugi = [], time.time(), 0.0, []
    while it < total:
        epoch, mulai = divmod(batch_ke, batch_per_epoch)
        t_tunggu = time.time()
        for x, y in buat_loader(data, epoch, mulai, g):
            t_data += time.time() - t_tunggu
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logit = model(x)
            loss = hitung_loss(logit, y)
            scaler.scale(loss / GRAD_ACCUM).backward()
            rugi.append(loss.item())
            batch_ke += 1
            if batch_ke % GRAD_ACCUM == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                sched.step(); ema.update_parameters(model)
                it += 1
                torch.cuda.synchronize()
                dt = time.time() - t_iter
                catat.append((dt, t_data))
                t_iter, t_data = time.time(), 0.0
                if it % LOG_TIAP == 0 or it == total:
                    print(f"iter {it}/{total}  loss {np.mean(rugi):.4f}  lr_dec {sched.get_last_lr()[1]:.2e}  "
                          f"{dt:.2f} dtk/iter  VRAM puncak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
                    rugi = []
                if it % SIMPAN_TIAP == 0 or it == total:
                    simpan_ckpt(path_ckpt, it, model, ema, opt, scaler, sched)
                if not MODE_UJI and it % EVAL_TIAP == 0:
                    ema.eval()
                    print(f"  IoU Alfa holdout cepat (EMA, sisi {SISI_LATIH}): {iou_holdout_cepat(ema.module, id_holdout):.4f}")
                if it >= total:
                    break
            t_tunggu = time.time()
    return ema, catat


# ================================================================ utama
def main():
    g = atur_seed()
    cetak_versi()
    print(f"mode: {'UJI ' + str(ITERASI_UJI) + ' iterasi' if MODE_UJI else 'prediksi saja' if HANYA_PREDIKSI else 'latihan penuh'}"
          f" | {ARSITEKTUR} + {ENCODER} | crop {CROP} pad {UKURAN_PAD} | batch {BATCH} x {GRAD_ACCUM}")

    split = list(csv.DictReader(open(PATH_SPLIT, encoding="utf-8")))
    id_train = sorted(r["image_id"] for r in split if r["split"] == "train")
    id_holdout = sorted(r["image_id"] for r in split if r["split"] == "holdout")
    assert not set(id_train) & set(id_holdout), "split train dan holdout tumpang tindih"
    anotasi = baca_csv_anotasi(PATH_ANOTASI)
    siapkan_cache(id_train + id_holdout, anotasi)       # holdout di-cache hanya untuk IoU cepat, tidak dilatih

    model = buat_model().cuda()
    data = DataAlfa(id_train)

    if HANYA_PREDIKSI:
        d = torch.load(os.path.join(FOLDER_CKPT, "terakhir.pt"), map_location="cuda", weights_only=False)
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
        ema.load_state_dict(d["ema"])
        print(f"checkpoint EMA iterasi {d['iterasi']}")
    else:
        ema, catat = latih(model, data, id_holdout, g)
        if MODE_UJI:
            stabil = catat[5:] if len(catat) > 10 else catat
            dtk = float(np.mean([c[0] for c in stabil]))
            dtk_data = float(np.mean([c[1] for c in stabil]))
            print("\n================ hasil uji")
            print(f"detik/iterasi (rata-rata iterasi 6..{len(catat)}): {dtk:.2f}  "
                  f"(menunggu data {dtk_data:.2f} dtk/iter; 1 iterasi = {BATCH * GRAD_ACCUM} sampel)")
            print(f"VRAM puncak: allocated {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB, "
                  f"reserved {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB")
            print(f"perkiraan latihan penuh {ITERASI} iterasi: {dtk * ITERASI / 3600:.1f} jam "
                  f"(~{ITERASI * BATCH * GRAD_ACCUM / len(id_train):.0f} epoch)")
            return

    ema.eval()
    model_ema = ema.module
    val = baca_csv_anotasi(os.path.join(FOLDER_VAL, "annotation_val.csv"))
    id_val = sorted(val)
    id_test = sorted(os.path.splitext(f)[0] for f in os.listdir(FOLDER_TEST))
    if MODE_UJI:
        id_holdout, id_val, id_test = (d[:JUMLAH_PREDIKSI_UJI] for d in (id_holdout, id_val, id_test))
    hasil = {"holdout": prediksi_split(model_ema, "holdout", id_holdout, FOLDER_GAMBAR_LATIH, anotasi),
             "val_mirip_uji": prediksi_split(model_ema, "val_mirip_uji", id_val, os.path.join(FOLDER_VAL, "images"), val)}
    prediksi_split(model_ema, "test", id_test, FOLDER_TEST)
    print(f"jumlah PNG: holdout {len(id_holdout)}, val_mirip_uji {len(id_val)}, test {len(id_test)}")
    with open(os.path.join(FOLDER_CKPT, "iou_alfa.json"), "w") as f:
        json.dump(hasil, f, indent=2)
    print(json.dumps(hasil, indent=2))


if __name__ == "__main__":
    main()
