import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config_dan_seed import (
    CROP_SIZE,
    FLIP_PROB,
    IMAGENET_MEAN,
    IMAGENET_STD,
    OBJECT_CENTRIC_PROB,
    PANORAMA_CROP_PROB,
    SEED,
    SISI_CACHE,
    TRAIN_SCALE_RANGE,
)


def normalisasi_gambar(img_rgb):
    arr = img_rgb.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def flip_horizontal(img, peta):
    return np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(peta[:, ::-1])


def crop_panorama_acak(img, peta, info, rng, korupsi_mod):
    h, w = peta.shape
    if w / max(1, h) >= 2.2:
        return img, peta, info
    rasio = float(rng.uniform(2.5, 4.6))
    h_baru = int(round(w / rasio))
    if h_baru < 240 or h_baru >= h:
        return img, peta, info
    y0 = int(rng.integers(0, h - h_baru + 1))
    peta_c, info_c = korupsi_mod.rapikan_peta(peta[y0 : y0 + h_baru], info)
    if not info_c:
        return img, peta, info
    img_c = np.ascontiguousarray(img[y0 : y0 + h_baru])
    return img_c, peta_c.astype(np.int32), info_c


def resize_dan_crop(
    img,
    peta,
    info,
    crop_size,
    scale_range,
    rng,
    korupsi_mod,
    obj_centric_prob=OBJECT_CENTRIC_PROB,
):
    h, w = peta.shape
    sisi_target = int(rng.integers(scale_range[0], scale_range[1] + 1))
    skala = sisi_target / max(h, w)
    nh = max(1, round(h * skala))
    nw = max(1, round(w * skala))
    img_r = korupsi_mod.ubah_ukuran_gambar(img, nh, nw)
    peta_r = korupsi_mod.ubah_ukuran_peta(peta, nh, nw)
    peta_r, info_r = korupsi_mod.rapikan_peta(peta_r, info)

    pad_h = max(0, crop_size - nh)
    pad_w = max(0, crop_size - nw)
    if pad_h > 0 or pad_w > 0:
        img_pad = np.zeros((nh + pad_h, nw + pad_w, 3), dtype=np.uint8)
        img_pad[:nh, :nw] = img_r
        peta_pad = np.zeros((nh + pad_h, nw + pad_w), dtype=np.int32)
        peta_pad[:nh, :nw] = peta_r
        pmask_pad = np.zeros((nh + pad_h, nw + pad_w), dtype=np.int64)
        pmask_pad[:nh, :nw] = 1
    else:
        img_pad = img_r
        peta_pad = peta_r.astype(np.int32)
        pmask_pad = np.ones((nh, nw), dtype=np.int64)

    hp, wp = peta_pad.shape
    thing_ids = [k for k, c in info_r.items() if c in (2, 3, 4)]

    for percobaan in range(5):
        pakai_obj = len(thing_ids) > 0 and (
            percobaan >= 2 or rng.random() < obj_centric_prob
        )
        if pakai_obj:
            pilih_id = int(thing_ids[int(rng.integers(len(thing_ids)))])
            ys, xs = np.where(peta_pad == pilih_id)
            if len(ys) > 0:
                idx_pt = int(rng.integers(len(ys)))
                cy, cx = int(ys[idx_pt]), int(xs[idx_pt])
                y_min = max(0, cy - crop_size + 1)
                y_max = min(hp - crop_size, cy)
                x_min = max(0, cx - crop_size + 1)
                x_max = min(wp - crop_size, cx)
                if y_max >= y_min:
                    y0 = int(rng.integers(y_min, y_max + 1))
                else:
                    y0 = max(0, min(hp - crop_size, cy - crop_size // 2))
                if x_max >= x_min:
                    x0 = int(rng.integers(x_min, x_max + 1))
                else:
                    x0 = max(0, min(wp - crop_size, cx - crop_size // 2))
            else:
                y0 = int(rng.integers(0, hp - crop_size + 1))
                x0 = int(rng.integers(0, wp - crop_size + 1))
        else:
            y0 = int(rng.integers(0, hp - crop_size + 1))
            x0 = int(rng.integers(0, wp - crop_size + 1))

        img_c = np.ascontiguousarray(img_pad[y0 : y0 + crop_size, x0 : x0 + crop_size])
        peta_c = np.ascontiguousarray(peta_pad[y0 : y0 + crop_size, x0 : x0 + crop_size])
        pmask_c = np.ascontiguousarray(pmask_pad[y0 : y0 + crop_size, x0 : x0 + crop_size])
        peta_c, info_c = korupsi_mod.rapikan_peta(peta_c, info_r)
        if len(info_c) > 0:
            return img_c, peta_c.astype(np.int32), info_c, pmask_c

    if np.any(peta_pad > 0):
        ys_all, xs_all = np.where(peta_pad > 0)
        idx_pt = int(rng.integers(len(ys_all)))
        cy, cx = int(ys_all[idx_pt]), int(xs_all[idx_pt])
        y0 = max(0, min(hp - crop_size, cy - crop_size // 2))
        x0 = max(0, min(wp - crop_size, cx - crop_size // 2))
        img_c = np.ascontiguousarray(img_pad[y0 : y0 + crop_size, x0 : x0 + crop_size])
        peta_c = np.ascontiguousarray(peta_pad[y0 : y0 + crop_size, x0 : x0 + crop_size])
        pmask_c = np.ascontiguousarray(pmask_pad[y0 : y0 + crop_size, x0 : x0 + crop_size])
        peta_c, info_c = korupsi_mod.rapikan_peta(peta_c, info_r)

    return img_c, peta_c.astype(np.int32), info_c, pmask_c


def peta_ke_target_mask2former(peta, info):
    h, w = peta.shape
    ids = sorted(info.keys())
    if not ids:
        return torch.zeros((0, h, w), dtype=torch.uint8), torch.zeros((0,), dtype=torch.int64)
    masks = np.zeros((len(ids), h, w), dtype=np.uint8)
    labels = np.zeros((len(ids),), dtype=np.int64)
    for i, sid in enumerate(ids):
        masks[i] = peta == sid
        labels[i] = int(info[sid]) - 1
    return torch.from_numpy(masks), torch.from_numpy(labels)


class _LazyDonorList:
    def __init__(self, loader_fn, donor_indices):
        self.loader_fn = loader_fn
        self.donor_indices = list(donor_indices)
        self.cache = {}

    def __len__(self):
        return len(self.donor_indices)

    def _get_one(self, pos):
        if pos not in self.cache:
            self.cache[pos] = self.loader_fn(self.donor_indices[pos])
        return self.cache[pos]

    def __getitem__(self, item):
        if isinstance(item, slice):
            indices = range(*item.indices(len(self)))
            return [self._get_one(i) for i in indices]
        pos = int(item)
        if pos < 0:
            pos += len(self)
        if pos < 0 or pos >= len(self):
            raise IndexError(item)
        return self._get_one(pos)

    def __iter__(self):
        for i in range(len(self)):
            yield self._get_one(i)


def _buat_satu_cache(tugas):
    iid, segments_json, img_dir, cache_dir, sisi_cache = tugas
    import kode_inti_task4 as ki
    import korupsi as kor

    img = ki.baca_gambar(ki.cari_path_gambar(img_dir, iid))
    h, w = img.shape[:2]
    peta, kelas = ki.segmen_ke_peta(json.loads(segments_json), h, w)
    info = {k: int(kelas[k]) for k in range(1, len(kelas))}
    peta, info = kor.rapikan_peta(peta, info)
    if max(h, w) > sisi_cache:
        skala = sisi_cache / float(max(h, w))
        nh = max(1, round(h * skala))
        nw = max(1, round(w * skala))
        img = kor.ubah_ukuran_gambar(img, nh, nw)
        peta, info = kor.rapikan_peta(kor.ubah_ukuran_peta(peta, nh, nw), info)
    if int(peta.max()) > 65535:
        raise ValueError(f"Jumlah segmen {iid} melebihi uint16")
    np.save(os.path.join(cache_dir, f"{iid}_img.npy"), np.ascontiguousarray(img, dtype=np.uint8))
    np.save(os.path.join(cache_dir, f"{iid}_peta.npy"), np.ascontiguousarray(peta, dtype=np.uint16))
    return iid, {str(k): int(v) for k, v in info.items()}, [int(h), int(w)], [int(img.shape[0]), int(img.shape[1])]


def bangun_cache_train(ann_csv, img_dir, cache_dir, n_proses=4, sisi_cache=SISI_CACHE):
    import multiprocessing as mp
    import time

    os.makedirs(cache_dir, exist_ok=True)
    path_manifest = os.path.join(cache_dir, "manifest.json")
    df = pd.read_csv(ann_csv)
    if os.path.exists(path_manifest):
        with open(path_manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("sisi_cache") == int(sisi_cache) and set(manifest.get("info", {})) == set(df["image_id"]):
            print(f"Cache sudah ada: {len(manifest['info'])} gambar, {manifest['total_mb']} MB", flush=True)
            return manifest
    t0 = time.time()
    tugas = [
        (iid, seg, str(img_dir), str(cache_dir), int(sisi_cache))
        for iid, seg in zip(df["image_id"].tolist(), df["segments"].tolist())
    ]
    if int(n_proses) > 1:
        metode = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        with mp.get_context(metode).Pool(int(n_proses)) as pool:
            hasil = pool.map(_buat_satu_cache, tugas, chunksize=1)
    else:
        hasil = [_buat_satu_cache(t) for t in tugas]
    total_byte = sum(
        os.path.getsize(os.path.join(cache_dir, nama)) for nama in os.listdir(cache_dir) if nama.endswith(".npy")
    )
    manifest = {
        "sisi_cache": int(sisi_cache),
        "info": {r[0]: r[1] for r in hasil},
        "ukuran_asli": {r[0]: r[2] for r in hasil},
        "ukuran_cache": {r[0]: r[3] for r in hasil},
        "total_mb": round(total_byte / (1024 * 1024), 1),
        "detik_bangun": round(time.time() - t0, 1),
    }
    with open(path_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    print(f"Cache dibuat: {len(hasil)} gambar, {manifest['total_mb']} MB, {manifest['detik_bangun']} s", flush=True)
    return manifest


class SamplerEpoch(torch.utils.data.Sampler):
    def __init__(self, n_data, rank=0, world_size=1, seed=SEED):
        self.n_data = int(n_data)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.epoch = 0
        self.mulai = 0
        self.n_per_rank = self.n_data // self.world_size

    def set_epoch(self, epoch, mulai=0):
        self.epoch = int(epoch)
        self.mulai = int(mulai)

    def _urutan_rank(self):
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch)
        urut = torch.randperm(self.n_data, generator=gen).tolist()
        urut = urut[: self.n_per_rank * self.world_size]
        return urut[self.rank :: self.world_size]

    def __iter__(self):
        return iter(self._urutan_rank()[self.mulai :])

    def __len__(self):
        return max(0, self.n_per_rank - self.mulai)


class DatasetPanopticB(Dataset):
    def __init__(
        self,
        ann_csv,
        img_dir,
        kode_inti_mod,
        korupsi_mod,
        split_csv=None,
        split_name="train",
        crop_size=CROP_SIZE,
        scale_range=TRAIN_SCALE_RANGE,
        pakai_korupsi=True,
        seed=SEED,
        cache_dir=None,
    ):
        self.img_dir = img_dir
        self.kode_inti = kode_inti_mod
        self.korupsi = korupsi_mod
        self.crop_size = int(crop_size)
        self.scale_range = tuple(scale_range)
        self.pakai_korupsi = bool(pakai_korupsi)
        self.seed = int(seed)
        self.epoch = 0
        self.cache_dir = cache_dir
        self.cache_info = None
        if cache_dir is not None:
            with open(os.path.join(cache_dir, "manifest.json"), "r", encoding="utf-8") as f:
                self.cache_info = json.load(f)["info"]

        df = pd.read_csv(ann_csv)
        if split_csv is not None and split_name in ("train", "holdout"):
            sp = pd.read_csv(split_csv)
            pilih_ids = set(sp.loc[sp["split"] == split_name, "image_id"].tolist())
            df = df[df["image_id"].isin(pilih_ids)].reset_index(drop=True)

        self.image_ids = df["image_id"].tolist()
        self.segments_teks = df["segments"].tolist()

    def jumlah_segmen(self, idx):
        iid = self.image_ids[idx]
        if self.cache_info is not None and iid in self.cache_info:
            return len(self.cache_info[iid])
        return len(json.loads(self.segments_teks[idx]))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.image_ids)

    def _muat_mentah(self, idx):
        iid = self.image_ids[idx]
        if self.cache_info is not None and iid in self.cache_info:
            img = np.load(os.path.join(self.cache_dir, f"{iid}_img.npy"))
            peta = np.load(os.path.join(self.cache_dir, f"{iid}_peta.npy")).astype(np.int32)
            info = {int(k): int(v) for k, v in self.cache_info[iid].items()}
            return img, peta, info
        path = self.kode_inti.cari_path_gambar(self.img_dir, iid)
        img = self.kode_inti.baca_gambar(path)
        h, w = img.shape[:2]
        peta, kelas = self.kode_inti.segmen_ke_peta(json.loads(self.segments_teks[idx]), h, w)
        info = {k: int(kelas[k]) for k in range(1, len(kelas))}
        peta, info = self.korupsi.rapikan_peta(peta, info)
        return img, peta.astype(np.int32), info

    def __getitem__(self, idx):
        for percobaan in range(4):
            sampel = self._buat_sampel(idx, percobaan, pakai_korupsi=self.pakai_korupsi and percobaan < 3)
            if sampel["class_labels"].numel() > 0:
                return sampel
        return sampel

    def _buat_sampel(self, idx, percobaan, pakai_korupsi):
        kunci_rng = [self.seed, self.epoch, int(idx)] + ([int(percobaan)] if percobaan > 0 else [])
        rng = np.random.default_rng(kunci_rng)
        img, peta, info = self._muat_mentah(idx)

        if pakai_korupsi:
            kandidat_lain = [i for i in range(len(self.image_ids)) if i != idx]
            donor_idx = rng.choice(kandidat_lain, size=min(3, len(kandidat_lain)), replace=False)
            sampel_lain = _LazyDonorList(self._muat_mentah, [int(j) for j in donor_idx])
            img, peta, info, dipakai = self.korupsi.korupsi_acak(
                img, peta, info, rng=rng, sampel_lain=sampel_lain
            )
            if rng.random() < FLIP_PROB:
                img, peta = flip_horizontal(img, peta)
            if "kolase" not in dipakai and rng.random() < PANORAMA_CROP_PROB:
                img, peta, info = crop_panorama_acak(img, peta, info, rng, self.korupsi)

        img_c, peta_c, info_c, pmask_c = resize_dan_crop(
            img,
            peta,
            info,
            self.crop_size,
            self.scale_range,
            rng,
            self.korupsi,
        )
        mask_labels, class_labels = peta_ke_target_mask2former(peta_c, info_c)
        return {
            "pixel_values": normalisasi_gambar(img_c),
            "pixel_mask": torch.from_numpy(pmask_c),
            "mask_labels": mask_labels,
            "class_labels": class_labels,
            "image_id": self.image_ids[idx],
        }


class DatasetValB(Dataset):
    def __init__(self, val_ann_csv, val_img_dir, kode_inti_mod, filter_jenis="semua"):
        self.val_img_dir = val_img_dir
        self.kode_inti = kode_inti_mod
        df = pd.read_csv(val_ann_csv)
        df["jenis"] = df["image_id"].str.split("_").str[0]
        if filter_jenis == "mirip_uji":
            df = df[df["jenis"] != "bersih"].reset_index(drop=True)
        elif filter_jenis != "semua":
            df = df[df["jenis"] == filter_jenis].reset_index(drop=True)
        self.image_ids = df["image_id"].tolist()
        self.jenis_list = df["jenis"].tolist()
        self.segments_raw = [json.loads(s) for s in df["segments"].tolist()]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        iid = self.image_ids[idx]
        path = self.kode_inti.cari_path_gambar(self.val_img_dir, iid)
        img = self.kode_inti.baca_gambar(path)
        h, w = img.shape[:2]
        return {
            "image_id": iid,
            "jenis": self.jenis_list[idx],
            "image": img,
            "segments": self.segments_raw[idx],
            "height": h,
            "width": w,
        }


def collate_train_b(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
        "pixel_mask": torch.stack([b["pixel_mask"] for b in batch], dim=0),
        "mask_labels": [b["mask_labels"] for b in batch],
        "class_labels": [b["class_labels"] for b in batch],
        "image_id": [b["image_id"] for b in batch],
    }
