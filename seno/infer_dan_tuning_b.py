import argparse
import csv
import json
import os

import cv2
import numpy as np
import pandas as pd
import torch

from config_dan_seed import INFER_SCALES, SEED, atur_seed, cari_direktori, siapkan_impor
from model_dan_ekstrak_b import (
    analisis_error_gambar,
    ekstrak_f5_dari_logits,
    muat_checkpoint_b,
    siapkan_input_inferensi,
)


def deteksi_titik_kolase(img_rgb, ambang_rasio=3.0):
    h, w = img_rgb.shape[:2]
    gray = img_rgb.mean(axis=2).astype(np.float32)
    gx = np.abs(gray[:, 1:] - gray[:, :-1]).mean(axis=0)
    gy = np.abs(gray[1:, :] - gray[:-1, :]).mean(axis=1)
    x0, x1 = int(0.25 * w), int(0.75 * w)
    y0, y1 = int(0.25 * h), int(0.75 * h)
    if x1 <= x0 or y1 <= y0:
        return None
    cx = x0 + int(np.argmax(gx[x0:x1]))
    cy = y0 + int(np.argmax(gy[y0:y1]))
    rasio_x = float(gx[cx]) / (float(np.median(gx[x0:x1])) + 1e-6)
    rasio_y = float(gy[cy]) / (float(np.median(gy[y0:y1])) + 1e-6)
    if rasio_x >= ambang_rasio and rasio_y >= ambang_rasio:
        return cx, cy
    return None


def normalisasi_gambar_rusak(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mean_v = float(gray.mean())
    std_v = float(gray.std())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    if mean_v >= 80.0 and std_v >= 40.0 and lap_var <= 1200.0:
        return None
    f = img_rgb.astype(np.float32)
    rata_ch = f.mean(axis=(0, 1)) + 1e-6
    skala = float(rata_ch.mean()) / rata_ch
    f = np.clip(f * skala.reshape(1, 1, 3), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    if lap_var > 1200.0:
        out = cv2.bilateralFilter(out, 5, 35, 35)
    return out


def prediksi_satu_view(
    model,
    img_rgb,
    sisi_target,
    kode_inti_mod,
    device,
    mask_thresh=0.5,
    min_score=0.05,
):
    use_cuda = str(device).startswith("cuda")
    pv, pm, meta = siapkan_input_inferensi(img_rgb, sisi_target)
    pv = pv.to(device, non_blocking=True)
    pm = pm.to(device, non_blocking=True)
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            out = model(pixel_values=pv, pixel_mask=pm)
    return ekstrak_f5_dari_logits(
        out.class_queries_logits[0],
        out.masks_queries_logits[0],
        meta,
        kode_inti_mod,
        mask_thresh=mask_thresh,
        min_score=min_score,
    )


def _prediksi_kuadran_kolase(
    model,
    img_rgb,
    cx,
    cy,
    sisi_target,
    kode_inti_mod,
    device,
    mask_thresh=0.5,
    min_score=0.05,
):
    h, w = img_rgb.shape[:2]
    kotak_list = [(0, cy, 0, cx), (0, cy, cx, w), (cy, h, 0, cx), (cy, h, cx, w)]
    kand_total = []
    alfa_kanvas = np.zeros((h, w), dtype=np.float32)
    for y0, y1, x0, x1 in kotak_list:
        sub = np.ascontiguousarray(img_rgb[y0:y1, x0:x1])
        kh, kw = sub.shape[:2]
        if kh < 32 or kw < 32:
            continue
        k_sub, a_sub = prediksi_satu_view(
            model, sub, sisi_target, kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score
        )
        for item in k_sub:
            m_full = np.zeros((h, w), dtype=bool)
            m_full[y0:y1, x0:x1] = item["mask"]
            kand_total.append(
                {
                    "category_id": item["category_id"],
                    "score": item["score"],
                    "mask": m_full,
                }
            )
        alfa_kanvas[y0:y1, x0:x1] = kode_inti_mod.ubah_ukuran_prob(a_sub, kh, kw)
    return kand_total, alfa_kanvas


def prediksi_gambar_tta(
    model,
    img_rgb,
    kode_inti_mod,
    device,
    scales=INFER_SCALES,
    pakai_flip=True,
    pakai_kolase=False,
    pakai_restorasi=False,
    mask_thresh=0.5,
    min_score=0.05,
    iou_merge=0.55,
):
    h, w = img_rgb.shape[:2]
    pool_kand = []
    pool_alfa = []

    for s in scales:
        kand, alfa = prediksi_satu_view(
            model, img_rgb, int(s), kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score
        )
        pool_kand.append(kand)
        pool_alfa.append(alfa)

        if pakai_flip:
            img_f = np.ascontiguousarray(img_rgb[:, ::-1])
            kf, af = prediksi_satu_view(
                model, img_f, int(s), kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score
            )
            kf_balik = [
                {
                    "category_id": item["category_id"],
                    "score": item["score"],
                    "mask": np.ascontiguousarray(item["mask"][:, ::-1]),
                }
                for item in kf
            ]
            pool_kand.append(kf_balik)
            pool_alfa.append(np.ascontiguousarray(af[:, ::-1]))

    if pakai_kolase and 960 <= h <= 1088 and 960 <= w <= 1088 and abs(h - w) <= 32:
        titik = deteksi_titik_kolase(img_rgb)
        if titik is not None:
            kq, aq = _prediksi_kuadran_kolase(
                model,
                img_rgb,
                titik[0],
                titik[1],
                int(scales[0]),
                kode_inti_mod,
                device,
                mask_thresh=mask_thresh,
                min_score=min_score,
            )
            pool_kand.append(kq)
            pool_alfa.append(aq)

    if pakai_restorasi:
        img_rest = normalisasi_gambar_rusak(img_rgb)
        if img_rest is not None:
            kr, ar = prediksi_satu_view(
                model, img_rest, int(scales[0]), kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score
            )
            pool_kand.append(kr)
            pool_alfa.append(ar)

    if len(pool_kand) == 1:
        return pool_kand[0], kode_inti_mod.ubah_ukuran_prob(pool_alfa[0], h, w)

    kand_gab = kode_inti_mod.gabung_kandidat(pool_kand, iou_min=iou_merge)
    alfa_gab = kode_inti_mod.gabung_alfa(pool_alfa, h, w)
    return kand_gab, alfa_gab


def jalankan_inferensi_split(
    path_ckpt,
    items,
    out_jsonl,
    out_alfa_dir,
    kode_inti_mod,
    scales=INFER_SCALES,
    pakai_flip=True,
    pakai_kolase=False,
    pakai_restorasi=False,
    mask_thresh=0.5,
    shard_idx=0,
    num_shards=1,
    gpu_id=0,
):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    model, _ = muat_checkpoint_b(path_ckpt, device=device, pakai_gc=False)
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    os.makedirs(out_alfa_dir, exist_ok=True)

    with open(out_jsonl, "w", encoding="utf-8") as fj:
        for idx, (iid, path_img) in enumerate(items):
            if idx % int(num_shards) != int(shard_idx):
                continue
            img = kode_inti_mod.baca_gambar(path_img)
            kand, alfa = prediksi_gambar_tta(
                model,
                img,
                kode_inti_mod,
                device,
                scales=scales,
                pakai_flip=pakai_flip,
                pakai_kolase=pakai_kolase,
                pakai_restorasi=pakai_restorasi,
                mask_thresh=mask_thresh,
            )
            fj.write(kode_inti_mod.kandidat_ke_json(iid, kand) + "\n")
            kode_inti_mod.simpan_alfa_png(
                os.path.join(out_alfa_dir, f"{iid}.png"),
                alfa,
                sisi_panjang=1536,
            )


def gabung_shard_jsonl(shard_paths, out_jsonl, urutan_ids):
    peta_baris = {}
    for sp in shard_paths:
        with open(sp, "r", encoding="utf-8") as f:
            for baris in f:
                baris = baris.strip()
                if not baris:
                    continue
                iid = json.loads(baris)["image_id"]
                peta_baris[iid] = baris
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for iid in urutan_ids:
            if iid in peta_baris:
                fout.write(peta_baris[iid] + "\n")


def _pilih_puncak_stabil(grid_nilai, grid_skor):
    n = len(grid_skor)
    if n == 0:
        raise ValueError("Grid kosong")
    if n == 1:
        return grid_nilai[0], float(grid_skor[0])
    skor_halus = []
    for i in range(n):
        tetangga = [grid_skor[j] for j in range(max(0, i - 1), min(n, i + 2))]
        skor_halus.append(float(np.mean(tetangga)))
    idx_terbaik = int(np.argmax(skor_halus))
    return grid_nilai[idx_terbaik], float(grid_skor[idx_terbaik])


def _evaluasi_koleksi_rakit(data_list, ambang_skor, ambang_sisa, luas_minimum, kode_inti_mod):
    stats = []
    err_per_kelas = {c: [0, 0, 0, 0] for c in kode_inti_mod.KELAS}
    for d in data_list:
        peta, info = kode_inti_mod.rakit_panoptic(
            d["kand"],
            d["alfa"],
            d["h"],
            d["w"],
            ambang_skor=ambang_skor,
            ambang_sisa=ambang_sisa,
            luas_minimum=luas_minimum,
        )
        pr_segs = kode_inti_mod.peta_ke_segmen(peta, info)
        st_full = analisis_error_gambar(d["gt"], pr_segs, d["h"], d["w"], kode_inti_mod)
        stats.append({c: st_full[c][:4] for c in st_full})
        for c, (tp, fp, fn, _, nm) in st_full.items():
            e = err_per_kelas[c]
            e[0] += tp
            e[1] += fp
            e[2] += fn
            e[3] += nm
    res = kode_inti_mod.skor_pq(stats)
    res["error_breakdown"] = {
        kode_inti_mod.KELAS[c]: {"tp": v[0], "fp": v[1], "fn": v[2], "near_miss_30_50": v[3]}
        for c, v in err_per_kelas.items()
    }
    return res


def tuning_ambang_bertahap(
    jsonl_val,
    alfa_val_dir,
    val_ann_csv,
    kode_inti_mod,
    path_ambang_json,
    meta_infer=None,
):
    df_gt = pd.read_csv(val_ann_csv)
    gt_map = dict(zip(df_gt["image_id"], df_gt["segments"]))

    data_mirip_uji = []
    data_bersih = []
    with open(jsonl_val, "r", encoding="utf-8") as f:
        for baris in f:
            baris = baris.strip()
            if not baris:
                continue
            iid, kand = kode_inti_mod.json_ke_kandidat(baris)
            if iid not in gt_map:
                continue
            gt_segs = json.loads(gt_map[iid])
            alfa = kode_inti_mod.muat_alfa_png(os.path.join(alfa_val_dir, f"{iid}.png"))
            h, w = gt_segs[0]["segmentation"]["size"] if gt_segs else alfa.shape[:2]
            entri = {"image_id": iid, "kand": kand, "alfa": alfa, "gt": gt_segs, "h": h, "w": w}
            if iid.startswith("bersih_"):
                data_bersih.append(entri)
            else:
                data_mirip_uji.append(entri)

    target_data = data_mirip_uji if data_mirip_uji else data_bersih
    ambang_skor = {1: 0.5, 2: 0.35, 3: 0.4, 4: 0.3}
    ambang_sisa = 0.45
    luas_minimum = {1: 100, 2: 16, 3: 16, 4: 12}

    grid_alfa = [round(0.30 + 0.02 * i, 2) for i in range(21)]
    skor_alfa = []
    for thr in grid_alfa:
        uji_amb = dict(ambang_skor, **{1: thr})
        res = _evaluasi_koleksi_rakit(target_data, uji_amb, ambang_sisa, luas_minimum, kode_inti_mod)
        val_c = res["pq_per_kelas"].get("Alfa") or 0.0
        skor_alfa.append(val_c)
    ambang_skor[1], _ = _pilih_puncak_stabil(grid_alfa, skor_alfa)

    grid_thing = [round(0.15 + 0.02 * i, 2) for i in range(26)]
    for cid in (2, 3, 4):
        nama_c = kode_inti_mod.KELAS[cid]
        skor_c = []
        for thr in grid_thing:
            uji_amb = dict(ambang_skor)
            uji_amb[cid] = thr
            res = _evaluasi_koleksi_rakit(target_data, uji_amb, ambang_sisa, luas_minimum, kode_inti_mod)
            skor_c.append(res["pq_per_kelas"].get(nama_c) or 0.0)
        ambang_skor[cid], _ = _pilih_puncak_stabil(grid_thing, skor_c)

    grid_sisa = [round(0.30 + 0.05 * i, 2) for i in range(7)]
    skor_sisa = []
    for ts in grid_sisa:
        res = _evaluasi_koleksi_rakit(target_data, ambang_skor, ts, luas_minimum, kode_inti_mod)
        skor_sisa.append(0.5 * (res["pq_dataset"] + res["pq_per_gambar"]))
    ambang_sisa, _ = _pilih_puncak_stabil(grid_sisa, skor_sisa)

    grid_luas = {1: [50, 100, 200], 2: [8, 16, 32, 64], 3: [16, 32, 64, 128], 4: [4, 8, 12, 16, 24]}
    for cid in (1, 2, 3, 4):
        nama_c = kode_inti_mod.KELAS[cid]
        skor_l = []
        for lmin in grid_luas[cid]:
            uji_l = dict(luas_minimum)
            uji_l[cid] = lmin
            res = _evaluasi_koleksi_rakit(target_data, ambang_skor, ambang_sisa, uji_l, kode_inti_mod)
            skor_l.append(res["pq_per_kelas"].get(nama_c) or 0.0)
        luas_minimum[cid], _ = _pilih_puncak_stabil(grid_luas[cid], skor_l)

    eval_mirip = _evaluasi_koleksi_rakit(target_data, ambang_skor, ambang_sisa, luas_minimum, kode_inti_mod)
    eval_bersih = _evaluasi_koleksi_rakit(data_bersih, ambang_skor, ambang_sisa, luas_minimum, kode_inti_mod) if data_bersih else None

    hasil = {
        "ambang_skor": {str(k): v for k, v in ambang_skor.items()},
        "ambang_sisa": ambang_sisa,
        "luas_minimum": {str(k): v for k, v in luas_minimum.items()},
        "meta_infer": meta_infer or {},
        "evaluasi_mirip_uji": eval_mirip,
        "evaluasi_bersih": eval_bersih,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path_ambang_json)), exist_ok=True)
    with open(path_ambang_json, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2)
    print("TUNING_SELESAI:", json.dumps(hasil, indent=2))
    return hasil


def buat_submission_csv(
    jsonl_test,
    alfa_test_dir,
    path_ambang_json,
    sample_sub_csv,
    test_img_dir,
    out_csv,
    kode_inti_mod,
):
    with open(path_ambang_json, "r", encoding="utf-8") as f:
        cfg_amb = json.load(f)
    ambang_skor = {int(k): float(v) for k, v in cfg_amb["ambang_skor"].items()}
    ambang_sisa = float(cfg_amb["ambang_sisa"])
    luas_minimum = {int(k): int(v) for k, v in cfg_amb["luas_minimum"].items()}

    peta_kand = {}
    with open(jsonl_test, "r", encoding="utf-8") as fj:
        for baris in fj:
            baris = baris.strip()
            if not baris:
                continue
            iid, kand = kode_inti_mod.json_ke_kandidat(baris)
            peta_kand[iid] = kand

    df_sample = pd.read_csv(sample_sub_csv)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)

    with open(out_csv, "w", encoding="utf-8", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["image_id", "segments"])
        for iid in df_sample["image_id"].tolist():
            img = kode_inti_mod.baca_gambar(kode_inti_mod.cari_path_gambar(test_img_dir, iid))
            h, w = img.shape[:2]
            kand = peta_kand.get(iid, [])
            path_alfa = os.path.join(alfa_test_dir, f"{iid}.png")
            alfa = kode_inti_mod.muat_alfa_png(path_alfa) if os.path.exists(path_alfa) else None
            peta, info = kode_inti_mod.rakit_panoptic(
                kand,
                alfa,
                h,
                w,
                ambang_skor=ambang_skor,
                ambang_sisa=ambang_sisa,
                luas_minimum=luas_minimum,
            )
            segs = kode_inti_mod.peta_ke_segmen(peta, info)
            writer.writerow([iid, json.dumps(segs, separators=(",", ":"))])

    ok, laporan = kode_inti_mod.cek_submission(out_csv, sample_sub_csv, test_img_dir)
    if not ok:
        raise RuntimeError(f"Submission gagal cek_submission: {laporan[:10]}")
    print(f"SUBMISSION_OK: {out_csv}")
    return ok, laporan


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--aksi", choices=["infer_val", "infer_test", "merge_shards", "tune", "submit"], required=True)
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--scales", type=int, nargs="+", default=list(INFER_SCALES))
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--pakai-kolase", action="store_true")
    p.add_argument("--pakai-restorasi", action="store_true")
    p.add_argument("--mask-thresh", type=float, default=0.5)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--ambang-json", type=str, default=None)
    p.add_argument("--out-csv", type=str, default=None)
    p.add_argument("--split-tag", type=str, default="val")
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    atur_seed(args.seed)
    paths = cari_direktori()
    siapkan_impor(paths)
    import kode_inti_task4 as ki

    out_dir = args.output_dir or paths["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    scales = tuple(args.scales)
    pakai_flip = not args.no_flip

    if args.aksi == "infer_val":
        df_val = pd.read_csv(paths["val_ann"])
        items = [(iid, ki.cari_path_gambar(paths["val_images"], iid)) for iid in df_val["image_id"].tolist()]
        suf = f"_s{args.shard_idx}" if args.num_shards > 1 else ""
        jalankan_inferensi_split(
            args.ckpt,
            items,
            os.path.join(out_dir, f"kandidat_B_val{suf}.jsonl"),
            os.path.join(out_dir, "alfa_B_val"),
            ki,
            scales=scales,
            pakai_flip=pakai_flip,
            pakai_kolase=args.pakai_kolase,
            pakai_restorasi=args.pakai_restorasi,
            mask_thresh=args.mask_thresh,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            gpu_id=args.gpu_id,
        )
    elif args.aksi == "infer_test":
        df_sub = pd.read_csv(paths["sample_sub"])
        items = [(iid, ki.cari_path_gambar(paths["test_images"], iid)) for iid in df_sub["image_id"].tolist()]
        suf = f"_s{args.shard_idx}" if args.num_shards > 1 else ""
        jalankan_inferensi_split(
            args.ckpt,
            items,
            os.path.join(out_dir, f"kandidat_B_test{suf}.jsonl"),
            os.path.join(out_dir, "alfa_B_test"),
            ki,
            scales=scales,
            pakai_flip=pakai_flip,
            pakai_kolase=args.pakai_kolase,
            pakai_restorasi=args.pakai_restorasi,
            mask_thresh=args.mask_thresh,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            gpu_id=args.gpu_id,
        )
    elif args.aksi == "merge_shards":
        if args.split_tag == "val":
            urutan = pd.read_csv(paths["val_ann"])["image_id"].tolist()
        else:
            urutan = pd.read_csv(paths["sample_sub"])["image_id"].tolist()
        shards = [os.path.join(out_dir, f"kandidat_B_{args.split_tag}_s{i}.jsonl") for i in range(args.num_shards)]
        gabung_shard_jsonl(shards, os.path.join(out_dir, f"kandidat_B_{args.split_tag}.jsonl"), urutan)
    elif args.aksi == "tune":
        amb_path = args.ambang_json or os.path.join(out_dir, "ambang.json")
        meta_inf = {
            "scales": list(scales),
            "pakai_flip": pakai_flip,
            "pakai_kolase": args.pakai_kolase,
            "pakai_restorasi": args.pakai_restorasi,
            "mask_thresh": args.mask_thresh,
        }
        tuning_ambang_bertahap(
            os.path.join(out_dir, "kandidat_B_val.jsonl"),
            os.path.join(out_dir, "alfa_B_val"),
            paths["val_ann"],
            ki,
            amb_path,
            meta_infer=meta_inf,
        )
    elif args.aksi == "submit":
        amb_path = args.ambang_json or os.path.join(out_dir, "ambang.json")
        csv_path = args.out_csv or os.path.join(out_dir, "submission_B.csv")
        buat_submission_csv(
            os.path.join(out_dir, "kandidat_B_test.jsonl"),
            os.path.join(out_dir, "alfa_B_test"),
            amb_path,
            paths["sample_sub"],
            paths["test_images"],
            csv_path,
            ki,
        )
