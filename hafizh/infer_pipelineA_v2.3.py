"""
Standalone Inferensi Pipeline A v2.3 (Mask2Former Swin-L v2.5 + Swin-B COCO + UPerNet Alfa)
Dapat dijalankan langsung dari CLI (lokal / Colab / Kaggle) maupun di-import untuk Bahan B Ensemble Tim.

Contoh pemakaian:
  python infer_pipelineA_v2.3.py \
      --img-dir "D:/data/test/images" \
      --weights-dir "D:/weights" \
      --out-dir "./output_test" \
      --split-name test \
      --sample-sub "D:/data/sample_submission.csv"

Output di --out-dir:
  - kandidat_A_<split_name>.jsonl   (format F5, resolusi asli)
  - alfa_A_<split_name>/<id>.png    (uint8 0-255, resolusi asli)
  - prediksi_<split_name>.csv       (format submission image_id,segments)
"""
import argparse
import ctypes
import gc
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# Impor kode_inti_task4 dari folder lokal atau repo DATAVIDIA_Task-4
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "DATAVIDIA_Task-4"))
for _p in (_THIS_DIR, _REPO_ROOT):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from kode_inti_task4 import (
    alfa_dari_mask2former,
    baca_gambar,
    cari_path_gambar,
    cek_submission,
    encode_rle_cepat,
    gabung_alfa,
    gabung_kandidat,
    kandidat_ke_json,
    peta_ke_segmen,
    rakit_panoptic,
    simpan_alfa_png,
)

Image.MAX_IMAGE_PIXELS = None
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")

# Ambang optimal hasil Zero-RAM Plateau Tuning Pipeline A v2.3
DEFAULT_AMBANG_SKOR = {1: 0.55, 2: 0.54, 3: 0.54, 4: 0.54}
DEFAULT_AMBANG_SISA = 0.40
DEFAULT_LUAS_MIN = {1: 100, 2: 16, 3: 16, 4: 10}


def find_file(name, search_roots):
    for root in search_roots:
        if not root or not os.path.exists(root):
            continue
        direct = os.path.join(root, name)
        if os.path.exists(direct):
            return direct
        for dp, _, fns in os.walk(root):
            if name in fns:
                return os.path.join(dp, name)
    return None


def compute_smart_size(H, W, long_side=1536, min_short=640, max_upscale=2.5, max_side=2944):
    orig_long = max(H, W)
    target_long = long_side
    if orig_long <= 800:
        target_long = min(long_side, max(1024, int(round(orig_long * max_upscale))))
    s = target_long / orig_long
    if min(H, W) * s < min_short:
        s = max(s, min_short / min(H, W))
    if orig_long * s > max_side:
        s = max_side / orig_long
    return max(32, int(round(H * s))), max(32, int(round(W * s)))


@torch.inference_mode()
def infer_raw_image(eval_model, img_rgb, long_side=1536, device="cuda", min_score=0.20):
    H, W = img_rgb.shape[:2]
    nh, nw = compute_smart_size(H, W, long_side=long_side)
    ph, pw = (32 - nh % 32) % 32, (32 - nw % 32) % 32
    img_rs = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    img_pad = cv2.copyMakeBorder(img_rs, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if (ph or pw) else img_rs

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    pv = (torch.from_numpy(img_pad).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0 - mean) / std
    if str(device).startswith("cuda"):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = eval_model(pixel_values=pv)
    else:
        out = eval_model(pixel_values=pv)

    cl_t = out.class_queries_logits[0].float()
    ml_t = out.masks_queries_logits[0].float()
    hm, wm = ml_t.shape[1], ml_t.shape[2]
    ch = max(1, int(round(hm * nh / (nh + ph))))
    cw = max(1, int(round(wm * nw / (nw + pw))))
    ml_crop_t = ml_t[:, :ch, :cw].clamp(-60.0, 60.0)

    cl_np = cl_t.cpu().numpy()
    alfa_prob = alfa_dari_mask2former(cl_np, ml_crop_t.cpu().numpy(), idx_alfa=0)

    probs = torch.softmax(cl_t, dim=-1)[:, :4]
    c_probs, c_idxs = probs.max(dim=-1)
    keep = torch.nonzero((c_idxs != 0) & (c_probs >= min_score), as_tuple=False).squeeze(1)

    kandidat = []
    if keep.numel() > 0:
        keep_list = keep.tolist()
        for start in range(0, len(keep_list), 4):
            idx_chunk = keep_list[start:start + 4]
            sub_ml = ml_crop_t[idx_chunk].unsqueeze(1)
            if str(device).startswith("cuda"):
                sub_ml = sub_ml.half()
            up = F.interpolate(sub_ml, size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
            m_bin = up > 0.0
            areas = m_bin.sum(dim=(1, 2))
            m_prob = torch.sigmoid(up)
            mean_probs = (m_prob * m_bin).sum(dim=(1, 2)).float() / areas.clamp(min=1).float()
            m_bin_np = m_bin.cpu().numpy()
            areas_np = areas.cpu().numpy()
            mean_np = mean_probs.cpu().numpy()
            del sub_ml, up, m_bin, m_prob, areas, mean_probs
            for j, q in enumerate(idx_chunk):
                if areas_np[j] == 0:
                    continue
                score = float(c_probs[q].item()) * float(mean_np[j])
                if score >= min_score:
                    kandidat.append({
                        "category_id": int(c_idxs[q].item()) + 1,
                        "score": score,
                        "mask": m_bin_np[j],
                    })
    return kandidat, alfa_prob


def compute_sahi_boxes(W, H, tile_sz=640, overlap=0.30, max_tiles=16):
    tw, th = min(tile_sz, W), min(tile_sz, H)
    sx, sy = max(1, int(tw * (1.0 - overlap))), max(1, int(th * (1.0 - overlap)))
    xs = list(range(0, max(1, W - tw + 1), sx))
    if not xs or xs[-1] + tw < W:
        xs.append(max(0, W - tw))
    ys = list(range(0, max(1, H - th + 1), sy))
    if not ys or ys[-1] + th < H:
        ys.append(max(0, H - th))
    boxes = [(x1, y1, min(W, x1 + tw), min(H, y1 + th)) for y1 in ys for x1 in xs]
    if len(boxes) > max_tiles:
        idx = np.linspace(0, len(boxes) - 1, max_tiles, dtype=int)
        boxes = [boxes[i] for i in idx]
    return boxes


def infer_selective_sahi(eval_model, img_rgb, global_kand, tile_sz=640, overlap=0.30, device="cuda"):
    H, W = img_rgb.shape[:2]
    ar = max(H, W) / max(1, min(H, W))
    if not (max(H, W) > 2048 or ar > 2.5 or len(global_kand) >= 100):
        return [], None
    scale = min(1.0, 2560.0 / max(H, W))
    sw, sh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    work_img = cv2.resize(img_rgb, (sw, sh), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else img_rgb
    boxes = compute_sahi_boxes(sw, sh, tile_sz=tile_sz, overlap=overlap, max_tiles=16)
    sahi_cands = []
    alfa_sum = np.zeros((sh, sw), dtype=np.float32)
    alfa_cnt = np.zeros((sh, sw), dtype=np.float32)
    for (x1, y1, x2, y2) in boxes:
        crop = work_img[y1:y2, x1:x2]
        tk, ta = infer_raw_image(eval_model, crop, long_side=tile_sz, device=device, min_score=0.20)
        if ta is not None:
            ta_rs = cv2.resize(ta, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
            alfa_sum[y1:y2, x1:x2] += ta_rs
            alfa_cnt[y1:y2, x1:x2] += 1.0
        for d in tk:
            m = d["mask"]
            touch_inner = (
                (x1 > 0 and m[:, 0].any()) or (x2 < sw and m[:, -1].any()) or
                (y1 > 0 and m[0, :].any()) or (y2 < sh and m[-1, :].any())
            )
            if touch_inner or (int(m.sum()) / float(sh * sw)) >= 0.005:
                continue
            full_s = np.zeros((sh, sw), dtype=np.uint8)
            full_s[y1:y2, x1:x2] = m.astype(np.uint8)
            full_orig = (cv2.resize(full_s, (W, H), interpolation=cv2.INTER_NEAREST) > 0) if scale < 1.0 else (full_s > 0)
            del full_s
            if full_orig.any():
                sahi_cands.append({"category_id": d["category_id"], "score": d["score"], "mask": full_orig})
    tile_alfa = (alfa_sum / np.maximum(alfa_cnt, 1.0)) if alfa_cnt.max() > 0 else None
    return sahi_cands, tile_alfa


def infer_multiscale_tta(eval_model, img_rgb, scales=(1536,), use_hflip=True, device="cuda"):
    H, W = img_rgb.shape[:2]
    all_k, all_a = [], []
    for sc in scales:
        k0, a0 = infer_raw_image(eval_model, img_rgb, long_side=sc, device=device, min_score=0.20)
        all_k.append(k0)
        all_a.append(a0)
        if use_hflip:
            img_fl = np.ascontiguousarray(img_rgb[:, ::-1])
            kf, af = infer_raw_image(eval_model, img_fl, long_side=sc, device=device, min_score=0.20)
            for d in kf:
                d["mask"] = np.ascontiguousarray(d["mask"][:, ::-1])
            all_k.append(kf)
            all_a.append(np.ascontiguousarray(af[:, ::-1]))
    k_merged = gabung_kandidat(all_k, iou_min=0.55) if len(all_k) > 1 else all_k[0]
    a_merged = gabung_alfa(all_a, H, W) if len(all_a) > 1 else all_a[0]
    return k_merged, a_merged


def _bbox(m):
    ys, xs = np.where(m)
    return (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1) if len(ys) else (0, 0, 0, 0)


def area_split_merge(global_kand, sahi_kand, H, W, area_thresh=0.005):
    if not sahi_kand:
        return global_kand
    img_area = float(H * W)
    big = [k for k in global_kand if (int(k["mask"].sum()) / img_area) >= area_thresh]
    small_g = [k for k in global_kand if (int(k["mask"].sum()) / img_area) < area_thresh]
    small_s = [k for k in sahi_kand if (int(k["mask"].sum()) / img_area) < area_thresh]
    merged_small = []
    for cand in sorted(small_s + small_g, key=lambda d: -d["score"]):
        cb = _bbox(cand["mask"])
        ca = int(cand["mask"].sum())
        dup = False
        for k, kb, ka in merged_small:
            if k["category_id"] != cand["category_id"]:
                continue
            if cb[0] >= kb[1] or cb[1] <= kb[0] or cb[2] >= kb[3] or cb[3] <= kb[2]:
                continue
            r0, r1, s0, s1 = min(cb[0], kb[0]), max(cb[1], kb[1]), min(cb[2], kb[2]), max(cb[3], kb[3])
            inter = int((k["mask"][r0:r1, s0:s1] & cand["mask"][r0:r1, s0:s1]).sum())
            if inter > 0 and inter / (ca + ka - inter) >= 0.55:
                dup = True
                break
        if not dup:
            merged_small.append((cand, cb, ca))
    return big + [k for k, _, _ in merged_small]


def load_alfa_upernet(ckpt_path, device="cuda"):
    import segmentation_models_pytorch as smp
    m = smp.Unet(encoder_name="tu-convnext_tiny.fb_in1k", encoder_weights=None, in_channels=3, classes=1)
    try:
        m = smp.UPerNet(encoder_name="tu-convnext_tiny.fb_in1k", encoder_weights=None, in_channels=3, classes=1)
    except Exception:
        pass
    sd = torch.load(ckpt_path, map_location="cpu")
    m.load_state_dict(sd.get("ema", sd.get("model", sd)), strict=False)
    return m.to(device).eval()


@torch.inference_mode()
def infer_upernet_alfa(alfa_model, img_rgb, scales=(1024, 1536), device="cuda"):
    H, W = img_rgb.shape[:2]
    acc = np.zeros((H, W), dtype=np.float32)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    n_pass = 0
    for sc in scales:
        nh, nw = compute_smart_size(H, W, long_side=sc)
        nh = max(32, ((nh + 31) // 32) * 32)
        nw = max(32, ((nw + 31) // 32) * 32)
        rs = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        for flip in (False, True):
            inp = np.ascontiguousarray(rs[:, ::-1]) if flip else rs
            pv = (torch.from_numpy(inp).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0 - mean) / std
            if str(device).startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = alfa_model(pv)
            else:
                lg = alfa_model(pv)
            pr = torch.sigmoid(lg[0, 0]).float().cpu().numpy()
            if flip:
                pr = pr[:, ::-1]
            acc += cv2.resize(pr, (W, H), interpolation=cv2.INTER_LINEAR)
            n_pass += 1
    return acc / max(1, n_pass)


def run_pipeline_a(
    img_dir,
    weights_dir,
    out_dir,
    split_name="test",
    sample_sub=None,
    device=None,
    max_work_side=2560,
    extra_weight=0.30,
    alfa_upernet_weight=0.60,
):
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    search_roots = [weights_dir, ".", _REPO_ROOT]
    ckpt_main = find_file("A_underrated_v15_c896_ema_best.pt", search_roots) or find_file("A_underrated_q300_cpbank_ema_best.pt", search_roots)
    assert ckpt_main is not None, f"Bobot utama A_underrated_v15_c896_ema_best.pt tidak ditemukan di {weights_dir}"
    ckpt_extra = find_file("C_swinb_coco_q300_ema_best.pt", search_roots)
    ckpt_alfa = find_file("alfa_upernet_ema_best.pt", search_roots)

    id2label = {0: "Alfa", 1: "Beta", 2: "Gama", 3: "Delta"}
    label2id = {v: k for k, v in id2label.items()}

    cfg = Mask2FormerConfig.from_pretrained("facebook/mask2former-swin-large-ade-panoptic")
    cfg.num_labels = 4
    cfg.id2label = id2label
    cfg.label2id = label2id
    cfg.num_queries = 300
    model = Mask2FormerForUniversalSegmentation(cfg)
    model.load_state_dict(torch.load(ckpt_main, map_location=device))
    model = model.to(device).eval()

    extra_model = None
    if ckpt_extra:
        ex_cfg = Mask2FormerConfig.from_pretrained("facebook/mask2former-swin-base-coco-panoptic")
        ex_cfg.num_labels = 4
        ex_cfg.id2label = id2label
        ex_cfg.label2id = label2id
        ex_cfg.num_queries = 300
        extra_model = Mask2FormerForUniversalSegmentation(ex_cfg)
        extra_model.load_state_dict(torch.load(ckpt_extra, map_location="cpu"), strict=False)
        extra_model = extra_model.to(device).eval()

    alfa_model = load_alfa_upernet(ckpt_alfa, device=device) if ckpt_alfa else None
    print(f"[INFO] Device={device} | Main={ckpt_main} | Extra={ckpt_extra} | Alfa={ckpt_alfa}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    alfa_dir = os.path.join(out_dir, f"alfa_A_{split_name}")
    os.makedirs(alfa_dir, exist_ok=True)
    kand_path = os.path.join(out_dir, f"kandidat_A_{split_name}.jsonl")
    csv_path = os.path.join(out_dir, f"prediksi_{split_name}.csv" if split_name != "test" else "submission.csv")
    ckpt_jsonl = os.path.join(out_dir, f"_checkpoint_{split_name}.jsonl")

    if sample_sub and os.path.exists(sample_sub):
        image_ids = list(pd.read_csv(sample_sub)["image_id"])
    else:
        image_ids = [os.path.splitext(fn)[0] for fn in sorted(os.listdir(img_dir)) if fn.lower().endswith(IMG_EXTS)]

    done_rows = {}
    if os.path.exists(ckpt_jsonl):
        with open(ckpt_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    done_rows[d["image_id"]] = d["segments"]
        print(f"[RESUME] {len(done_rows)}/{len(image_ids)} gambar sudah selesai.", flush=True)

    try:
        libc = ctypes.CDLL("libc.so.6")
    except Exception:
        libc = None

    ckpt_f = open(ckpt_jsonl, "a", encoding="utf-8")
    f5_mode = "a" if (len(done_rows) > 0 and os.path.exists(kand_path)) else "w"
    f5_f = open(kand_path, f5_mode, encoding="utf-8")

    t0 = time.time()
    for idx, iid in enumerate(image_ids):
        if iid in done_rows:
            continue
        img = baca_gambar(cari_path_gambar(img_dir, iid))
        H, W = img.shape[:2]
        if max(H, W) > max_work_side:
            sc = max_work_side / float(max(H, W))
            wH, wW = max(32, int(round(H * sc))), max(32, int(round(W * sc)))
            work_img = cv2.resize(img, (wW, wH), interpolation=cv2.INTER_LINEAR)
        else:
            wH, wW = H, W
            work_img = img
        del img

        k_g, a_g = infer_multiscale_tta(model, work_img, scales=(1536,), use_hflip=True, device=device)
        k_s, a_tile = infer_selective_sahi(model, work_img, k_g, tile_sz=640, overlap=0.30, device=device)
        k_final = area_split_merge(k_g, k_s, wH, wW, area_thresh=0.005)
        del k_g, k_s
        a_list = [a_g] + ([a_tile] if a_tile is not None else [])
        w_a = [1.0] + ([0.35] if a_tile is not None else [])
        del a_g, a_tile

        if extra_model is not None:
            ke, ae = infer_raw_image(extra_model, work_img, long_side=1536, device=device, min_score=0.22)
            k_final = gabung_kandidat([k_final, ke], bobot=[1.0, extra_weight], iou_min=0.55)
            a_list.append(ae)
            w_a.append(extra_weight)
            del ke, ae

        if alfa_model is not None:
            a_up = infer_upernet_alfa(alfa_model, work_img, scales=(1024, 1536), device=device)
            a_list.append(a_up)
            w_a.append(alfa_upernet_weight)
            del a_up

        a_final = gabung_alfa(a_list, wH, wW, bobot=w_a)
        del a_list, work_img

        # Export Bahan A F5 (resolusi asli)
        if (wH, wW) != (H, W):
            out_k = []
            for k in k_final:
                m_full = cv2.resize(k["mask"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                out_k.append({
                    "category_id": int(k["category_id"]),
                    "score": round(float(k["score"]), 5),
                    "segmentation": {"size": [int(H), int(W)], "counts": encode_rle_cepat(m_full)},
                })
                del m_full
            f5_f.write(json.dumps({"image_id": iid, "kandidat": out_k}, separators=(",", ":")) + "\n")
            del out_k
        else:
            f5_f.write(kandidat_ke_json(iid, k_final) + "\n")
        simpan_alfa_png(os.path.join(alfa_dir, f"{iid}.png"), a_final, sisi_panjang=max(H, W))

        peta, info = rakit_panoptic(k_final, a_final, wH, wW, DEFAULT_AMBANG_SKOR, ambang_sisa=DEFAULT_AMBANG_SISA, luas_minimum=DEFAULT_LUAS_MIN)
        del k_final, a_final
        if (wH, wW) != (H, W):
            peta = cv2.resize(peta.astype(np.int32), (W, H), interpolation=cv2.INTER_NEAREST)
        segs = peta_ke_segmen(peta, info)
        del peta, info

        seg_str = json.dumps(segs, separators=(",", ":"))
        del segs
        done_rows[iid] = seg_str
        ckpt_f.write(json.dumps({"image_id": iid, "segments": seg_str}, separators=(",", ":")) + "\n")

        gc.collect()
        if (idx + 1) % 10 == 0:
            ckpt_f.flush()
            f5_f.flush()
            if libc is not None:
                libc.malloc_trim(0)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if (idx + 1) % 25 == 0 or (idx + 1) == len(image_ids):
            print(f"[{split_name}] {idx+1}/{len(image_ids)} ({time.time()-t0:.1f}s)", flush=True)

    ckpt_f.close()
    f5_f.close()

    rows = [{"image_id": iid, "segments": done_rows[iid]} for iid in image_ids]
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    if sample_sub and os.path.exists(sample_sub):
        ok, laporan = cek_submission(csv_path, sample_sub, img_dir)
        print(f"cek_submission: {ok} | masalah: {len(laporan)}", flush=True)
    print(f"[DONE] Output siap di {out_dir}:\n  - {csv_path}\n  - {kand_path}\n  - {alfa_dir}/", flush=True)
    return csv_path, kand_path, alfa_dir


def main():
    ap = argparse.ArgumentParser(description="Inferensi Standalone Pipeline A v2.3")
    ap.add_argument("--img-dir", required=True, help="Folder gambar input (mis. test/images atau val_keras/images)")
    ap.add_argument("--weights-dir", required=True, help="Folder berisi file .pt bobot Pipeline A")
    ap.add_argument("--out-dir", default="./output_pipelineA", help="Folder output hasil")
    ap.add_argument("--split-name", default="test", help="Nama split (mis. test atau val_keras)")
    ap.add_argument("--sample-sub", default=None, help="Path sample_submission.csv (opsional)")
    ap.add_argument("--max-work-side", type=int, default=2560, help="Batas sisi kerja maks untuk cegah RAM OOM")
    args = ap.parse_args()
    run_pipeline_a(
        img_dir=args.img_dir,
        weights_dir=args.weights_dir,
        out_dir=args.out_dir,
        split_name=args.split_name,
        sample_sub=args.sample_sub,
        max_work_side=args.max_work_side,
    )


if __name__ == "__main__":
    main()
