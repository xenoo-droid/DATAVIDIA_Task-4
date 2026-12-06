import argparse
import json
import os
import random
import time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
SEED = 42
INFER_SCALES = (2048,)
MAKS_PIKSEL_KANDIDAT = 1500000000
UKURAN_CHUNK_UPSAMPLE = 8
MIN_SHORT_SIDE_WIDE = 768
WIDE_ASPECT_THRESH = 2.2
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def atur_seed(seed=SEED):
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def normalisasi_gambar(img_rgb):
    arr = img_rgb.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))

def muat_checkpoint_b(path_ckpt, device='cpu'):
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
    ckpt = torch.load(path_ckpt, map_location='cpu', weights_only=False)
    cfg = Mask2FormerConfig.from_dict(ckpt['config'])
    if hasattr(cfg, 'use_pretrained_backbone'):
        cfg.use_pretrained_backbone = False
    bb_cfg = getattr(cfg, 'backbone_config', None)
    if bb_cfg is not None and hasattr(bb_cfg, 'use_pretrained_backbone'):
        bb_cfg.use_pretrained_backbone = False
    model = Mask2FormerForUniversalSegmentation(cfg)
    sd = ckpt.get('ema_state_dict')
    if sd is None:
        sd = ckpt['model_state_dict']
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return (model, ckpt)

def siapkan_input_inferensi(img_rgb, sisi_target, min_short_wide=MIN_SHORT_SIDE_WIDE, wide_thresh=WIDE_ASPECT_THRESH, kelipatan=32):
    h, w = img_rgb.shape[:2]
    skala = float(sisi_target) / float(max(h, w))
    nh = max(1, int(round(h * skala)))
    nw = max(1, int(round(w * skala)))
    rasio = float(max(h, w)) / float(max(1, min(h, w)))
    if rasio > wide_thresh and min(nh, nw) < min_short_wide:
        skala_lebar = float(min_short_wide) / float(max(1, min(h, w)))
        skala_maks = 2560.0 / float(max(h, w))
        skala = min(skala_lebar, skala_maks)
        nh = max(1, int(round(h * skala)))
        nw = max(1, int(round(w * skala)))
    interp = cv2.INTER_AREA if nh * nw < h * w else cv2.INTER_LINEAR
    img_r = cv2.resize(img_rgb, (nw, nh), interpolation=interp)
    ph = (nh + kelipatan - 1) // kelipatan * kelipatan
    pw = (nw + kelipatan - 1) // kelipatan * kelipatan
    img_pad = np.zeros((ph, pw, 3), dtype=np.uint8)
    img_pad[:nh, :nw] = img_r
    pmask = np.zeros((ph, pw), dtype=np.int64)
    pmask[:nh, :nw] = 1
    pv = normalisasi_gambar(img_pad).unsqueeze(0)
    pm = torch.from_numpy(pmask).unsqueeze(0)
    meta = {'h_asli': h, 'w_asli': w, 'nh': nh, 'nw': nw, 'ph': ph, 'pw': pw}
    return (pv, pm, meta)

def _kotak_mask(mask_bool):
    ys = np.flatnonzero(mask_bool.any(axis=1))
    xs = np.flatnonzero(mask_bool.any(axis=0))
    return (int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1)

def _nms_internal_thing(kandidat, iou_thresh=0.8):
    hasil = []
    for cid in sorted({int(k['category_id']) for k in kandidat}):
        items = sorted([k for k in kandidat if int(k['category_id']) == cid], key=lambda d: -float(d['score']))
        kotak_list = [_kotak_mask(k['mask']) for k in items]
        luas_list = [int(k['mask'].sum()) for k in items]
        buang = [False] * len(items)
        for i in range(len(items)):
            if buang[i]:
                continue
            hasil.append(items[i])
            y0, y1, x0, x1 = kotak_list[i]
            mi = items[i]['mask']
            li = luas_list[i]
            for j in range(i + 1, len(items)):
                if buang[j]:
                    continue
                a0, a1, b0, b1 = kotak_list[j]
                if a0 >= y1 or a1 <= y0 or b0 >= x1 or (b1 <= x0):
                    continue
                r0, r1 = (min(y0, a0), max(y1, a1))
                s0, s1 = (min(x0, b0), max(x1, b1))
                inter = int((mi[r0:r1, s0:s1] & items[j]['mask'][r0:r1, s0:s1]).sum())
                if inter == 0:
                    continue
                union = li + luas_list[j] - inter
                if union > 0 and inter / union >= iou_thresh:
                    buang[j] = True
    return hasil

def ekstrak_f5_dari_logits(class_logits, mask_logits, meta, kode_inti_mod, mask_thresh=0.5, min_score=0.05, min_area=4, nms_iou=0.8):
    class_logits = class_logits.detach().float()
    mask_logits = mask_logits.detach().float()
    if class_logits.ndim == 3:
        class_logits = class_logits[0]
    if mask_logits.ndim == 4:
        mask_logits = mask_logits[0]
    mh, mw = (int(mask_logits.shape[-2]), int(mask_logits.shape[-1]))
    valid_mh = max(1, min(mh, int(round(mh * meta['nh'] / max(1, meta['ph'])))))
    valid_mw = max(1, min(mw, int(round(mw * meta['nw'] / max(1, meta['pw'])))))
    ml_valid = mask_logits[:, :valid_mh, :valid_mw]
    peta_alfa = kode_inti_mod.alfa_dari_mask2former(class_logits.cpu().numpy(), np.clip(ml_valid.cpu().numpy(), -60.0, 60.0), idx_alfa=0)
    probs = torch.softmax(class_logits, dim=-1)
    no_obj_idx = probs.shape[-1] - 1
    cls_probs, pred_thing = probs[:, 1:no_obj_idx].max(dim=-1)
    pred_cls = pred_thing + 1
    logit_thresh = float(np.log(float(mask_thresh) / (1.0 - float(mask_thresh))))
    maks_logit = ml_valid.flatten(1).max(dim=1).values
    keep_idx = torch.nonzero((cls_probs >= float(min_score)) & (maks_logit > logit_thresh), as_tuple=False).squeeze(-1)

    if keep_idx.numel() == 0:
        return [], peta_alfa

    sig_low = torch.sigmoid(ml_valid[keep_idx])
    m_low = (sig_low > float(mask_thresh)).float()
    rata_low = (sig_low * m_low).flatten(1).sum(1) / m_low.flatten(1).sum(1).clamp(min=1.0)
    keep_idx = keep_idx[torch.argsort(cls_probs[keep_idx] * rata_low, descending=True)]
    h_asli, w_asli = int(meta["h_asli"]), int(meta["w_asli"])
    maks_kandidat = max(1, int(MAKS_PIKSEL_KANDIDAT // max(1, h_asli * w_asli)))

    kandidat = []
    for mulai in range(0, int(keep_idx.numel()), UKURAN_CHUNK_UPSAMPLE):
        if len(kandidat) >= maks_kandidat:
            break
        idx_chunk = keep_idx[mulai : mulai + UKURAN_CHUNK_UPSAMPLE]
        up_logits = F.interpolate(
            ml_valid[idx_chunk].unsqueeze(1),
            size=(h_asli, w_asli),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        for pos, q_idx in enumerate(idx_chunk.tolist()):
            sig = torch.sigmoid(up_logits[pos])
            m_bool = sig > float(mask_thresh)
            area = int(m_bool.sum().item())
            if area < int(min_area):
                continue
            mean_sig = float(sig[m_bool].mean().item())
            score = float(cls_probs[q_idx].item()) * mean_sig
            if score < float(min_score):
                continue
            kandidat.append(
                {
                    "category_id": int(pred_cls[q_idx].item()) + 1,
                    "score": score,
                    "mask": m_bool.cpu().numpy(),
                }
            )
            if len(kandidat) >= maks_kandidat:
                break
        del up_logits

    if not kandidat:
        return [], peta_alfa
    return _nms_internal_thing(kandidat, iou_thresh=nms_iou), peta_alfa


def deteksi_titik_kolase(img_rgb, ambang_rasio=3.0):
    h, w = img_rgb.shape[:2]
    gray = img_rgb.mean(axis=2).astype(np.float32)
    gx = np.abs(gray[:, 1:] - gray[:, :-1]).mean(axis=0)
    gy = np.abs(gray[1:, :] - gray[:-1, :]).mean(axis=1)
    x0, x1 = (int(0.25 * w), int(0.75 * w))
    y0, y1 = (int(0.25 * h), int(0.75 * h))
    if x1 <= x0 or y1 <= y0:
        return None
    cx = x0 + int(np.argmax(gx[x0:x1]))
    cy = y0 + int(np.argmax(gy[y0:y1]))
    rasio_x = float(gx[cx]) / (float(np.median(gx[x0:x1])) + 1e-06)
    rasio_y = float(gy[cy]) / (float(np.median(gy[y0:y1])) + 1e-06)
    if rasio_x >= ambang_rasio and rasio_y >= ambang_rasio:
        return (cx, cy)
    return None

def normalisasi_gambar_rusak(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mean_v = float(gray.mean())
    std_v = float(gray.std())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    if mean_v >= 80.0 and std_v >= 40.0 and (lap_var <= 1200.0):
        return None
    f = img_rgb.astype(np.float32)
    rata_ch = f.mean(axis=(0, 1)) + 1e-06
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

def prediksi_satu_view(model, img_rgb, sisi_target, kode_inti_mod, device, mask_thresh=0.5, min_score=0.05):
    use_cuda = str(device).startswith('cuda')
    pv, pm, meta = siapkan_input_inferensi(img_rgb, sisi_target)
    pv = pv.to(device, non_blocking=True)
    pm = pm.to(device, non_blocking=True)
    with torch.inference_mode():
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_cuda):
            out = model(pixel_values=pv, pixel_mask=pm)
    return ekstrak_f5_dari_logits(out.class_queries_logits[0], out.masks_queries_logits[0], meta, kode_inti_mod, mask_thresh=mask_thresh, min_score=min_score)

def _prediksi_kuadran_kolase(model, img_rgb, cx, cy, sisi_target, kode_inti_mod, device, mask_thresh=0.5, min_score=0.05):
    h, w = img_rgb.shape[:2]
    kotak_list = [(0, cy, 0, cx), (0, cy, cx, w), (cy, h, 0, cx), (cy, h, cx, w)]
    kand_total = []
    alfa_kanvas = np.zeros((h, w), dtype=np.float32)
    for y0, y1, x0, x1 in kotak_list:
        sub = np.ascontiguousarray(img_rgb[y0:y1, x0:x1])
        kh, kw = sub.shape[:2]
        if kh < 32 or kw < 32:
            continue
        k_sub, a_sub = prediksi_satu_view(model, sub, sisi_target, kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score)
        for item in k_sub:
            m_full = np.zeros((h, w), dtype=bool)
            m_full[y0:y1, x0:x1] = item['mask']
            kand_total.append({'category_id': item['category_id'], 'score': item['score'], 'mask': m_full})
        alfa_kanvas[y0:y1, x0:x1] = kode_inti_mod.ubah_ukuran_prob(a_sub, kh, kw)
    return (kand_total, alfa_kanvas)

def prediksi_gambar_tta(model, img_rgb, kode_inti_mod, device, scales=INFER_SCALES, pakai_flip=True, pakai_kolase=False, pakai_restorasi=False, mask_thresh=0.5, min_score=0.05, iou_merge=0.55):
    h, w = img_rgb.shape[:2]
    pool_kand = []
    pool_alfa = []
    for s in scales:
        kand, alfa = prediksi_satu_view(model, img_rgb, int(s), kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score)
        pool_kand.append(kand)
        pool_alfa.append(alfa)
        if pakai_flip:
            img_f = np.ascontiguousarray(img_rgb[:, ::-1])
            kf, af = prediksi_satu_view(model, img_f, int(s), kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score)
            kf_balik = [{'category_id': item['category_id'], 'score': item['score'], 'mask': np.ascontiguousarray(item['mask'][:, ::-1])} for item in kf]
            pool_kand.append(kf_balik)
            pool_alfa.append(np.ascontiguousarray(af[:, ::-1]))
    if pakai_kolase and 960 <= h <= 1088 and (960 <= w <= 1088) and (abs(h - w) <= 32):
        titik = deteksi_titik_kolase(img_rgb)
        if titik is not None:
            kq, aq = _prediksi_kuadran_kolase(model, img_rgb, titik[0], titik[1], int(scales[0]), kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score)
            pool_kand.append(kq)
            pool_alfa.append(aq)
    if pakai_restorasi:
        img_rest = normalisasi_gambar_rusak(img_rgb)
        if img_rest is not None:
            kr, ar = prediksi_satu_view(model, img_rest, int(scales[0]), kode_inti_mod, device, mask_thresh=mask_thresh, min_score=min_score)
            pool_kand.append(kr)
            pool_alfa.append(ar)
    if len(pool_kand) == 1:
        return (pool_kand[0], kode_inti_mod.ubah_ukuran_prob(pool_alfa[0], h, w))
    kand_gab = kode_inti_mod.gabung_kandidat(pool_kand, iou_min=iou_merge)
    alfa_gab = kode_inti_mod.gabung_alfa(pool_alfa, h, w)
    return (kand_gab, alfa_gab)

def jalankan_inferensi_test(path_ckpt, sample_sub_csv, test_img_dir, out_jsonl, out_alfa_dir, kode_inti_mod, scales=INFER_SCALES, pakai_flip=True, pakai_kolase=False, pakai_restorasi=False, mask_thresh=0.5, shard_idx=0, num_shards=1, gpu_id=0, batas_detik=0):
    device = f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu'
    model, _ = muat_checkpoint_b(path_ckpt, device=device)
    df_sub = pd.read_csv(sample_sub_csv)
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    os.makedirs(out_alfa_dir, exist_ok=True)
    daftar_shard = [iid for idx, iid in enumerate(df_sub['image_id'].tolist()) if idx % int(num_shards) == int(shard_idx)]
    n_total = len(daftar_shard)
    flip_aktif = bool(pakai_flip)
    t0 = time.time()
    n_selesai = 0
    with open(out_jsonl, 'w', encoding='utf-8') as fj:
        for iid in daftar_shard:
            img = kode_inti_mod.baca_gambar(kode_inti_mod.cari_path_gambar(test_img_dir, iid))
            kand, alfa = prediksi_gambar_tta(model, img, kode_inti_mod, device, scales=scales, pakai_flip=flip_aktif, pakai_kolase=pakai_kolase, pakai_restorasi=pakai_restorasi, mask_thresh=mask_thresh)
            fj.write(kode_inti_mod.kandidat_ke_json(iid, kand) + '\n')
            fj.flush()
            kode_inti_mod.simpan_alfa_png(os.path.join(out_alfa_dir, f'{iid}.png'), alfa, sisi_panjang=1536)
            del kand, alfa, img
            n_selesai += 1
            elapsed = time.time() - t0
            proyeksi = elapsed / n_selesai * n_total
            if n_selesai in (1, 5) or n_selesai % 20 == 0:
                print(f'shard {shard_idx}: {n_selesai}/{n_total} gambar, {elapsed / n_selesai:.2f} s per gambar, elapsed {elapsed:.0f} s, proyeksi {proyeksi:.0f} s, flip {flip_aktif}', flush=True)
            if float(batas_detik) > 0 and flip_aktif and n_selesai >= 5 and proyeksi > float(batas_detik):
                flip_aktif = False
                print(f'shard {shard_idx}: proyeksi {proyeksi:.0f} s melebihi batas {float(batas_detik):.0f} s, flip TTA dimatikan untuk sisa gambar', flush=True)
    print(f'shard {shard_idx}: selesai {n_selesai} gambar dalam {time.time() - t0:.0f} s', flush=True)

def gabung_shard_jsonl(shard_paths, out_jsonl, sample_sub_csv):
    urutan_ids = pd.read_csv(sample_sub_csv)['image_id'].tolist()
    peta_baris = {}
    for sp in shard_paths:
        with open(sp, 'r', encoding='utf-8') as f:
            for baris in f:
                baris = baris.strip()
                if not baris:
                    continue
                iid = json.loads(baris)['image_id']
                peta_baris[iid] = baris
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    with open(out_jsonl, 'w', encoding='utf-8') as fout:
        for iid in urutan_ids:
            if iid in peta_baris:
                fout.write(peta_baris[iid] + '\n')
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--aksi', choices=['infer_test', 'merge_shards'], required=True)
    p.add_argument('--ckpt', type=str, default=None)
    p.add_argument('--ambang-json', type=str, required=True)
    p.add_argument('--sample-sub', type=str, required=True)
    p.add_argument('--test-images', type=str, required=True)
    p.add_argument('--out-dir', type=str, required=True)
    p.add_argument('--shard-idx', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--gpu-id', type=int, default=0)
    p.add_argument('--batas-detik', type=float, default=0.0)
    args = p.parse_args()
    atur_seed()
    import kode_inti_task4 as ki
    with open(args.ambang_json, 'r', encoding='utf-8') as fa:
        cfg_amb = json.load(fa)
    meta_inf = cfg_amb.get('meta_infer', {})
    scales = tuple(meta_inf.get('scales', list(INFER_SCALES)))
    pakai_flip = bool(meta_inf.get('pakai_flip', True))
    pakai_kolase = bool(meta_inf.get('pakai_kolase', False))
    pakai_restorasi = bool(meta_inf.get('pakai_restorasi', False))
    mask_thresh = float(meta_inf.get('mask_thresh', 0.5))
    if args.aksi == 'infer_test':
        suf = f'_s{args.shard_idx}' if args.num_shards > 1 else ''
        jalankan_inferensi_test(args.ckpt, args.sample_sub, args.test_images, os.path.join(args.out_dir, f'kandidat_B_test{suf}.jsonl'), os.path.join(args.out_dir, 'alfa_B_test'), ki, scales=scales, pakai_flip=pakai_flip, pakai_kolase=pakai_kolase, pakai_restorasi=pakai_restorasi, mask_thresh=mask_thresh, shard_idx=args.shard_idx, num_shards=args.num_shards, gpu_id=args.gpu_id, batas_detik=args.batas_detik)
    elif args.aksi == 'merge_shards':
        shards = [os.path.join(args.out_dir, f'kandidat_B_test_s{i}.jsonl') for i in range(args.num_shards)]
        gabung_shard_jsonl(shards, os.path.join(args.out_dir, 'kandidat_B_test.jsonl'), args.sample_sub)