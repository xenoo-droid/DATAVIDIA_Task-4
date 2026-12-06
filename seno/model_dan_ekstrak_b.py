import cv2
import numpy as np
import torch
import torch.nn.functional as F

from config_dan_seed import (
    ID2LABEL,
    MAKS_PIKSEL_KANDIDAT,
    UKURAN_CHUNK_UPSAMPLE,
    LABEL2ID,
    MIN_SHORT_SIDE_WIDE,
    MODEL_ID,
    NUM_LABELS,
    NUM_QUERIES,
    SEED,
    WIDE_ASPECT_THRESH,
)
from dataset_b import normalisasi_gambar


def nonaktifkan_backbone_pretrained(cfg):
    if hasattr(cfg, "use_pretrained_backbone"):
        cfg.use_pretrained_backbone = False
    bb_cfg = getattr(cfg, "backbone_config", None)
    if bb_cfg is not None and hasattr(bb_cfg, "use_pretrained_backbone"):
        bb_cfg.use_pretrained_backbone = False


def aktifkan_gc(model):
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        try:
            model.model.pixel_level_module.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except Exception:
            try:
                model.gradient_checkpointing_enable()
            except Exception:
                pass


def _perpanjang_tensor_query(w_lama, num_queries, gen):
    old_q, dim = w_lama.shape
    w_baru = w_lama.repeat((num_queries + old_q - 1) // old_q, 1)[:num_queries].clone()
    if num_queries > old_q:
        noise = torch.randn((num_queries - old_q, dim), generator=gen, dtype=w_lama.dtype) * 0.01
        w_baru[old_q:] = w_baru[old_q:] + noise
    return w_baru


def bangun_model_b(
    model_id=MODEL_ID,
    num_queries=NUM_QUERIES,
    num_labels=NUM_LABELS,
    id2label=ID2LABEL,
    label2id=LABEL2ID,
    seed=SEED,
    pakai_gc=True,
):
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

    base = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_id,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    if int(base.config.num_queries) == int(num_queries):
        model = base
    else:
        cfg = Mask2FormerConfig.from_dict(base.config.to_dict())
        cfg.num_queries = int(num_queries)
        model = Mask2FormerForUniversalSegmentation(cfg)
        src_sd = base.state_dict()
        dst_sd = model.state_dict()
        gen = torch.Generator()
        gen.manual_seed(int(seed))
        for k, v in src_sd.items():
            if k not in dst_sd:
                continue
            if dst_sd[k].shape == v.shape:
                dst_sd[k] = v.clone()
            elif k.endswith("queries_embedder.weight") or k.endswith("queries_features.weight"):
                dst_sd[k] = _perpanjang_tensor_query(v, int(num_queries), gen)
        model.load_state_dict(dst_sd, strict=True)

    if pakai_gc:
        aktifkan_gc(model)
    return model


def muat_checkpoint_b(path_ckpt, device="cpu", pakai_gc=False):
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

    ckpt = torch.load(path_ckpt, map_location="cpu", weights_only=False)
    cfg = Mask2FormerConfig.from_dict(ckpt["config"])
    nonaktifkan_backbone_pretrained(cfg)
    model = Mask2FormerForUniversalSegmentation(cfg)
    sd = ckpt.get("ema_state_dict")
    if sd is None:
        sd = ckpt["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    if pakai_gc:
        aktifkan_gc(model)
    model.to(device)
    model.eval()
    return model, ckpt


def siapkan_input_inferensi(
    img_rgb,
    sisi_target,
    min_short_wide=MIN_SHORT_SIDE_WIDE,
    wide_thresh=WIDE_ASPECT_THRESH,
    kelipatan=32,
):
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

    ph = ((nh + kelipatan - 1) // kelipatan) * kelipatan
    pw = ((nw + kelipatan - 1) // kelipatan) * kelipatan
    img_pad = np.zeros((ph, pw, 3), dtype=np.uint8)
    img_pad[:nh, :nw] = img_r
    pmask = np.zeros((ph, pw), dtype=np.int64)
    pmask[:nh, :nw] = 1

    pv = normalisasi_gambar(img_pad).unsqueeze(0)
    pm = torch.from_numpy(pmask).unsqueeze(0)
    meta = {"h_asli": h, "w_asli": w, "nh": nh, "nw": nw, "ph": ph, "pw": pw}
    return pv, pm, meta


def _kotak_mask(mask_bool):
    ys = np.flatnonzero(mask_bool.any(axis=1))
    xs = np.flatnonzero(mask_bool.any(axis=0))
    return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1


def _nms_internal_thing(kandidat, iou_thresh=0.80):
    hasil = []
    for cid in sorted({int(k["category_id"]) for k in kandidat}):
        items = sorted(
            [k for k in kandidat if int(k["category_id"]) == cid],
            key=lambda d: -float(d["score"]),
        )
        kotak_list = [_kotak_mask(k["mask"]) for k in items]
        luas_list = [int(k["mask"].sum()) for k in items]
        buang = [False] * len(items)
        for i in range(len(items)):
            if buang[i]:
                continue
            hasil.append(items[i])
            y0, y1, x0, x1 = kotak_list[i]
            mi = items[i]["mask"]
            li = luas_list[i]
            for j in range(i + 1, len(items)):
                if buang[j]:
                    continue
                a0, a1, b0, b1 = kotak_list[j]
                if a0 >= y1 or a1 <= y0 or b0 >= x1 or b1 <= x0:
                    continue
                r0, r1 = min(y0, a0), max(y1, a1)
                s0, s1 = min(x0, b0), max(x1, b1)
                inter = int((mi[r0:r1, s0:s1] & items[j]["mask"][r0:r1, s0:s1]).sum())
                if inter == 0:
                    continue
                union = li + luas_list[j] - inter
                if union > 0 and (inter / union) >= iou_thresh:
                    buang[j] = True
    return hasil


def ekstrak_f5_dari_logits(
    class_logits,
    mask_logits,
    meta,
    kode_inti_mod,
    mask_thresh=0.5,
    min_score=0.05,
    min_area=4,
    nms_iou=0.80,
):
    if not isinstance(class_logits, torch.Tensor):
        class_logits = torch.as_tensor(class_logits, dtype=torch.float32)
    else:
        class_logits = class_logits.detach().float()
    if not isinstance(mask_logits, torch.Tensor):
        mask_logits = torch.as_tensor(mask_logits, dtype=torch.float32)
    else:
        mask_logits = mask_logits.detach().float()

    if class_logits.ndim == 3:
        class_logits = class_logits[0]
    if mask_logits.ndim == 4:
        mask_logits = mask_logits[0]

    mh, mw = int(mask_logits.shape[-2]), int(mask_logits.shape[-1])
    valid_mh = max(1, min(mh, int(round(mh * meta["nh"] / max(1, meta["ph"])))))
    valid_mw = max(1, min(mw, int(round(mw * meta["nw"] / max(1, meta["pw"])))))
    ml_valid = mask_logits[:, :valid_mh, :valid_mw]

    peta_alfa = kode_inti_mod.alfa_dari_mask2former(
        class_logits.cpu().numpy(),
        np.clip(ml_valid.cpu().numpy(), -60.0, 60.0),
        idx_alfa=0,
    )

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


def analisis_error_gambar(gt_segs, pr_segs, h, w, kode_inti_mod):
    g, gk = kode_inti_mod.segmen_ke_peta(gt_segs, h, w)
    p, pk = kode_inti_mod.segmen_ke_peta(pr_segs, h, w)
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
    near = (iou >= 0.3) & (iou <= 0.5)
    st = {}
    for c in kode_inti_mod.KELAS:
        n_g = int((gk[1:] == c).sum())
        n_p = int((pk[1:] == c).sum())
        mc = cocok & (pk[pi] == c)
        mn = near & (pk[pi] == c)
        tp = int(mc.sum())
        st[c] = (tp, n_p - tp, n_g - tp, float(iou[mc].sum()), int(mn.sum()))
    return st


def evaluasi_val_b(
    model,
    val_dataset,
    kode_inti_mod,
    device,
    sisi_target=1536,
    ambang_skor=None,
    ambang_sisa=0.45,
    luas_minimum=None,
    mask_thresh=0.5,
):
    if ambang_skor is None:
        ambang_skor = {1: 0.5, 2: 0.35, 3: 0.4, 4: 0.3}
    if luas_minimum is None:
        luas_minimum = {1: 100, 2: 16, 3: 16, 4: 12}

    was_training = model.training
    model.eval()
    use_cuda = str(device).startswith("cuda")

    stat_semua = []
    stat_per_jenis = {}
    err_per_kelas = {c: [0, 0, 0, 0] for c in kode_inti_mod.KELAS}

    with torch.inference_mode():
        for i in range(len(val_dataset)):
            item = val_dataset[i]
            pv, pm, meta = siapkan_input_inferensi(item["image"], sisi_target)
            pv = pv.to(device, non_blocking=True)
            pm = pm.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                out = model(pixel_values=pv, pixel_mask=pm)
            kand, peta_alfa = ekstrak_f5_dari_logits(
                out.class_queries_logits[0],
                out.masks_queries_logits[0],
                meta,
                kode_inti_mod,
                mask_thresh=mask_thresh,
            )
            peta, info = kode_inti_mod.rakit_panoptic(
                kand,
                peta_alfa,
                item["height"],
                item["width"],
                ambang_skor=ambang_skor,
                ambang_sisa=ambang_sisa,
                luas_minimum=luas_minimum,
            )
            pr_segs = kode_inti_mod.peta_ke_segmen(peta, info)
            st_full = analisis_error_gambar(
                item["segments"], pr_segs, item["height"], item["width"], kode_inti_mod
            )
            st_pq = {c: st_full[c][:4] for c in st_full}
            stat_semua.append(st_pq)
            stat_per_jenis.setdefault(item["jenis"], []).append(st_pq)
            for c, (tp, fp, fn, _, nm) in st_full.items():
                e = err_per_kelas[c]
                e[0] += tp
                e[1] += fp
                e[2] += fn
                e[3] += nm

    if was_training:
        model.train()

    hasil = {
        "semua": kode_inti_mod.skor_pq(stat_semua),
        "per_jenis": {j: kode_inti_mod.skor_pq(v) for j, v in stat_per_jenis.items()},
        "error_breakdown": {
            kode_inti_mod.KELAS[c]: {
                "tp": v[0],
                "fp": v[1],
                "fn": v[2],
                "near_miss_30_50": v[3],
            }
            for c, v in err_per_kelas.items()
        },
    }
    non_bersih = [s for j, lst in stat_per_jenis.items() if j != "bersih" for s in lst]
    if non_bersih:
        hasil["mirip_uji"] = kode_inti_mod.skor_pq(non_bersih)
    return hasil
