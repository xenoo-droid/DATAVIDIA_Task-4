import argparse
import contextlib
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from config_dan_seed import (
    AMBANG_DEFAULT,
    BATAS_DETIK_SESI,
    BATCH_PER_GPU,
    CADANGAN_DETIK,
    CROP_SIZE,
    CROP_SIZE_FALLBACK,
    EMA_DECAY,
    EVAL_EVERY,
    FAKTOR_AMAN_STEP,
    GRAD_ACCUM,
    GRADSCALER_INIT,
    JUMLAH_SESI,
    LOG_SETIAP,
    LR_BACKBONE,
    LR_HEAD,
    MAX_GRAD_NORM,
    MODEL_ID,
    NUM_QUERIES,
    SAVE_STATE_EVERY,
    SEED,
    STEP_KALIBRASI_AKHIR,
    STEP_KALIBRASI_MULAI,
    TOTAL_STEPS,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    atur_seed,
    buat_generator,
    cari_direktori,
    catat_versi,
    siapkan_impor,
    worker_init_fn,
)
from dataset_b import DatasetPanopticB, DatasetValB, SamplerEpoch, collate_train_b
from model_dan_ekstrak_b import (
    aktifkan_gc,
    bangun_model_b,
    evaluasi_val_b,
    nonaktifkan_backbone_pretrained,
)


def cetak(*args):
    print(*args, flush=True)


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


class ModelEMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.decay = float(decay)
        self.n_update = 0
        raw = _unwrap(model)
        self.shadow = {k: v.detach().cpu().clone().float() for k, v in raw.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        raw = _unwrap(model)
        d = 0.0 if self.n_update == 0 else self.decay
        for k, v in raw.state_dict().items():
            src = v.detach().cpu().float()
            if k not in self.shadow:
                self.shadow[k] = src.clone()
                continue
            if self.shadow[k].dtype.is_floating_point and v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(src, alpha=1.0 - d)
            else:
                self.shadow[k].copy_(src)
        self.n_update += 1

    def state_dict(self):
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd, n_update=0):
        for k, v in sd.items():
            self.shadow[k] = v.detach().cpu().clone().float()
        self.n_update = int(n_update)


def faktor_lr(step, jadwal):
    warmup = int(jadwal["warmup"])
    total = int(jadwal["total"])
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    rem = max(0, total - step)
    span = max(1, total - warmup)
    return max(0.01, (float(rem) / float(span)) ** 0.9)


def buat_optimizer_dan_scheduler(model, jadwal, lr_head=LR_HEAD, lr_backbone=LR_BACKBONE, weight_decay=WEIGHT_DECAY):
    raw = _unwrap(model)
    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for nama, param in raw.named_parameters():
        if not param.requires_grad:
            continue
        is_bb = "pixel_level_module.encoder" in nama
        no_wd = param.ndim <= 1 or nama.endswith(".bias") or "norm" in nama.lower()
        if is_bb:
            (bb_no_decay if no_wd else bb_decay).append(param)
        else:
            (hd_no_decay if no_wd else hd_decay).append(param)

    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": lr_backbone, "weight_decay": weight_decay})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": lr_backbone, "weight_decay": 0.0})
    if hd_decay:
        groups.append({"params": hd_decay, "lr": lr_head, "weight_decay": weight_decay})
    if hd_no_decay:
        groups.append({"params": hd_no_decay, "lr": lr_head, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: faktor_lr(s, jadwal))
    return optimizer, scheduler


def inisialisasi_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=15))
        device = torch.device(f"cuda:{local_rank}")
    elif world_size > 1:
        dist.init_process_group(backend="gloo", timeout=timedelta(minutes=15))
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    return rank, local_rank, world_size, device


def tulis_detak(out_dir, tahap, step):
    try:
        path = os.path.join(out_dir, "detak.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"tahap": tahap, "step": int(step), "waktu": time.time()}, f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def tulis_penanda_oom(out_dir, rank, step, pesan):
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "gagal_oom.json"), "w", encoding="utf-8") as f:
            json.dump({"rank": int(rank), "step": int(step), "pesan": str(pesan)[:500], "waktu": time.time()}, f)
    except OSError:
        pass


def _simpan_atomik(payload, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    path_tmp = f"{path}.tmp"
    torch.save(payload, path_tmp)
    os.replace(path_tmp, path)
    return round(os.path.getsize(path) / (1024 * 1024), 1)


def simpan_checkpoint(path_ckpt, model_asli, ema, step, best_pq, args_dict, versi_dict, info_tambahan=None):
    raw = _unwrap(model_asli)
    if ema is not None:
        bobot = ema.state_dict()
        sumber = "ema"
    else:
        bobot = {k: v.detach().cpu() for k, v in raw.state_dict().items()}
        sumber = "model"
    payload = {
        "config": raw.config.to_dict(),
        "ema_state_dict": bobot,
        "sumber_bobot": sumber,
        "step": int(step),
        "best_pq": float(best_pq),
        "train_args": args_dict,
        "versi": versi_dict,
    }
    mb = _simpan_atomik(payload, path_ckpt)
    meta = {"step": int(step), "sumber_bobot": sumber, "ukuran_mb": mb}
    meta.update(info_tambahan or {})
    with open(os.path.splitext(path_ckpt)[0] + "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    cetak(f"CHECKPOINT {path_ckpt} step={step} bobot={sumber} ukuran={mb} MB")
    return mb


def simpan_state(path_state, model_asli, ema, optimizer, scheduler, scaler, info):
    raw = _unwrap(model_asli)
    payload = {
        "config": raw.config.to_dict(),
        "model_state_dict": {k: v.detach().cpu() for k, v in raw.state_dict().items()},
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "ema_n_update": ema.n_update if ema is not None else 0,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
    }
    payload.update(info)
    mb = _simpan_atomik(payload, path_state)
    cetak(f"STATE {path_state} step={info['step']} epoch={info['epoch']} posisi={info['posisi_epoch']} ukuran={mb} MB")
    return mb


def cari_file_resume(resume_arg, out_dir, mode):
    if not resume_arg:
        return None
    if resume_arg == "auto":
        nama = f"state_{mode}.pt"
        lokal = os.path.join(out_dir, nama)
        if os.path.exists(lokal):
            return lokal
        k_in = Path("/kaggle/input")
        if k_in.exists():
            semua = [p for p in k_in.rglob(nama) if p.is_file()]
            if semua:
                return str(max(semua, key=lambda p: p.stat().st_mtime))
        return None
    if not os.path.exists(resume_arg):
        raise FileNotFoundError(resume_arg)
    return resume_arg


def uji_vram_crop(model, ds_train, device, crop_utama=CROP_SIZE, crop_cadangan=CROP_SIZE_FALLBACK):
    if not str(device).startswith("cuda"):
        return int(crop_utama)
    ds_train.crop_size = int(crop_utama)
    model.train()
    urut_berat = sorted(range(len(ds_train)), key=lambda i: -ds_train.jumlah_segmen(i))[:2]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    ok = True
    try:
        for idx in urut_berat:
            batch = collate_train_b([ds_train[idx]])
            pv = batch["pixel_values"].to(device)
            pm = batch["pixel_mask"].to(device)
            ml = [m.to(device).float() for m in batch["mask_labels"]]
            cl = [c.to(device) for c in batch["class_labels"]]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(pixel_values=pv, pixel_mask=pm, mask_labels=ml, class_labels=cl).loss
            loss.backward()
            del loss, pv, pm, ml, cl
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        ok = False
    model.zero_grad(set_to_none=True)
    puncak = torch.cuda.max_memory_allocated(device)
    total = torch.cuda.get_device_properties(device).total_memory
    byte_param = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    perkiraan = puncak + 3 * byte_param
    if ok and perkiraan > 0.92 * total:
        ok = False
    cetak(f"UJI_VRAM crop={crop_utama} lulus={ok} puncak={puncak / 2 ** 30:.2f}GB perkiraan_dengan_adam_ddp={perkiraan / 2 ** 30:.2f}GB total={total / 2 ** 30:.2f}GB gambar_terberat={[ds_train.jumlah_segmen(i) for i in urut_berat]}")
    torch.cuda.empty_cache()
    ds_train.crop_size = int(crop_utama if ok else crop_cadangan)
    return int(crop_utama if ok else crop_cadangan)


def _evaluasi_ema_pada_val(model, ema, val_ds, kode_inti_mod, device, sisi_eval):
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    raw = _unwrap(model)
    eval_cfg = Mask2FormerConfig.from_dict(raw.config.to_dict())
    nonaktifkan_backbone_pretrained(eval_cfg)
    eval_model = Mask2FormerForUniversalSegmentation(eval_cfg)
    eval_model.load_state_dict(ema.state_dict(), strict=True)
    eval_model.to(device)
    eval_model.eval()
    hasil = evaluasi_val_b(eval_model, val_ds, kode_inti_mod, device, sisi_target=sisi_eval)
    del eval_model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return hasil


def _samakan(nilai, device, world_size, op="max", dtype=torch.float64):
    if world_size <= 1:
        return nilai
    t = torch.tensor([nilai], device=device, dtype=dtype)
    if op == "broadcast":
        dist.broadcast(t, src=0)
    else:
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def latih_pipeline_b(args):
    t_proses = time.time()
    t_mulai_sesi = float(args.t_mulai_sesi) if float(args.t_mulai_sesi) > 0 else t_proses
    rank, local_rank, world_size, device = inisialisasi_ddp()
    atur_seed(int(args.seed) + rank)
    paths = cari_direktori()
    siapkan_impor(paths)

    import kode_inti_task4 as ki
    import korupsi

    out_dir = args.output_dir or paths["output_dir"]
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        tulis_detak(out_dir, "mulai_proses", 0)
    versi_dict = catat_versi(os.path.join(out_dir, "meta_versions.json") if rank == 0 else None)

    cache_dir = args.cache_dir
    if cache_dir and not os.path.exists(os.path.join(cache_dir, "manifest.json")):
        if rank == 0:
            cetak(f"Cache {cache_dir} belum ada, training membaca gambar asli")
        cache_dir = None

    split_name = "train" if args.mode == "holdout" else "all"
    ds_train = DatasetPanopticB(
        paths["train_ann"],
        paths["train_images"],
        ki,
        korupsi,
        split_csv=paths["split_csv"],
        split_name=split_name,
        crop_size=args.crop_size,
        pakai_korupsi=True,
        seed=args.seed,
        cache_dir=cache_dir,
    )

    resume_path = cari_file_resume(args.resume, out_dir, args.mode)
    st = None
    ema = None
    if resume_path is not None:
        from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st.get("mode") != args.mode:
            raise ValueError(f"Mode state {st.get('mode')} tidak cocok dengan {args.mode}")
        cfg_res = Mask2FormerConfig.from_dict(st["config"])
        nonaktifkan_backbone_pretrained(cfg_res)
        model = Mask2FormerForUniversalSegmentation(cfg_res)
        model.load_state_dict(st["model_state_dict"], strict=True)
        aktifkan_gc(model)
        model.to(device)
        crop_aktif = int(args.paksa_crop) if int(args.paksa_crop) > 0 else int(st["crop_aktif"])
        ds_train.crop_size = crop_aktif
        step = int(st["step"])
        epoch = int(st["epoch"])
        posisi = int(st.get("posisi_epoch", 0))
        best_pq = float(st["best_pq"])
        jadwal = dict(st["jadwal"])
        sesi_ke = int(st.get("sesi_ke", 1)) + (0 if args.ulang_dalam_sesi else 1)
        n_lewat = int(st.get("n_step_dilewati", 0))
        if rank == 0:
            ema = ModelEMA(model, decay=EMA_DECAY)
            if st.get("ema_state_dict") is not None:
                ema.load_state_dict(st["ema_state_dict"], st.get("ema_n_update", 0))
            cetak(f"RESUME {resume_path} sesi_ke={sesi_ke} step={step} epoch={epoch} posisi={posisi} crop={crop_aktif} jadwal={jadwal}")
    else:
        model = bangun_model_b(model_id=MODEL_ID, num_queries=args.num_queries, seed=args.seed, pakai_gc=True)
        model.to(device)
        crop_aktif = int(args.paksa_crop) if int(args.paksa_crop) > 0 else int(args.crop_size)
        ds_train.crop_size = crop_aktif
        if args.auto_crop and int(args.paksa_crop) <= 0 and str(device).startswith("cuda"):
            crop_aktif = int(_samakan(-uji_vram_crop(model, ds_train, device, args.crop_size, CROP_SIZE_FALLBACK), device, world_size, dtype=torch.int64) * -1)
            ds_train.crop_size = crop_aktif
        if rank == 0:
            cetak(f"crop_aktif={crop_aktif}")
        step, epoch, posisi, best_pq, sesi_ke, n_lewat = 0, 0, 0, -1.0, 1, 0
        total_awal = int(args.smoke_steps) if args.smoke_steps > 0 else int(args.total_steps)
        warmup_awal = WARMUP_STEPS if args.smoke_steps <= 0 else max(1, total_awal // 10)
        jadwal = {"total": total_awal, "warmup": warmup_awal, "dikalibrasi": False}
        if rank == 0:
            ema = ModelEMA(model, decay=EMA_DECAY)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if str(device).startswith("cuda") else None, find_unused_parameters=True)

    sampler = SamplerEpoch(len(ds_train), rank=rank, world_size=world_size, seed=args.seed)
    use_cuda = str(device).startswith("cuda")
    loader = DataLoader(
        ds_train,
        batch_size=BATCH_PER_GPU,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        collate_fn=collate_train_b,
        worker_init_fn=worker_init_fn,
        generator=buat_generator(int(args.seed) + rank),
        drop_last=True,
        persistent_workers=False,
        timeout=int(args.timeout_loader) if int(args.num_workers) > 0 else 0,
    )

    val_ds = None
    if args.mode == "holdout" and rank == 0 and os.path.exists(paths["val_ann"]):
        val_ds = DatasetValB(paths["val_ann"], paths["val_images"], ki, filter_jenis="mirip_uji")

    optimizer, scheduler = buat_optimizer_dan_scheduler(model, jadwal)
    scaler = torch.amp.GradScaler("cuda", init_scale=GRADSCALER_INIT, enabled=use_cuda)
    if st is not None:
        optimizer.load_state_dict(st["optimizer_state_dict"])
        scheduler.load_state_dict(st["scheduler_state_dict"])
        scaler.load_state_dict(st["scaler_state_dict"])
        del st

    batas_aktif = float(args.batas_detik_sesi) > 0
    deadline = t_mulai_sesi + float(args.batas_detik_sesi) - CADANGAN_DETIK if batas_aktif else math.inf
    step_awal_sesi = step
    args_dict = dict(vars(args))
    args_dict["crop_aktif"] = crop_aktif
    state_path = os.path.join(out_dir, f"state_{args.mode}.pt")
    nama_ckpt = "model_B_holdout_last.pt" if args.mode == "holdout" else "model_B_full.pt"

    def target_sesi():
        if int(args.max_steps_sesi) > 0:
            return min(int(jadwal["total"]), step_awal_sesi + int(args.max_steps_sesi))
        return int(jadwal["total"])

    t_loop = time.time()
    overhead_detik = t_loop - t_mulai_sesi
    t_detak = t_loop
    step_tersimpan = step
    if rank == 0:
        tulis_detak(out_dir, "loop", step)
    if rank == 0:
        sisa = deadline - t_loop if batas_aktif else None
        cetak(f"MULAI sesi_ke={sesi_ke} step={step} total={jadwal['total']} warmup={jadwal['warmup']} overhead_sebelum_loop={overhead_detik:.0f}s sisa_sebelum_pagar={sisa}")

    profil = {"sesi_ke": sesi_ke, "overhead_sebelum_loop": round(overhead_detik, 1), "kalibrasi": None, "log": []}
    t_kal_a = None
    loss_acc, n_loss, micro_step = 0.0, 0, 0
    t_tunggu, t_hitung, t_log = 0.0, 0.0, time.time()
    step_log = step
    alasan_berhenti = "target"
    berhenti = False

    try:
        optimizer.zero_grad(set_to_none=True)
        while step < target_sesi() and not berhenti:
            ds_train.set_epoch(epoch)
            sampler.set_epoch(epoch, posisi)
            it = iter(loader)
            epoch_habis = False
            while True:
                t_a = time.time()
                try:
                    batch = next(it)
                except StopIteration:
                    epoch_habis = True
                    break
                t_b = time.time()
                t_tunggu += t_b - t_a
                posisi += 1
                if rank == 0 and micro_step == 0 and step == step_awal_sesi:
                    cetak(f"BATCH_PERTAMA tunggu={t_b - t_a:.1f}s elapsed_sesi={t_b - t_mulai_sesi:.0f}s")
                    tulis_detak(out_dir, "batch_pertama", step)

                model.train()
                pv = batch["pixel_values"].to(device, non_blocking=True)
                pm = batch["pixel_mask"].to(device, non_blocking=True)
                ml = [m.to(device, non_blocking=True).float() for m in batch["mask_labels"]]
                cl = [c.to(device, non_blocking=True) for c in batch["class_labels"]]
                sinkron = (micro_step + 1) % int(args.grad_accum) == 0
                ctx = model.no_sync() if (world_size > 1 and not sinkron and not args.tanpa_no_sync) else contextlib.nullcontext()
                with ctx:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                        out = model(pixel_values=pv, pixel_mask=pm, mask_labels=ml, class_labels=cl)
                        loss = out.loss / float(args.grad_accum)
                    scaler.scale(loss).backward()
                nilai_loss = float(out.loss.detach().item())
                if math.isfinite(nilai_loss):
                    loss_acc += nilai_loss
                    n_loss += 1
                micro_step += 1
                t_hitung += time.time() - t_b
                if not sinkron:
                    continue

                t_c = time.time()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                skala_sebelum = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                dilewati = scaler.get_scale() < skala_sebelum
                if dilewati:
                    n_lewat += 1
                    if rank == 0 and n_lewat <= 20:
                        cetak(f"Update dilewati GradScaler (overflow fp16), skala {skala_sebelum:.0f} -> {scaler.get_scale():.0f}, step tetap {step}")
                else:
                    scheduler.step()
                    step += 1
                    if ema is not None and step >= int(jadwal["warmup"]):
                        ema.update(model)
                t_hitung += time.time() - t_c

                if dilewati:
                    continue
                if rank == 0 and time.time() - t_detak >= 30:
                    tulis_detak(out_dir, "latih", step)
                    t_detak = time.time()

                langkah_sesi = step - step_awal_sesi
                if langkah_sesi == STEP_KALIBRASI_MULAI:
                    t_kal_a = time.time()
                if langkah_sesi == STEP_KALIBRASI_AKHIR and t_kal_a is not None and args.smoke_steps <= 0:
                    detik_per_step = (time.time() - t_kal_a) / float(STEP_KALIBRASI_AKHIR - STEP_KALIBRASI_MULAI)
                    total_baru = int(jadwal["total"])
                    if batas_aktif and not args.tanpa_auto_steps:
                        sisa_ini = max(0.0, deadline - time.time())
                        if not jadwal.get("dikalibrasi"):
                            anggaran_lain = (int(args.jumlah_sesi) - sesi_ke) * max(0.0, float(args.batas_detik_sesi) - CADANGAN_DETIK - min(overhead_detik, 1800.0))
                            total_baru = min(int(args.total_steps), step + int(FAKTOR_AMAN_STEP * (sisa_ini + anggaran_lain) / detik_per_step))
                        elif sesi_ke >= int(args.jumlah_sesi):
                            total_baru = min(int(jadwal["total"]), step + int(FAKTOR_AMAN_STEP * sisa_ini / detik_per_step))
                    total_baru = int(_samakan(max(step + 1, int(jadwal["warmup"]) + 1, total_baru), device, world_size, op="broadcast", dtype=torch.int64))
                    jadwal["total"] = total_baru
                    jadwal["dikalibrasi"] = True
                    profil["kalibrasi"] = {"step": step, "detik_per_step": round(detik_per_step, 3), "total": total_baru, "warmup": jadwal["warmup"]}
                    if rank == 0:
                        cetak(f"KALIBRASI detik_per_step={detik_per_step:.2f} total_steps={total_baru} warmup={jadwal['warmup']} jumlah_sesi={args.jumlah_sesi} sesi_ke={sesi_ke}")

                langkah_awal = step - step_awal_sesi in (1, 5, 10)
                if rank == 0 and (step % LOG_SETIAP == 0 or langkah_awal or args.smoke_steps > 0):
                    n_step_log = max(1, step - step_log)
                    durasi = time.time() - t_log
                    baris = {
                        "step": step,
                        "total": int(jadwal["total"]),
                        "loss": round(loss_acc / max(1, n_loss), 4),
                        "detik_per_step": round(durasi / n_step_log, 2),
                        "tunggu_data_per_step": round(t_tunggu / n_step_log, 2),
                        "hitung_per_step": round(t_hitung / n_step_log, 2),
                        "lr_head": round(scheduler.get_last_lr()[-1], 8),
                        "skala": float(scaler.get_scale()),
                        "dilewati": n_lewat,
                        "epoch": epoch,
                        "elapsed_sesi": round(time.time() - t_mulai_sesi, 0),
                    }
                    profil["log"].append(baris)
                    cetak("LOG " + json.dumps(baris))
                if step % LOG_SETIAP == 0:
                    loss_acc, n_loss, t_tunggu, t_hitung, t_log, step_log = 0.0, 0, 0.0, 0.0, time.time(), step

                if val_ds is not None and args.eval_every > 0 and step % int(args.eval_every) == 0:
                    t_e = time.time()
                    res = _evaluasi_ema_pada_val(model, ema, val_ds, ki, device, args.sisi_eval)
                    pq_info = res.get("mirip_uji", res["semua"])
                    skor_gab = 0.5 * (pq_info["pq_dataset"] + pq_info["pq_per_gambar"])
                    cetak(f"EVAL step={step} detik={time.time() - t_e:.0f}: {json.dumps(pq_info)}")
                    if skor_gab > best_pq:
                        best_pq = skor_gab
                        simpan_checkpoint(os.path.join(out_dir, "model_B_holdout_best.pt"), model, ema, step, best_pq, args_dict, versi_dict)
                if world_size > 1 and args.eval_every > 0 and args.mode == "holdout" and step % int(args.eval_every) == 0:
                    dist.barrier()

                info_state = {
                    "step": step,
                    "epoch": epoch,
                    "posisi_epoch": posisi,
                    "best_pq": best_pq,
                    "crop_aktif": crop_aktif,
                    "mode": args.mode,
                    "jadwal": jadwal,
                    "sesi_ke": sesi_ke,
                    "n_step_dilewati": n_lewat,
                    "train_args": args_dict,
                    "versi": versi_dict,
                }
                if rank == 0 and int(args.save_state_every) > 0 and step % int(args.save_state_every) == 0:
                    tulis_detak(out_dir, "simpan_state", step)
                    simpan_state(state_path, model, ema, optimizer, scheduler, scaler, info_state)
                    step_tersimpan = step
                    tulis_detak(out_dir, "latih", step)
                    t_detak = time.time()

                durasi_sesi = time.time() - t_loop
                rata_step = durasi_sesi / max(1, step - step_awal_sesi)
                stop_lokal = 1.0 if (batas_aktif and time.time() + rata_step > deadline) else 0.0
                if _samakan(stop_lokal, device, world_size) > 0:
                    berhenti = True
                    alasan_berhenti = "pagar_waktu"
                    break
                if step >= target_sesi():
                    break
            if epoch_habis:
                epoch += 1
                posisi = 0
    except Exception as galat:
        if isinstance(galat, torch.cuda.OutOfMemoryError) or "out of memory" in str(galat).lower():
            tulis_penanda_oom(out_dir, rank, step, galat)
        if rank == 0:
            cetak(f"GALAT {type(galat).__name__} pada step {step}: {str(galat)[:300]}")
        if rank == 0 and step > step_tersimpan:
            try:
                info_darurat = {
                    "step": step,
                    "epoch": epoch,
                    "posisi_epoch": posisi,
                    "best_pq": best_pq,
                    "crop_aktif": crop_aktif,
                    "mode": args.mode,
                    "jadwal": jadwal,
                    "sesi_ke": sesi_ke,
                    "n_step_dilewati": n_lewat,
                    "train_args": args_dict,
                    "versi": versi_dict,
                }
                optimizer.zero_grad(set_to_none=True)
                simpan_state(state_path, model, ema, optimizer, scheduler, scaler, info_darurat)
                cetak("State darurat tersimpan")
            except Exception as galat_simpan:
                cetak(f"State darurat gagal disimpan: {str(galat_simpan)[:300]}")
        raise

    selesai = step >= int(jadwal["total"])
    if rank == 0:
        cetak(f"BERHENTI alasan={alasan_berhenti} step={step}/{jadwal['total']} selesai={selesai} elapsed_sesi={time.time() - t_mulai_sesi:.0f}s")
        info_state = {
            "step": step,
            "epoch": epoch,
            "posisi_epoch": posisi,
            "best_pq": best_pq,
            "crop_aktif": crop_aktif,
            "mode": args.mode,
            "jadwal": jadwal,
            "sesi_ke": sesi_ke,
            "n_step_dilewati": n_lewat,
            "train_args": args_dict,
            "versi": versi_dict,
        }
        tulis_detak(out_dir, "simpan_akhir", step)
        simpan_state(state_path, model, ema, optimizer, scheduler, scaler, info_state)
        info_ckpt = {"total_steps": int(jadwal["total"]), "selesai": bool(selesai), "sesi_ke": sesi_ke, "mode": args.mode}
        simpan_checkpoint(os.path.join(out_dir, nama_ckpt), model, ema, step, best_pq, args_dict, versi_dict, info_ckpt)
        path_ambang = os.path.join(out_dir, "ambang.json")
        if not os.path.exists(path_ambang):
            ambang = dict(AMBANG_DEFAULT)
            ambang["sumber"] = "default_tanpa_tuning"
            ambang["meta_infer"] = {"scales": [2048], "pakai_flip": True, "pakai_kolase": False, "pakai_restorasi": False, "mask_thresh": 0.5}
            with open(path_ambang, "w", encoding="utf-8") as f:
                json.dump(ambang, f, indent=2)
        profil.update({"step_akhir": step, "total": int(jadwal["total"]), "selesai": bool(selesai), "alasan_berhenti": alasan_berhenti, "detik_sesi": round(time.time() - t_mulai_sesi, 0)})
        with open(os.path.join(out_dir, f"profil_{args.mode}_sesi{sesi_ke}.json"), "w", encoding="utf-8") as f:
            json.dump(profil, f, indent=2)
        tulis_detak(out_dir, "selesai", step)
        cetak(f"SESI SELESAI elapsed_sesi={time.time() - t_mulai_sesi:.0f}s")
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def ekspor_checkpoint_dari_state(path_state, out_dir, nama_ckpt="model_B_full.pt"):
    st = torch.load(path_state, map_location="cpu", weights_only=False)
    sumber = "ema" if st.get("ema_state_dict") is not None else "model"
    bobot = st["ema_state_dict"] if sumber == "ema" else st["model_state_dict"]
    payload = {
        "config": st["config"],
        "ema_state_dict": bobot,
        "sumber_bobot": sumber,
        "step": int(st["step"]),
        "best_pq": float(st.get("best_pq", -1.0)),
        "train_args": st.get("train_args", {}),
        "versi": st.get("versi", {}),
    }
    path_ckpt = os.path.join(out_dir, nama_ckpt)
    mb = _simpan_atomik(payload, path_ckpt)
    jadwal = st.get("jadwal", {})
    meta = {
        "step": int(st["step"]),
        "sumber_bobot": sumber,
        "ukuran_mb": mb,
        "total_steps": int(jadwal.get("total", -1)),
        "selesai": bool(int(st["step"]) >= int(jadwal.get("total", 10 ** 9))),
        "sesi_ke": int(st.get("sesi_ke", 1)),
        "mode": st.get("mode"),
        "diekspor_dari_state": True,
    }
    with open(os.path.splitext(path_ckpt)[0] + "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    path_ambang = os.path.join(out_dir, "ambang.json")
    if not os.path.exists(path_ambang):
        ambang = dict(AMBANG_DEFAULT)
        ambang["sumber"] = "default_tanpa_tuning"
        ambang["meta_infer"] = {"scales": [2048], "pakai_flip": True, "pakai_kolase": False, "pakai_restorasi": False, "mask_thresh": 0.5}
        with open(path_ambang, "w", encoding="utf-8") as f:
            json.dump(ambang, f, indent=2)
    cetak(f"CHECKPOINT dari state {path_state}: {path_ckpt} step={meta['step']} ukuran={mb} MB")
    return path_ckpt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["holdout", "full"], default="full")
    p.add_argument("--crop-size", type=int, default=CROP_SIZE)
    p.add_argument("--auto-crop", action="store_true")
    p.add_argument("--num-queries", type=int, default=NUM_QUERIES)
    p.add_argument("--total-steps", type=int, default=TOTAL_STEPS)
    p.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    p.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    p.add_argument("--sisi-eval", type=int, default=1536)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--smoke-steps", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--max-steps-sesi", type=int, default=0)
    p.add_argument("--save-state-every", type=int, default=SAVE_STATE_EVERY)
    p.add_argument("--t-mulai-sesi", type=float, default=0.0)
    p.add_argument("--batas-detik-sesi", type=float, default=BATAS_DETIK_SESI)
    p.add_argument("--jumlah-sesi", type=int, default=JUMLAH_SESI)
    p.add_argument("--tanpa-auto-steps", action="store_true")
    p.add_argument("--tanpa-no-sync", action="store_true")
    p.add_argument("--timeout-loader", type=int, default=600)
    p.add_argument("--ulang-dalam-sesi", action="store_true")
    p.add_argument("--paksa-crop", type=int, default=0)
    p.add_argument("--ekspor-dari-state", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    argumen = parse_args()
    if argumen.ekspor_dari_state:
        ekspor_checkpoint_dari_state(argumen.ekspor_dari_state, argumen.output_dir or os.path.dirname(os.path.abspath(argumen.ekspor_dari_state)))
    else:
        latih_pipeline_b(argumen)
