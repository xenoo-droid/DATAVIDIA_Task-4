# Pipeline A (Hafizh) — Mask2Former Swin-L + UPerNet Alfa

Implementasi Pipeline A untuk Task-4 Datavidia 11.0 (Panoptic Segmentation), mengikuti fondasi `kode_inti_task4.py` dan `strategi_task4_v4.md` di root repo.

## Konvensi Versi
- `v1.*` — Jalur dasar (8000 iter 1-fase)
- `v2.*` — Jalur utama (2-ronde `Copy-Paste Bank` + `crop=896` + spesialis `Alfa` + submission ensemble)
- `v3.*` — Jalur alternatif (`Swin-B COCO`)

## Daftar File
- `01_train_pipelineA_v2.5.ipynb` — Training utama (`Mask2Former Swin-L ADE20K`, `Q=300`, `crop=896`, PointRend 25k, RFS `Beta` + `Gama`, Curriculum 2-Stage + Test-Domain Copy-Paste Bank).
- `01b_train_alfa_v2.1.ipynb` — Model spesialis `Alfa` (`UPerNet` + `tu-convnext_tiny.fb_in1k`, `BCE + Dice`, `corrupt_aug`, `EMA=0.999`).
- `02_submit_pipelineA_v2.3.ipynb` — Notebook submission mandiri (tanpa retrain): HFlip TTA + Selective SAHI + Area-Split Routing + Zero-RAM Grid Search + ensemble 3 model + ekspor F5 (`kandidat_hafizh.jsonl`, `alfa_hafizh/`).
- `Bahan_ensamble/` — Panduan (`README_F5.md`) & script penggabung lintas-pipeline (`ensemble_tim.py`) berbasis format F5.
- `configs/` — File threshold (`ambang_*.json`).
- `arsip/` — `01_train_pipelineA_v1.4.ipynb` (`v1`, 8000 iter DDP) dan `01c_train_pipelineA_v3.1.ipynb` (`v3`, Swin-B COCO).

## Ringkasan Hasil Validasi (`val_mirip_uji` 155 gambar)
- **Pipeline A `v2.4` (`crop=640`, R1 + CP Bank + Grid Search):** `val_score = 0.4176` (`Alfa: 0.579, Beta: 0.282, Gama: 0.357, Delta: 0.341`).
- **Pipeline A `v2.5` (`crop=896`, warm-start + fix kolase `Beta`):** `pq_ds = 0.4073 | pq_img = 0.4361` (`best_pq = 0.4217`; `Beta: 0.324`, `Delta: 0.417`, pre-grid).
- **UPerNet Alfa `v2.1` (`ConvNeXt-Tiny`):** `val_mirip_uji IoU Alfa = 0.5127`.
- **Pipeline A `v1.4` (`Swin-L ADE20K`, 8000 iter DDP):** `val_score = 0.3469`.
- **Pipeline A `v3.1` (`Swin-B COCO`, 6000 iter DDP):** `val_score = 0.3046`.

## Bobot & Bahan Ensemble (Di Luar GitHub)
Bobot `.pt` (`A_underrated_v15_c896_ema_best.pt`, `alfa_upernet_ema_best.pt`, `C_swinb_coco_q300_ema_best.pt`) dan keluaran F5 (`kandidat_hafizh.jsonl`, `alfa_hafizh/`) disimpan di Kaggle Dataset / Google Drive karena melebihi batas ukuran GitHub.
