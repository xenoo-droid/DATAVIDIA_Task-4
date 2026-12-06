# Pipeline A (Hafizh) — Mask2Former Swin-L + UPerNet Alfa

Implementasi Pipeline A untuk Task-4 Datavidia 11.0 (Panoptic Segmentation), mengikuti fondasi `kode_inti_task4.py` dan `strategi_task4_v4.md` di root repo.

## Konvensi Versi
- `v1.*` — Jalur dasar (8000 iter 1-fase)
- `v2.*` — Jalur utama (2-ronde `Copy-Paste Bank` + `crop=896` + spesialis `Alfa` + submission ensemble)
- `v3.*` — Jalur alternatif (`Swin-B COCO`)

## Daftar File
- `01_train_pipelineA_v2.5.ipynb` — Training utama (`Mask2Former Swin-L ADE20K`, `Q=300`, `crop=896`, PointRend 25k, RFS `Beta` + `Gama`, Curriculum 2-Stage + Test-Domain Copy-Paste Bank).
- `01b_train_alfa_v2.1.ipynb` — Model spesialis `Alfa` (`UPerNet` + `tu-convnext_tiny.fb_in1k`, `BCE + Dice`, `corrupt_aug`, `EMA=0.999`).
- `02_submit_pipelineA_v2.3.ipynb` — Notebook submission mandiri (tanpa retrain): HFlip TTA + Selective SAHI + Area-Split Routing + ensemble 3 model + `MAX_WORK_SIDE=2560` anti-OOM + checkpoint resume + ekspor F5 (`kandidat_hafizh.jsonl`, `alfa_hafizh/`).
- `infer_pipelineA_v2.3.py` — Skrip inferensi standalone CLI/fungsi (`run_pipeline_a`) untuk menghasilkan F5 (`kandidat_A_<split>.jsonl`, `alfa_A_<split>/`) dan CSV prediksi dari folder gambar.
- `Bahan_ensamble/` — Panduan (`README_F5.md`) & script penggabung lintas-pipeline (`ensemble_tim.py`) berbasis format F5.
- `configs/` — File threshold (`ambang_*.json`).
- `arsip/` — `01_train_pipelineA_v1.4.ipynb` (`v1`, 8000 iter DDP) dan `01c_train_pipelineA_v3.1.ipynb` (`v3`, Swin-B COCO).

## Ringkasan Hasil Validasi (`val_mirip_uji` 155 gambar)
- **Pipeline A `v2.4` (`crop=640`, R1 + CP Bank + Grid Search):** `val_score = 0.4176` (`Alfa: 0.579, Beta: 0.282, Gama: 0.357, Delta: 0.341`).
- **Pipeline A `v2.5` (`crop=896`, warm-start + fix kolase `Beta`):** `pq_ds = 0.4073 | pq_img = 0.4361` (`best_pq = 0.4217`; `Beta: 0.324`, `Delta: 0.417`, pre-grid).
- **UPerNet Alfa `v2.1` (`ConvNeXt-Tiny`):** `val_mirip_uji IoU Alfa = 0.5127`.
- **Pipeline A `v1.4` (`Swin-L ADE20K`, 8000 iter DDP):** `val_score = 0.3469`.
- **Pipeline A `v3.1` (`Swin-B COCO`, 6000 iter DDP):** `val_score = 0.3046`.
- **Ensemble Internal `v2.3` (`v2.5` w=1.0 + `v3.1` w=0.30 + `UPerNet Alfa` w=0.60):** `val_mirip_uji = 0.4744` (`pq_ds = 0.4657 | pq_img = 0.4830`, `Alfa: 0.613, Beta: 0.357, Gama: 0.462, Delta: 0.432`).

## Hasil Validasi Keras (`task4-val-keras-tim`, 180 gambar, 0% leakage — murni split 80% / 242 train)
- **SEMUA (180 gambar):** **`PQ per dataset = 0.3802`** | **`PQ per gambar = 0.3999`** (rata-rata `0.3901`)
  - Per kelas: `Alfa = 0.5310`, `Beta = 0.2612`, `Gama = 0.3735`, `Delta = 0.3554`
- **`bagian A` (60):** `PQ data = 0.3408` | `PQ gbr = 0.3621`
- **`bagian B` (120):** `PQ data = 0.3996` | `PQ gbr = 0.4189`
- **`noise ringan` (97):** `PQ data = 0.4115` | `PQ gbr = 0.4189`
- **`noise berat` (83):** `PQ data = 0.3487` | `PQ gbr = 0.3778`

## Reproducibility, Durasi & Lisensi
- **Durasi Kaggle `GPU T4 x2`:** `val_keras` (180 gbr) = `2522.6s` (~42 mnt); `test` (401 gbr) = ~80 mnt.
- **Library:** `python=3.13.16`, `torch=2.11.0+cu130`, `transformers=4.57.6`, `albumentations=2.0.8`, `numpy=2.1.3`, `cv2=4.14.0`, `PIL=13.0.0`, `segmentation-models-pytorch`, `timm`.
- **Lisensi Pretrained:** `facebookresearch/Mask2Former` (MIT + Deformable-DETR Apache-2.0; HF model card `facebook/mask2former-swin-large-ade-panoptic` & `swin-base-coco-panoptic` bertag `other` karena merujuk repo upstream), `microsoft/Swin-Transformer` (MIT), `tu-convnext_tiny.fb_in1k` via `timm` (Apache-2.0).

## Bobot & Bahan Ensemble (Di Luar GitHub)
Bobot `.pt` (`A_underrated_v15_c896_ema_best.pt`, `alfa_upernet_ema_best.pt`, `C_swinb_coco_q300_ema_best.pt`) dan keluaran F5 (`kandidat_hafizh.jsonl`, `alfa_hafizh/`) disimpan di Kaggle Dataset / Google Drive karena melebihi batas ukuran GitHub.
