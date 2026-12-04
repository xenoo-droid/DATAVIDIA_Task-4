# DATAVIDIA_Task-4

Datavidia 11.0, Task-4: *Blind Segmentation* (panoptic segmentation, 4 kelas anonim).
Deadline: Minggu 6 Des 2026, 23.59 WIB. Metrik: Panoptic Quality (PQ).

## Ringkasan

- **Kelas:** Alfa (stuff, satu segmen per gambar), Beta, Gama, Delta (thing).
- **Data:** 302 gambar latih, 401 gambar uji. Gambar uji banyak yang dirusak (tint, gelap, noise, blur, kolase 2×2, CutMix, rotasi), jadi pelatihan memakai augmentasi pengrusakan dan validasi `val_mirip_uji`.
- **Kunci skor:** ketahanan terhadap kerusakan gambar, objek kecil yang banyak (≥ 250 query/deteksi), dan ambang yang di-tuning untuk PQ.
- **Hasil akhir:** maksimal 2 notebook (notebook model dan notebook submission), model reproducible, plus file bobot.

Detail lengkap ada di [strategi_task4_v4.md](strategi_task4_v4.md).

## Pembagian tugas

| Slot | Pemegang | Model | Alfa |
|---|---|---|---|
| A (andalan) | Hafizh | Mask2Former Swin-L, bobot ADE20K panoptic | dari semua query model sendiri |
| B | Seno | Mask2Former Swin-B, bobot COCO panoptic, resolusi lebih tinggi | dari semua query model sendiri |
| C | Fahmi | RF-DETR-Seg L/XL, khusus Beta/Gama/Delta | model Alfa bersama (SMP) |

Fahmi juga menyiapkan fondasi bersama (split holdout, `val_mirip_uji`, `korupsi.py`) dan model Alfa bersama yang boleh dipakai semua pipeline saat ensemble.

## Daftar file

File bersama ada di akar repo. File khusus pipeline ada di folder pemiliknya. Lihat `CLAUDE.md` bagian 8.

| File | Isi |
|---|---|
| `README.md` | ringkasan proyek (file ini) |
| `CLAUDE.md` | aturan kerja untuk Claude Code dan tim |
| `strategi_task4_v4.md` | strategi final: fakta dataset, larangan, resep pipeline, jadwal |
| `kode_inti_task4.py` | kode bersama: `baca_gambar`, RLE, `rakit_panoptic`, ensemble, format kandidat F5, PQ lokal, `cek_submission` (jalankan langsung untuk uji) |
| `buat_split.py` | F1: membuat `split_holdout.csv` (seed 42, stratifikasi jumlah segmen dan ada/tidaknya Gama, pasangan duplikat di train) |
| `split_holdout.csv` | F1: `image_id,split`, berisi 242 train dan 60 holdout |
| `korupsi.py` | F3: fungsi pengrusakan gambar bersama (belum dibuat) |
| `buat_val_mirip_uji.py` | F2: membuat `val_mirip_uji/` dari 60 gambar holdout (belum dibuat) |
| `fahmi/` | Pipeline C (RF-DETR-Seg + model Alfa bersama) dan skrip ensemble. Lihat `fahmi/README.md` |
| `hafizh/` | Pipeline A (Mask2Former Swin-L) (belum dibuat) |
| `seno/` | Pipeline B (Mask2Former Swin-B) (belum dibuat) |
| `.gitignore` | data gambar, bobot, kandidat, dan submission tidak masuk repo |

Data (`dataset/`, `val_mirip_uji/`, kandidat, peta Alfa) dan bobot model disimpan di luar repo (Kaggle Dataset / Drive).
