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
| C | Fahmi | RF-DETR-Seg 2XL (864 px), khusus Beta/Gama/Delta | model Alfa bersama (SMP) |

Fahmi juga menyiapkan fondasi bersama (split holdout, `val_mirip_uji`, `korupsi.py`) dan model Alfa bersama yang boleh dipakai semua pipeline saat ensemble.

## Daftar file

File bersama ada di akar repo. File khusus pipeline ada di folder pemiliknya. Lihat `CLAUDE.md` bagian 8.

| File | Isi | Status |
|---|---|---|
| `README.md` | ringkasan proyek (file ini) | ✅ |
| `CLAUDE.md` | aturan kerja untuk Claude Code dan tim | ✅ |
| `strategi_task4_v4.md` | strategi final: fakta dataset, larangan, resep pipeline, jadwal | ✅ |
| `kode_inti_task4.py` | kode bersama: `baca_gambar`, RLE, `rakit_panoptic`, ensemble (`gabung_kandidat`, `gabung_alfa`), format kandidat F5, PQ lokal (`skor_pq`), `cek_submission`. Jalankan langsung untuk uji | ✅ |
| `buat_split.py` | F1: membuat `split_holdout.csv` (seed 42, stratifikasi jumlah segmen dan ada/tidaknya Gama, pasangan duplikat di train) | ✅ |
| `split_holdout.csv` | F1: `image_id,split`, berisi 242 train dan 60 holdout | ✅ |
| `korupsi.py` | F3: pengrusakan gambar bersama (tint/saturasi, gelap, noise, blur, JPEG, rotasi, kolase 2×2, CutMix) + `korupsi_acak` untuk augmentasi | ✅ |
| `buat_val_mirip_uji.py` | F2: membuat `val_mirip_uji/` (155 gambar: 60 bersih, 60 rusak, 15 kolase, 6 CutMix, 8 kecil, 6 lebar) dari 60 gambar holdout | ✅ |
| `fahmi/` | Pipeline C: `c_siapkan_coco.py` (data COCO), `c_rfdetr_kaggle.ipynb` + `kernel-metadata.json` (latih RF-DETR di Kaggle). Model Alfa bersama dan skrip ensemble menyusul. Lihat `fahmi/README.md` | berjalan |
| `hafizh/` | Pipeline A (Mask2Former Swin-L) | belum ada di repo |
| `seno/` | Pipeline B (Mask2Former Swin-B) | belum ada di repo |
| `.gitignore` | data gambar, bobot, kandidat, submission, dan file cadangan tidak masuk repo | ✅ |

## Data dan file di luar repo

Data gambar dan bobot model tidak masuk GitHub. Semua anggota tim (kolaborator) bisa mengambilnya dari Kaggle:

| Tempat | Isi | Dipakai untuk |
|---|---|---|
| Kaggle Dataset `fahmidzul/task4-fondasi` | `kode_inti_task4.py`, `korupsi.py`, `buat_val_mirip_uji.py`, `split_holdout.csv`, `strategi_task4_v4.md`, `val_mirip_uji/` (`images/`, `annotation_val.csv`) | fondasi bersama di notebook Kaggle A/B/C: augmentasi dan validasi di `val_mirip_uji` |
| Kaggle Dataset `fahmidzul/task4-coco-c` | `train/` (726 gambar, 242 train × versi bersih + rusak) dan `valid/` (60 holdout), format COCO poligon kelas Beta/Gama/Delta | khusus Pipeline C (RF-DETR) |
| Kaggle Notebook `fahmidzul/task4-c-rfdetr` | pelatihan RF-DETR-Seg 2XL (sumber: `fahmi/c_rfdetr_kaggle.ipynb`) | khusus Pipeline C |
| Google Drive | bobot akhir tiap pipeline (`.pth`/`.pt`) dan file ambang | penyerahan akhir |

## Cara mulai (untuk anggota tim)

1. `git checkout main && git pull origin main`, lalu buat branch sendiri (`git checkout -b c<nama>`) dan kerjakan di folder `<nama>/`.
2. Di notebook Kaggle, tambahkan input Dataset `fahmidzul/task4-fondasi`, lalu `sys.path.insert(0, "<path dataset>")` agar bisa `import kode_inti_task4, korupsi`.
3. Ukur skor lokal di `val_mirip_uji` dengan `statistik_pq_gambar` + `skor_pq`; simpan kandidat dalam format F5 (`kandidat_<model>_<split>.jsonl` + `alfa_<model>_<split>/`) agar bisa di-ensemble.
4. Kirim perubahan lewat Pull Request ke `main`. Jangan commit data gambar atau bobot (sudah diatur `.gitignore`).

Catatan: `split_holdout.csv` bisa tampil sebagai *modified* di Windows hanya karena akhir baris (CRLF); isinya sama, jangan di-commit.

Catatan: `info_val.csv` belum ada di `task4-fondasi` (tidak wajib untuk menghitung PQ; hanya untuk analisis skor per jenis kerusakan).
