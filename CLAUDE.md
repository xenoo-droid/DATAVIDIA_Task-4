# CLAUDE.md — Datavidia 11.0 Task-4 (Blind Segmentation)

## 1. Acuan utama
- `strategi_task4_v4.md`: strategi final (fakta dataset, larangan, resep pipeline A/B/C, jadwal).
- `kode_inti_task4.py`: kode bersama (baca gambar, RLE, rakit panoptic, ensemble, format kandidat F5, PQ lokal, `cek_submission`).
- Jika ada yang bertentangan dengan dokumen lain, ikuti kedua file ini. Jalankan `python kode_inti_task4.py` untuk uji (harus mencetak `semua uji lulus`).

## 2. Jangan menimpa file asli
- Jangan mengubah atau menimpa file yang sudah ada (termasuk `kode_inti_task4.py` dan `strategi_task4_v4.md`).
- Untuk perubahan, buat file baru (mis. `kode_inti_task4_v3.py`) atau buat backup dulu (mis. `nama_file_backup.py`).

## 3. Membaca gambar
- Baca gambar **hanya** dengan `baca_gambar` dari `kode_inti_task4.py` (RGB, orientasi piksel mentah, sama dengan anotasi).
- Jangan pakai `ImageOps.exif_transpose`. Jangan pakai `cv2.imread` biasa (memutar foto ber-EXIF; 25 gambar latih punya tag rotasi).
- Cari path dengan `cari_path_gambar` (ekstensi latih campuran jpg/png/webp).

## 4. Gaya kode
- Sederhana dan mudah dibaca. Nama variabel/fungsi boleh bahasa Indonesia seperti kode inti.
- Semua angka pengaturan (path, resolusi, lr, iterasi, ambang, seed) di **bagian atas file** sebagai konstanta.
- Fungsi secukupnya, jangan dipecah terlalu banyak. Hindari kelas dan abstraksi yang tidak perlu.

## 5. Larangan kompetisi
- Dilarang memakai SAM/SAM2/FastSAM/MobileSAM, CLIP, OneFormer, VLM, LLM, AutoML, atau AI generatif untuk prediksi (termasuk distilasi darinya).
- Dilarang data eksternal berlabel.
- Dilarang mask manual, hardcode, atau memilih/mengoreksi pseudolabel dengan mata.
- Hindari lisensi non-komersial/AGPL (lihat tabel lisensi di strategi bagian 3).

## 6. Data tidak masuk repo
- Gambar, dataset, `val_mirip_uji/`, kandidat, peta Alfa, bobot model, zip, dan submission tidak boleh di-commit (sudah ada di `.gitignore`).
- Sebelum `git add`, cek `git status` agar tidak ada file data yang ikut.

## 7. Siap dijadikan notebook (reproducible)
Hasil akhir dikumpulkan sebagai **maksimal 2 notebook**: notebook model (melatih) dan notebook submission (prediksi + CSV, tanpa latih ulang). Model wajib reproducible. Karena itu setiap skrip:
- Mudah ditempel ke sel notebook: pengaturan di atas file, lalu fungsi, lalu bagian utama.
- Tanpa dependensi antar-file yang rumit. Paling jauh mengimpor file bersama di akar repo (`kode_inti_task4.py`, `korupsi.py`), yang nanti ditempel utuh ke sel pertama notebook.
- Seed tetap lewat **satu** fungsi `atur_seed`, dipanggil di awal dan dipakai untuk DataLoader:

```python
import os, random
import numpy as np, torch

SEED = 42

def atur_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    g = torch.Generator(); g.manual_seed(seed)
    return g

def worker_init(i):   # fungsi bernama di tingkat modul (lambda tidak bisa di-pickle di Windows/spawn)
    np.random.seed(SEED + i); random.seed(SEED + i)

# g = atur_seed()
# loader = DataLoader(data, batch_size=..., shuffle=True, num_workers=2, generator=g, worker_init_fn=worker_init)
```

- Catat versi library di awal output (python, torch, torchvision, transformers, albumentations, numpy, dll.), dan catat tabel bobot pretrained (nama, URL, versi, lisensi, modifikasi).

## 8. Struktur repo
- **File bersama** ada di akar repo: `kode_inti_task4.py`, `split_holdout.csv`, `korupsi.py`, `buat_val_mirip_uji.py`, dan `strategi_task4_v4.md`.
- **File khusus pipeline** ada di folder pemiliknya: `fahmi/` (Pipeline C), `hafizh/` (Pipeline A), dan `seno/` (Pipeline B).
- Skrip di folder pipeline (mis. `fahmi/`) mengimpor file bersama dengan:

```python
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
```

- Jangan mengubah file bersama tanpa memberi tahu tim.
