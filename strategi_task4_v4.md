# Strategi Task-4 Datavidia 11.0 v4 (Final)

Disusun Jumat, 4 Desember 2026, 18.45 WIB.
Dokumen ini menggabungkan `strategi_task4.md` (analisis Claude), `review.md`, dan `strategi_task4_v3.md` (tim), setelah setiap klaim dicek ulang ke data.
Menggantikan `task4_team_workflow.md`, `task4_team_workflow_v2.md`, `strategi_task4.md`, `strategi_task4_max.md`, dan `strategi_task4_v3.md`.

- Deadline: **Minggu 6 Des 2026, 23.59 WIB**.
- Maksimal 2 submission per hari; reset sekitar pukul 07.00 WIB.
- Kode bersama: `kode_inti_task4.py` versi 2. Versi lama disimpan sebagai `kode_inti_task4_v1_backup.py`.

---

## 1. Ringkasan

Skor PQ paling ditentukan oleh tiga hal:
1. **Ketahanan terhadap gambar uji yang dirusak**: tint, saturasi, gelap, noise, blur, kolase 2×2, CutMix, rotasi.
2. **Objek kecil dan banyak**: resolusi tinggi dan kapasitas minimal 250 query/deteksi per gambar.
3. **Ambang yang di-tuning untuk PQ** pada validasi yang mirip gambar uji.

Tiga pipeline:

| Slot | Model | Cara menangani Alfa | Dipegang oleh |
|---|---|---|---|
| A (andalan) | Mask2Former Swin-L dari bobot ADE20K panoptic | dari semua query Alfa model itu sendiri | anggota dengan Colab L4 24 GB |
| B | Mask2Former Swin-B dari bobot COCO panoptic, resolusi lebih tinggi | dari semua query Alfa model itu sendiri | anggota Kaggle T4 |
| C | RF-DETR-Seg L/XL, **khusus Beta, Gama, Delta** | **model Alfa bersama** (SMP) | anggota Kaggle T4 |

Model Alfa bersama (SMP) dilatih sekali oleh anggota C dan boleh dipakai pipeline mana pun saat ensemble.

---

## 2. Fakta dataset (terverifikasi)

### 2.1 Gambar

| Hal | Latih | Uji |
|---|---|---|
| Jumlah, format | 302 (299 jpg, 2 png, 1 webp) | 401 png |
| Mode warna | 290 RGB, 11 grayscale, 1 RGBA | semua RGB |
| Tag rotasi EXIF | 25 (anotasi tetap mengikuti piksel mentah, 302/302 cocok) | 0 |
| Sisi panjang > 2048 px / > 4096 px | 97 / 29 | 106 / 34 |
| Sisi panjang ≤ 800 px | 2 | **53** (terkecil 267×189) |
| Rasio W/H | 0,47–2,22 | 0,50–**4,60** |
| Persis 1024×1024 | 1 | **80** (sebagian besar kolase 2×2, ±15% data uji) |

Gambar besar ada di **kedua** data, jadi bukan masalah khusus data uji (lihat bagian 9).
Yang khusus data uji adalah gambar kecil, gambar sangat lebar, dan kolase.

### 2.2 Kerusakan gambar uji

| Kondisi | Latih | Uji |
|---|---|---|
| Saturasi tinggi (HSV S rata-rata > 90) | 17% | 78% |
| Gelap (kecerahan rata-rata < 80) | 12% | 32% |
| Kontras rendah (std < 40) | 9% | 29% |
| Noise berat | 3% | 31% |
| Noise sedang | 2% | 20% |
| Buram kuat tanpa noise | 9% | 26% |

- Angka dari analisis tim sedikit berbeda karena ambangnya berbeda. Kesimpulannya sama.
- Kerusakan yang terlihat langsung: tint satu warna, blur gerak, blur zoom, defocus, kolase 2×2 dengan titik potong acak, CutMix, benda penghalang, bayangan gelap, bayangan ganda, distorsi lensa, rotasi 90°.
- Tidak ada gambar uji yang merupakan duplikat gambar latih.

### 2.3 Anotasi

| | Alfa | Beta | Gama | Delta |
|---|---|---|---|---|
| Jenis | stuff | thing | thing | thing |
| Total segmen | 299 | 9.265 | 983 | 4.092 |
| Muncul di berapa gambar | 299 | 297 | 230 | 277 |
| Maksimum per gambar | 1 | 388 | 31 | 127 |
| Segmen < 0,1% luas gambar | 0,3% | 40% | 19% | 58% |
| Terdiri dari > 1 potongan | ±99% (median 19) | 32% | 30% | 15% |
| Menempel segmen sekelas | — | 86,5% | 35,8% | 33,6% |
| PQ maksimum jika semantik dipecah per potongan | — | 0,22 | 0,39 | 0,73 |

- Segmen per gambar: median 37, p90 94, p99 204, maksimum 408. 27 gambar > 100, 4 gambar > 200, 2 gambar > 300.
- Median 27% piksel tanpa label (p90 60%). Tidak ada mask tumpang tindih atau kosong.
- Objek < 16 px (sisi ekuivalen) setelah resize sisi panjang 1024 / 1536 / 2048: Delta 34% / 19% / 12%, Beta 16% / 6% / 3%.
- Posisi dan bentuk (temuan tim, untuk Write-Up):
  - Beta: tengah–bawah (y tengah median 0,57).
  - Gama: tegak (W/H kotak median 0,64), tengah–atas.
  - Delta: bagian atas (y tengah median 0,34), memanjang horizontal (W/H median 1,50).

### 2.4 Hipotesis kelas (untuk Write-Up)

| Kelas | Dugaan | Bukti |
|---|---|---|
| Alfa | dinding, lantai, plafon | stuff; menutupi ±38% gambar |
| Beta | furnitur | paling banyak, posisi bawah, saling menempel (deretan kursi) |
| Gama | jendela, pintu | bentuk tegak |
| Delta | lampu, layar, papan, AC | kecil, di bagian atas, memanjang |

Konfirmasi tambahan (opsional, bagian 8): pemetaan zero-shot Mask2Former ADE20K terhadap 302 mask acuan.

---

## 3. Larangan dan lisensi

**Dilarang:**
- Model berbasis prompt (SAM, SAM2, FastSAM, MobileSAM, CLIP, OneFormer), VLM, LLM, AutoML, AI generatif, termasuk distilasi darinya.
- Data eksternal berlabel.
- Mask manual, hardcode, dan memilih atau mengoreksi pseudolabel dengan mata.

**Lisensi:**

| Aman | Hindari |
|---|---|
| Mask2Former repo (MIT), HF `transformers` (Apache-2.0), DINOv2 (Apache-2.0), `rfdetr` Seg (Apache-2.0), `segmentation_models_pytorch` dan `timm` (MIT/Apache-2.0), torchvision (BSD), EoMT (MIT), `albumentations==2.0.8` (MIT) | SegFormer NVIDIA (non-komersial), DINOv3 (bukan OSI), model RF-DETR berbasis DINOv3 (PML 1.0), Ultralytics (AGPL), AlbumentationsX (AGPL) |

- Kartu model Mask2Former di HF menulis lisensi "other", tetapi repo-nya MIT. Catat ini di notebook.
- Setiap notebook mencantumkan tabel bobot pretrained: nama, URL, versi, lisensi, modifikasi.

---

## 4. Fondasi bersama (Jumat 19.00–22.00)

| Kode | Isi | Status |
|---|---|---|
| F1 | `split_holdout.csv`: 242 latih / 60 holdout. Stratifikasi berdasarkan jumlah segmen dan ada/tidaknya Gama. Seed 42. Pasangan duplikat di sisi yang sama. | dibuat |
| F2 | `val_mirip_uji/` + anotasinya: 60 holdout dirusak, 15 kolase 2×2, 6 CutMix (±80 gambar), seed tetap. Juga salinan 60 holdout bersih. Sertakan gambar kecil (sisi ≤ 800) dan gambar sangat lebar (crop panorama) agar mirip data uji. | dibuat |
| F3 | `korupsi.py`: fungsi pengrusakan bersama (bagian 5) | dibuat |
| F4 | `kode_inti_task4.py` v2 | **selesai dan teruji** |
| F5 | Format kandidat bersama (di bawah) | ditentukan |

**Format kandidat F5** (dibuat untuk `val_mirip_uji` dan gambar uji):
- `kandidat_<model>_<split>.jsonl`: satu baris per gambar, dibuat dengan `kandidat_ke_json`. Isinya kandidat **benda** (category_id 2–4), skor ≥ 0,05, mask RLE di ukuran asli, boleh tumpang tindih.
- `alfa_<model>_<split>/<image_id>.png`: peta probabilitas Alfa dari `simpan_alfa_png` (uint8, sisi panjang 1536). Ukurannya diubah otomatis saat dirakit.

Aturan anti-bug:
- Indeks kelas model 0–3 → `category_id` 1–4.
- `size` RLE selalu [tinggi, lebar].
- Gambar tanpa segmen ditulis `[]`.

---

## 5. Augmentasi pengrusakan (`korupsi.py`)

- Library: `albumentations==2.0.8` (pin versi ini), atau torchvision v2 + OpenCV.
- 20% sampel dibiarkan bersih; sisanya terkena 1–3 pengrusakan.

| Pengrusakan | Peluang latih | Parameter awal |
|---|---|---|
| Tint, saturasi, hue | 0,7 | hue ±30, saturasi +20 s.d. +80; tint = grayscale × warna acak |
| Gelap, kontras rendah, bagian terang terpotong | 0,5 | kecerahan −0,45 s.d. +0,1; kontras −0,5 s.d. 0; gamma 1–2 |
| Noise Gaussian | 0,45 | σ 5–50 (skala 0–255) |
| Blur (Gaussian, gerak, zoom, defocus) | 0,4 | kernel 7–41; panjang gerak 15–60 |
| Kolase 2×2, titik potong acak | 0,2 | keluaran 1024×1024; potong di 25–75%; **total segmen ≤ 250** |
| CutMix | 0,1 | 10–35% luas |
| Rotasi 90/180/270 | 0,35 | — |
| Flip horizontal | 0,5 | — |
| Rotasi kecil, perspektif, distorsi lensa | 0,15 | ±15° |
| Penghalang tempelan, bayangan gelap | 0,15 | 1–3 tempelan, 3–15% luas |
| Bayangan ganda (blend) | 0,05 | alpha 0,15–0,35 |
| Downscale, kompresi JPEG | 0,2 | skala 0,3–0,6; kualitas 20–60 |
| Crop panorama (rasio W/H 2,5–4,6) | 0,05 | meniru gambar uji yang sangat lebar |

Aturan label:
- **Kolase:** benda tiap kuadran tetap segmen sendiri (dipotong, yang kosong dibuang). Alfa keempat kuadran = **satu** segmen.
- **CutMix:** label di area tempelan diganti label potongan; segmen yang habis dibuang; Alfa tetap satu.
- **Penghalang dan bayangan ganda:** label tidak diubah (dugaan, belum pasti).
- **Geometris:** diterapkan ke mask dengan interpolasi nearest.

---

## 6. Pengaturan inti

### 6.1 Resolusi
- **Latih:** sisi panjang acak 1024–2048, lalu crop 640–1024 sesuai memori.
- **Inferensi:** satu gambar utuh, diperbesar/diperkecil **proporsional** ke sisi panjang target, lalu di-padding (jangan ditarik menjadi kotak):
  - A: 1536; B: 2048; C: setinggi resolusi yang muat.
  - Bandingkan 1280 / 1536 / 2048 di `val_mirip_uji`.
- **Gambar kecil** (53 gambar uji ≤ 800 px) dan **kolase** 1024 ikut diperbesar ke sisi target. Ini justru membantu objek kecil.
- **Gambar sangat lebar** (rasio > 2,5): pakai sisi **pendek** minimal ±640 supaya objeknya tidak terlalu kecil.
- **Tiling hanya eksperimen** (bagian 8), bukan wajib.

### 6.2 Tuning ambang PQ
- Menambah satu segmen selalu menambah penyebut PQ sebesar 0,5, benar atau salah.
- Segmen layak dipertahankan jika (peluang benar × IoU) > (PQ kelas ÷ 2). Dengan PQ ±0,4, kandidat berskor ±0,3 sering masih menguntungkan.
- Grid search di `val_mirip_uji` untuk:
  - `ambang_skor` per kelas (untuk Alfa: ambang probabilitas piksel),
  - `ambang_sisa`,
  - `luas_minimum` per kelas.
- Hitung PQ versi dataset **dan** per gambar. Pilih ambang yang stabil di keduanya, bukan puncak tunggal yang sempit.
- Selisih < 0,01 pada ±80 gambar validasi masih bisa kebetulan.
- Simpan hasilnya ke `ambang.json`.

---

## 7. Resep tiga pipeline

### 7.1 Pipeline A: Mask2Former Swin-L (ADE20K panoptic), di Colab L4
- Checkpoint: `facebook/mask2former-swin-large-ade-panoptic`.
- **Warm-start query:**
  - Muat dengan `num_labels=4` dan `ignore_mismatched_sizes=True`, tetapi **tanpa mengubah** `num_queries`. Dengan begitu hanya classification head yang direset.
  - Cek `model.config.num_queries`.
  - Perbesar `queries_embedder` dan `queries_features` ke 250–300: isi dengan salinan berulang dari query pretrained + noise Gaussian (std 0,01). Lalu set `config.num_queries`.
- **Latih:** crop 768–896, batch 1, akumulasi gradien 4–8, AMP fp16, `gradient_checkpointing_enable()`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Optimizer:** AdamW lr 1e-4 (backbone 1e-5), weight decay 0,05, warmup 500, poly, clip gradien. Total 6.000–10.000 iterasi; evaluasi `val_mirip_uji` tiap 1.000 iterasi. Pakai EMA bobot.
- **Kandidat F5:**
  - Benda: tiap query → kelas = argmax kelas 2–4 (tanpa no-object), skor = peluang kelas × rata-rata sigmoid mask di dalam mask, mask = sigmoid > 0,5.
  - Alfa: `alfa_dari_mask2former(class_logits, mask_logits)`, yang menggabungkan **semua** query.
- Jika di T4: crop 640 dan batch 1. Kalau masih kehabisan memori, pindah ke resep B.

### 7.2 Pipeline B: Mask2Former Swin-B (COCO panoptic), resolusi tinggi
- Checkpoint: `facebook/mask2former-swin-base-coco-panoptic` atau versi IN21k (cek ketersediaannya).
- Kode **sama dengan A**; bedanya hanya konfigurasi: crop 1024, inferensi 2048, query 300.
- Fokus pada objek kecil (Delta, Beta).
- Perbedaan dari A (pretrained COCO vs ADE, Swin-B vs Swin-L, resolusi) memberi keragaman untuk ensemble tanpa menambah risiko kode baru.

### 7.3 Pipeline C: RF-DETR-Seg (benda) + model Alfa bersama
- **RF-DETR-Seg L/XL** (`rfdetr`, Apache-2.0), **hanya kelas 2, 3, 4**, data format COCO poligon (`cv2.findContours`; satu segmen boleh banyak poligon).
- Augmentasi bawaannya terbatas, jadi buat **dataset offline** yang sudah dirusak: tiap gambar latih 3–4 versi + ±150 kolase + ±50 CutMix (pakai `korupsi.py`).
- Naikkan `resolution` sebesar yang muat (ikuti aturan kelipatan di dokumentasi `rfdetr`), dan batas deteksi ≥ 300.
- **Model Alfa bersama:**
  - UPerNet atau DeepLabV3+ dari `segmentation_models_pytorch`, encoder ConvNeXt/ResNet-50 (bobot ImageNet dari timm).
  - Tugas biner Alfa vs bukan-Alfa, dilatih dengan augmentasi yang sama, input sisi panjang 1024–1536.
  - Keluaran: PNG probabilitas lewat `simpan_alfa_png`.
  - Model ini relatif cepat dilatih; hasilnya boleh dipakai A dan B saat ensemble.

---

## 8. Ensemble, TTA, latih final, dan tambahan

1. **Bandingkan:** PQ dataset & per gambar, per kelas, di `val_mirip_uji` dan holdout bersih.
2. **Latih final:** model terbaik dilatih ulang di 302 gambar dengan iterasi sama + EMA. Simpan juga checkpoint split 80% sebagai cadangan. **Tidak ada k-fold** (kuota GPU tidak cukup).
3. **TTA:** flip horizontal dulu. Rotasi 90/180/270 dan multi-skala hanya jika validasi naik, karena inferensinya 4× lebih lama dan mask harus diputar balik sebelum digabung.
4. **Ensemble** dengan `kode_inti_task4.py`:
   ```python
   kandidat = gabung_kandidat([kand_A, kand_B, kand_C], bobot=[...], iou_min=0.55)
   alfa = gabung_alfa([alfa_A, alfa_B, alfa_SMP], H, W, bobot=[...])
   peta, info = rakit_panoptic(kandidat, alfa, H, W, ambang_skor, ambang_sisa, luas_minimum)
   ```
   Hasil TTA diperlakukan sebagai "model" tambahan. Ensemble hanya dipakai jika PQ `val_mirip_uji` naik ≥ 0,01 dari model tunggal terbaik.
5. **Tambahan jika ada waktu:**
   - Tiling: hanya untuk gambar yang objeknya sangat kecil. Prediksi yang menyentuh batas dalam tile dibuang, lalu digabung dengan `gabung_kandidat`. Pakai hanya jika validasi naik.
   - Denoise saat inferensi untuk gambar bernoise, hanya jika validasi naik.
   - Pseudo-label uji dengan ambang otomatis, hanya jika validasi naik.
   - Pemetaan zero-shot ADE20K untuk Write-Up (bukan submission).

---

## 9. Yang keliru atau tidak dipakai di strategi ini

### 9.1 Klaim yang keliru
| Klaim | Sumber | Yang benar |
|---|---|---|
| "`kode_inti_task4.py` belum ada di folder lokal" | v3 | Sudah ada sejak 16.41 dan teruji. Sekarang versi 2. |
| Antarmuka `rakit_panoptic(kandidat_thing, peta_alfa_prob, ...)` dan `cek_submission` → `(ok, laporan)` | v3 | Saat v3 ditulis, kodenya belum begitu. **Sekarang sudah disesuaikan** (versi 2). |
| "106 gambar uji > 2048 px, jadi wajib inferensi bertile" | v3, review | Data latih juga punya 97 gambar > 2048 px. Setelah di-resize, yang menentukan adalah ukuran objek **relatif**, bukan jumlah piksel asli. |
| "Inferensi Swin-L 2048 di T4 berisiko besar kehabisan memori" | v3 | Berlebihan. Risiko besar ada di training; inferensi fp16 tanpa gradien jauh lebih ringan. Coba dulu. |
| "Checkpoint ADE20K dan COCO hanya punya 100 query" | v3 | Default HF memang 100, tetapi checkpoint ADE panoptic belum dipastikan. Cek `config.num_queries`. Resep warm-start tetap benar. |
| "rfdetr-sem berlisensi PML 1.0" | v3 | Belum terverifikasi. Yang diketahui: model **deteksi** RF-DETR XL/2XL berbasis DINOv3 berlisensi PML 1.0; model **Seg** Apache-2.0. |
| "Duplikat `train_6f25...`/`train_9db8...` adalah foto yang sama" | strategi Claude | Piksel mentahnya berbeda (kemungkinan dibalik/diputar; hash cocok setelah transformasi). Tetap ditaruh di sisi split yang sama. |
| Beta multi-potongan 23,2% | review | Hanya dari sampel 60 gambar. Dari 302 gambar: 32%. |
| Saturasi latih 32,8%, kontras 4,6% / 16,5%, noise latih 0,3% | review | Bukan salah; ambangnya berbeda. Kesimpulannya sama. |

### 9.2 Usulan yang tidak dipakai
| Usulan | Sumber | Alasan tidak dipakai |
|---|---|---|
| Pipeline B = Cascade Mask R-CNN (Detectron2/MMDet) | v3 | Instalasi di Kaggle sering memakan berjam-jam; NMS membuang objek asli karena 86,5% Beta saling menempel; waktu tinggal ±2 hari. Keragaman sudah didapat dari Pipeline C. (Jika ada waktu lebih: `torchvision` Mask R-CNN v2, batas deteksi 450, ambang NMS ±0,7.) |
| Cabang Alfa SMP terpisah untuk B **dan** C | v3 | Dobel kerja. Diganti satu model Alfa bersama. |
| Inferensi bertile sebagai langkah wajib | v3, review | Memotong objek di batas tile dan memecah Alfa. Dijadikan eksperimen opsional. |
| 2–3 fold di hari Minggu | v3 | Tidak cukup kuota GPU dan waktu. Cukup EMA + checkpoint cadangan. |
| TTA rotasi wajib | v3 | Inferensi 4× lebih lama. Hanya jika validasi naik. |
| Peta probabilitas Alfa disimpan di ukuran asli | v3 | 401 gambar bisa beberapa GB. Disimpan sisi panjang 1536, diubah ukurannya saat dirakit. |
| EoMT-L di T4 | strategi Claude, v3 | Terbukti kehabisan memori di T4 (uji tim). Tidak dipakai. |
| Alfa sebagai satu instance di RF-DETR | strategi Claude | Alfa terpecah puluhan potongan dan sangat lebar; diganti model Alfa bersama. |
| Pipeline B Swin-B dengan Alfa dari model sendiri saja | — | Tetap dipakai, tetapi saat ensemble Alfa digabung dengan model Alfa bersama. |
| Semantik + connected components untuk benda | semua | PQ Beta maksimum 0,22. |
| Mengisi piksel sisa dengan Alfa | semua | 27% piksel memang tanpa label. |

---

## 10. Jadwal dan submission (WIB)

| Waktu | Kegiatan | Submission |
|---|---|---|
| Jum 19.00–22.00 | F1–F3 dengan Claude Code; tim menyiapkan notebook latih dan men-debug dengan data bersih | — |
| Jum 22.00 – Sab 07.00 | Run pertama A, B, C (dengan pengrusakan) + model Alfa bersama | 1–2: baseline tercepat (uji format) |
| Sab 07.00–14.00 | Nilai di `val_mirip_uji`, tuning ambang | — |
| Sab 14.00–22.00 | Perbaikan: resolusi, jumlah query, kekuatan augmentasi | 2: model tunggal terbaik |
| Sab 22.00 – Min 09.00 | Latih final di 302 gambar (EMA) untuk 1–2 model terbaik; simpan kandidat F5 data uji | — |
| Min 09.00–18.00 | Ensemble + TTA di validasi; `cek_submission` | 2: kandidat final (sebelum ±18.00) |
| Min 18.00–23.59 | Pilih 2 submission final; notebook inferensi, bobot, `ambang.json`, tabel lisensi, Write-Up | tutup 23.59 |

---

## 11. Pertanyaan untuk panitia
- PQ dihitung per dataset atau per gambar?
- Label di bawah penghalang tempelan diubah atau tidak?
- Tenggat dan cara menyerahkan notebook, bobot, dan Write-Up?

---

## 12. Lampiran: antarmuka `kode_inti_task4.py` v2

```python
from kode_inti_task4 import (baca_gambar, alfa_dari_mask2former, rakit_panoptic, peta_ke_segmen,
                             gabung_kandidat, gabung_alfa, kandidat_ke_json, json_ke_kandidat,
                             simpan_alfa_png, muat_alfa_png, statistik_pq_gambar, skor_pq, cek_submission)

img = baca_gambar(path)                          # RGB, orientasi mentah
kandidat_thing = [...]                           # dict(category_id 2..4, score, mask bool H x W)
peta_alfa_prob = muat_alfa_png(path_png)         # uint8/float, ukuran apa pun (diubah otomatis)

peta, info_kelas = rakit_panoptic(kandidat_thing, peta_alfa_prob, H, W,
                                  ambang_skor={1: 0.5, 2: 0.35, 3: 0.4, 4: 0.3},
                                  ambang_sisa=0.4,
                                  luas_minimum={1: 100, 2: 16, 3: 16, 4: 16})
segments = peta_ke_segmen(peta, info_kelas)      # json.dumps(segments, separators=(",", ":"))

hasil = skor_pq([statistik_pq_gambar(segments_acuan, segments, H, W)])

ok, laporan = cek_submission("submission.csv", "dataset/sample_submission.csv", "dataset/test/images")
```

Checklist penyerahan:
- Notebook inferensi berjalan tanpa latih ulang.
- Bobot (.pt / .pth / format lain yang bisa dimuat) + `ambang.json`.
- Dependensi beserta versi; tabel sumber, versi, lisensi, dan modifikasi bobot pretrained.
- Write-Up: hipotesis kelas, buktinya, dan dampaknya pada desain model.
