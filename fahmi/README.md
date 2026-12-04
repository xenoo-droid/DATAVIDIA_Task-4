# fahmi/: Pipeline C (RF-DETR-Seg + model Alfa bersama)

Pekerjaan khusus Pipeline C (strategi bagian 7.3). File bersama ada di akar repo dan diimpor dengan:

```python
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
```

## Daftar file

| File | Isi | Status |
|---|---|---|
| `c_siapkan_coco.py` | membuat dataset COCO poligon kelas Beta/Gama/Delta (category_id 0/1/2 = kelas kompetisi 2/3/4) dari sisi train `split_holdout.csv` (242 gambar × versi bersih + rusak = 726) dan valid (60 holdout). Hasilnya diunggah sebagai Kaggle Dataset `task4-coco-c` | ✅ dijalankan di laptop |
| `c_rfdetr_kaggle.ipynb` | notebook Kaggle pelatihan RF-DETR-Seg 2XL (`rfdetr==1.13.0`, Apache-2.0). Satu-satunya sel yang diubah: sel pengaturan. `MODE_UJI=True` untuk uji singkat (detik/iterasi, VRAM, saran EPOCH), `False` untuk latihan penuh. Ada penghenti rapi sebelum batas sesi 12 jam dan dukungan lanjut sesi (`RESUME_DARI`) | ✅ uji lolos, latihan penuh berikutnya |
| `c_rfdetr_kaggle_cadangan_v1.ipynb` | cadangan lokal sebelum perbaikan; tidak masuk repo (`*_cadangan*` di `.gitignore`) | lokal saja |
| `kernel-metadata.json` | pengaturan Kaggle untuk notebook di atas (id `fahmidzul/task4-c-rfdetr`, GPU T4, internet, input `task4-coco-c`) | ✅ |
| `c_alfa.py` | melatih model Alfa bersama (SMP UPerNet/DeepLabV3+, bobot ImageNet, biner Alfa vs bukan-Alfa) di laptop | belum |
| `c_inferensi.py` | membuat `kandidat_rfdetr_<split>.jsonl` dan `alfa_smp_<split>/` dalam format F5 | belum |
| `c_tuning.py` | mencari ambang `rakit_panoptic` yang memaksimalkan PQ di `val_mirip_uji` | belum |
| `c_buat_submission.py` | membuat CSV submission Pipeline C lalu mengeceknya dengan `cek_submission` (tidak mengirim ke Kaggle) | belum |
| `gabung_ensemble.py` | menggabungkan kandidat dan Alfa dari pipeline A, B, dan C (`gabung_kandidat`, `gabung_alfa`, `rakit_panoptic`) | belum |
| `ambang_C.json` | ambang terbaik hasil `c_tuning.py` | belum |
| `notebook_model_C.ipynb`, `notebook_submission_C.ipynb` | dua notebook penyerahan sesuai aturan panitia (model reproducible; submission tanpa melatih ulang) | belum |

## Pengaturan latihan RF-DETR saat ini

Hasil uji di T4 (768 px, batch 1): 0,63 detik/iterasi, VRAM puncak 5,6 GB dari 14,6 GB.
Batch 2 + multi-scale (888 px) sempat kehabisan VRAM (OOM), jadi dipakai:

| Pengaturan | Nilai | Alasan |
|---|---|---|
| `MODEL` | `RFDETRSeg2XLarge` | model Seg terbesar berlisensi Apache-2.0 |
| `RESOLUSI` | 864 | 21% Delta < 16 px pada 768 px; resolusi dinaikkan untuk objek kecil |
| `BATCH` × `GRAD_ACCUM` | 1 × 16 | batch efektif 16, hemat VRAM |
| `MULTI_SCALE` | False | skala 888 px penyebab OOM |
| `GRADIENT_CHECKPOINTING` | True | hemat VRAM |
| `EPOCH` | 40 | perkiraan ±7,3 jam dalam satu sesi |
| `NUM_QUERIES` / `NUM_SELECT` | 300 / 300 | hanya 6 dari 726 gambar latih punya > 300 objek |
