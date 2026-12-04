# fahmi/: Pipeline C (RF-DETR-Seg + model Alfa bersama)

Pekerjaan khusus Pipeline C (strategi bagian 7.3). File bersama ada di akar repo dan diimpor dengan:

```python
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
```

## Daftar file (rencana)

| File | Isi |
|---|---|
| `c_siapkan_coco.py` | membuat dataset COCO poligon kelas 2–4 (Beta, Gama, Delta) dari sisi train `split_holdout.csv`, termasuk versi rusak offline, kolase, dan CutMix dari `korupsi.py` |
| `c_latih_rfdetr.py` | melatih RF-DETR-Seg L/XL dengan resolusi tinggi dan batas deteksi ≥ 300 |
| `c_alfa_kaggle.ipynb` | notebook Kaggle untuk melatih model Alfa bersama (SMP UPerNet/DeepLabV3+, biner Alfa vs bukan-Alfa) |
| `c_inferensi.py` | membuat `kandidat_rfdetr_<split>.jsonl` dan `alfa_smp_<split>/` dalam format F5 |
| `c_tuning.py` | mencari ambang `rakit_panoptic` yang memaksimalkan PQ di `val_mirip_uji` |
| `c_buat_submission.py` | membuat CSV submission Pipeline C lalu mengeceknya dengan `cek_submission` |
| `gabung_ensemble.py` | menggabungkan kandidat dan Alfa dari pipeline A, B, dan C (`gabung_kandidat`, `gabung_alfa`, `rakit_panoptic`) |
| `ambang_C.json` | ambang terbaik hasil `c_tuning.py` |
