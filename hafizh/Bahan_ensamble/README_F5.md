# Bahan Ensemble Tim (Format F5 — `kode_inti_task4.py`)

Untuk menggabungkan prediksi lintas-pipeline (**Hafizh / Pipeline A**, **Seno / Pipeline B**, **Fahmi / Pipeline C**), masing-masing cukup menaruh 2 hasil inferensi **401 gambar `test/`** ke folder ini:

1. `kandidat_<nama>.jsonl` (hasil `kandidat_ke_json(image_id, kandidat_thing)`)
2. `alfa_<nama>/` berisi `401` file `<image_id>.png` (hasil `simpan_alfa_png(...)`)

Contoh struktur saat siap digabung:
```text
Bahan_ensamble/
├── kandidat_hafizh.jsonl
├── alfa_hafizh/
├── kandidat_seno.jsonl
├── alfa_seno/
├── kandidat_fahmi.jsonl
├── alfa_fahmi/
└── ensemble_tim.py
```

Setelah file terkumpul, jalankan:
```bash
python ensemble_tim.py
```
Script otomatis menggabungkan seluruh model yang tersedia di folder ini, memvalidasi dengan `cek_submission`, dan menyimpan `submission_ensemble_tim.csv`.
