# Catatan Hasil Submission Pipeline B untuk Ensemble Tim

Pipeline B (Mask2Former Swin-B pretrained COCO panoptic, 300 query, full-train 302 gambar sekitar 10 ribu step dengan EMA) mendapat **PQ leaderboard 0,25009**.

**Artefak di folder `output_sub_b/`:**
- `kandidat_B_test.jsonl`: kandidat benda kelas 2 sampai 4 dengan skor minimal 0,05 dan mask RLE di ukuran asli (format F5, dibuat dengan `kandidat_ke_json`).
- `alfa_B_test/<image_id>.png`: peta probabilitas Alfa dengan sisi panjang 1536 (dibuat dengan `simpan_alfa_png`).

**Catatan untuk blending:**
1. B dilatih di semua 302 gambar, termasuk 60 gambar holdout yang menjadi sumber `val_mirip_uji`. Bobot B tidak boleh di-tuning di `val_mirip_uji` karena skornya bocor (terlalu bagus). Bobot B ditetapkan, tidak ikut grid search.
2. Kandidat B masih mentah, belum disaring ambang. Ambang `rakit_panoptic` setelah penggabungan memakai ambang hasil tuning C, bukan ambang default B.
3. Usulan bobot awal berdasarkan skor leaderboard (C 0,300 dan B 0,250):
   - `gabung_kandidat([kand_C, kand_B], bobot=[0.6, 0.4], iou_min=0.55)`
   - `gabung_alfa([alfa_C, alfa_B], H, W, bobot=[0.75, 0.25])`
4. Bobot A dan C boleh di-tuning di `val_mirip_uji` asalkan A dan C dilatih tanpa 60 gambar holdout.
