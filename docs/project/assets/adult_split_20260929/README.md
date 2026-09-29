# Pembagian data OPG dewasa yang dibekukan

`split_manifest.csv` adalah penetapan satu kali atas 1.573 citra rilis dewasa `v1.1.0-20260923`. Kolomnya berisi ID samaran, sumber, label, kelompok pembagian, bagian (`train`, `val`, `test`), dan SHA-256 citra; tidak ada citra atau tanggal lahir. `split_summary.json` mencatat hitungan, seed, algoritme, dan hash kedua manifest. `gradcam_examples.csv` mengunci dua citra uji per sumber dan kelas sebelum prediksi dilihat; SHA-256 daftar pilihan ini `3a9fb73859187e5558fcf7b4998c6c33d3b046ee50991ed8843398372d98ee60`. Berkas-berkas ini bukan hasil pelatihan.

| Sumber | Latih perempuan/laki-laki | Validasi perempuan/laki-laki | Uji perempuan/laki-laki |
| --- | --- | --- | --- |
| FKG UB | 137/82 | 29/18 | 29/18 |
| IIUM | 562/320 | 120/69 | 120/69 |

Stratifikasi dilakukan **menurut sumber dan label pada tingkat kelompok**, bukan acak per citra. Ke-1.505 `split_group_id` utuh di satu bagian. Tidak ada kelompok dengan campuran sumber atau label pada manifest ini. **Kuota bilangan bulat hasil pembulatan** target 70/15/15 tercapai persis pada setiap strata; persentase riilnya dapat sedikit berbeda akibat pembulatan. Hal ini bukan jaminan umum untuk dataset lain. Tidak ada kelompok yang melintasi sumber pada manifest saat pembekuan. `split_group_id` konservatif, bukan bukti bahwa semua pasien unik telah diidentifikasi.

Pembagian ini dipakai bersama oleh *baseline*, pencarian hiperparameter, dan tiga *seed* final. Data uji FKG UB identik untuk E1 dan E4; data uji IIUM identik untuk E2 dan E3. Pengembangan model FKG UB hanya memakai latih/validasi FKG UB, demikian pula IIUM. Jangan mengubah atau memilih ulang pembagian setelah melihat prediksi/skor. Jika daftar citra, kelompok, label, atau keputusan QC berubah, buat versi split baru dan laporkan alasannya; pembangkit menolak manifest input dengan hash yang berubah dan menolak menimpa output yang berbeda.

Reproduksi dari akar repo:

```bash
python3 scripts/freeze_adult_split.py
python3 scripts/freeze_gradcam_examples.py
```

Seed pembagian `20260929`; seed pencarian `8128`; seed pelatihan final `1103`, `2207`, `3301`. Nilai ini ditetapkan sebelum pelatihan dan tidak dipilih berdasarkan kinerja. Aturan pengendalian sumber acak saat pelatihan dijelaskan di [protokol eksperimen](../../PROTOKOL_SPLIT_DAN_SEED_20260929.md).
