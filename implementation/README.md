# Implementasi Penelitian OPG

Folder ini disediakan untuk kode eksperimen skripsi klasifikasi jenis kelamin dari radiograf panoramik gigi dewasa menggunakan EfficientNet-B4.

Status saat ini: **perencanaan**. Belum ada CLI atau program pelatihan baru di folder ini. Rencana lengkap tersedia pada [Rencana Bab V](../docs/project/RENCANA_BAB5_IMPLEMENTASI.md).

## Susunan yang dipakai

- `configs/`: konfigurasi YAML. [experiment_draft.yaml](configs/experiment_draft.yaml) memuat acuan data, split, seed, nilai awal, dan keputusan yang masih terbuka.
- `src/opg/`: lokasi kode ketika implementasi dimulai.
- `tests/`: pemeriksaan data, model, checkpoint, evaluator, dan Grad-CAM.
- `outputs/`: keluaran lokal percobaan, checkpoint, prediksi, dan visualisasi; diabaikan Git.

Dataset dibaca dari `../dataset_filtered_final/` dengan jalur yang diselesaikan terhadap akar repo. Pembagian dibaca dari manifest yang sudah dibekukan pada `docs/project/assets/adult_split_20260929/`. Semua kode eksperimen baru ditaruh di folder ini; utilitas arsip/dokumen yang sudah ada tetap berada di `scripts/`.

## Konfigurasi

YAML draf memisahkan nilai yang telah ditetapkan dari nilai awal yang perlu dikunci sebelum pencarian. Nilai `null` menyatakan keputusan yang belum selesai, bukan izin memakai nilai bawaan pustaka secara diam-diam. Pengaturan sumber, seed, praproses, pelatihan, dan pengujian harus dapat ditelusuri dari konfigurasi efektif setiap run.

Setelah uji teknis selesai, siapkan `configs/experiment_frozen.yaml` dan catat semua keputusan operasional. Perintah eksekusi ditambahkan setelah CLI tersedia. Penyusunan rencana ini belum menjalankan pelatihan, tuning, atau evaluasi data uji.
