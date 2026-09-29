# Protokol pembagian data dan seed — 29 September 2026

Dokumen implementasi penelitian; bukan hasil eksperimen.

## Keputusan pembagian yang dibekukan

Dataset acuan adalah 1.573 citra OPG usia ≥18,0 tahun pada rilis dewasa `v1.1.0-20260923`. Hash SHA-256 `freeze_manifest.csv` adalah `d0cdadf3f8ff3c9d316f362a3048f81fc0ae44ee3b43dc401c1da9796ad3`. Seluruh berkas citra sumber tetap utuh. Berkas pembagian dan audit ada pada [folder split](assets/adult_split_20260929/README.md); hash CSV split tercatat dalam `split_summary.json`.

**Stratifikasi diperlukan** karena jumlah perempuan dan laki-laki tidak sama pada masing-masing sumber, terutama FKG UB. Namun stratifikasi dilakukan atas gabungan kategori `sumber × label` **dengan `split_group_id` sebagai unit tak terpisah**, bukan membagi citra satu per satu. Ini mempertahankan keterwakilan kedua kelas pada setiap bagian sekaligus mengurangi peluang foto terkait masuk ke train dan test. Pengelompokan konservatif tidak membuktikan keunikan pasien sempurna; jika bukti hubungan baru ditemukan, status split harus ditinjau sebelum eksperimen, bukan diperbaiki setelah melihat skor. [Dokumentasi resmi StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) menjelaskan prinsip mempertahankan kelompok sambil menjaga proporsi kelas; implementasi proyek memakai algoritme deterministik tersendiri untuk target 70/15/15 yang tetap.

Aturan algoritme: hitung target 70/15/15 pada tiap strata dengan pembulatan *largest remainder*; urutkan kelompok dengan SHA-256 dari seed, sumber, label, dan ID kelompok; pilih subset kelompok tepat untuk test, lalu validasi, dengan subset-sum; sisanya menjadi latih. Tidak memakai label data uji untuk memilih model atau mengubah pembagian. Pada manifest saat ini target tepat tercapai untuk semua strata. Jika target tak mungkin dicapai tanpa memecah kelompok, skrip berhenti daripada diam-diam melanggar kelompok. Hash input dan output mengunci identitas data serta penetapan subset.

| Sumber | Latih (P/L) | Validasi (P/L) | Uji (P/L) | Total |
| --- | ---: | ---: | ---: | ---: |
| FKG UB | 137/82 | 29/18 | 29/18 | 313 |
| IIUM | 562/320 | 120/69 | 120/69 | 1.260 |

FKG UB mempunyai 219 latih, 47 validasi, 47 uji; IIUM mempunyai 882 latih, 189 validasi, 189 uji. Kedua sumber mempunyai bagian uji tetap. E1 dan E4 memakai **47 citra uji FKG UB yang sama**, sedangkan E2 dan E3 memakai **189 citra uji IIUM yang sama**. Model dari satu sumber tidak melihat validasi/test sumber tujuan selama pemilihan bobot, hiperparameter, atau ambang. Transformasi data uji hanya deterministik. Dataset tidak diubah atau diunggah ulang hanya karena membuat split.

## Semua sumber acak yang ditetapkan

| Fungsi | Seed atau aturan |
| --- | --- |
| Urutan pembagian kelompok | `20260929`, terenkode dalam SHA-256; dipakai satu kali |
| Pencarian hiperparameter | `8128`, sama untuk kandidat dan kedua sumber |
| Pelatihan final | `1103`, `2207`, `3301`, sama untuk *baseline* dan konfigurasi terpilih pada kedua sumber |
| Pemilihan delapan contoh Grad-CAM | Urutan SHA-256 identitas sumber dan ID citra pada test; dua per sumber dan kelas, dikunci di `gradcam_examples.csv`, **bukan** pemilihan berdasar prediksi |
| Inisialisasi, *shuffle*, augmentasi, *dropout*, *stochastic depth* | Dikendalikan oleh seed pencarian/final yang berlaku untuk run tersebut |
| Pekerja DataLoader | Diturunkan dari `torch.initial_seed()`, lalu digunakan untuk NumPy dan Python pada tiap pekerja |

Untuk setiap run, proses Python baru diluncurkan dengan `PYTHONHASHSEED=<seed_run>` dan `CUBLAS_WORKSPACE_CONFIG=:4096:8` **sebelum mengimpor PyTorch atau menginisialisasi CUDA**. Setelah itu panggil `configure_run(seed_run)` dari [skrip pengaturan seed](../../scripts/reproducibility.py) sebelum membuat model, transformasi acak, pengoptimasi, dan DataLoader. Fungsi ini menetapkan seed Python, NumPy, PyTorch CPU, dan semua perangkat CUDA; menonaktifkan benchmark cuDNN; menyalakan algoritme deterministik; serta menyediakan `torch.Generator` untuk DataLoader. Teruskan `seed_worker` sebagai `worker_init_fn`. Kondisi RNG dan generator perlu disimpan bersama *checkpoint* bila pelatihan akan dilanjutkan di tengah run.

Pedoman itu mengikuti [catatan reproduksibilitas resmi PyTorch](https://docs.pytorch.org/docs/2.14/notes/randomness.html). Seed yang sama **tidak menjamin bit-identical** lintas versi PyTorch/CUDA/cuDNN, perangkat keras, atau operasi yang tidak mendukung mode deterministik. Jika suatu operasi gagal dalam mode deterministik, dokumentasikan dan selesaikan sebelum eksperimen pembanding; jangan menonaktifkan mode tersebut diam-diam. Versi perangkat lunak, CUDA, bobot pralatih, GPU, pengaturan presisi, serta hash split harus ikut dicatat pada Bab V/log run.

## Gerbang sebelum pelatihan

Split dan seed sekarang dibekukan; ini **bukan** berarti pelatihan telah dimulai. Nilai final *batch size*, batas *epoch*, *patience*, augmentasi, ruang/urutan pencarian, kebijakan run gagal, versi Torchvision/bobot, dan aturan serialisasi *checkpoint* masih harus ditetapkan sebelum baseline/tuning. Test tetap tertutup sampai keputusan pengembangan kedua sumber selesai. Jangan membuat ulang split karena hasil model kurang baik. Setiap perubahan data/kelompok/pembagian sesudah pembekuan wajib versi baru, alasan, dan penyelarasan Bab III–IV.
