# Implementasi Penelitian OPG

Folder ini disediakan untuk kode eksperimen skripsi klasifikasi jenis kelamin dari radiograf panoramik gigi dewasa menggunakan EfficientNet-B4.

Status saat ini: **tahap A–B telah diimplementasikan**: validasi konfigurasi dan manifest, pemuat data, transformasi, seed, EfficientNet-B4 biner, serta satu langkah propagasi maju/mundur dan Adam. Tersedia CLI `validate` dan `preflight`. Rencana lengkap tersedia pada [Rencana Bab V](../docs/project/RENCANA_BAB5_IMPLEMENTASI.md).

## Susunan yang dipakai

- `configs/`: [experiment_draft.yaml](configs/experiment_draft.yaml) berisi rancangan; [preflight.yaml](configs/preflight.yaml) mewarisi rancangan dan melengkapi setelan untuk uji teknis.
- `src/opg/`: validator, audit manifest, Dataset/DataLoader, transformasi, model, seed, langkah pelatihan, checkpoint, dan CLI.
- `tests/`: pemeriksaan konfigurasi, integritas pembagian, transformasi, model, gradien, dan checkpoint/RNG.
- `outputs/`: keluaran lokal percobaan, checkpoint, prediksi, dan visualisasi; diabaikan Git.

Dataset dibaca dari `../dataset_filtered_final/` dengan jalur yang diselesaikan terhadap akar repo. Pembagian dibaca dari manifest yang sudah dibekukan pada `docs/project/assets/adult_split_20260929/`. Semua kode eksperimen baru ditaruh di folder ini; utilitas arsip/dokumen yang sudah ada tetap berada di `scripts/`.

## Konfigurasi

YAML draf memisahkan nilai yang telah ditetapkan dari nilai awal yang perlu dikunci sebelum pencarian. Nilai `null` menyatakan keputusan yang belum selesai, bukan izin memakai nilai bawaan pustaka secara diam-diam. Pengaturan sumber, seed, praproses, pelatihan, dan pengujian harus dapat ditelusuri dari konfigurasi efektif setiap run.

`preflight.yaml` menggunakan bobot `EfficientNet_B4_Weights.IMAGENET1K_V1`, padding hitam, interpolasi bicubic, dan statistik normalisasi bobot tersebut. Augmentasi awal berupa rotasi maksimum 5°, translasi maksimum 3%, perubahan kecerahan/kontras 0,9–1,1, masing-masing dengan peluang 0,5. Nilai ini khusus uji teknis dan masih dapat ditinjau dari contoh bagian latih sebelum konfigurasi eksperimen dibekukan.

Pengaturan YAML mendukung `extends` relatif dan penggabungan bertingkat. Kunci ganda, kunci yang tidak dikenal, label/skenario/seed yang menyimpang dari protokol, serta nilai operasional yang tidak sah ditolak. `validate` menerima draf; `preflight` memerlukan nilai konkret untuk komponen yang dijalankan. Validator tahap eksperimen memerlukan status beku, izin eksekusi, dan keputusan terbuka yang sudah selesai. CLI eksperimen penuh belum disediakan.

## Pemasangan lokal untuk pemeriksaan CPU

Dari akar repo:

```bash
python3 -m venv implementation/.venv
implementation/.venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu'
implementation/.venv/bin/pip install --no-cache-dir -e implementation
```

Pasangan ini telah dipakai untuk verifikasi CPU. Paket versi CPU tidak digunakan untuk menentukan kemampuan GPU. Lingkungan pada server L40 harus mempunyai build PyTorch/CUDA yang sesuai perangkat, dan versi aktualnya dicatat sebelum eksperimen. Identitas bobot serta statistik normalisasi mengacu pada [dokumentasi resmi EfficientNet-B4](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b4.html).

## Perintah yang tersedia

```bash
# YAML, metadata, hash manifest, kelompok, hitungan, dan keberadaan citra.
implementation/.venv/bin/python -m opg validate

# Juga cocokkan SHA-256 seluruh 1.573 berkas citra sumber.
implementation/.venv/bin/python -m opg validate --verify-images

# Satu batch latih, ukuran input asli rancangan 380 × 380.
implementation/.venv/bin/python -m opg preflight --source fkg_ub --device cpu --batch-size 1
implementation/.venv/bin/python -m opg preflight --source iium --device cpu --batch-size 1

# Unit/integration checks; memakai data sintetis dan audit berkas beku.
implementation/.venv/bin/python -m unittest discover -s implementation/tests -v
```

`preflight` memulai ulang proses bila diperlukan agar `PYTHONHASHSEED` dan pengaturan cuBLAS telah berlaku sebelum impor PyTorch. Data yang dimuat hanya bagian latih dari sumber yang disebutkan. Bobot ImageNet diunduh saat penggunaan pertama ke `outputs/weights_cache/`; opsi `--random-init` tersedia untuk pemeriksaan offline dan dicatat sebagai inisialisasi acak pada laporan.

Setiap preflight membuat direktori baru `outputs/preflight/<run_id>/` berisi konfigurasi efektif dan `report.json`, termasuk identitas kode, lingkungan, bobot, sumber/seed, dimensi tensor, BCE, gradien, dan status pembaruan kepala. Bobot hasil satu langkah ini merupakan keluaran diagnostik, bukan model final penelitian. Konfigurasi dan dataset asal tidak ditimpa.

Tambahkan `--check-checkpoint` untuk memeriksa penyimpanan/pemuatan ulang model dan Adam pada batch yang sama. Pemeriksaan ini memerlukan ruang sementara sekitar ukuran bobot beserta dua momen Adam; CLI menolak bila ruang kurang. Berkas checkpoint sementara dibersihkan setelah pemeriksaan. Pengujian checkpoint/RNG juga tersedia pada jaringan sintetis kecil dalam unit test.

Pada server GPU, perintah preflight yang sama dapat memakai `--device cuda --batch-size 8`, lalu ukuran 16 dan 32 sesuai kapasitas. Tahap awal ini memakai float32; uji AMP dan pelatihan multi-epoch belum diimplementasikan. Pemilihan batch final menggunakan catatan kedua sumber sebelum pencarian hiperparameter dimulai.

## Tahap berikutnya

Setelah uji teknis GPU, lengkapi `configs/experiment_frozen.yaml`, lalu implementasikan pelatihan per epoch, pemilihan checkpoint, pencarian, dan pelatihan final. Evaluator E1–E4, penggabungan hasil, dan Grad-CAM mengikuti setelah komponen tersebut siap. Prediksi data uji belum dibuka oleh dua perintah saat ini.
