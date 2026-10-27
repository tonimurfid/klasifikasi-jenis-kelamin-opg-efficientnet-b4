# Implementasi Penelitian OPG

Folder ini disediakan untuk kode eksperimen skripsi klasifikasi jenis kelamin dari radiograf panoramik gigi dewasa menggunakan EfficientNet-B4.

Status saat ini: **kode pipeline telah disiapkan** dari validasi dan pelatihan sampai tuning, evaluasi E1–E4, agregasi antar-seed, serta Grad-CAM. Pengaturan server ditinjau dan dibekukan ketika penelitian akan dijalankan. Panduan lengkap tersedia pada [RUNBOOK_GPU.md](RUNBOOK_GPU.md); struktur Bab V mengacu pada [rencana penulisan](../docs/project/RENCANA_BAB5_IMPLEMENTASI.md).

## Susunan yang dipakai

- `configs/`: YAML rancangan, preflight, dan [contoh pengaturan server](configs/server.example.yaml).
- `src/opg/`: validator, audit manifest, Dataset/DataLoader, transformasi, model, seed, trainer, pencarian, registry, evaluator, agregasi, Grad-CAM, dan CLI.
- `tests/`: pemeriksaan komponen serta alur sintetis lengkap dengan checkpoint, 24 slot evaluasi, dan 32 slot visualisasi.
- `outputs/`: keluaran lokal percobaan, checkpoint, prediksi, dan visualisasi; diabaikan Git.

## Mulai dari clone: unduh HF dan smoke test

```bash
git clone --branch codex/clean-dataset-final git@github.com:tonimurfid/skripsi.git
cd skripsi
bash implementation/scripts/bootstrap_smoke.sh
```

Script memasang `uv` bila belum tersedia, menyiapkan environment CUDA 12.4, meminta login HF bila diperlukan, mengunduh dataset privat pada commit `06aef139164433fbb7b1005cab53bb1b126725c2`, memvalidasi manifest serta hash citra, dan menjalankan satu langkah forward/backward/Adam serta round-trip checkpoint pada bagian latih masing-masing sumber. Gunakan akun HF yang memiliki akses baca. Token tidak ditulis di kode atau argumen command; login dapat menyimpannya dalam cache autentikasi HF pengguna.

Default batch diagnostik 8; gunakan `--batch-size 4` jika memori GPU tidak cukup, atau `--cpu` untuk CPU (default batch 1). Script tidak memasang driver NVIDIA. Sediakan internet dan sekitar 10 GB ruang kosong untuk paket CUDA, dataset lengkap sekitar 2 GB, bobot pralatih, serta checkpoint sementara; ini perkiraan, bukan jaminan kapasitas.

`--skip-setup` memakai environment yang sudah siap dan `--skip-download` memakai dataset lokal yang tersedia, tetapi validasi hash tetap dijalankan. Unduhan menggunakan cache HF sehingga dapat dilanjutkan dengan menjalankan ulang script. Konfigurasi server tidak diubah. Bootstrap ditolak bila konfigurasi beku atau direktori study sudah ada untuk melindungi eksperimen berjalan.

Log berada di `outputs/bootstrap/run_*/`, sedangkan JSON diagnostik berada di `outputs/preflight/<run_id>/report.json`. Tidak ada tuning, training final, evaluasi test, atau freeze konfigurasi otomatis. Smoke test satu batch bukan pengukuran performa penelitian atau jaminan batch maksimum.

Dataset dibaca dari `../dataset_filtered_final/` dengan jalur yang diselesaikan terhadap akar repo. Pembagian dibaca dari manifest yang sudah dibekukan pada `docs/project/assets/adult_split_20260929/`. Semua kode eksperimen baru ditaruh di folder ini; utilitas arsip/dokumen yang sudah ada tetap berada di `scripts/`.

## Konfigurasi

YAML draf memisahkan nilai yang telah ditetapkan dari nilai awal yang perlu dikunci sebelum pencarian. Nilai `null` menyatakan keputusan yang belum selesai, bukan izin memakai nilai bawaan pustaka secara diam-diam. Pengaturan sumber, seed, praproses, pelatihan, dan pengujian harus dapat ditelusuri dari konfigurasi efektif setiap run.

`preflight.yaml` menggunakan bobot `EfficientNet_B4_Weights.IMAGENET1K_V1`, padding hitam, interpolasi bicubic, dan statistik normalisasi bobot tersebut. Augmentasi awal berupa rotasi maksimum 5°, translasi maksimum 3%, perubahan kecerahan/kontras 0,9–1,1, masing-masing dengan peluang 0,5. Nilai ini khusus uji teknis dan masih dapat ditinjau dari contoh bagian latih sebelum konfigurasi eksperimen dibekukan.

Pengaturan YAML mendukung `extends` relatif dan penggabungan bertingkat. Kunci ganda, kunci yang tidak dikenal, label/skenario/seed yang menyimpang dari protokol, serta nilai operasional yang tidak sah ditolak. `validate` menerima draf; `preflight` memerlukan nilai konkret untuk komponen yang dijalankan. `freeze` mengunci pengaturan yang telah ditinjau dan versi perangkat lunak aktual ke YAML baru. Tahap eksperimen memerlukan konfigurasi beku tersebut.

## Pemasangan lokal untuk pemeriksaan CPU

Dari akar repo:

```bash
bash implementation/scripts/setup_uv.sh --backend cpu
# Di server GPU, gunakan --backend cu124. Default Python 3.12.
```

Script memerlukan `uv` terpasang dan hanya menyiapkan environment serta pemeriksaan perangkat, bukan menjalankan eksperimen. Detail dan batasannya tersedia pada [runbook](RUNBOOK_GPU.md#1-siapkan-lingkungan). Setelah setup, semua perintah `.venv/bin/python` di bawah tetap berlaku tanpa aktivasi environment.

Alternatif manual:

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

Pada server GPU, perintah preflight yang sama dapat memakai `--device cuda --batch-size 8`, lalu ukuran 16 dan 32 sesuai kapasitas. Pengaturan `runtime.mixed_precision` menentukan float32 atau AMP CUDA. Pemilihan batch final menggunakan catatan kedua sumber sebelum pencarian hiperparameter dimulai.

## Perintah eksperimen di server

```bash
# Tinjau server.example.yaml dan jalankan preflight terlebih dahulu.
implementation/.venv/bin/python -m opg freeze --config implementation/configs/server.example.yaml
implementation/.venv/bin/python -m opg search
implementation/.venv/bin/python -m opg train-final
implementation/.venv/bin/python -m opg evaluate
implementation/.venv/bin/python -m opg aggregate
implementation/.venv/bin/python -m opg gradcam
```

Seluruh penjelasan pengaturan server, posisi hasil, penanganan alias/percobaan gagal, dan aturan pembukaan data uji ada pada [runbook](RUNBOOK_GPU.md). Penyiapan kode dan pengujian sintetis lokal tidak menjalankan rangkaian penelitian tersebut.
