# Menjalankan Eksperimen Skripsi

Seluruh perintah dijalankan dari akar repo `skripsi/`. Akses server dan pemindahan dataset dilakukan oleh peneliti. Perintah di bawah menjalankan eksperimen hanya ketika dipanggil; penyiapan kode tidak otomatis memulai pelatihan penelitian.

## 1. Siapkan lingkungan

Untuk setup awal, download HF dan smoke test sekaligus, cukup jalankan `bash implementation/scripts/bootstrap_smoke.sh` setelah clone. Lihat [petunjuk quick start](README.md#mulai-dari-clone-unduh-hf-dan-smoke-test). Tahapan manual di bawah tetap tersedia untuk pengaturan eksperimen setelah smoke test selesai.

Gunakan `uv` yang sudah dipasang sesuai [panduan resmi](https://docs.astral.sh/uv/getting-started/installation/). Script berikut membuat atau memakai ulang `implementation/.venv`, memasang paket, memeriksa dependensi, dan menguji operasi kecil PyTorch/Torchvision pada perangkat. Tidak ada pelatihan, unduhan dataset, penyalinan konfigurasi, atau pembekuan otomatis.

Untuk server NVIDIA yang kompatibel dengan build CUDA 12.4:

```bash
bash implementation/scripts/setup_uv.sh --backend cu124
```

Untuk pemeriksaan CPU:

```bash
bash implementation/scripts/setup_uv.sh --backend cpu
```

Script memakai Python 3.12 sesuai environment verifikasi (NumPy yang dipatok memerlukan Python ≥3.12). Environment yang sudah ada harus memakai versi Python tersebut; script tidak menghapus atau menggantinya. CUDA yang tidak tersedia menyebabkan kegagalan, bukan perpindahan diam-diam ke CPU. Script tidak memasang driver NVIDIA atau mengonfigurasi SSH.

Versi utama dipatok ke PyTorch 2.5.1/Torchvision 0.20.1, NumPy 2.5.2, Pillow 12.3.0, dan PyYAML 6.0.3. Ini **bukan lockfile seluruh dependensi transitif**: versi aktual tetap dicatat saat `freeze`. Jangan menjalankan ulang setup atau memperbarui paket di tengah study beku. Pemilihan wheel melalui `uv pip --torch-backend` mengikuti [integrasi resmi uv/PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/); pasangan CUDA mengacu pada [PyTorch v2.5.1](https://pytorch.org/get-started/previous-versions/#v251).

Alternatif pemasangan manual dengan pip:

```bash
python3 -m venv implementation/.venv
implementation/.venv/bin/pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
implementation/.venv/bin/pip install --no-cache-dir -e 'implementation[ml]'
implementation/.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Dataset dewasa final harus tersedia di `dataset_filtered_final/`, termasuk metadata, citra subfolder FKG UB/IIUM, dan `freeze_manifest.csv`. Manifest split dan pilihan Grad-CAM sudah berada di `docs/project/assets/adult_split_20260929/`. Pemuat data tidak membangkitkan split baru.

Keluaran dapat memerlukan beberapa GB: satu checkpoint B4 dengan dua momen Adam berukuran kira-kira 210 MB, dan paling banyak terdapat delapan run pencarian serta 12 run final unik. Sediakan ruang tambahan untuk penulisan checkpoint sementara, citra visualisasi, dan cache bobot. Ukuran ini perkiraan penyimpanan, bukan hasil pengukuran kapasitas GPU.

## 2. Tinjau YAML server dan uji teknis

```bash
cp implementation/configs/server.example.yaml implementation/configs/server.yaml
implementation/.venv/bin/python -m opg validate --config implementation/configs/server.yaml --verify-images

implementation/.venv/bin/python -m opg preflight --config implementation/configs/server.yaml --source fkg_ub --device cuda --batch-size 8 --check-checkpoint
implementation/.venv/bin/python -m opg preflight --config implementation/configs/server.yaml --source iium --device cuda --batch-size 8 --check-checkpoint
```

Periksa batch 16 dan 32 dengan perintah yang sama sesuai kapasitas. Tinjau juga contoh augmentasi dari bagian latih. Tetapkan satu `training.batch_size` yang dapat dijalankan pada kedua sumber, jumlah pekerja, presisi, serta nilai lain dalam `server.yaml` sebelum membekukannya. `runtime.mixed_precision: true` mengaktifkan autocast/GradScaler CUDA pada preflight dan trainer; `false` memakai float32.

Nilai awal rancangan adalah maksimal 25 epoch, patience 5, Adam dengan LR 0,0001 dan weight decay 0. Empat kandidat LR/weight decay sudah tercantum pada YAML induk. Konfirmasi nilai ini sebelum `freeze`. Seluruh aturan augmentasi, Grad-CAM, dan pemilihan model ikut dibekukan; jangan menyesuaikannya berdasarkan skor uji.

## 3. Bekukan konfigurasi

```bash
implementation/.venv/bin/python -m opg freeze --config implementation/configs/server.yaml --output implementation/configs/experiment_frozen.yaml
```

Perintah ini mencatat versi perangkat lunak aktual, memeriksa model/lapisan target dan manifest, menyelesaikan penanda konfigurasi rancangan, lalu menulis satu YAML penuh. Berkas yang sudah ada tidak ditimpa. Menjalankan `freeze` berarti pengaturan operasional pada YAML telah ditinjau untuk eksperimen.

`search`, `train-final`, `evaluate`, `aggregate`, dan `gradcam` memerlukan YAML beku. Ubah lokasi melalui `--config` bila nama berkas berbeda. Setiap study mempunyai identitas hash konfigurasi, data/split, dan kode Python. Mengubah kode atau lingkungan di tengah study akan ditolak; revisi yang memang diperlukan menggunakan output root baru dan alasan yang dicatat.

## 4. Pencarian hiperparameter

```bash
implementation/.venv/bin/python -m opg search
```

Empat kandidat dijalankan berurutan pada masing-masing sumber menggunakan seed 8128. Setiap run dimulai dalam proses Python baru dengan pengaturan seed saat startup. FKG UB memakai latih/validasi FKG UB; IIUM memakai latih/validasi IIUM. Pemenang ditentukan dari BA validasi tertinggi, BCE terendah, kemudian urutan kandidat bila masih seri.

Gunakan `--source fkg_ub` atau `--source iium` untuk menjalankan satu sumber dahulu. Memanggil kembali perintah akan memverifikasi dan memakai run yang sudah selesai. Run yang terputus tanpa status akhir memerlukan pemeriksaan operator. Pengulangan otomatis dibatasi untuk gangguan infrastruktur yang ditandai retryable; kesalahan model, kehabisan memori, dan ketidakcocokan determinisme menghentikan rangkaian untuk diperiksa.

## 5. Pelatihan final

```bash
implementation/.venv/bin/python -m opg train-final
```

Baseline dan konfigurasi terpilih masing-masing sumber dilatih dari bobot pralatih pada seed 1103, 2207, dan 3301. Checkpoint dipilih dengan BA validasi tertinggi, BCE terendah, lalu epoch terawal. Patience hanya diulang ketika BA meningkat ketat; perbaikan BCE pada BA seri dapat mengganti checkpoint tanpa mengulang patience.

Bila konfigurasi terpilih sama dengan baseline, slot `selected` merujuk run baseline pada seed yang sama melalui `alias_of`. Keduanya tetap dapat ditampilkan pada tabel, dengan penjelasan bahwa hasil tersebut berasal dari run yang sama. Jumlah run unik dan jumlah posisi pelaporan berbeda.

Registry `development_complete.json` baru dibuat setelah pemilihan kedua sumber dan seluruh 12 slot final selesai. Isinya mengikat konfigurasi, hasil pemilihan, run, dan hash checkpoint. Evaluasi serta Grad-CAM memeriksa registry ini sebelum membaca citra uji.

## 6. Evaluasi dan ringkasan

```bash
implementation/.venv/bin/python -m opg evaluate
implementation/.venv/bin/python -m opg aggregate
```

Evaluasi menulis 24 slot E1–E4 × baseline/selected × tiga seed. E1/E2 menggunakan checkpoint model FKG UB yang sama; E3/E4 menggunakan checkpoint model IIUM yang sama. Bagian uji FKG UB tetap 47 citra, sedangkan IIUM 189 citra. Alias memakai ulang prediksi checkpoint yang sama dan dicatat secara eksplisit.

Keluaran mencakup CSV per citra, BCE, confusion matrix, BA, accuracy, precision, sensitivity, specificity, F1, dan AUC-ROC. JSON menyimpan nilai tidak terdefinisi sebagai `null` dengan alasan; tabel CSV menuliskannya sebagai `NA`.

`aggregate` secara default memakai evaluasi lengkap terbaru pada study tersebut. Untuk memilih satu evaluasi:

```bash
implementation/.venv/bin/python -m opg aggregate --evaluation implementation/outputs/study_HASH/evaluation/RUN_ID/results.json
```

Penggabungan memeriksa kembali hash CSV, identitas citra/label, checkpoint, dan metrik yang dihitung ulang. Tabel `per_run.csv`, `per_scenario.csv`, serta `gaps.csv` menyajikan hasil tiap seed dan rerata/SD sampel. Gap E1−E2 dan E3−E4 dihitung dalam seed yang sama sebelum diringkas; pasangan yang tidak terdefinisi tetap tercatat. Analisis ini deskriptif.

## 7. Grad-CAM

```bash
implementation/.venv/bin/python -m opg gradcam
```

Delapan ID pada manifest pilihan digunakan pada dua model sumber dan dua konfigurasi dengan seed 1103, menghasilkan 32 slot visualisasi. Skor target mengikuti label acuan: `z` untuk laki-laki dan `-z` untuk perempuan. Lapisan default ialah `features.8`, dengan interpolasi bilinear, normalisasi maksimum per citra, warna jet, dan alpha overlay 0,4.

Setiap slot menyimpan citra terpraproses, heatmap, overlay, serta metadata sumber, label, prediksi, probabilitas, kelas target, checkpoint, dan alias. Grad-CAM menggunakan model mode evaluasi dengan gradien skor aktif tanpa langkah optimizer. Peta seluruhnya nol tetap dinormalisasi menjadi nol. Interpretasi lokasi aktivasi menjadi pembahasan penelitian setelah hasil tersedia.

## 8. Isi direktori hasil

```text
implementation/outputs/
├── weights_cache/
├── preflight/<run_id>/
└── study_<config_hash>/
    ├── frozen_config.yaml
    ├── study.json
    ├── search/<source>/<candidate>/seed_<seed>/
    │   ├── attempt_001/{history.jsonl,effective_config.yaml,best.pt,status.json}
    │   └── result.json
    ├── selected_fkg_ub.json
    ├── selected_iium.json
    ├── final/<source>/<configuration>/seed_<seed>/
    ├── development_complete.json
    ├── evaluation/<run_id>/{results.json,E1_baseline_1103.csv,...}
    ├── reports/<run_id>/{summary.json,per_run.csv,per_scenario.csv,gaps.csv}
    └── gradcam/<run_id>/{metadata.csv,provenance.json,...}
```

Checkpoint terbaik tiap attempt diperbarui secara atomik dan memuat bobot, Adam, RNG/generator, state presisi, konfigurasi, epoch, serta skor validasi. Perintah tingkat atas melanjutkan dari **run selesai**, sedangkan percobaan ulang yang diizinkan dimulai dari awal; pemulihan di tengah epoch belum disediakan. Direktori hasil, cache bobot, dan lingkungan lokal diabaikan Git.

## 9. Pemeriksaan sebelum eksekusi penelitian

```bash
implementation/.venv/bin/python -m unittest discover -s implementation/tests -v
OPG_REAL_AUDIT=1 implementation/.venv/bin/python -m unittest discover -s implementation/tests -p test_config_manifests.py -k test_frozen_release -v
```

Pengujian pipeline memakai jaringan kecil dan data sintetis untuk memeriksa aliran sampai evaluator, agregasi, serta 32 slot Grad-CAM. Uji tersebut memastikan perilaku program; hasil penelitian tetap berasal dari eksekusi B4 pada konfigurasi dan data beku di lingkungan eksperimen.
