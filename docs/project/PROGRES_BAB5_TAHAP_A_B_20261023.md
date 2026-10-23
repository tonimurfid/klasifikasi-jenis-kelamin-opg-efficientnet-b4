# Implementasi Bab V — Tahap A–B, 23 Oktober 2026

Tahap awal rencana Bab V sudah diwujudkan dalam paket Python pada [`implementation/`](../../implementation/README.md). Perintah yang tersedia adalah `validate` untuk audit konfigurasi/data dan `preflight` untuk satu langkah pelatihan menggunakan bagian latih. Pelatihan multi-epoch, pencarian hiperparameter, evaluator E1–E4, dan Grad-CAM menjadi tahap berikutnya setelah pengaturan operasional diselesaikan.

## Komponen yang tersedia

| Komponen | Implementasi dan bukti |
| --- | --- |
| Konfigurasi | YAML dengan `extends`, penggabungan bertingkat, penolakan kunci ganda/tidak dikenal, pemeriksaan protokol dan kesiapan menurut tahap |
| Manifest | Gabungan inklusi, split, metadata sumber, dan pilihan Grad-CAM; periksa identitas, umur, label, SHA-256, lokasi, dan kelompok |
| Dataset | Satu lokasi sumber per citra, label float32 perempuan=0/laki-laki=1, DataLoader dengan generator dan seed pekerja |
| Praproses | Orientasi EXIF, grayscale, padding simetris, resize 380 × 380, tiga kanal, dan normalisasi bobot pralatih |
| Augmentasi awal | Rotasi maksimum 5°, translasi maksimum 3%, brightness/contrast 0,9–1,1; peluang masing-masing 0,5; hanya latih |
| Model | Torchvision EfficientNet-B4, ImageNet V1, linear satu logit, seluruh 17.550.409 parameter dapat dilatih |
| Langkah pelatihan | BCEWithLogitsLoss, pemeriksaan gradien, dan satu langkah Adam |
| Checkpoint/RNG | Simpan/muat ulang state model, Adam, Python/NumPy/PyTorch, serta generator loader; diperiksa pada jaringan sintetis kecil |
| CLI dan pencatatan | ID run baru, YAML efektif, versi lingkungan/kode, hash bobot, identitas sumber/seed, tensor, dan status uji |

Pengaturan seed utama sekarang berada di `implementation/src/opg/reproducibility.py`. `scripts/reproducibility.py` menjadi penghubung kompatibilitas sehingga kode lama dan implementasi eksperimen memakai fungsi yang sama.

## Pemeriksaan data beku

Perintah `python -m opg validate --verify-images` berhasil mencocokkan seluruh **1.573 berkas citra sumber** dengan SHA-256 manifest. Jumlah kelompok adalah **1.505**, tanpa kelompok yang melintasi bagian latih/validasi/uji. Komposisi label serta sumber sesuai pembagian 29 September 2026; delapan ID Grad-CAM tetap cocok dengan bagian uji dan urutan pemilihan deterministik.

| Sumber | Latih perempuan/laki-laki | Validasi perempuan/laki-laki | Uji perempuan/laki-laki |
| --- | ---: | ---: | ---: |
| FKG UB | 137/82 | 29/18 | 29/18 |
| IIUM | 562/320 | 120/69 | 120/69 |

Manifest inklusi: `d0cdadf3f8ff3c9d316f362a3048f81fc0ae44ee3b6d3b43dc401c1da9796ad3`.

Manifest split: `a18862b353691d9353cda5e1f47117076045fba4e5937b783a7889362c5825f0`.

Audit ini merupakan pemeriksaan integritas berkas dan metadata. Keputusan QC yang telah dibekukan tetap menjadi acuan.

## Hasil uji teknis CPU

Pengujian menggunakan Python 3.12.3, PyTorch 2.5.1+cpu, Torchvision 0.20.1+cpu, NumPy 2.5.2, Pillow 12.3.0, dan PyYAML 6.0.3. Mesin sesi ini tidak menyediakan GPU. Daftar dependensi utama tersimpan pada [`requirements-cpu-verified.txt`](../../implementation/requirements-cpu-verified.txt).

Bobot yang benar-benar dimuat adalah `EfficientNet_B4_Weights.IMAGENET1K_V1` dengan SHA-256 `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e`. Ukuran masukan adalah `[1, 3, 380, 380]`, menggunakan seed pencarian 8128 dan satu contoh dari bagian latih masing-masing sumber.

| Pemeriksaan | FKG UB | IIUM |
| --- | ---: | ---: |
| Status satu langkah | Lulus | Lulus |
| ID latih | `fkg_ub_000003` | `iium_000001` |
| BCE diagnostik | 0,6480625272 | 0,6736004353 |
| Norma gradien konvolusi awal | 0,8535885215 | 0,9482159019 |
| Norma gradien kepala | 8,6964960098 | 8,6586046219 |
| Bobot kepala diperbarui | Ya | Ya |

Angka BCE tersebut menjelaskan keberhasilan satu langkah komputasi pada contoh latih, bukan metrik pengujian penelitian. Seluruh gradien parameter diperiksa terhingga; gradien konvolusi awal dan kepala diperiksa bernilai lebih dari nol. Bobot hasil langkah diagnostik tidak ditetapkan sebagai model final.

Laporan lokal awal:

- `implementation/outputs/preflight/20261023T020501Z_aa921dc9/report.json` untuk FKG UB.
- `implementation/outputs/preflight/20261023T020635Z_b1437732/report.json` untuk IIUM.
- `implementation/outputs/preflight/20261023T021033Z_3d70d824/report.json` untuk pengulangan FKG UB pada proses baru; seed, citra, BCE, dan norma gradien cocok persis dengan run FKG UB awal pada lingkungan CPU ini.
- `implementation/outputs/preflight/20261023T021658Z_8fd3cb15/report.json` untuk pemeriksaan CLI terakhir dari direktori kerja di luar repo setelah perbaikan pelaporan kegagalan; status lulus.

Laporan dan cache bobot berada di direktori keluaran yang diabaikan Git. Pemeriksaan pemuatan ulang checkpoint lengkap B4 dengan state Adam disediakan melalui opsi `--check-checkpoint`; pelaksanaannya memerlukan ruang sementara tambahan. Unit test checkpoint/RNG memakai jaringan kecil dan telah berjalan. Kapasitas batch pada L40 belum diukur dari mesin sesi ini.

Suite pengujian mencakup 42 pemeriksaan unik: 41 lulus pada eksekusi standar, sedangkan satu audit rilis nyata bersifat opt-in dan lulus pada eksekusi tersendiri. Cakupannya meliputi YAML yang salah, kesiapan tahap, pembalikan label/seed, hash yang tidak cocok, kebocoran kelompok, duplikat, umur tidak sah, pilihan Grad-CAM, transformasi deterministik, aliran gradien, checkpoint/RNG, dan pelaporan kegagalan saat penyiapan. Pemeriksaan dependensi `pip check` juga lulus.

## Hubungan dengan penulisan Bab V

Materi yang telah mempunyai kode dan bukti adalah pembacaan YAML/seed pada §5.1, pemrosesan dan pemuatan data pada §5.2, serta model dan satu langkah propagasi pada §5.3. Tabel lingkungan eksperimen L40, setelan yang dibekukan, pelatihan per epoch, pemilihan konfigurasi, dan evaluasi akan dilengkapi dari tahap berikutnya.

## Langkah berikutnya

1. Siapkan akses server L40 dan lingkungan PyTorch/CUDA yang sesuai.
2. Periksa hasil augmentasi pada bagian latih dan jalankan uji kapasitas kedua sumber.
3. Tetapkan batch size, pekerja pemuat, presisi, batas epoch/patience, serta keputusan operasional lain pada YAML beku.
4. Lanjutkan trainer per epoch, validasi dan pemilihan checkpoint, pencarian empat kandidat, serta pelatihan final tiga seed.
5. Setelah pengembangan kedua sumber selesai, buka prediksi E1–E4 dan lanjutkan evaluator serta Grad-CAM.
