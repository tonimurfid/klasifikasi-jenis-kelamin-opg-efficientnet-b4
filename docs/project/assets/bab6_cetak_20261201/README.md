# Aset cetak Bab VI — 1 Desember 2026

Versi baru terpisah dari `bab6/`; aset lama, PDF skripsi, dan isi bab tidak ditimpa. Dibuat menggunakan `scripts/build_bab6_print_assets.py`, dari arsip evaluasi/riwayat final dan formulir aktual. Tidak ada pelatihan, inferensi, perubahan split, atau penyesuaian hasil.

## Berkas yang dipakai

| Keperluan | Nama dasar berkas | Format |
|---|---|---|
| Pengganti Gambar 6.1 | `gambar_6_1_ba_skenario` | PNG 300 dpi, SVG, PDF vektor |
| Pengganti Gambar 6.2 | `gambar_6_2_gap_ba` | PNG 300 dpi, SVG, PDF vektor |
| Kurva FKG UB baseline | `kurva_final_fkg_ub_baseline` | PNG 300 dpi, SVG, PDF vektor |
| Kurva FKG UB terpilih | `kurva_final_fkg_ub_selected` | PNG 300 dpi, SVG, PDF vektor |
| Kurva IIUM baseline/terpilih | `kurva_final_iium_baseline` | PNG 300 dpi, SVG, PDF vektor |
| Instrumen aktual untuk lampiran | `lampiran_instrumen_gradcam_anonim.pdf` | PDF 49 halaman |
| Cek keterbacaan pada ukuran nyata | `pratinjau_cetak_A4.pdf` | 5 halaman, grafik utama lebar 14 cm dan kurva 16 cm |

Gunakan SVG jika Word mendukungnya, atau PNG tanpa kompresi gambar yang agresif. Dua gambar utama dibuat pada lebar 15,24 cm dengan label sumbu 14 pt, angka sumbu 13 pt, dan legenda 12 pt (label kategori Gambar 6.2 12 pt). Pasang pada lebar sekitar **14–15,2 cm**, bukan mengecilkannya menjadi setengah kolom. Kurva berukuran 16,76 × 21,84 cm; sebaiknya satu kelompok per halaman dengan lebar **15–16,7 cm**. Jangan memperkecil ketiga kelompok sekaligus ke satu halaman.

## Caption dan pembacaan gambar

**Gambar 6.1.** Balanced accuracy pada empat skenario untuk tiga seed, beserta rerata dan SD sampel antar-seed. Lingkaran, persegi, dan segitiga menandai seed 1103, 2207, dan 3301; wajik menandai rerata, garis vertikal SD. Biru = baseline; jingga = konfigurasi terpilih. E1: FKG UB → FKG UB; E2: FKG UB → IIUM; E3: IIUM → IIUM; E4: IIUM → FKG UB. Pada E3/E4, terpilih merupakan alias baseline, bukan pengulangan independen. SD bukan interval kepercayaan pasien.

**Gambar 6.2.** Selisih BA internal dikurangi lintas sumber pada seed yang sama: E1−E2 untuk model FKG UB dan E3−E4 untuk model IIUM. Satuan **poin persentase**. Selisih dibentuk per seed sebelum diringkas menjadi rerata ± SD sampel. Nilai negatif dipertahankan. IIUM hanya ditampilkan satu kelompok karena baseline dan terpilih merujuk checkpoint yang sama. SD tidak diperoleh dengan mengurangkan SD skenario.

**Kurva pelatihan.** Pada setiap kelompok sumber–konfigurasi, tiga baris mewakili seed 1103, 2207, dan 3301. Panel kiri menampilkan BCE latih dan BCE validasi; panel kanan BA validasi. Garis putus-putus menandai epoch checkpoint final yang terpilih; titik menandai nilai validasi pada epoch tersebut. Pemilihan mengikuti aturan BA/BCE penelitian, bukan harus pada loss validasi minimum. Kurva dipotong pada epoch yang benar-benar tercatat, bukan diperpanjang atau dihaluskan.

Rekaman hanya mempunyai **BCE latih, BCE validasi, dan BA validasi**. Tidak ada kurva BA latih, loss uji, atau BA uji per epoch yang direkayasa. BCE latih direkam saat pembaruan parameter dan augmentasi aktif; validasi menggunakan mode evaluasi, sehingga keduanya tidak diukur dalam kondisi yang sepenuhnya identik. Sembilan run final unik ditampilkan tanpa menggandakan IIUM selected sebagai model baru.

Kurva dapat dimasukkan sebagai **Lampiran C** agar pembahasan Bab VI tetap ringkas; nama dan nomor lampiran disesuaikan bila sudah digunakan. Bila dimasukkan ke tubuh Bab VI, perbarui semua nomor gambar dan rujukannya sesuai urutan kemunculan—jangan otomatis menganggapnya Gambar 6.7–6.9 jika disisipkan sebelum gambar lain. Tidak ada renumerasi naskah otomatis dalam pekerjaan ini.

## Salinan instrumen anonim

Sumbernya adalah PDF formulir yang benar-benar digunakan, bukan template rencana awal. Seluruh **16 bagian B01–B16, 48 pertanyaan kasus, empat kategori relevansi, dan 32 gambar** dipertahankan. Area anatomi tetap berupa jawaban bebas, bukan kotak pilihan. Formulir asli tidak diubah.

Pada versi lampiran, bagian nama/NIM/fakultas diganti keterangan bahwa identitas diwakili P01. Tanggal pencetakan, tautan edit Google Form, dan anotasi tautan dihapus; metadata PDF diganti. Perubahan ini dijelaskan pada halaman pertama agar salinan tidak dianggap sebagai formulir baru yang digunakan untuk mengumpulkan respons. Tidak ada tanggapan responden atau nilai kategori yang ditambahkan.

Gambar radiograf tidak diedit, sehingga penanda alat/sumber pada piksel tetap mungkin terlihat. Ini penyamaran informasi formulir, **bukan audit anonimisasi pasien baru atau izin publikasi gambar**. Simpan paket secara privat sampai izin penggunaan lampiran dipastikan.

## Bukti pemeriksaan

- `ba_per_seed.csv`: 24 slot BA resmi, termasuk slot alias.
- `seri_gap_ba.csv`: selisih berpasangan dan ringkasannya, tanpa alias duplikat.
- `riwayat_final.csv`: 135 rekaman epoch dari sembilan pelatihan final unik.
- `verification.json`: hash sumber, spesifikasi cetak, daftar epoch checkpoint, serta pemeriksaan preservasi instrumen.

Paket ZIP menyertakan seluruh berkas tersebut untuk keterlacakan. Jangan mengganti angka hasil pada naskah hanya karena tampilan grafik diperbaiki.
