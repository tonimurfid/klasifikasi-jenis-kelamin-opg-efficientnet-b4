# Dataset final untuk skripsi

**Pembaruan 21 November 2026:** salinan dataset lokal di VPS telah dihapus atas permintaan peneliti setelah pemeriksaan ulang 39.620 berkas di Drive menunjukkan nol perbedaan. Lokasi pemulihan dataset skripsi: `gdrive:all about skripsi/data/dataset_filtered_final/`. Split beku tetap tersedia secara lokal pada `docs/project/assets/adult_split_20260929/`. Path lokal pada uraian historis di bawah bukan lagi lokasi dataset yang tersedia saat ini. Catatan penghapusan: `/home/ubuntu/skripsi_drive_transfer_20261120/cleanup_receipt.json`. Tidak ada data di Drive yang dihapus.

Diverifikasi ulang pada 26 September 2026. Dokumen ini peta penggunaan data, bukan bagian naskah.

## Lokasi final

- Dataset lokal: `dataset_filtered_final/`.
- Rilis kanonis: `dataset_frozen/releases/v1.1.0-20260923/adult_age18plus/`.
- [HF privat, tag v1.1.0](https://huggingface.co/datasets/tonimurfid/dental-panoramic-adult-qc-frozen-v1/tree/v1.1.0).
- Commit: `06aef139164433fbb7b1005cab53bb1b126725c2`.
- Citra yang disertakan: `dataset_filtered_final/freeze_manifest.csv`.
- Label/metadata: setiap folder `fkg_ub/`, `iium/`, `combined/` memiliki `labels.csv` dan `metadata.csv`.
- Eksklusi QC dewasa: `dataset_filtered_final/excluded_by_qc.csv`.
- Bukti verifikasi: `dataset_frozen/audits/adult_final_reverification_20260926.json`.

| Sumber | Perempuan | Laki-laki | Total |
| --- | ---: | ---: | ---: |
| FKG UB | 195 | 118 | 313 |
| IIUM | 802 | 458 | 1.260 |
| Inventaris gabungan | 997 | 576 | 1.573 |

Usia tercatat ≥18,0 tahun, termasuk tepat 18,0; rentang 18,0–76,6 tahun. Seleksi lanjutan mempertahankan 1.573 dari 1.613 citra kerja setelah 40 eksklusi QC. Kebijakan sebelumnya dipertahankan: eksklusi QC mahasiswa dan AI LIKELY_EXCLUDE; AI FLAG_REVIEW saja tidak otomatis dikeluarkan. SHA-256 citra inklusi tidak beririsan dengan daftar QC final dewasa maupun lintas usia. Tidak ada dua baris inklusi dengan SHA-256 sama; salinan identik telah ditangani pada pembersihan awal sehingga tidak ada eksklusi duplikat tambahan pada rilis dewasa ini.

Terdapat 1.505 kelompok pembagian konservatif, **bukan jumlah pasien terverifikasi**. Citra terkait yang dipertahankan harus berada pada subset yang sama. Kelompok sudah tercatat, tetapi **train/validasi/test belum ditetapkan**. Folder gabungan hanya inventaris, bukan data untuk model ketiga.

## Verifikasi dan batasnya

Seluruh 3.146 salinan citra lokal (1.573 di gabungan dan 1.573 di folder sumber) cocok dengan SHA-256 metadata. Kedua lokasi final lokal identik pada seluruh berkas. Di HF, seluruh 3.161 berkas rilis dicocokkan dengan ukuran serta hash LFS/Git; manifest juga diunduh dan dicocokkan. Pemeriksaan ini tidak mengunduh ulang seluruh piksel dari HF, melakukan QC visual baru, memverifikasi ulang usia dari tanggal individual, atau membuktikan bahwa seluruh otorisasi etik/publikasi sudah selesai.

Rilis HF sudah lengkap dan identik, sehingga **tidak dibuat versi baru atau unggahan ulang tanpa perubahan data**. Repo tetap privat dan tag lama tetap utuh. Tanggal lahir, tanggal pengambilan individual, serta pemetaan identitas privat tidak ditambahkan. Izin penelitian dan publikasi citra tetap terpisah dari pembekuan teknis.

Folder lama `dataset_filtered/` tetap disimpan tanpa perubahan sebagai sumber/cadangan. Jangan gunakan versi 1.613 citra itu menggantikan dataset final. Dataset dan citra dikecualikan dari Git. Perubahan inklusi atau piksel berikutnya harus menjadi versi baru setelah keputusan manusia, bukan suntingan diam-diam terhadap rilis beku.
