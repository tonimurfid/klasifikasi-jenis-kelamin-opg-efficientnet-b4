# Bahan Bab VI — lokal, bukan paket publikasi

Dibuat oleh `scripts/build_bab6_assets.py` dari arsip eksperimen dan tiga berkas pada `qualitative_result/`. Tidak ada pelatihan, inferensi, pengeditan sumber, atau unggahan eksternal. Jalankan menggunakan interpreter dengan Pillow, NumPy, dan PyMuPDF; pada workspace saat ini tersedia `/tmp/skripsi-report-pdf-20261103/bin/python`.

- `tables.md`: tabel angka sumber serta lampiran hasil tiap seed dan jawaban P01 verbatim.
- `lampiran_bab6.md`: lampiran terpisah, mencakup seluruh metrik tiap seed, transkrip anonim P01, dan delapan panel awal. Ini bahan lokal yang tetap memerlukan izin sebelum dibagikan.
- `ba_skenario.svg/.png`, `gap_ba.svg/.png`: grafik deskriptif dengan rerata, SD sampel antar-seed, dan titik seed; bukan interval kepercayaan.
- `gradcam_awal_1.png`, `gradcam_awal_2.png`: empat contoh awal yang dipilih dari urutan seleksi asli, satu per strata sumber–label. Kolom: citra input, FKG UB baseline, FKG UB terpilih, IIUM baseline, IIUM terpilih (alias).
- `lampiran_gradcam_awal_1.png` sampai `_4.png`: seluruh delapan citra awal dalam urutan semula. ID C01–C08 tidak menggantikan ID studi; pemetaan disimpan privat.
- `gradcam_fkg_1.png`, `gradcam_fkg_2.png`: B02/B03 dan B07/B12 sebagai ilustrasi variasi penilaian, bukan contoh acak baru atau penaksir frekuensi pola.
- `PRIVATE_case_responses.csv`: satu baris per penilai–kasus, tanpa nama atau NIM. Jawaban bebas tetap verbatim, termasuk ketidakjelasan B10/B12. Konten tersebut tidak otomatis aman untuk publikasi.
- `PRIVATE_evidence.json`: hash sumber, pemetaan C01–C08, ringkasan respons, dan batas verifikasi. Jangan bagikan kepada penilai atau publikasikan.

Sumber gambar tetap utuh. Panel hanya menyusun ulang turunan untuk pembacaan; padding tidak dihilangkan dan tidak ada pemilihan ulang berdasarkan warna. PNG masih dapat memuat penanda sumber. Gambar, jawaban bebas, dan pemetaan privat diabaikan Git secara lokal. Izin publikasi dan pemeriksaan anonimisasi harus selesai sebelum penyisipan naskah yang dibagikan. Tidak ada hasil yang diunggah atau di-commit otomatis.
