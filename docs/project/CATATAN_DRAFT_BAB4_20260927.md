# Catatan draf lengkap Bab IV — 27 September 2026

Dokumen kerja; tidak dimasukkan ke naskah.

**Status: catatan historis sebelum perluasan manualisasi MBConv.** Jumlah bagian, tabel, persamaan, dan angka verifikasi di bawah merujuk pada draf sebelumnya yang disimpan di [arsip sebelum manualisasi](../skripsi/archive/bab4_sebelum_manualisasi_mbconv_20260927.md), bukan versi aktif terbaru. Perluasan dan hasil pemeriksaan versi aktif dicatat dalam [catatan manualisasi MBConv](CATATAN_MANUALISASI_MBCONV_20260927.md). Pernyataan belum commit/push di bawah juga merekam keadaan saat draf sebelumnya dibuat.

## Hasil penyusunan

Draf aktif: [bab4_perancangan_draft.md](../skripsi/chapters/bab4_perancangan_draft.md). Struktur dua bagian besar, enam subbagian 4.1 dan lima subbagian 4.2, dua diagram Mermaid, enam tabel, dan 14 persamaan bernomor. Sekitar 5.000 kata berdasarkan hitungan token kata shell, bukan batas panjang resmi fakultas.

Versi sebelum perubahan disimpan di [arsip](../skripsi/archive/bab4_perancangan_sebelum_draft_lengkap_20260927.md). Tidak mengubah Bab I–III, PDF proposal, dataset, split, rilis HF, atau daftar pustaka Bab I–III. Belum melakukan commit/push pada tugas ini. Perubahan rumusan masalah yang dibahas dengan peneliti belum diterapkan; fokus tugas ini hanya Bab IV.

## Perubahan 4.1 berdasarkan audit

- Menegaskan penggunaan arsitektur tersedia, bukan arsitektur baru.
- Memisahkan panah penggunaan checkpoint dari ketergantungan kesiapan kedua jalur; jalur uji menunjukkan transformasi deterministik.
- Memperjelas agregasi rata-rata adaptif, flatten, dropout, dan linear satu logit. Dropout 0,4 adalah usulan mengikuti bawaan Torchvision, bukan ketetapan proposal atau hasil tuning. Dimensi/versi/bobot tetap diverifikasi saat implementasi.
- Menetapkan waktu pembekuan augmentasi sebelum baseline/pencarian, bukan baru sebelum pelatihan final.
- Membedakan pemilihan checkpoint tiap trial dari konfigurasi per sumber. Satu seed pencarian bersama merupakan rancangan awal; nilai seed, urutan kandidat, anggaran dan kebijakan kegagalan belum dikunci. Bila beberapa seed pencarian digunakan, daftar dan agregasinya ditetapkan sebelum pencarian, bukan setelah skor terlihat.
- Menyebut rerata/SD selisih berpasangan secara eksplisit.

Nilai awal batch/epoch/patience/LR/weight decay masih rancangan. Pemeriksaan perangkat dan keputusan operasional harus selesai sebelum baseline dan pencarian pembanding digunakan. Tidak ada model gabungan, split baru, benchmark, pelatihan, atau hasil performa yang dibuat.

## Isi 4.2 dan verifikasi

Seluruh contoh sintetis, bukan radiograf/label/bobot/skor penelitian. Kepala ilustratif tiga fitur tanpa pemodelan dropout bukan representasi lengkap B4. Sepuluh skor evaluasi diberikan tersendiri, bukan diklaim sebagai hasil forward dari tiga fitur tersebut.

Perhitungan independen menggunakan Python, membaca kembali tabel sampel dari Markdown:

| Pemeriksaan | Hasil |
| --- | --- |
| Rata-rata tiga kanal | 0,5; 0,2; 0,8 |
| Logit / sigmoid | 0,5 / 0,6224593312 |
| BCE, probabilitas vs bentuk stabil logit | 0,4740769842; konsisten |
| Gradien bobot pertama | −0,1887703344 |
| Adam langkah pertama | Bobot 0,2 → 0,200099999995 |
| Matriks kebingungan dari sepuluh baris | TP 3, FN 1, FP 2, TN 4 |
| Balanced accuracy | 0,7083333333 |
| AUC pasangan vs integrasi trapesium ROC | Keduanya 0,875 |
| Bobot kanal Grad-CAM | 0,05; −0,10; 0,15 |
| Peta Grad-CAM | Baris (0,06; 0,13), (0,12; 0,19) |
| Struktur, nomor persamaan, rujukan tebal | Lolos; 4.1/4.2, 11 subbagian, 4.1–4.14 berurutan |

Render lokal menggunakan marked, Mermaid, KaTeX, dan Chromium ke PDF sementara 17 halaman. Pemeriksaan visual langsung dilakukan pada halaman render 6 (diagram model), 13 (BCE/Adam), 15 (matriks/metrik), dan 17 (Grad-CAM). Ini **bukan** audit ulang visual seluruh halaman oleh tiga agen. Pagination sementara bukan format final Word; pengaturan tabel/caption saat ekspor tetap perlu ditinjau. Render berada di `/tmp/bab4-complete-KrUduc/`; dapat hilang saat direktori sementara dibersihkan.

## Rujukan yang diperiksa

- [Kode sumber resmi Torchvision EfficientNet](https://docs.pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html): pooling, flatten, dropout, dan kepala linear; default B4 0,4. Tidak menjadi dasar angka epoch/batch OPG.
- [PyTorch BCEWithLogitsLoss](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html).
- [Kingma dan Ba, Adam](https://arxiv.org/abs/1412.6980) dan [dokumentasi Adam](https://docs.pytorch.org/docs/main/generated/torch.optim.Adam.html). Sitasi naskah memakai tahun publikasi konferensi 2015, bukan tanggal preprint 2014.
- [Selvaraju et al., Grad-CAM](https://arxiv.org/abs/1610.02391). Sitasi naskah memakai tahun konferensi 2017.
- [Fawcett (2006), salinan artikel asli di UC Davis](https://www.math.ucdavis.edu/~saito/data/roc/fawcett-roc.pdf), bagian AUC: ekuivalensi pemeringkatan pasangan dan integrasi ROC. DOI penerbit tidak dapat diakses langsung saat pemeriksaan, sehingga artikel diperiksa dari salinan PDF ini.

Akses dokumentasi 27 September 2026; halaman `main` bukan versi perangkat lunak eksperimen yang sudah dikunci. Rujukan Adam perlu dimasukkan ke daftar pustaka skripsi final bersama rujukan Bab IV lainnya; daftar referensi khusus Bab I–III tidak diperluas diam-diam. Naskah tetap memerlukan penyuntingan akhir, keputusan operasional, dan persetujuan peneliti/pembimbing sebelum eksperimen.
