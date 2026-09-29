# Catatan restrukturisasi Bab IV — 28 September 2026

Dokumen kerja ini bukan bagian naskah skripsi.

## Keputusan struktur

Versi baru: [bab4_perancangan_restrukturisasi_draft.md](../skripsi/chapters/bab4_perancangan_restrukturisasi_draft.md). Draf Bab IV [sebelumnya](../skripsi/chapters/bab4_perancangan_draft.md) dipertahankan tanpa perubahan. Bagian 4.1 baru berfokus pada asal data dan aliran seleksi 1.740 → 1.613 → 1.573 citra dewasa; rincian QC per citra tidak dijadikan daftar panjang di dalam bab. Bagian 4.2 memuat inti rancangan alur dan arsitektur dari 4.1 sebelumnya, lalu detailnya dipisah agar tidak berulang: 4.3 propagasi maju, 4.4 propagasi mundur, 4.5 pelatihan, 4.6 prediksi, 4.7 evaluasi, 4.8 Grad-CAM, dan 4.9 manualisasi. Urutan ini mengikuti fungsi struktur contoh skripsi Dzaki tanpa mengadopsi modul domain generalization, label semu, ELU, atau kombinasi fungsi objektif yang tidak dipakai penelitian ini.

### Mengapa pembersihan data dibahas di 4.1?

Bab III menetapkan kriteria dan prosedur; Bab IV memperlihatkan bagaimana koleksi yang tersedia menjadi data masukan rancangan. Ringkasan sumber, angka sebelum/sesudah seleksi, aturan duplikat tepat, dan prinsip citra hampir sama cukup untuk memberikan jejak data. Jangan mengklaim jumlah pasien unik atau penyebab setiap eksklusi dari tabel agregat. Rincian alasan per citra tetap mengikuti catatan QC dan bukan hasil penilaian model klasifikasi.

## Status spreadsheet manualisasi

`Manualisasi Skripsi (2).xlsx` adalah **contoh format dari kasus MediaPipe/BlazePose**, bukan sumber rumus atau angka EfficientNet. File tersebut tidak diubah dan tidak dimasukkan ke naskah. Pola yang diambil hanya urutan kerja: tetapkan masukan/parameter → hitung dengan rumus sel yang saling merujuk → periksa keluaran → pindahkan hasil terverifikasi ke naskah.

[Workbook EfficientNet baru](assets/manualisasi_mbconv_20260928/manualisasi_efficientnet_b4_contoh.xlsx) sengaja berlabel **parsial**. Ia memuat rumus berantai untuk *stem* (konvolusi, BN, SiLU), kepala (agregasi, *dropout*, *logit*, BCE), gradien kepala, dan pembaruan Adam. Peta fitur setelah MBConv dan satu gradien kernel awal masih diimpor dari [verifier numerik](../../scripts/verify_manualisasi_efficientnet.py), sehingga perubahan masukan *stem* belum merambat hingga hasil kepala. Data impor diberi label jelas pada workbook. Pembangun workbook tersedia pada [skrip pembangkit](../../scripts/build_manualisasi_efficientnet_workbook.py); [README workbook](assets/manualisasi_mbconv_20260928/README.md) menjelaskan keterbatasannya.

Kalkulasi ulang dengan Excel/LibreOffice belum diuji di lingkungan ini. Cache formula dan 28 pemeriksaan terhadap nilai acuan telah lolos, tetapi itu bukan bukti bahwa seluruh forward/backward MBConv sudah menjadi rumus spreadsheet. Angka manualisasi lengkap dari draf lama belum otomatis dipindahkan ke 4.9 baru. Bagian 4.9 saat ini adalah kerangka naratif dan aturan penyajian; tabel hasil numerik baru boleh diisi setelah alur sel untuk seluruh bagian yang diklaim telah lengkap, nilai antara, dan pemeriksaan silang dinyatakan cocok.

Langkah berikutnya ialah melengkapi workbook dengan rumus *forward* ekspansi–*depthwise*–SE–proyeksi–residual–konvolusi akhir, lalu *backward* yang mempertahankan dua jalur SE/residual dan BN pelatihan. Setelah itu tambahkan lembar prediksi mode inferensi, metrik dari sejumlah sampel sintetis, serta Grad-CAM dari skor kelas. Jalankan kalkulasi ulang di aplikasi spreadsheet, cocokkan sel kunci dengan verifier independen, lalu salin tabel ringkas dan substitusi satu-dua lokasi representatif ke 4.9. Jangan memindahkan seluruh 32 blok B4 atau jutaan nilai ke naskah: satu blok kecil yang terhubung secara matematis cukup, sementara pemetaan ukuran B4 yang sesungguhnya disampaikan terpisah.

## Pemeriksaan sebelum naskah final

- Kunci versi Torchvision/bobot, augmentasi, pembagian berkelompok, *seed*, anggaran dan urutan tuning, serta aturan kegagalan percobaan sebelum data uji dibuka.
- Pastikan **Tabel 4.1–4.7** cocok dengan Bab III; periksa nomor tabel dan letak gambar ulang saat ekspor Word.
- Periksa kembali penggunaan huruf miring untuk istilah asing dan gaya daftar pustaka sesuai pedoman fakultas. Sitasi dalam draf masih memakai tautan kerja, belum format akhir Zotero.
- Saat manualisasi lengkap, pindahkan hanya angka yang dapat ditelusuri ke rumus spreadsheet, bukan angka yang sekadar cocok dengan skrip verifikasi.

## Penyesuaian 29 September 2026

Praproses dipindahkan dari 4.2.2 ke 4.1.3 agar alur 4.1 mencakup sumber data, pembersihan, dan penyiapan masukan. 4.2.2 kini membahas pembagian data saja; rujukan silang dari manualisasi ke ukuran masukan diperbarui. Penomoran tabel tidak berubah. Peneliti kemudian mengonfirmasi bahwa pihak FKG UB menelaah seluruh citra yang ditandai untuk peninjauan mutu dari **kedua** sumber, bukan hanya citra FKG UB. Kalimat Bab III dan Bab IV diselaraskan berdasarkan konfirmasi ini; naskah tidak menyatakan bahwa setiap citra yang tidak ditandai ikut ditelaah. Pemeriksaan metadata dan usia tetap dibedakan dari penelaahan mutu. Jejak atau catatan penelaahan FKG UB atas citra bertanda dari kedua sumber sebaiknya disimpan sebagai bukti saat naskah difinalkan.
