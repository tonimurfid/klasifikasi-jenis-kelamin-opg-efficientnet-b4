# Pemeriksaan PDF — 3 November 2026

PDF: `LAPORAN_ANALISIS_EKSPERIMEN_20261103.pdf`.

SHA-256 setelah pemeriksaan akhir: `52ba77cdff73fb951c67f49fa1288b5618b4f840f12d3eaf83d632b0050e37c2`.

- 21 halaman, sekitar 5,14 MB, dengan 20 bookmark bagian.
- Pemeriksaan otomatis mencocokkan 32 ringkasan metrik yang tampil dengan hitungan ulang dari 24 slot evaluasi. Tidak ditemukan glyph pengganti atau teks di luar batas halaman.
- Contact sheet seluruh halaman diperiksa; tabel hasil (halaman 7), contoh Grad-CAM (15), lampiran hitungan per-seed (20), dan diagram (2) juga dilihat pada render halaman penuh.
- Setelah penajaman label diagram, PDF dibuat ulang dan halaman 2 diperiksa kembali. Data test tidak ditempatkan dalam kotak pengembangan; jumlah run unik per sumber dan gerbang test dinyatakan terpisah.
- Label grafik tuning dibedakan dari label grafik test: warna grafik tuning menunjukkan sumber, warna grafik test menunjukkan baseline/selected.
- Tidak terlihat halaman kosong tak disengaja, tabel terpotong, atau tumpang tindih besar pada halaman yang diperiksa. Penilaian visual bukan pembuktian bahwa seluruh kemungkinan kekeliruan telah dihilangkan.

Audit sumber tetap `passed_with_warnings`. Tidak dilakukan pelatihan atau pemuatan bobot penelitian. Selisih probabilitas Grad-CAM/evaluator dan ketiadaan checkpoint tetap disampaikan dalam PDF. Dokumen ini memuat turunan radiograf dan ditujukan untuk penelaahan internal, bukan publikasi otomatis.

Receipt QA mesin sengaja menyatakan bahwa preview telah dihasilkan dan perlu dilihat setelah setiap pembuatan ulang. Catatan visual ini hanya berlaku untuk hash PDF di atas, bukan untuk versi baru yang belum diperiksa.
