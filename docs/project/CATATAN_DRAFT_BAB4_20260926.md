# Catatan penyusunan Bab IV — 26 September 2026

Dokumen kerja ini tidak dimasukkan ke naskah.

**Catatan historis:** keadaan draf pada 26 September 2026. Bagian 4.2 kemudian disusun dan diperluas; lihat [catatan manualisasi terbaru](CATATAN_MANUALISASI_MBCONV_20260927.md) untuk status versi aktif.

## Selesai

- Dataset final dewasa 1.573 citra disalin ke `dataset_filtered_final/`; rilis HF privat v1.1.0 diverifikasi pada seluruh daftar berkas/hash. Tidak ada QC atau split baru.
- Draf lama diamankan di `docs/skripsi/archive/bab4_perancangan_sebelum_20260926.md`.
- Draf Bab IV sekarang memuat pengantar dan 4.1 dengan enam subbagian, dua diagram Mermaid, serta tiga tabel.
- 4.2 Perhitungan Manual belum ditulis. Materi manual lama tidak otomatis dianggap memenuhi ruang lingkup yang akan disepakati.
- Bab I–III, PDF, citra sumber, dan tag rilis tidak diubah untuk penulisan bab ini.

## Sebelum protokol dijalankan

Keputusan tetap mengikuti proposal: dua sumber terpisah; empat skenario; usia ≥18,0; tiga kanal 380 × 380; Adam dan BCE tanpa pembobotan; laki-laki positif; ambang 0,5; BA utama; tiga seed final pada split tetap; delapan contoh Grad-CAM; analisis deskriptif. Akses L40 sudah dikonfirmasi peneliti, benchmark belum dilakukan.

Batch 16, LR 1e-4, weight decay 0, batas 25 epoch, patience 5, dan empat kandidat pencarian adalah **rancangan awal**, bukan konfigurasi optimal/final. Brainstorming juga menyoroti alternatif batas/patience lebih panjang akibat validasi FKG UB kecil; masalah itu tidak dinyatakan selesai. Sebelum pencarian/pengujian:

1. Kunci algoritme/seed split, audit keterkaitan lintas sumber, dukungan kelas, dan penanganan konflik metadata. Jangan memilih ulang split karena skor buruk.
2. Kunci interpolasi, intensitas padding, bobot/statistik normalisasi, serta urutan, rentang, dan peluang augmentasi.
3. Catat versi perangkat lunak/bobot, detail kepala/dropout, parameter Adam lainnya, ada/tidaknya scheduler, serta presisi komputasi.
4. Ukur batch di L40; tetapkan batas epoch/patience, anggaran tuning, seed/jumlah pengulangan pencarian, tiga seed final, dan aturan seri konfigurasi. BA → BCE → epoch awal untuk checkpoint masih aturan rancangan.
5. Tetapkan penanganan trial gagal/NaN/kehabisan memori. Perubahan batch per trial tidak boleh disembunyikan.
6. Jika konfigurasi terpilih sama dengan baseline, jangan menyajikan run identik sebagai replikasi independen atau bukti peningkatan. 12 pelatihan dan 24 evaluasi adalah jumlah rencana.
7. Kunci lapisan Grad-CAM, skor perempuan -z, interpolasi/skala peta, alpha overlay, dan pelaporan target label acuan versus prediksi.

Semua keputusan pengembangan kedua jalur harus selesai sebelum test dibuka. Rerata/SD tiga seed hanya variasi pelatihan pada satu split tetap, bukan interval ketidakpastian populasi. Otorisasi etik/publikasi tetap harus diverifikasi terpisah.

## Rujukan teknis

- [Tan dan Le (2019)](https://proceedings.mlr.press/v97/tan19a.html): arsitektur/compound scaling, bukan dasar angka batch atau epoch OPG.
- [Torchvision EfficientNet-B4](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b4.html): bobot dan transformasi; padding penelitian berbeda dari centre crop bawaan.
- [PyTorch BCEWithLogitsLoss](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html): konsistensi satu logit dan BCE.
- [PyTorch AMP](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html): pilihan implementasi, bukan hasil benchmark.
- [Selvaraju et al. (2017)](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html): dasar Grad-CAM; seleksi delapan contoh merupakan rancangan penelitian ini.

Catat tanggal akses/versi dokumentasi pada daftar pustaka final. PDF Dzaki menjadi contoh fungsi/struktur, bukan sumber nilai hiperparameter atau modul domain generalization yang tidak digunakan.
