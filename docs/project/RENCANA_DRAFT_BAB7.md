# Rencana Draf Markdown Bab VII — Penutup

Tanggal: 28 November 2026. Acuan utama: PDF terbaru yang diperiksa dalam [basis pengetahuan](BASE_PENGETAHUAN_BAB7_DARI_PDF_FINAL.md), bukan Bab VII MoMLD/NIDS yang masih menempel pada PDF. Rencana ini telah diterapkan dalam [draf Bab VII](../skripsi/chapters/bab7_penutup_draft.md). PDF dan Bab I–VI tidak diubah; penerapan draf ke Word/PDF belum dilakukan. Istilah netral “satu penilai dari FKG” dipertahankan karena konflik preklinik/koas belum dikonfirmasi.

## 1. Tujuan dan bentuk keluaran

Pada tahap penulisan berikutnya, buat `docs/skripsi/chapters/bab7_penutup_draft.md` sebagai berkas baru. Gunakan susunan **BAB VII PENUTUP → 7.1 Kesimpulan → 7.2 Saran**, dengan tiga butir kesimpulan berurutan sesuai tiga rumusan masalah PDF. Target sekitar 700–1.100 kata sebagai pedoman keringkasan, bukan syarat minimal. Jangan menambah tabel, grafik, kajian pustaka baru, hasil baru, atau menjadikan Bab VII pengulangan Bab VI.

Pembuka cukup menjelaskan bahwa kesimpulan ditarik dari penerapan dan pengujian yang telah dibahas. Tiap kesimpulan terdiri atas paragraf utuh dengan jawaban tegas, bukti paling relevan, lalu pembatasan seperlunya. Saran ditulis dalam lima butir yang operasional, bukan daftar algoritme populer tanpa kaitan temuan.

## 2. Isi tiga kesimpulan yang dikunci

| Butir | Pertanyaan yang dijawab | Isi dan bukti yang dipakai | Batas yang harus dijaga |
|---|---|---|---|
| **1. Penerapan EfficientNet-B4** | Rumusan masalah pertama | Penerapan B4 pralatih dengan kepala satu logit, BCE/Adam, dua model sumber, input 380 × 380 dengan padding, empat skenario, serta pemilihan berdasarkan validasi sumber. Singgung 1.573 citra dewasa bila diperlukan untuk konteks. | Penelitian tidak menciptakan arsitektur baru. Tiga rumusan masih ada pada PDF, jadi jangan menghapus butir penerapan berdasarkan rencana percakapan lama. |
| **2. Kinerja internal dan lintas sumber** | Rumusan masalah kedua | BA baseline E1 83,24 ± 3,14%; E2 76,81 ± 2,65%; E3 94,15 ± 0,47%; E4 60,50 ± 4,49%. Sertakan selisih berpasangan 6,43 ± 4,44 dan 33,64 ± 4,66 poin untuk menegaskan ketidaksimetrian. Tuning sebagai temuan pendukung: terpilih UB 79,53 ± 7,51%/75,11 ± 2,01%, belum mengungguli rerata baseline; IIUM alias. | Jangan menyamakan persen dan poin persentase, memilih model/seed terbaik dari uji, menyebut gap kecil pasti lebih baik, atau menyalahkan satu perangkat secara kausal. BA bukan akurasi biasa. |
| **3. Area sorotan Grad-CAM** | Rumusan masalah ketiga | Deskripsikan variasi sorotan pada area radiograf dan nonanatomi/padding, lalu hasil P01: 2 relevan, 10 sebagian relevan, 4 tidak relevan dari 16 kasus. Sebut contoh area dentoalveolar/mandibula, nasal/sinus, dan nonanatomi sebagai deskripsi pada contoh, bukan prevalensi populasi. | Bedakan 8 contoh bertarget acuan dan 16 purposif bertarget prediksi. Satu penilai FKG, bukan validasi dokter/pakar. Jangan mengubah 12/16 menjadi 75% tervalidasi atau mengklaim model menemukan ciri biologis penentu jenis kelamin. |

Rujukan angka utama: **Tabel 6.3**, **Tabel 6.5**, **Tabel 6.6**, dan **Tabel 6.9**. Dalam draf penutup, rujuk seperlunya; jangan menyalin seluruh metrik/hasil per seed. Bila dua paragraf dibutuhkan untuk butir kinerja, tetap jadikan satu jawaban rumusan kedua, bukan menambah rumusan baru tentang tuning.

## 3. Lima saran dan alasan pemilihannya

1. **Validasi eksternal serta integritas tingkat pasien.** Gunakan institusi/perangkat tambahan dengan pencatatan akuisisi yang jelas dan pengenal kelompok pasien terverifikasi. Pertimbangkan pengulangan pembagian atau rancangan validasi berkelompok dan pelaporan ketidakpastian yang sesuai. Dasar: dua sumber, satu split, ukuran data berbeda, unit analisis citra, dan penurunan dua arah yang tidak simetris.
2. **Pengembangan tuning yang lebih kuat.** Tambah ruang pencarian dan pengulangan seed pencarian dengan anggaran setara antarkonfigurasi, tetapi pemilihan tetap menggunakan validasi pengembangan. Gunakan uji independen yang tidak dipakai untuk keputusan lanjutan jika model dituning ulang. Dasar: empat kandidat/satu seed pencarian dan konfigurasi terpilih UB tidak meningkatkan rerata uji.
3. **Pemeriksaan terkontrol pada informasi nonanatomi.** Rancang pemeriksaan perubahan padding/penanda atau pembatasan area dengan prosedur konsisten untuk memeriksa sensitivitas prediksi, bukan sekadar membuat heatmap tampak lebih baik. Jika praproses/pelatihan diubah, jadikan eksperimen lanjutan yang terpisah dan jangan mengganti hasil beku. Dasar: sorotan padding teramati tetapi peran kausalnya belum diuji.
4. **Telaah anatomis yang lebih independen.** Libatkan lebih dari satu dokter gigi dengan kriteria penilaian yang ditetapkan lebih dahulu, penyamaran yang diperiksa, dan pemilihan kasus tanpa mengutamakan heatmap yang dianggap bagus. Untuk klaim lokalisasi kuantitatif, buat ROI rujukan secara independen dan rancang ukuran kesesuaian/kesepakatan yang relevan. Dasar: satu penilai, seleksi purposif yang berbeda untuk benar/salah, dan jawaban ambigu B10/B12.
5. **Evaluasi kinerja per kelas dan penanganan ketidakseimbangan.** Uji strategi pelatihan atau kalibrasi yang sesuai hanya pada data pengembangan, dengan pembandingan terkontrol dan pelaporan BA/sensitivitas/spesifisitas. Ambang tidak ditentukan dari data uji. Dasar: spesifisitas lintas sumber rendah dan strategi penyeimbangan belum diterapkan. Jangan menjanjikan strategi ini pasti memperbaiki kinerja.

## 4. Urutan kerja saat drafting

1. Baca kembali rumusan masalah PDF dan ringkasan terstruktur. Gunakan angka presisi penuh untuk perhitungan, angka dua desimal untuk narasi. Tidak perlu memulihkan dataset dari Drive atau mengubah eksperimen.
2. Tulis tiga kesimpulan, lalu periksa apakah masing-masing betul menjawab pertanyaan yang bersesuaian. Pertahankan hasil negatif tuning dan alias IIUM secara terbuka.
3. Tulis lima saran dengan penghubung eksplisit ke keterbatasan penelitian, bukan saran milik skripsi pembanding. Hindari MoMLD, NIDS, pseudo-domain, dan jumlah klaster sebagai kesimpulan atau pekerjaan yang sudah dilakukan.
4. Gunakan “radiograf panoramik gigi”, ejaan baku, pemiringan istilah asing yang perlu, dan rujukan bernomor dengan kapital serta cetak tebal. Jangan masukkan path lokal, nama CSV, kode penilai beridentitas pribadi, catatan percakapan, atau komentar editorial dalam tubuh naskah.
5. Periksa konsistensi ke PDF, bukan hanya Markdown Bab VI lama. Pemeriksaan akhir mencakup angka, satuan, kesesuaian cakupan, dan penolakan klaim kausal/klinis berlebihan. Laporkan catatan belum selesai secara terpisah, tidak sebagai fakta yang diasumsikan.

## 5. Konfirmasi dan kriteria selesai

- **Penilai:** PDF menyebut preklinik; konfirmasi lama menyebut koas. Perlu ditanyakan kepada peneliti. Sambil menunggu, istilah netral “satu penilai dari FKG” membuat rencana dan draf tetap dapat dilanjutkan tanpa mengunci kualifikasi yang salah.
- **Perangkat:** ikuti PDF yang membedakan Acteon X-MIND prime 2D sebagai unit FKG UB dari Planmeca Romexis sebagai PACS IIUM. Jangan menetapkan nama perangkat IIUM atau efek kausalnya tanpa bukti.
- **Penggantian Bab VII:** draf baru nantinya menggantikan seluruh teks Bab VII yang belum sesuai. Penerapan ke Word/PDF adalah pekerjaan terpisah; tidak menimpa PDF sumber sekarang. Nomor daftar isi, daftar referensi, dan lampiran perlu diperbarui ketika penerapan dilakukan.
- **Selesai bila:** berkas baru berisi 7.1/7.2 lengkap, tiga kesimpulan terpetakan ke rumusan, seluruh angka didukung Bab VI, lima saran didukung keterbatasan, dan tidak ada materi NIDS atau eksperimen baru yang menyusup. Tidak ada kewajiban melakukan eksperimen tambahan sebelum draf penutup ditulis.
