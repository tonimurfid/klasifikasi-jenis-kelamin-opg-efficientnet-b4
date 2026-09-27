# Review B — Bab 4.1 Fatoni: tekstual dan visual

Tanggal: 27 September 2026. Lingkup hanya naskah Fatoni, bukan Dzaki. Naskah dan dataset dibaca tanpa diubah; satu-satunya keluaran reviewer ialah laporan ini.

## Putusan ringkas

Bab 4.1 layak dipertahankan sebagai Bab Perancangan, dengan penguatan spesifikasi sebelum disebut rancangan siap dijalankan. Enam subbagian sesuai plan, bukan laporan implementasi atau hasil. Tidak ditemukan pertukaran E1–E4, model gabungan, perubahan ambang uji, ataupun pernyataan bahwa split/pelatihan sudah selesai. Tiga temuan wajib di bawah adalah celah spesifikasi/urutan keputusan, bukan bukti eksperimen salah atau kebocoran aktual.

Angka hiperparameter awal tidak harus dipaksakan menjadi keputusan final: plan memang mengizinkan usulan yang menunggu uji perangkat. Yang perlu diperjelas ialah operasi model dan aturan keputusan eksperimen; kode, skor benchmark, dan hasil aktual tetap milik Bab V–VI.

## Bahan dan bukti pemeriksaan visual

- Naskah: `/home/ubuntu/skripsi/docs/skripsi/chapters/bab4_perancangan_draft.md`, 138 baris. SHA-256 saat diperiksa: `b163629eb64356bb04a517b481ada6303fc4c219b587bab8bd4723c8e79f54bb`, sesuai konfirmasi Main dan `render_receipt.json` yang tersedia.
- Acuan utama: `docs/project/PLAN_BAB4_BERDASARKAN_PROPOSAL_FINAL.md`. Catatan pendukung dibaca: `CATATAN_DRAFT_BAB4_20260926.md`; potongan relevan Bab II §2.6.3 dan Bab III diperiksa untuk konteks spesifikasi dan rujukan silang. Tidak browsing.
- Render yang menjadi acuan nomor halaman: `/tmp/bab41-visual-9hGoHl/bab4_1_render.pdf`, versi sementara terakhir, sembilan halaman. A4, Times 12, margin 24/22 mm; bukan format Word final.
- Daftar aktif diverifikasi dengan shell `ls -1 /tmp/bab41-visual-9hGoHl/page_0[1-9].png`. Direktori masih memuat `page_10.png` dari render lama; file itu tidak dihitung sebagai halaman versi terakhir.
- Seluruh sembilan PNG halaman terbaru benar-benar dibuka dengan `view_image`, bukan hanya diekstrak teksnya. Kedua PNG figure yang diperbarui juga dibuka dengan `view_image`. Render pertama sudah diperiksa, tetapi nomor halaman temuan di laporan ini seluruhnya memakai versi terakhir.

| Halaman render dilihat | Bukti isi visual yang diperiksa |
| --- | --- |
| 1 — `page_01.png` | Pembuka Bab IV, judul 4.1/4.1.1, komposisi sumber dan uraian dua jalur. |
| 2 — `page_02.png` | Akhir 4.1.1; Gambar 4.1 utuh berikut caption, alur dua sumber dan dua pasangan skenario. |
| 3 — `page_03.png` | 4.1.2, kelompok lintas sumber, split, praproses; awal Tabel 4.1. |
| 4 — `page_04.png` | Lanjutan Tabel 4.1, augmentasi hanya latih; 4.1.3 dan uraian BCE/inferensi. |
| 5 — `page_05.png` | Gambar 4.2 utuh; rumus logit/sigmoid/ambang; awal 4.1.4 dan caption Tabel 4.2. |
| 6 — `page_06.png` | Seluruh badan Tabel 4.2, ruang pencarian, checkpoint, dan tiga seed final. |
| 7 — `page_07.png` | 4.1.5, Tabel 4.3 E1–E4, rencana 12 pelatihan/24 evaluasi dan keluaran metrik. |
| 8 — `page_08.png` | Analisis deskriptif, 4.1.6, seleksi delapan citra dan rumus target Grad-CAM z/−z. |
| 9 — `page_09.png` | Dua baris penutup batas interpretasi Grad-CAM; tidak ada isi lanjutan terlewat. |
| Figure standalone | `figure_1.png`: seluruh jalur dan persilangan panah; `figure_2.png`: percabangan logit ke BCE dan sigmoid serta panah balik pembaruan parameter. |

## Hal yang sudah sesuai dan perlu dipertahankan

1. **Batas bab:** pembuka halaman 1 menempatkan implementasi pada Bab V dan hasil pada Bab VI. Uraian sesudahnya menggunakan bahasa rancangan, bukan skor/hasil eksperimen. Pembersihan yang sudah dilakukan adalah konteks data, bukan klaim pelatihan selesai.
2. **Struktur:** tepat enam subbagian 4.1.1–4.1.6 sesuai plan. Belum adanya 4.2 tidak dinilai sebagai cacat 4.1; manualisasi memang belum masuk lingkup ini.
3. **Dua jalur, bukan gabungan:** halaman 1–2 dan 7 konsisten. E1 = FKG UB → FKG UB; E2 = FKG UB → IIUM; E3 = IIUM → IIUM; E4 = IIUM → FKG UB. Pasangan E1–E2 dan E3–E4 memakai checkpoint yang sama untuk konfigurasi/seed tertentu. Bagian uji bersama E1/E4 dan E2/E3 dijelaskan benar. Rencana 2 sumber × 2 konfigurasi × 3 seed = 12 pelatihan, masing-masing dua pengujian = 24 evaluasi, di luar tuning.
4. **Anti-leak:** halaman 3–4 dan 6–7 menetapkan kelompok lintas sumber, pembagian tetap, integritas kelompok didahulukan, augmentasi hanya latih, transformasi validasi/uji deterministik, dan pengembangan kedua jalur selesai sebelum prediksi uji diperiksa. Tidak ditemukan panah data uji menuju pemilihan model pada Gambar 4.1.
5. **Keluaran model:** halaman 4–5 dan figure 2 konsisten mengenai satu logit, BCE berbasis logit tanpa pembobotan, sigmoid terpisah saat diperlukan untuk probabilitas, label positif laki-laki, dan ambang 0,5. Tidak tampak rumus mentah atau sigmoid ganda pada diagram.
6. **Grad-CAM:** halaman 8–9 menetapkan delapan citra unik secara deterministik sebelum prediksi, seed pertama, target label acuan, serta skor z/−z. Penundaan nama lapisan/overlay ke implementasi diperbolehkan plan; bukan kekurangan wajib tersendiri.

## Temuan wajib — spesifikasi naskah

### W1. Operasi agregasi dan kepala B4 masih terlalu generik

Lokasi: 4.1.3, baris 63 dan 69–72; halaman 4–5, Gambar 4.2 dan `figure_2.png`.

Kutipan: “Agregasi fitur”; “Kepala klasifikasi biner”; “satu keluaran logit”.

Bukti/masalah: diagram berhasil menjelaskan aliran konseptual, tetapi belum menjelaskan operasi agregasi yang dirancang dan susunan kepala yang benar-benar dipertahankan/diganti. Bab II §2.6.3 sudah memberi pemetaan linear ke satu logit; Bab IV belum memperjelas pilihan operasionalnya. Detail kepala/dropout juga masih tercantum sebagai keputusan terbuka dalam catatan drafting.

Rekomendasi: tambahkan spesifikasi ringkas tentang jenis agregasi, perubahan bentuk fitur menjadi vektor, lapisan pemetaan ke satu logit, dan status dropout bawaan (dipertahankan/diubah/dihapus, atau keputusan yang masih terbuka). Tegaskan cakupan parameter yang di-fine-tune. Tidak perlu menyalin seluruh tabel blok MBConv dari Bab II, menambah kode, atau mengarang dimensi/parameter yang belum ditetapkan. Level sekarang cukup sebagai diagram alur, belum cukup sebagai spesifikasi arsitektur operasional.

### W2. Pemilihan konfigurasi belum dibedakan penuh dari pemilihan checkpoint

Lokasi: 4.1.4, baris 109–111; halaman 6, Tabel 4.2.

Kutipan: “jumlah pengulangan pencarian”; “checkpoint ... balanced accuracy ... tertinggi”; “kemudian epoch lebih awal”.

Bukti/masalah: aturan memilih checkpoint dalam satu pelatihan sudah jelas. Namun, bila kandidat diulang, belum dinyatakan bagaimana skor antarpercobaan/seed pencarian diringkas untuk memilih konfigurasi. Pemecah seri BCE lalu epoch awal dijelaskan untuk checkpoint; aturan itu tidak otomatis mendefinisikan seri antar-konfigurasi. Naskah jujur menundanya, sehingga ini celah kesiapan protokol, bukan kontradiksi hasil.

Rekomendasi: bedakan dua tingkat keputusan secara eksplisit: (a) checkpoint terbaik tiap trial; (b) konfigurasi terbaik per sumber menggunakan skor/ringkasan validasi yang ditentukan. Nyatakan satu seed pencarian bersama atau aturan agregasi jika berulang, serta penanganan seri antar-konfigurasi. Angka seed/anggaran boleh tetap calon, tetapi aturan ini wajib dikunci sebelum pencarian; tiga seed final jangan dibaca sebagai otomatis tiga seed pencarian.

### W3. Waktu pembekuan augmentasi perlu maju sebelum pencarian

Lokasi: 4.1.2, baris 59, dibandingkan 4.1.4 baris 91 dan 109–111; halaman 4–6.

Kutipan: “Rentang dan peluang augmentasi ... sebelum pelatihan final”.

Bukti/masalah: baseline dan konfigurasi tuning dinyatakan memakai aturan sama, tetapi batas waktu ini masih memungkinkan rentang augmentasi diputuskan sesudah pencarian. Hal itu menyisakan ketidakjelasan apakah kandidat tuning dinilai pada pipeline yang sama dengan pelatihan final. Tidak ada bukti perubahan augmentasi benar-benar dilakukan.

Rekomendasi: nyatakan pemeriksaan contoh dan penetapan urutan/rentang/peluang augmentasi dilakukan pada data latih sebelum baseline/pencarian yang dibandingkan, lalu dibekukan untuk keduanya dan tiga seed final. Aturan praproses tetap seperti interpolasi, intensitas padding, dan normalisasi juga perlu tercatat sebelum pipeline dipakai. Ini sejalan dengan catatan drafting “Sebelum pencarian/pengujian”, tanpa mengharuskan benchmark atau split sudah dilaksanakan.

## Temuan opsional — diagram dan penyuntingan

### O1. Gambar 4.1: bedakan aliran checkpoint dari gerbang kesiapan

Lokasi: 4.1.1, baris 25–34; halaman 2 dan `figure_1.png`.

Kutipan: “Penetapan konfigurasi dan aturan analisis kedua jalur”.

Kedua checkpoint masuk ke satu simpul lalu bercabang kembali. Label keluaran masih menyebut sumber masing-masing dengan benar, sehingga ini bukan bukti model digabung. Namun, jenis panah sama membuat gerbang kesiapan mudah dibaca sebagai pengolahan checkpoint bersama. Lebih informatif bila checkpoint langsung menuju pasangan skenarionya, sementara gerbang pembekuan keputusan ditandai sebagai kontrol/ketergantungan yang berbeda. Keterangan singkat “baseline dan hasil tuning, masing-masing tiga seed” akan membantu: multiplicity itu kini hanya tampak pada prosa/tabel, bukan diagram. Tidak perlu menggambar 12 model satu per satu.

### O2. Gambar 4.1: praproses uji hanya tersirat

Lokasi: 4.1.1/Gambar 4.1 versus 4.1.2/Tabel 4.1; halaman 2–4, figure 1.

Kutipan: “Praproses dan pengembangan model FKG UB”; “Data uji ... yang disisihkan”.

Praproses terlihat hanya pada jalur pengembangan; dua data uji langsung menuju evaluasi. Tabel 4.1 sudah mengoreksi pembacaan bahwa uji tidak ditransformasi, sehingga bukan kontradiksi substantif. Tambahkan label transformasi deterministik pada jalur uji atau keterangan bahwa transformasi berlaku untuk semua subset. Jangan menambah panah uji ke pengembangan model.

### O3. Ringkasan selisih per seed perlu disebut lebih eksplisit

Lokasi: 4.1.5, baris 130; halaman 8.

Kutipan: “Hasil setiap seed akan diringkas melalui rerata dan simpangan baku”.

Selisih berpasangan E1–E2/E3–E4 sudah didefinisikan, tetapi “hasil” masih luas. Nyatakan rerata/SD juga dihitung atas tiga selisih berpasangan, selain atas metrik skenario, agar selaras dengan uraian Bab III. Tidak perlu menambah uji signifikansi/interval kepercayaan.

### O4. Kurangi nada checklist defensif tanpa menghapus batas ilmiah

Lokasi: 4.1.3 baris 63/65/85, 4.1.4 baris 109, 4.1.5 baris 126, 4.1.6 baris 138; halaman 4–9.

Kutipan: “Tidak ditambahkan klasifikator domain”; “sigmoid dua kali”; “bukan dinyatakan sebagai hasil”.

Batas kausal, pemisahan test, dan keterbatasan Grad-CAM relevan dan perlu dipertahankan. Namun, rangkaian penyangkalan teknis/editorial memberi kesan jawaban atas checklist reviewer. Padatkan menjadi uraian positif tentang arsitektur/protokol yang dipakai; keterangan administrasi pencatatan run/hasil dapat diringkas. Pengingat perhitungan ilustratif pada akhir 4.1.3 cukup menjadi transisi ke 4.2. Jangan menghapus kehati-hatian ilmiah hanya demi gaya.

### O5. Konsistensi istilah asing dan kesiapan delapan contoh

Lokasi: 4.1.3 baris 63 dan 4.1.6 baris 136; halaman 4 dan 8.

Kutipan: “mekanisme adversarial”; “dua citra perempuan dan dua citra laki-laki”.

Selaraskan pencetakan miring istilah asing yang belum diserap dengan istilah lain. Pada pemeriksaan dukungan kelas sebelum split dipakai, tambahkan kecukupan minimal dua citra tiap kelas pada bagian uji setiap sumber untuk memenuhi rancangan Grad-CAM; sekarang baru disebut dukungan kedua kelas. Ini antisipasi kecukupan protokol, bukan klaim ada subset yang kekurangan citra.

## Tabel dan diagram: membantu atau tumpang tindih?

Tiga tabel memiliki fungsi berbeda dan layak dipertahankan. Tabel 4.1 mengungkap perbedaan augmentasi menurut subset; Tabel 4.2 membedakan parameter tetap dengan usulan; Tabel 4.3 mengikat E1–E4 pada sumber dan checkpoint. Gambar 4.1 menyajikan dependensi keseluruhan, sedangkan Gambar 4.2 memisahkan aliran fitur, loss, dan inferensi. Tidak perlu menambah tabel komposisi dataset karena rujukan Tabel 3.1 sudah memadai.

Ada pengulangan wajar pada prosa sekitar tabel, tetapi prosa dapat dipadatkan dengan mempertahankan alasan pilihan dan aturan yang tidak tampak pada tabel. Menambah tabel arsitektur panjang justru berpotensi mengulang Bab II; W1 dapat dipenuhi dengan paragraf pendek dan pelabelan operasi yang lebih spesifik.

Pada halaman 5, Gambar 4.2 sangat melebar dan label lebih kecil daripada teks badan meskipun standalone masih terbaca. Ini calon perbaikan tata letak: susun dua cabang lebih kompak/subgraf, atau sediakan ukuran tampilan yang terbaca pada ekspor final. Diagram tidak menunjukkan salah fungsi objektif atau salah arah pembaruan.

## Catatan render sementara — bukan cacat isi naskah

1. Render pertama membuat halaman 2 hampir kosong dan Gambar 4.1 terbelah pada halaman 3–4, dengan jarak kata label berlebihan. Setelah CSS diperbaiki tanpa mengubah Markdown/Mermaid, diagram utuh pada halaman 2 dan label normal. Temuan pagination lama ini ditutup, bukan dibawa sebagai revisi sumber.
2. Pada render terakhir, Tabel 4.1 terpisah halaman 3–4 dengan header berulang dan satu baris tersisa; caption Tabel 4.2 berada di akhir halaman 5 sedangkan badan di halaman 6. Halaman 9 hanya memuat dua baris penutup. Semua merupakan indikator aturan keep-with-next/keep-together dan aliran halaman saat ekspor Word nanti, bukan bug isi tabel atau struktur subbab.
3. Kedua Mermaid dan rumus KaTeX tampil sebagai diagram/rumus, bukan pagar kode atau sintaks mentah. Halaman 5 menunjukkan z_i, p_i, dan ambang; halaman 8 menunjukkan z/−z. Tidak ditemukan bagian diagram hilang pada versi terakhir.

## Keterbatasan dan arahan untuk evaluator C

Review ini tidak menguji model, tidak memeriksa dataset/split aktual, dan tidak memvalidasi sumber pustaka melalui web. Rujukan Bab II–III diperiksa pada Markdown lokal yang relevan, bukan kesesuaian pagination PDF proposal. Tidak ada klaim verifikasi etik, identitas pasien, perangkat, izin publikasi, atau normalisasi aktual. Nomor halaman laporan ini hanya nomor urut render Bab 4.1 versi sembilan halaman; bukan nomor PDF proposal maupun Word final.

Untuk sintesis evaluator C: pertahankan struktur enam subbagian dan skenario yang sudah benar. Dahulukan W1–W3 sebagai penguatan desain, lalu pertimbangkan O1–O5 sebagai penyempurnaan. Jangan mengubah fakta split/eksperimen belum dilakukan, menambah model gabungan, memasukkan hasil yang belum ada, atau menjadikan artefak render lama sebagai cacat sumber. Laporan ini tidak membandingkan kualitas Fatoni dengan Dzaki; penilaian Dzaki berada pada penelaah A.
