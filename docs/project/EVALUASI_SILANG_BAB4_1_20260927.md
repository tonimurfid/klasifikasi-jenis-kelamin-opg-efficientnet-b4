# Evaluasi silang Bab 4.1 Fatoni terhadap rujukan Dzaki

Tanggal: 27 September 2026. Evaluator ketiga (C), berdasarkan dua laporan penelaah, dua dokumen acuan proyek, dan pemeriksaan visual terbatas yang disebutkan di bawah. Evaluasi ini tidak mengubah draf, dataset, atau rancangan eksperimen.

## 1. Verdict dan batas penerimaan

**Bab 4.1 Fatoni layak dipertahankan sebagai Perancangan Alur Sistem, dengan penguatan terbatas; belum layak disebut protokol operasional yang seluruh keputusannya sudah dikunci.** Tidak ada dasar dari bahan telaah untuk merombak struktur menjadi pengumpulan dataset saja, menambahkan model gabungan, atau meniru algoritma NIDS Dzaki.

Enam subbagian Fatoni sudah menjalankan fungsi data → penyiapan/pembagian → model → pelatihan/pemilihan → pengujian/evaluasi → Grad-CAM. Reviewer B melaporkan kesesuaian dua sumber, E1–E4, baseline dan tuning, tiga seed final, ambang 0,5, BA utama, serta bahasa rancangan. Temuan W1–W3 menunjukkan kekurangan spesifikasi atau ketegasan waktu keputusan, bukan bukti eksperimen keliru, kebocoran aktual, atau hasil yang sudah diperoleh.

Angka batch 16, LR 1e-4, weight decay 0, batas 25 epoch, patience 5, dan kandidat pencarian boleh tetap sebagai **rancangan awal yang belum dibenchmark**. Tidak perlu menggantinya sekarang dengan angka seolah-olah optimal. Yang wajib ialah membedakan keputusan tetap, calon nilai, dan kapan calon itu akan dikunci.

Penerimaan 4.1 tidak berarti Bab IV lengkap: 4.2 Perhitungan Manual masih pekerjaan terpisah, berupa contoh sintetis, bukan hasil eksperimen. Kekosongan 4.2 tidak menjadi alasan memperluas diagram 4.1 menjadi manualisasi semua operasi jaringan.

## 2. Dasar dan uji silang laporan

Dokumen yang dibaca penuh:

- [Plan Bab IV](PLAN_BAB4_BERDASARKAN_PROPOSAL_FINAL.md).
- [Catatan drafting](CATATAN_DRAFT_BAB4_20260926.md).
- [Laporan reviewer A — Dzaki](REVIEW_DZAKI_BAB4_1_VISUAL_20260927.md).
- [Laporan reviewer B — Fatoni](REVIEW_FATONI_BAB4_1_VISUAL_20260927.md).

| Pokok silang | Bukti dan kedudukan | Keputusan evaluator C |
| --- | --- | --- |
| Dzaki 4.1 bukan overview pipeline | A menempatkan 4.1 pada PDF 62–64 sebagai Pengumpulan Dataset; Gambar 4.1 sudah masuk 4.2 | Bandingkan fungsi pembuka dan 4.1–4.8 Dzaki, terutama pipeline 4.2–4.8, bukan nomor subbab |
| Dua jalur Fatoni dan empat skenario | B memeriksa prosa, tabel skenario, dan gambar; C melihat langsung label pasangan E1/E2 serta E3/E4 pada Gambar 4.1 | Struktur benar; simpul bersama adalah ambiguitas representasi kontrol, bukan bukti penggabungan model |
| Training terpisah dari inference | A menunjukkan manfaat pemisahan itu pada Dzaki; B dan visual C menunjukkan cabang logit–BCE versus sigmoid–ambang Fatoni | Pertahankan Gambar 4.2; tidak perlu mengadopsi classifier domain atau loss Dzaki |
| Rincian operasional belum lengkap | A juga menemukan batas replikabilitas Dzaki; B menemukan kepala model dan pemilihan konfigurasi Fatoni masih terbuka | Dzaki bukan standar sempurna; penguatan Fatoni mengikuti protokolnya sendiri, bukan salinan detail rujukan |
| Angka awal versus keputusan final | Plan/catatan mengizinkan angka awal; B mengakui penundaan secara jujur | Tidak ada konflik: layak sebagai rancangan, belum siap dijalankan tanpa pembekuan keputusan |
| Visual dan pagination | B menutup cacat render lama; C melihat Gambar 4.1 utuh pada halaman 2 dan Gambar 4.2 utuh pada halaman 5 | Jangan membawa cacat ekspor lama sebagai cacat Markdown; keterbacaan ekspor akhir tetap perlu dijaga |

Tidak ditemukan konflik substantif antarpenelaah. Mereka menelaah objek berbeda: saran A untuk target Fatoni bersifat transfer fungsi, sedangkan B menguji draf Fatoni. Saran A tentang tambahan rincian, tabel, atau flowchart tidak otomatis menjadi kewajiban bila fungsi tersebut sudah dipenuhi oleh prosa/tabel Fatoni.

## 3. Prioritas wajib: sekarang versus sebelum pelaksanaan

“Wajib sekarang” berarti penguatan pada revisi naskah berikutnya, bukan perubahan yang telah dilakukan evaluator. “Wajib sebelum pelaksanaan” berarti keputusan operasional harus selesai sebelum tahap yang bergantung padanya; tidak harus semuanya sudah berangka final dalam draf saat ini.

| Temuan | Wajib sekarang dalam naskah | Wajib dikunci sebelum pelaksanaan |
| --- | --- | --- |
| W1 — agregasi/kepala terlalu generik | Perjelas operasi agregasi menuju vektor, pemetaan ke satu logit, cakupan fine-tuning, serta status dropout: pilihan rancangan atau keputusan terbuka. Jangan mengarang dimensi/parameter | Susunan kepala, dropout, parameter yang dilatih/dibekukan, serta bobot/versi harus tetap sebelum baseline/pencarian pembanding dijalankan |
| W2 — checkpoint berbeda dari konfigurasi | Bedakan checkpoint terbaik dalam satu trial dari konfigurasi terbaik per sumber; jelaskan bahwa tiga seed final bukan otomatis seed pencarian. Nyatakan aturan agregasi/seri masih terbuka bila belum diputuskan | Jumlah/seed trial, ringkasan skor validasi antarulangan, aturan seri antar-konfigurasi, dan trial gagal dikunci sebelum tuning |
| W3 — pembekuan augmentasi terlalu terlambat | Perbaiki batas waktu “sebelum pelatihan final” menjadi sebelum baseline/pencarian yang dibandingkan; nyatakan pipeline yang sama berlaku sampai tiga seed final | Urutan/rentang/peluang augmentasi dan transformasi deterministik dibekukan sebelum pipeline pembanding dipakai, bukan sesudah melihat hasil pencarian |

W3 paling mendesak karena langsung menyangkut kesetaraan baseline–tuning. W1 dan W2 perlu kejelasan/status keputusan sekarang, tetapi tidak mewajibkan evaluator memilihkan arsitektur rinci atau rumus agregasi tanpa keputusan peneliti. Tidak cukup hanya mengisi angka: dua tingkat pemilihan pada W2 harus benar-benar dibedakan.

Gerbang operasional lain yang sudah tercantum dalam plan/catatan tetap berlaku, bukan temuan cacat baru:

- Sebelum split: aturan kelompok dan keterkaitan lintas sumber, konflik metadata, algoritme/seed, serta dukungan kelas. Kelompok bukan otomatis pasien unik; split tidak dipilih ulang karena skor buruk. Kecukupan dua citra per kelas per sumber uji untuk delapan contoh Grad-CAM harus diperiksa sebagai syarat pelaksanaan, walaupun penambahan kalimatnya dalam naskah bersifat penyempurnaan.
- Sebelum baseline/tuning: interpolasi, padding, normalisasi, augmentasi, konfigurasi komputasi yang dibandingkan, baseline, batas epoch/patience, parameter optimizer, scheduler/presisi bila digunakan, anggaran pencarian, seri, dan penanganan kegagalan. Uji perangkat pada data latih boleh mendahului pembekuan konfigurasi komputasi; bukan dasar klaim performa optimal.
- Sebelum pelatihan final: konfigurasi terpilih dan daftar tiga seed final pada split tetap. Jika tuning memilih baseline yang sama, jangan menganggap run identik sebagai replikasi independen atau bukti peningkatan. 12 pelatihan/24 evaluasi tetap jumlah rencana, di luar tuning.
- Sebelum test dibuka: keputusan pengembangan dan aturan analisis kedua jalur selesai. BA utama, ambang tetap 0,5, dan analisis deskriptif tidak diubah berdasarkan hasil test. Rerata/SD tiga seed menggambarkan variasi pelatihan pada satu split, bukan ketidakpastian populasi.
- Sebelum Grad-CAM digunakan: lapisan yang sama, skor target z/−z menurut label acuan, interpolasi/skala/overlay, dan seleksi deterministik delapan citra dikunci. Penundaan detail lapisan ke Bab V tidak otomatis mencacatkan 4.1, tetapi detailnya tidak boleh dipilih setelah melihat peta yang menarik.
- Otorisasi penggunaan/publikasi, kebutuhan etik, dan bukti perbedaan perangkat tetap diverifikasi terpisah. Laporan ini tidak mengesahkannya dan tidak mengubah motivasi lintas sumber menjadi klaim efek kausal perangkat.

## 4. Prioritas opsional dan keputusan diagram training loop

**Diagram training loop tambahan opsional, bukan syarat lulus 4.1.** Fatoni sudah mempunyai overview sistem, aliran model/loss/inference, dan tabel konfigurasi. Diagram baru berguna hanya bila memperjelas orkestrasi yang berbeda: inisialisasi → batch forward/BCE/backward/Adam → validasi sumber → checkpoint → kenaikan epoch → lanjut/berhenti → keluaran checkpoint. Ia tidak menyelesaikan W2 jika aturan pemilihan konfigurasi tetap kabur dalam teks.

Jika dibuat, gunakan parameter simbolik atau nilai yang jelas berstatus rancangan; tunjukkan cabang berhenti dan posisi checkpoint secara tegas. Jangan memasukkan test ke pemilihan model, atau menyalin epoch genap, generasi pseudo-label, GRL, klasterisasi, loss adversarial, dan scheduler hanya karena ada di Dzaki. Reviewer A justru menemukan loop Dzaki belum lengkap secara visual; contoh itu bukan pola yang harus disalin persis. Tanpa diagram baru pun, prosa prosedural yang ringkas dapat memenuhi fungsi ini.

Urutan penyempurnaan visual/editorial yang disarankan:

1. **O1, bernilai tinggi:** pisahkan panah checkpoint langsung ke pasangan skenarionya dari gerbang kesiapan kedua jalur. Gunakan label/jenis hubungan kontrol berbeda; jangan menggambar model gabungan. Ringkas multiplicity sebagai baseline+tuning × tiga seed, bukan 12 kotak model.
2. **O2, bernilai tinggi:** beri label transformasi deterministik pada jalur uji atau keterangan berlaku untuk seluruh subset. Ini menutup hal yang tersirat pada overview; B melaporkan Tabel 4.1 sudah menjelaskan transformasi uji sehingga bukan kontradiksi substantif.
3. **Keterbacaan Gambar 4.2:** susun cabang lebih kompak atau perbesar pada ekspor akhir. C mengonfirmasi label kecil pada halaman 5 dibanding teks badan, tetapi standalone terbaca dan kedua cabang tampak. Keterbacaan final merupakan syarat penyajian; tata letak tertentu tetap pilihan, bukan kewajiban mengganti diagram.
4. **O3:** sebut eksplisit rerata/SD atas tiga selisih berpasangan selain metrik per skenario, tanpa uji signifikansi atau interval kepercayaan baru.
5. **O4/O5:** padatkan penyangkalan berulang menjadi uraian positif dan konsistenkan istilah asing. Pertahankan batas kausal, pemisahan test, status rancangan, dan keterbatasan Grad-CAM.

Tiga tabel dan dua gambar layak dipertahankan karena fungsinya berbeda. Tidak perlu tabel komposisi data baru jika sudah merujuk Tabel 3.1, tabel MBConv panjang yang mengulang Bab II, atau jumlah gambar yang menyerupai Dzaki. Caption Tabel 4.2 terpisah dari badan pada render sementara merupakan kebutuhan pengaturan ekspor, bukan alasan mengganti isi tabel. Halaman 9 yang pendek juga tidak membuktikan kekurangan substansi.

## 5. Rekomendasi agar naskah tetap wajar

Pertahankan 4.1 sebagai pipeline dan 4.2 sebagai manualisasi sintetis. Penguatan W1 dapat berupa paragraf singkat dan label operasi, W2 berupa dua tingkat pemilihan yang eksplisit, W3 berupa batas waktu pembekuan yang diperbaiki. Hindari menjadikan bab ini daftar bantahan reviewer atau log administrasi proyek; keputusan terbuka yang panjang dapat tetap tercatat di dokumen kerja, dengan status dan batas waktunya jelas dalam naskah.

Jangan menyamakan dua sumber penelitian dengan kebutuhan classifier domain. Jangan menyebut total 1.573 citra sebagai pasien unik atau sebagai model ketiga. Jangan mengklaim split, benchmark, pelatihan, peningkatan tuning, signifikansi, atau identifikasi anatomi Grad-CAM sudah terbukti. Sebaliknya, jangan menurunkan keputusan proposal yang sudah tetap menjadi “usulan” hanya karena eksperimen belum dilakukan.

Handoff yang proporsional: revisi kejelasan W1–W3, pertimbangkan O1/O2 dan keterbacaan gambar, pertahankan struktur/protokol inti, lalu kunci keputusan operasional pada gerbang waktunya. Tidak diperlukan perombakan menyeluruh atau diagram training loop wajib.

## 6. Batas visual dan pekerjaan yang benar-benar dilakukan

Evaluator C membaca penuh empat dokumen di Bagian 2, lalu membuka dan melihat langsung melalui `view_image` tepat empat berkas yang sudah tersedia:

- `/tmp/bab41-visual-9hGoHl/page_02.png`: Gambar 4.1 utuh, caption, dua jalur, simpul kesiapan bersama, panah uji, dan label pasangan skenario.
- `/tmp/bab41-visual-9hGoHl/page_05.png`: Gambar 4.2 pada ukuran halaman, caption, rumus inferensi, uraian rancangan awal pelatihan, serta caption Tabel 4.2 di bawah halaman.
- `/tmp/bab41-visual-9hGoHl/figure_1.png`: label, persilangan panah, dan dependensi kedua jalur pada ukuran standalone.
- `/tmp/bab41-visual-9hGoHl/figure_2.png`: masukan 3 × 380 × 380, agregasi/kepala generik, percabangan logit ke BCE dan sigmoid, label acuan, serta panah balik pembaruan parameter.

Evaluator C **tidak** melihat sendiri PDF Dzaki 62–77, seluruh sembilan halaman Fatoni, atau halaman Fatoni lainnya; cakupan tersebut adalah pekerjaan A/B yang dilaporkan, bukan pemeriksaan ulang C. C tidak membuka draf sumber untuk audit baru, tidak memverifikasi hash naskah secara independen, tidak merender ulang, tidak memeriksa dataset/split/kode/hasil, dan tidak browsing. Konfirmasi visual langsung C terbatas pada empat objek di atas; penilaian isi di luar objek tersebut bersumber pada laporan A/B dan acuan proyek.

Render Fatoni merupakan ekspor sementara, bukan pagination Word/PDF skripsi final. Nomor render Fatoni berbeda dari nomor PDF/halaman tercetak Dzaki. Artefak `/tmp` dapat hilang dan bukan arsip permanen. Tidak dibuat kesimpulan baru tentang bibliografi, izin/etik, identitas pasien, perangkat, atau efektivitas model.

Satu-satunya berkas proyek yang dibuat evaluator C adalah laporan ini. Draf dan dataset tidak diubah.
