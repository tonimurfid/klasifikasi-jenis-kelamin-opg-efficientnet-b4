# Rencana penyusunan Bab IV Perancangan

## Arah dan batas pekerjaan

Bab IV akan menjadi **Perancangan**, diikuti Bab V Implementasi dan Bab VI Hasil dan Pembahasan. Acuan isi yang sudah ditetapkan ialah proposal final Bab I–III; draf Bab IV lama dipakai sebagai bahan kerja, bukan sebagai sumber keputusan yang lebih tinggi. Penulisan Bab IV menjelaskan rancangan sistem dan protokol eksperimen, bukan melaporkan pelatihan atau skor yang belum diperoleh. Naskah bab tidak memuat nama berkas kerja, path, nomor versi rilis, label status editor, ataupun keterangan administrasi internal.

Keputusan yang harus konsisten sejak pembuka hingga penutup Bab IV:

1. Citra OPG dewasa usia **≥18,0 tahun**, termasuk tepat 18,0 tahun. Terdapat **1.573 citra**: FKG UB 313 (195 perempuan, 118 laki-laki) dan IIUM 1.260 (802 perempuan, 458 laki-laki). Angka gabungan hanya untuk inventarisasi, bukan model ketiga atau jumlah pasien unik.
2. Kedua institusi menggunakan **model perangkat radiografi panoramik yang berbeda** tanpa perlu menyebut merek atau tipe. Hal ini memotivasi pengujian lintas sumber; perbedaan performa tidak membuktikan besarnya efek perangkat karena komposisi subjek, protokol, dan kualitas citra juga dapat berbeda.
3. Empat skenario E1 FKG UB → FKG UB, E2 FKG UB → IIUM, E3 IIUM → IIUM, dan E4 IIUM → FKG UB. Dua model sumber dilatih terpisah; tiap sumber mempunyai baseline dan hasil penyesuaian hiperparameter. Tiga *seed* pelatihan final pada pembagian data tetap menghasilkan **12 pelatihan final dan 24 evaluasi skenario**, di luar percobaan penyesuaian hiperparameter.
4. Salinan berkas yang identik dikeluarkan. Citra hampir sama yang telah ditinjau tetap disimpan dan harus berada pada subset yang sama. **Pembagian train/validasi/test belum dilaksanakan**; Bab IV hanya merancangnya dengan target 70/15/15, menjaga label bila memungkinkan dan mendahulukan integritas kelompok daripada proporsi tepat.
5. Masukan 380 × 380 piksel, *padding* simetris, replikasi *grayscale* menjadi tiga kanal, dan normalisasi sesuai bobot pralatih. Augmentasi hanya pada data latih. EfficientNet-B4 berbobot pralatih mempunyai kepala biner satu *logit*, optimisasi Adam, dan BCE tanpa pembobotan kelas. Laki-laki adalah kelas positif (1); ambang inferensi **tetap 0,5**, tidak dikalibrasi dari data uji.
6. *Balanced accuracy* adalah metrik utama sekaligus dasar pemilihan konfigurasi/*checkpoint* pada validasi sumber. Accuracy, precision, recall/sensitivity, specificity, F1-score, AUC-ROC, dan matriks kebingungan adalah pelengkap. Perbandingan internal–lintas sumber serta baseline–hasil penyesuaian bersifat **deskriptif**; tidak ada klaim signifikansi atau interval kepercayaan yang belum dirancang.
7. Grad-CAM menggunakan lapisan konvolusional yang sama: dua citra perempuan dan dua laki-laki dari masing-masing sumber uji (**delapan citra unik**), dipilih secara deterministik menurut urutan SHA-256 dari identitas sumber dan citra sebelum melihat prediksi. Citra yang sama dibandingkan antar-konfigurasi dan kedua model, memakai *seed* pelatihan pertama; kelas target mengikuti label sebenarnya. Interpretasi bersifat kualitatif, bukan identifikasi struktur anatomis definitif.

## Struktur Bab IV yang disepakati dan status drafting

Diperbarui 27 September 2026: dua bagian besar, **4.1 Perancangan Alur Sistem** dan **4.2 Perhitungan Manual**, sudah didraf dalam Markdown. Bagian 4.1 diperkuat berdasarkan evaluasi silang; 4.2 kini memuat sembilan subbagian dengan contoh jaringan kecil yang mencakup operasi utama EfficientNet, propagasi balik hingga masukan, Adam, metrik, dan Grad-CAM. Angka contoh seluruhnya sintetis, bukan hasil penelitian. Akses GPU L40 dikonfirmasi peneliti, tetapi split dan seluruh eksperimen belum dijalankan. Dataset final dewasa sebelumnya telah diverifikasi ulang di lokal dan HF; tugas penulisan ini tidak mengubah rilis dataset. Riwayat draf lengkap tersedia pada [catatan 27 September](CATATAN_DRAFT_BAB4_20260927.md), sedangkan pemeriksaan manualisasi terbaru tersedia pada [catatan MBConv](CATATAN_MANUALISASI_MBCONV_20260927.md).

| Bagian | Isi rancangan yang harus ada | Materi pendukung |
| --- | --- | --- |
| 4.1.1 Gambaran alur dan peran sumber data | Dua jalur model, unit citra, usia, masukan/keluaran, motivasi perbedaan perangkat dan batas kausal. | **Gambar 4.1** alur keseluruhan; komposisi merujuk **Tabel 3.1**. |
| 4.1.2 Penyiapan citra dan pembagian data | Kelompok lintas sumber, target 70/15/15, praproses deterministik dan augmentasi hanya latih. | **Tabel 4.1** transformasi menurut subset. |
| 4.1.3 Arsitektur dan aliran prediksi | EfficientNet-B4, satu logit, BCE berbasis logit untuk pelatihan, sigmoid/ambang untuk inferensi. | **Gambar 4.2** aliran fitur dan fungsi objektif. |
| 4.1.4 Pelatihan dan pemilihan model | Uji perangkat L40, baseline/tuning, checkpoint validasi sumber dan tiga seed. | **Tabel 4.2** parameter tetap versus rancangan awal. |
| 4.1.5 Pengujian dan evaluasi | E1–E4, checkpoint berpasangan, 24 evaluasi yang direncanakan, BA utama dan metrik pelengkap. | **Tabel 4.3** skenario; keluaran mengikuti **Tabel 3.2**. |
| 4.1.6 Visualisasi Grad-CAM | Delapan citra deterministik, target label acuan, seed pertama, dan batas interpretasi. | Rincian lapisan dan overlay dikunci sebelum digunakan. |
| 4.2 Perhitungan Manual | Pemetaan dimensi B4; konvolusi awal, BN/SiLU, MBConv dengan SE/residual, konvolusi akhir, kepala, BCE, backward, Adam, metrik, dan Grad-CAM. | Sudah didraf; seluruh angka contoh sintetis. Keseluruhan bab memuat tiga gambar, sebelas tabel, dan 26 persamaan. |

## Perubahan pada draf Bab IV lama

Draf lama sudah diarsipkan dan struktur baru sudah diterapkan pada 4.1. Butir di bawah menjadi alasan penyelarasan, bukan keputusan yang masih tertunda.

1. Hapus pembuka yang menyatakan empat skenario belum disetujui, dataset belum dibekukan, dan Bab I–III masih memuat model gabungan. Keempat skenario serta komposisi 1.573 citra sudah ada pada proposal final. Namun, jangan mengubah fakta bahwa pembagian data dan pelatihan belum dijalankan; verifikasi izin/etik dan identitas pasien tetap dibedakan dari pembekuan citra.
2. Komposisi citra mengikuti Bab III dengan rujukan **Tabel 3.1**, tanpa mengulang tabel atau mengarang jumlah pasien. Kelompok pembagian tidak disamakan dengan pasien unik.
3. Ubah semua frasa “ambang akan dipilih/dikalibrasi” menjadi ambang tetap **0,5**. Ubah “metrik utama diusulkan” menjadi keputusan **balanced accuracy**. Untuk klaim perbandingan primer, ikuti analisis deskriptif proposal; jangan menjanjikan uji signifikansi atau *bootstrap* tanpa protokol tambahan.
4. Tetapkan pada uraian Grad-CAM aturan **delapan citra**, pemilihan sebelum prediksi, *seed* pertama, dan target kelas berdasarkan label sebenarnya. Rincian nama lapisan, interpolasi, dan transparansi masih boleh dijelaskan sebagai spesifikasi implementasi yang akan dicatat pada Bab V, bukan keputusan yang sudah diam-diam dilakukan.
5. Hapus kalimat yang menyatakan tidak ada kegiatan QC/pembekuan sama sekali. Sebaliknya, jelaskan seleksi citra yang sudah tercermin pada proposal final, sambil tidak mengklaim bahwa seluruh persetujuan etik, pembagian data, atau adjudikasi pasien telah selesai.
6. Tempatkan hasil pelatihan, jumlah run yang benar-benar sukses, grafik, dan skor pada Bab V–VI sesuai fungsinya. Bab IV cukup mendefinisikan rancangan, contoh sintetis, serta kriteria penerimaan implementasi.

## Keputusan yang masih perlu dikunci sebelum Bab IV dianggap siap dijalankan

Daftar lebih rinci dan kedudukan angka awal berada di [catatan drafting](CATATAN_DRAFT_BAB4_20260926.md). Angka batch/epoch/patience serta ruang pencarian dalam draf merupakan usulan, bukan hasil benchmark atau keputusan optimal.

- Nilai baseline yang benar-benar akan dipakai: *learning rate*, *batch size*, batas epoch, *weight decay*, aturan penghentian dini, augmentasi, dan versi bobot/pustaka. Proposal final menyebut Adam, tetapi tidak boleh meminjam nilai numerik dari draf lama tanpa keputusan baru.
- Ruang pencarian dan jumlah percobaan tuning per sumber, *seed* pencarian, daftar tiga *seed* final, aturan penanganan percobaan gagal, dan pemecah seri saat skor validasi sama.
- Aturan operasional pembagian berkelompok, pemeriksaan keterkaitan lintas sumber, serta tanggal pembekuan keputusan sebelum data uji dibuka. Nilai *seed* pembagian tidak dinyatakan sudah dipakai jika split belum dibuat.
- Status izin penggunaan dan publikasi citra, penelaahan/otorisasi data yang diperlukan, dan bukti pendukung bahwa model perangkat kedua institusi berbeda. Bab IV dapat menyatakan informasi yang diberikan peneliti, tetapi tidak boleh mengklaim efek kausal perangkat.

## Urutan pelaksanaan setelah rencana disetujui

1. Revisi draf Bab IV yang sudah ada sesuai struktur di atas, sambil mempertahankan bagian teknis yang konsisten dengan proposal final dan membuang status kerja lama dari isi naskah.
2. Periksa setiap rujukan silang ke Bab I–III, nomor tabel/gambar, nilai komposisi data, empat skenario, fungsi *loss*, ambang, *seed*, dan rancangan Grad-CAM.
3. Lakukan penyuntingan bahasa akademik sesuai KBBI/ejaan yang berlaku. Istilah asing yang perlu dicetak miring dibuat konsisten. Rujukan di dalam paragraf ditulis dengan kapital dan tebal, misalnya **Tabel 4.1** dan **Gambar 4.1**.
4. Serahkan Bab IV Markdown beserta daftar keputusan terbuka di luar naskah. Tidak mengubah PDF atau dataset pada tahap penulisan ini, dan tidak mengarang hasil eksperimen.
