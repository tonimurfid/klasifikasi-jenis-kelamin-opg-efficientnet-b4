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

## Struktur Bab IV yang akan ditulis

| Bagian | Isi rancangan yang harus ada | Materi pendukung |
| --- | --- | --- |
| 4.1 Perancangan data penelitian | Sumber, unit citra versus pasien, usia, label, komposisi akhir, kriteria kelayakan dan batas interpretasi perbedaan perangkat. | **Tabel 4.1** komposisi dua sumber; jangan mengarang jumlah pasien/kelompok subjek. |
| 4.2 Perancangan alur sistem | Aliran dari verifikasi data dan pembagian berkelompok ke dua jalur pelatihan, pemilihan *checkpoint* pada validasi sumber, empat uji, metrik, dan Grad-CAM. | **Gambar 4.1** alur sistem; berbeda fungsi dari alur metodologi Gambar 3.1. |
| 4.3 Perancangan praproses dan pembagian data | Transformasi deterministik, augmentasi khusus train, pemeriksaan citra hasil transformasi, pembagian 70/15/15, keterkaitan antarcitra dalam satu subset, pemisahan sumber target dari tuning. | **Tabel 4.2** transformasi per subset; prosedur pemeriksaan *shortcut* nonanatomi. |
| 4.4 Perancangan model | Lima komponen Bab III: masukan/praproses, ekstraktor EfficientNet-B4, kepala satu *logit*, sigmoid dan BCE, serta optimisasi Adam. Jelaskan perbedaan BCE konseptual dan perhitungan berbasis *logit* yang stabil tanpa sigmoid ganda. | **Gambar 4.2** alur tensor–fitur–logit–probabilitas; rumus singkat bila perlu, tanpa menyalin ulang seluruh Bab II. |
| 4.5 Perancangan pelatihan dan tuning | Baseline lengkap, ruang dan anggaran pencarian, data train/validasi yang sah, pemilihan *checkpoint* memakai *balanced accuracy*, tiga *seed* final, satu aturan *checkpoint* per pasangan skenario. | **Tabel 4.3** parameter rancangan; nilai yang belum disetujui tidak disamarkan sebagai fakta. |
| 4.6 Perancangan pengujian | Matriks E1–E4, pasangan E1–E2 dan E3–E4 memakai *checkpoint*, *seed*, serta ambang 0,5 yang sama; 24 evaluasi final. | **Tabel 4.4** skenario; tidak ada baris model gabungan. |
| 4.7 Perancangan evaluasi kuantitatif | BA utama, metrik pelengkap, dukungan tiap kelas, aturan NA, selisih BA internal–lintas sumber, rerata/simpangan baku tiga *seed*, dan analisis kesalahan deskriptif. | Format keluaran selaras dengan Tabel 3.2; angka hasil baru pada Bab VI. |
| 4.8 Perancangan Grad-CAM | Lapisan dan target kelas yang konsisten, aturan delapan citra deterministik, *seed* pertama, pasangan baseline–hasil penyesuaian, keluaran *heatmap/overlay*, dan batas interpretasi. | Diagram/tabel seleksi citra hanya bila membantu; tidak perlu contoh citra pasien sebelum izin publikasi jelas. |
| 4.9 Ilustrasi dan pemeriksaan rancangan | Satu contoh numerik sintetis untuk *logit* → probabilitas → ambang 0,5 → BCE → matriks kebingungan/BA, lalu daftar pemeriksaan teknis sebelum implementasi. | Tandai jelas sebagai ilustrasi, bukan hasil penelitian atau manualisasi seluruh jaringan. |

## Perubahan yang diperlukan pada draf Bab IV lama

1. Hapus pembuka yang menyatakan empat skenario belum disetujui, dataset belum dibekukan, dan Bab I–III masih memuat model gabungan. Keempat skenario serta komposisi 1.573 citra sudah ada pada proposal final. Namun, jangan mengubah fakta bahwa pembagian data dan pelatihan belum dijalankan; verifikasi izin/etik dan identitas pasien tetap dibedakan dari pembekuan citra.
2. Isi tabel komposisi dengan jumlah citra dan rentang usia dari Bab III. Kolom jumlah kelompok subjek hanya diisi jika dapat dihitung secara sah dan dijelaskan sebagai kelompok konservatif, bukan pasien unik; jika tidak, hilangkan kolom itu dari tabel utama.
3. Ubah semua frasa “ambang akan dipilih/dikalibrasi” menjadi ambang tetap **0,5**. Ubah “metrik utama diusulkan” menjadi keputusan **balanced accuracy**. Untuk klaim perbandingan primer, ikuti analisis deskriptif proposal; jangan menjanjikan uji signifikansi atau *bootstrap* tanpa protokol tambahan.
4. Tetapkan pada uraian Grad-CAM aturan **delapan citra**, pemilihan sebelum prediksi, *seed* pertama, dan target kelas berdasarkan label sebenarnya. Rincian nama lapisan, interpolasi, dan transparansi masih boleh dijelaskan sebagai spesifikasi implementasi yang akan dicatat pada Bab V, bukan keputusan yang sudah diam-diam dilakukan.
5. Hapus kalimat yang menyatakan tidak ada kegiatan QC/pembekuan sama sekali. Sebaliknya, jelaskan seleksi citra yang sudah tercermin pada proposal final, sambil tidak mengklaim bahwa seluruh persetujuan etik, pembagian data, atau adjudikasi pasien telah selesai.
6. Tempatkan hasil pelatihan, jumlah run yang benar-benar sukses, grafik, dan skor pada Bab V–VI sesuai fungsinya. Bab IV cukup mendefinisikan rancangan, contoh sintetis, serta kriteria penerimaan implementasi.

## Keputusan yang masih perlu dikunci sebelum Bab IV dianggap siap dijalankan

- Nilai baseline yang benar-benar akan dipakai: *learning rate*, *batch size*, batas epoch, *weight decay*, aturan penghentian dini, augmentasi, dan versi bobot/pustaka. Proposal final menyebut Adam, tetapi tidak boleh meminjam nilai numerik dari draf lama tanpa keputusan baru.
- Ruang pencarian dan jumlah percobaan tuning per sumber, *seed* pencarian, daftar tiga *seed* final, aturan penanganan percobaan gagal, dan pemecah seri saat skor validasi sama.
- Aturan operasional pembagian berkelompok, pemeriksaan keterkaitan lintas sumber, serta tanggal pembekuan keputusan sebelum data uji dibuka. Nilai *seed* pembagian tidak dinyatakan sudah dipakai jika split belum dibuat.
- Status izin penggunaan dan publikasi citra, penelaahan/otorisasi data yang diperlukan, dan bukti pendukung bahwa model perangkat kedua institusi berbeda. Bab IV dapat menyatakan informasi yang diberikan peneliti, tetapi tidak boleh mengklaim efek kausal perangkat.

## Urutan pelaksanaan setelah rencana disetujui

1. Revisi draf Bab IV yang sudah ada sesuai struktur di atas, sambil mempertahankan bagian teknis yang konsisten dengan proposal final dan membuang status kerja lama dari isi naskah.
2. Periksa setiap rujukan silang ke Bab I–III, nomor tabel/gambar, nilai komposisi data, empat skenario, fungsi *loss*, ambang, *seed*, dan rancangan Grad-CAM.
3. Lakukan penyuntingan bahasa akademik sesuai KBBI/ejaan yang berlaku. Istilah asing yang perlu dicetak miring dibuat konsisten. Rujukan di dalam paragraf ditulis dengan kapital dan tebal, misalnya **Tabel 4.1** dan **Gambar 4.1**.
4. Serahkan Bab IV Markdown beserta daftar keputusan terbuka di luar naskah. Tidak mengubah PDF atau dataset pada tahap penulisan ini, dan tidak mengarang hasil eksperimen.
