# Basis Pengetahuan Skripsi Fatoni

> Dokumen kerja utama (single source of truth) untuk memahami, mengembangkan, dan menulis skripsi Fatoni Murfid Syaafii. Diperbarui: 10 Agustus 2026.

## 1. Identitas akademik

- **Nama:** Fatoni Murfid Syaafii
- **NIM:** 235150207111014
- **Universitas:** Universitas Brawijaya
- **Fakultas:** Fakultas Ilmu Komputer
- **Departemen/Program Studi:** Teknik Informatika
- **Keminatan:** Komputasi Cerdas
- **Bidang:** Computer Vision / Deep Learning
- **Jenis penelitian pada prap proposal:** Nonimplementatif
- **Tipe penelitian:** Analitik
- **Asal judul:** Usulan sendiri
- **Calon pembimbing:** Rizal Setya Perdana, S.Kom., M.Kom., Ph.D.
- **Tanggal prap proposal:** 15 Juli 2026

## 2. Judul dan fokus penelitian

### Judul pada prap proposal

**Klasifikasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4**

### Formulasi istilah yang disarankan

Dalam konteks forensik, istilah yang lebih presisi adalah **sex estimation** atau **estimasi jenis kelamin biologis**, bukan *gender classification*. Label penelitian berasal dari jenis kelamin biologis yang tercatat pada data, sedangkan gender memiliki makna identitas/konstruksi sosial yang berbeda.

Judul kerja yang lebih lengkap dan mencerminkan kontribusi:

> **Estimasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4 dengan Validasi Lintas Populasi dan Grad-CAM**

Judul ini masih perlu disesuaikan dengan panduan skripsi dan arahan pembimbing. Jangan mengganti judul final sebelum scope, ketersediaan data, dan desain evaluasi disepakati.

### Inti masalah

Identifikasi forensik membutuhkan estimasi jenis kelamin, terutama pada bencana massal atau jenazah yang terfragmentasi. Gigi dan struktur rahang relatif tahan terhadap dekomposisi, panas, dan benturan. OPG/orthopantomogram memberikan gambaran menyeluruh gigi dan rahang sehingga berpotensi dianalisis otomatis.

Metode manual biasanya menggunakan pengukuran morfometrik, misalnya dimensi mahkota atau sudut mandibula. Metode tersebut membutuhkan keahlian, waktu, dan dapat mengalami variasi antar-pengamat. CNN dapat belajar representasi visual langsung dari citra, tetapi performanya belum tentu menggeneralisasi ke populasi, rumah sakit, perangkat, dan protokol akuisisi yang berbeda.

## 3. Tujuan dan kontribusi yang diharapkan

### Tujuan utama

Menganalisis kemampuan EfficientNet-B4 berbasis transfer learning untuk mengestimasi jenis kelamin dewasa dari citra OPG, termasuk performa internal, generalisasi lintas populasi, dan pola area yang menjadi perhatian model melalui Grad-CAM.

### Kontribusi yang diharapkan

1. Menerapkan/fine-tune EfficientNet-B4 untuk klasifikasi biner jenis kelamin pada OPG dewasa.
2. Menguji generalisasi lintas populasi antara data FKG Universitas Brawijaya dan Kulliyyah of Dentistry, IIUM Malaysia.
3. Mengevaluasi performa menggunakan metrik yang lebih lengkap daripada accuracy saja.
4. Menganalisis interpretabilitas visual model dengan Grad-CAM.

Klaim kontribusi harus dibatasi pada data dan eksperimen yang benar-benar dilakukan. EfficientNet-B4 tidak boleh disebut sebagai arsitektur terbaik secara universal tanpa perbandingan yang sah.

## 4. Rumusan masalah

Rumusan pada prap proposal:

1. Bagaimana EfficientNet-B4 dapat diterapkan untuk mengklasifikasikan jenis kelamin berdasarkan citra OPG gigi dewasa?
2. Bagaimana performa model dalam mengklasifikasikan jenis kelamin?
3. Region anatomis apa yang paling berkontribusi berdasarkan visualisasi Grad-CAM?

### Rumusan yang lebih tajam untuk dipertimbangkan

1. Bagaimana performa EfficientNet-B4 yang di-fine-tune dari bobot pretrained dalam mengestimasi jenis kelamin dari OPG dewasa?
2. Bagaimana perbandingan performa model pada validasi internal dan pengujian eksternal lintas populasi UB–IIUM?
3. Bagaimana distribusi dan konsistensi aktivasi Grad-CAM pada region anatomi OPG antar-populasi?

Catatan: rumusan ketiga sebaiknya tidak langsung menyatakan bahwa Grad-CAM membuktikan region “paling berkontribusi”. Heatmap adalah indikasi perhatian model, bukan bukti kausal.

## 5. Dataset dan konteks populasi

- **Jenis citra:** Radiograf panoramik gigi / OPG.
- **Subjek:** Dewasa, usia minimal 18 tahun.
- **Sumber yang direncanakan:** FKG Universitas Brawijaya dan Kulliyyah of Dentistry, International Islamic University Malaysia.
- **Label:** Jenis kelamin biner sesuai label/metadata yang tersedia. Definisi label, sumber label, dan konsistensinya harus dijelaskan.
- **Klaim utama:** Validasi lintas populasi/domain UB–IIUM.

### Hal yang wajib diaudit sebelum eksperimen

- Jumlah pasien dan jumlah citra per institusi serta per kelas.
- Apakah satu pasien memiliki lebih dari satu OPG.
- Usia minimum, rentang usia, dan distribusi usia antar-populasi.
- Etnis/populasi, bila tersedia dan etis untuk dilaporkan.
- Merek/perangkat radiografi, resolusi, format, preprocessing awal, dan protokol akuisisi.
- Kriteria inklusi/eksklusi: kualitas citra, artefak, kehilangan gigi, lesi, implan, dan kondisi patologis.
- Kesetaraan definisi jenis kelamin antara kedua sumber data.
- Persetujuan etik, anonimisasi, izin penggunaan data, dan keamanan penyimpanan.

## 6. Desain evaluasi yang disarankan

### Prinsip split

Split harus **patient-level**, bukan image-level. Semua citra dari pasien yang sama harus berada pada subset yang sama untuk mencegah data leakage.

Split acak 70:15:15 hanya mengukur performa internal; split tersebut tidak cukup untuk mendukung klaim generalisasi lintas populasi.

### Evaluasi minimal

- **Internal:** train/validation/test dalam populasi yang sama, dengan stratifikasi pada level pasien.
- **Cross-population dua arah:** train UB → test IIUM dan train IIUM → test UB.
- Bila memungkinkan, gunakan validation dari sumber training dan jangan memakai test eksternal untuk tuning.
- Laporkan performa per institusi dan per kelas, bukan hanya agregat.
- Jika jumlah data memungkinkan, pertimbangkan repeated runs atau k-fold patient-level pada data training/internal.

### Interpretasi domain shift

Penurunan performa pada external test set dapat berasal dari perbedaan populasi, usia, perangkat, kualitas citra, preprocessing, atau distribusi klinis. Metadata domain harus dicatat agar penurunan tidak langsung disimpulkan sebagai efek etnis.

## 7. Rancangan model

- **Backbone:** EfficientNet-B4.
- **Pendekatan:** Transfer learning dari pretrained weights, kemungkinan ImageNet.
- **Input yang direncanakan:** 380 × 380 piksel, sesuai konfigurasi EfficientNet-B4.
- **Output:** Binary classifier head dengan sigmoid.
- **Loss:** Binary cross-entropy sebagai baseline.
- **Optimizer:** Adam.
- **Learning rate awal:** 1 × 10⁻⁴.

### Hal yang harus dijelaskan dalam proposal

- Bobot pretrained yang dipakai dan alasan pemilihannya.
- Apakah backbone dibekukan pada fase awal lalu di-fine-tune bertahap.
- Struktur classifier head, dropout, dan regularisasi.
- Batch size, jumlah epoch, early stopping, checkpoint, scheduler, seed, dan hardware.
- Penanganan citra grayscale: replikasi menjadi tiga kanal atau modifikasi layer pertama.
- Penanganan aspect ratio OPG yang lebar. Resize langsung dapat mendistorsi anatomi; pertimbangkan resize dengan padding atau strategi cropping yang tidak menghapus maksila, mandibula, dan struktur penting.

### Baseline/ablation yang realistis

EfficientNet-B4 adalah model utama, tetapi interpretasi hasil akan lebih kuat bila ada baseline sederhana yang realistis, misalnya EfficientNet-B0 atau ResNet-50/DenseNet-121. Jika sumber daya terbatas, minimal bandingkan model utama dengan baseline yang dilatih menggunakan pipeline dan split yang sama. Jangan menambah banyak arsitektur tanpa tujuan karena dapat memperlebar scope skripsi.

## 8. Preprocessing dan augmentasi

Tahap yang direncanakan:

1. Quality control dan penghapusan/penandaan citra yang tidak layak.
2. Cropping yang konsisten.
3. Resize ke ukuran input model.
4. Normalisasi sesuai pretrained backbone.
5. Augmentasi hanya pada data training.

Augmentasi yang masuk akal: rotasi kecil, translasi ringan, variasi contrast/intensity yang realistis, dan noise terbatas. Hindari transformasi yang mengubah anatomi secara tidak fisiologis. Horizontal flip perlu dipertimbangkan hati-hati karena dapat memengaruhi orientasi dan metadata anatomi, walaupun sebagian morfologi bersifat bilateral.

## 9. Metrik dan analisis statistik

Laporkan minimal:

- accuracy;
- precision;
- recall/sensitivity;
- specificity;
- F1-score;
- balanced accuracy bila kelas tidak seimbang;
- AUROC dan, bila relevan karena imbalance, AUPRC;
- confusion matrix.

Tambahkan confidence interval 95%, misalnya bootstrap pada level pasien. Jelaskan unit resampling agar satu pasien tidak dihitung sebagai observasi independen berulang. Laporkan distribusi kelas dan gunakan class-weighted loss bila imbalance bermakna. Focal loss hanya dipakai bila ada alasan dan analisis yang jelas.

Accuracy saja tidak cukup, terutama bila distribusi kelas atau threshold tidak seimbang. Threshold, calibration, dan probabilitas prediksi juga layak diperhatikan bila model disebut sebagai alat bantu forensik.

## 10. Grad-CAM dan batas interpretasi

Grad-CAM (Selvaraju et al., 2017) dapat digunakan untuk menghasilkan heatmap aktivasi kelas pada layer konvolusional terakhir EfficientNet-B4.

Rencana analisis:

1. Pilih layer target secara eksplisit.
2. Hasilkan heatmap untuk prediksi benar dan salah.
3. Overlay heatmap pada OPG asli.
4. Kelompokkan secara deskriptif area yang disorot: gigi, mandibula, maksila, sinus, atau background.
5. Bandingkan pola antar-populasi dan antar-kelas.

Penguatan yang disarankan:

- ROI anatomi bila anotasi tersedia.
- Persentase/proporsi aktivasi di ROI versus background.
- Occlusion test atau faithfulness test sederhana.
- Penilaian blinded oleh ahli, bila feasible.

Grad-CAM tidak membuktikan kausalitas, tidak otomatis menunjukkan anatomi yang benar, dan tidak boleh dipakai untuk menyimpulkan mekanisme biologis tanpa validasi tambahan.

## 11. Peta literatur dan fungsi evidensinya

### Forensik dan biological variation

- Heng, Manica, & Franco (2022): review teknik estimasi jenis kelamin dalam forensic dentistry. Mendukung konteks masalah dan keterbatasan metode konvensional.
- Khamis et al. (2014): odontometric sex variation pada orang Malaysia. Mendukung isu variasi dimorfisme, tetapi bukan studi CNN dan bukan validasi OPG lintas populasi.
- Lukacs & Kuswandari (2022): dimorfisme ukuran mahkota gigi sulung Melayu. Relevan sebagai latar variasi biologis, tetapi tidak menjadi bukti langsung untuk OPG dewasa.

### Deep learning pada OPG

- Franco et al. (2022): diagnostic performance CNN untuk dental sexual dimorphism. Mendukung feasibility CNN.
- Ciconelle et al. (2023): analisis lebih dari 200.000 radiograf panoramik. Mendukung kelayakan skala besar, tetapi hasilnya tidak otomatis berlaku pada Indonesia/Malaysia.
- Hirunchavarod et al. (2024): DeepToothDuo, multitask age-sex estimation dan interpretability pada radiograf panoramik.
- Park et al. (2024): multi-task estimation sex dan chronological age pada populasi Korea, dengan ForensicNet/EfficientNet-B3, attention branch, dan CBAM. Mendukung relevansi attention dan pentingnya validasi populasi.

### Model dan interpretabilitas

- Tan & Le (2019): EfficientNet dan compound scaling. Mendukung alasan arsitektur, bukan bukti B4 paling unggul untuk dataset ini.
- Selvaraju et al. (2017): Grad-CAM. Mendukung metode visual explanation.

## 12. Referensi awal (APA 7; verifikasi final tetap wajib)

> Daftar penulis lengkap, volume/issue, halaman, DOI, dan metadata harus dicocokkan dengan PDF/publisher sebelum dimasukkan ke daftar pustaka final kampus.

- Ciconelle, A. C. M., Rocha, B. A., Vianna, L. G. R., Kim, J. H., Costa, J. O., Vicente, R., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376
- Franco, A., Porto, L., Heng, D., Murray, J., Lygate, A., Franco, R., et al. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, Article 17230. https://doi.org/10.1038/s41598-022-21294-1
- Heng, D., Manica, S., & Franco, A. (2022). Forensic dentistry as an analysis tool for sex estimation: A review of current techniques. *Research and Reports in Forensic Medical Science, 12*, 25–39. https://doi.org/10.2147/RRFMS.S334796
- Hirunchavarod, N., et al. (2024). Deeptoothduo: Multi-task age-sex estimation and understanding via panoramic radiograph. *Proceedings of IEEE ISBI*. https://doi.org/10.1109/ISBI56570.2024.10635634
- Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019
- Lukacs, J. R., & Kuswandari, S. (2022). Crown dimensions of Malay deciduous teeth: Sex dimorphism and tooth size in Asia. *Archives of Oral Biology, 141*, 105481. https://doi.org/10.1016/j.archoralbio.2022.105481
- Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of ICCV*, 618–626. https://doi.org/10.1109/ICCV.2017.74
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *Proceedings of ICML*, 6105–6114. https://proceedings.mlr.press/v97/tan19a.html

## 13. Risiko metodologis utama

1. **Data leakage:** duplicate/serial OPG pasien tersebar antar split.
2. **Domain shift:** perangkat, protokol, kualitas, dan populasi berbeda.
3. **Confounding:** model belajar artefak institusi, marker, cropping, atau metadata, bukan anatomi.
4. **Class imbalance:** accuracy terlihat tinggi karena kelas mayoritas.
5. **Age confounding:** distribusi usia berbeda dan model mungkin menangkap sinyal usia.
6. **Overclaim XAI:** heatmap dianggap bukti anatomi/kausalitas.
7. **Ukuran dataset kecil:** EfficientNet-B4 berisiko overfitting dan membutuhkan resource besar.
8. **Klaim representativitas:** dua institusi tidak otomatis merepresentasikan seluruh populasi Indonesia/Malaysia.

## 14. Checklist sebelum proposal final

- [ ] Panduan fakultas/prodi sudah dipahami dan format mengikuti versi terbaru.
- [ ] Istilah sex/gender dipilih konsisten.
- [ ] Judul, rumusan masalah, tujuan, dan kontribusi saling selaras.
- [ ] Akses dan izin dataset UB serta IIUM sudah realistis.
- [ ] Etik, anonimisasi, dan perlindungan data dijelaskan.
- [ ] Unit analisis dan patient-level split ditetapkan.
- [ ] Desain UB→IIUM dan IIUM→UB ditetapkan.
- [ ] Kriteria inklusi/eksklusi dan quality control ditulis.
- [ ] Preprocessing tidak mendistorsi anatomi.
- [ ] Baseline dan konfigurasi EfficientNet-B4 ditetapkan.
- [ ] Metrik, CI 95%, seed, dan prosedur statistik ditetapkan.
- [ ] Protokol Grad-CAM dan batas klaim interpretasi ditetapkan.
- [ ] Semua referensi diverifikasi dari sumber primer.

## 15. Pertanyaan terbuka untuk dikunci

1. Berapa jumlah subjek unik dan distribusi kelas di UB serta IIUM?
2. Apakah kedua dataset sudah memiliki izin etik dan label jenis kelamin yang konsisten?
3. Apakah target utama benar-benar validasi cross-population, atau hanya evaluasi pada dataset gabungan?
4. Apakah pembimbing mengizinkan baseline pembanding selain EfficientNet-B4?
5. Apakah tersedia anotasi ROI atau ahli untuk menilai Grad-CAM?
6. Apakah penelitian “nonimplementatif” berarti analisis eksperimental tetap dilakukan menggunakan model yang sudah tersedia, atau ada batasan implementasi khusus dari prodi?
7. Format bab, batas halaman/kata, gaya sitasi, dan ketentuan gambar/tabel apa yang diwajibkan panduan skripsi?

## 16. Prinsip kerja Inut untuk skripsi ini

- Menjaga konsistensi antara klaim, data, desain eksperimen, dan bukti.
- Memisahkan fakta dari literatur, asumsi desain, dan hasil eksperimen.
- Mengutamakan validasi eksternal/patient-level dan audit leakage.
- Tidak menyebut Grad-CAM sebagai bukti kausal.
- Memverifikasi referensi primer sebelum penulisan final.
- Menyesuaikan seluruh struktur penulisan dengan panduan resmi kampus setelah panduan diterima.

## 17. Panduan resmi Filkom UB v3.0 yang sudah dipahami

**Sumber:** *Panduan Skripsi Fakultas Ilmu Komputer Universitas Brawijaya, Versi 3.0*, ditetapkan 20 Agustus 2018. Dokumen yang dianalisis terdiri atas 248 halaman PDF. Nomor halaman di bawah merujuk nomor halaman isi panduan; bila perlu, PDF page dapat berbeda karena bagian awal memakai angka Romawi.

### 17.1 Klasifikasi resmi penelitian Fatoni

- Program Studi Teknik Informatika memiliki bidang Komputasi Cerdas (KC).
- KC pada Tabel 2.6 hanya mengizinkan tipe **nonimplementatif-deskriptif** dan **nonimplementatif-analitik**; tipe implementatif tidak ditandai relevan (hlm. 26).
- Penelitian nonimplementatif berfokus pada investigasi/analisis; software atau hardware yang dibuat hanya alat bantu, bukan artefak utama (hlm. 8–9).
- Untuk KC, artefak utama adalah **hasil investigasi atau hasil analisis**, bukan aplikasi/model software semata (hlm. 13; Lampiran A.1 hlm. 110–111).
- Desain Fatoni paling konsisten dengan **nonimplementatif–analitik/eksperimen**: model deep learning dipakai sebagai metode analisis, sedangkan artefak utamanya adalah hasil analisis performa dan generalisasi.

### 17.2 Kecukupan yang wajib dijaga

Kriteria umum berlaku untuk semua skripsi (hlm. 19–24):

1. **Keunikan:** minimal satu dari metode, data, atau mekanisme pengujian harus berbeda dari penelitian sebelumnya; pengulangan mutlak didefinisikan sebagai kesamaan latar belakang, objek, metode, data, dan pengujian.
2. **Objek jelas:** untuk data kuantitatif harus dijelaskan validitas sumber data, prosedur pengumpulan, dan penentuan sampel dari populasi.
3. **Hasil sistematis:** sajikan data terolah, analisis ilmiah yang mengacu pada metodologi, dan jawaban yang tepat terhadap rumusan masalah.
4. Untuk nonimplementatif, bila menggunakan data primer harus dijelaskan teknik pengumpulan, validasi data, serta rancangan pengolahan/analisis data.

Kriteria khusus KC (Lampiran A.1, hlm. 110–111):

- Kasus harus didasarkan pada permasalahan nyata; konstruksinya perlu survei, wawancara, atau pengamatan langsung.
- Data sekunder boleh digunakan bila akuisisinya dapat dipertanggungjawabkan; untuk UB–IIUM, dokumentasi asal data, izin, etik, anonimisasi, dan validitas label harus ditulis eksplisit.
- Objek antar-penelitian dibedakan terutama berdasarkan karakteristik perlakuan data.
- Jenis kasus harus selaras dengan Rencana Induk Penelitian UB.
- Metode/algoritme harus pernah dipelajari atau diperkaya dari jurnal/konferensi nasional maupun internasional bereputasi dan sesuai dengan karakter data/problem.
- Harus ada patokan pengujian dan hasil yang terukur; contoh ukuran yang disebut panduan meliputi accuracy, error rate, precision, recall, F-measure, ROC, dan lainnya.
- Untuk eksperimen KC: konstruksi kasus harus menghasilkan karakteristik masalah dari perspektif machine learning; pengumpulan data dapat berupa observasi, wawancara, survei, sampling, atau data sekunder; pengujian mencakup parameter standar metode **ditambah analisis kinerja komputasi** (kompleksitas waktu, durasi eksekusi, memori, dan sebagainya); digunakan **lebih dari dua macam metode evaluasi**; dan eksperimen membandingkan minimal **dua algoritme**.

Implikasi langsung: EfficientNet-B4 boleh tetap menjadi model utama, tetapi proposal perlu menjelaskan baseline/algoritme pembanding dan analisis komputasi. Jika pembimbing menyetujui satu-model study, alasan metodologis dan interpretasi terhadap indikator KC harus dikunci secara tertulis sebelum eksperimen.

### 17.3 Struktur penulisan yang berlaku

Bagian awal (hlm. 28–32): sampul, pengesahan/persetujuan, pernyataan orisinalitas, prakata, abstrak, abstract, daftar isi, daftar tabel, daftar gambar, daftar lampiran, dan daftar istilah/simbol/singkatan bila diperlukan.

Bagian utama (hlm. 28, 33–46):

1. Bab 1 Pendahuluan: latar belakang, rumusan masalah, tujuan, manfaat, batasan masalah, sistematika pembahasan.
2. Bab 2 Landasan Kepustakaan: teori, konsep, metode, dan penelitian terdahulu yang relevan; boleh diberi judul tematik bila lebih deskriptif.
3. Bab 3 Metodologi Penelitian: tipe penelitian, strategi/rancangan, subjek atau unit analisis, lokasi, pengumpulan data, analisis data, perangkat pendukung, dan alasan pemilihan metode.
4. Bab 4 sampai n: hasil dan pembahasan; jumlah serta penamaan bab boleh tematik dan disesuaikan karakter penelitian.
5. Bab penutup: kesimpulan dan saran secara terpisah.

Untuk desain Fatoni, struktur yang paling defensible adalah Bab 4 Hasil Eksperimen, Bab 5 Pembahasan/Analisis Generalisasi dan Interpretabilitas, Bab 6 Penutup; atau Bab 4 Hasil dan Pembahasan bila lebih mudah dibaca. Panduan membolehkan hasil dan pembahasan dipisah, digabung dalam satu bab, atau dilebur secara naratif (hlm. 42–45).

### 17.4 Aturan substansi yang harus diterapkan

- Latar belakang harus menurunkan masalah dari fakta pustaka/lapangan dan menjelaskan urgensinya; rumusan masalah berbentuk pertanyaan; tujuan berbentuk pernyataan sederhana; manfaat menyebut kontribusi/stakeholder; batasan menyatakan ruang lingkup; dan sistematika menunjukkan susunan laporan (hlm. 9–11).
- Landasan kepustakaan harus membahas penelitian terdahulu sekaligus perbedaan/kontribusi penelitian, serta teori/metode dari berbagai sumber (hlm. 10).
- Metodologi harus menjelaskan bukan hanya apa yang dilakukan, tetapi mengapa metode dipilih; hasil pelaksanaan metode tidak ditaruh di Bab 3 (hlm. 40–41).
- Untuk penelitian ini, metodologi harus memuat patient-level split, sumber/populasi UB–IIUM, definisi unit analisis, preprocessing, augmentasi, konfigurasi EfficientNet-B4, baseline, skema validasi internal dan eksternal, metrik, confidence interval/statistik, analisis komputasi, serta prosedur Grad-CAM.
- Bab hasil menyajikan data terolah dan urut; Bab pembahasan menafsirkan hasil untuk menjawab masalah, mengevaluasi ketercapaian tujuan, mengaitkan dengan teori/literatur, serta membahas keterbatasan (hlm. 42–43).
- Kesimpulan harus singkat, tepat, tidak memuat informasi baru, dan menjawab rumusan masalah; saran harus realistis serta dapat diarahkan pada metode, instrumen, populasi, atau sampel (hlm. 45–46).

### 17.5 Format teknis penting

- Kertas HVS 70 mg A4, satu sisi; margin kiri 4 cm, atas/kanan/bawah 3 cm (hlm. 47).
- Font Calibri: judul bab 16 pt; subbab level 2 dan 3 sebesar 14 pt; level 4 sebesar 12 pt; badan teks 12 pt. Spasi badan teks satu spasi.
- Nomor halaman bagian awal memakai Romawi kecil mulai sampul dalam; bagian utama/akhir memakai Arab mulai Bab 1; posisi tengah bawah (hlm. 47–48).
- Bahasa Indonesia baku; istilah asing yang belum diserap dicetak miring, kecuali nama.
- Persamaan diberi nomor berdasarkan bab dan urutan, misalnya (3.10).
- Nomor dan judul tabel diletakkan di atas, tebal, ringkas, tanpa titik akhir; nomor dan judul gambar diletakkan di bawah. Semua tabel/gambar harus dirujuk dalam teks, termasuk yang di lampiran; sumber eksternal wajib disitasi (hlm. 49–51).
- Kode sumber dibatasi pada bagian penting; pseudocode lebih disarankan. Bila wajib ditampilkan, gunakan Courier New 9 pt, single spacing, dan nomor baris (hlm. 51–52).

### 17.6 Abstrak, sitasi, dan integritas akademik

- Abstrak umumnya 200–300 kata, berisi apa/mengapa, bagaimana, hasil penting, dan kesimpulan; tanpa sitasi, gambar, tabel, rumus, jargon yang tidak dijelaskan, atau angka berlebihan. Kata kunci normalnya 5–7 (hlm. 31–32).
- Sistem referensi adalah adaptasi Harvard–Anglia/nama–tahun. Semua sumber yang disitasi dalam teks harus ada di daftar referensi dan sebaliknya; daftar referensi diurutkan berdasarkan nama belakang dan tahun (hlm. 46, 53–54).
- Parafrase tetap harus disitasi; kutipan langsung harus diberi tanda kutip dan sitasi; metadata sumber harus diverifikasi. Panduan merekomendasikan Mendeley/Zotero/Word untuk menjaga konsistensi.
- Plagiarisme mencakup penyalinan kata/ide tanpa kredit, kutipan tanpa tanda kutip, sumber palsu, parafrase yang mempertahankan struktur kalimat, dan dominasi materi sumber lain (hlm. 52–53).

### 17.7 Evaluasi dan administrasi yang relevan

- Seminar hasil menilai sistematika, kemampuan menjelaskan, teknik presentasi, sikap, kreativitas, dan manajemen waktu; skala 1–7 (hlm. 72).
- Nilai akhir terdiri dari seminar hasil 5%, ujian skripsi 85%, dan naskah publikasi 10%. Nilai ujian menggabungkan pembimbing 60% dan penguji 40% (hlm. 73–75).
- Kelulusan mensyaratkan nilai akhir dan setiap kriteria lebih dari 55. Revisi mayor wajib; revisi minor wajib bila disetujui pembimbing. Revisi normal diselesaikan dalam 30 hari (hlm. 75–76).
- Panduan menetapkan proses skripsi dalam satu semester dan menyediakan milestone P0, P1 minimal 50%, dan P2 minimal 80%; jadwal aktual mengikuti kalender fakultas (hlm. 20, 78–82).
- Versi panduan ini bertanggal 2018, sehingga aturan administratif/format yang mungkin sudah diperbarui harus dikonfirmasi ke prodi, pembimbing, atau akademik sebelum pengajuan final.

### 17.8 Keputusan kerja setelah membaca panduan

1. Pertahankan klasifikasi kerja **KC–nonimplementatif–analitik**.
2. Tambahkan eksperimen pembanding minimal dua algoritme/model dan analisis kinerja komputasi, kecuali ada keputusan pembimbing yang terdokumentasi untuk menyederhanakan scope.
3. Jadikan UB–IIUM sebagai perbedaan data dan mekanisme pengujian yang mendukung keunikan, tetapi jangan mengklaim representasi seluruh populasi Indonesia/Malaysia.
4. Susun proposal dengan Bab 1–3 sesuai struktur resmi; tempatkan hasil aktual, tabel metrik, cross-population evaluation, dan Grad-CAM di bab hasil/pembahasan.
5. Gunakan template Filkom bila tersedia, karena panduan menyebut template sebagai acuan style, multilevel list, dan konsistensi format (hlm. 27–28).
