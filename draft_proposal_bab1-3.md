# DRAFT PROPOSAL SKRIPSI

## Evaluasi Lintas Cohort EfficientNet-B4 untuk Estimasi Jenis Kelamin Biologis dari Radiograf Panoramik Gigi Dewasa

**Disusun oleh:** Fatoni Murfid Syaafii  
**NIM:** 235150207111014  
**Program Studi:** Teknik Informatika  
**Jurusan:** Teknik Informatika  
**Fakultas:** Ilmu Komputer  
**Universitas:** Universitas Brawijaya  

> Catatan drafting: bagian bertanda `[PERLU DIKONFIRMASI]` membutuhkan data atau keputusan pembimbing. Angka hasil eksperimen belum ditulis karena penelitian belum dilakukan.

# BAB 1 PENDAHULUAN

## 1.1 Latar Belakang

Estimasi jenis kelamin biologis merupakan salah satu komponen dalam pembuatan profil forensik dan dapat membantu mempersempit kandidat pada proses identifikasi manusia. Dalam kedokteran gigi forensik, gigi dan struktur rahang dapat memberikan informasi karena karakteristik morfologinya relatif bertahan dan dapat terdokumentasi melalui radiograf. Namun, estimasi jenis kelamin dari ciri dental bersifat probabilistik dan dipengaruhi oleh metode, populasi, usia, serta karakteristik sampel; karena itu, hasilnya tidak boleh diperlakukan sebagai penentuan definitif identitas (Heng et al., 2022).

Radiograf panoramik gigi atau orthopantomogram (OPG) menampilkan gigi dan struktur dentomaksilofasial dalam bidang pandang yang luas. Citra ini menyediakan sumber data yang relevan untuk mengkaji dimorfisme seksual, sementara penelitian morfometrik menunjukkan bahwa pola ukuran gigi dan parameter rahang dapat berbeda antar kelompok populasi (Khamis et al., 2014). Bukti tersebut mendukung relevansi biologis task, tetapi tidak membuktikan bahwa model deep learning dapat membedakan penyebab biologis dari artefak akuisisi atau karakteristik site.

Metode konvensional biasanya melibatkan pengukuran atau penilaian morfologi gigi dan rahang. Prosedur tersebut membutuhkan keahlian dan dapat dipengaruhi oleh pemilihan fitur, kualitas citra, serta variasi antar-pemeriksa. CNN menawarkan pendekatan untuk mempelajari representasi visual secara otomatis. Studi Franco et al. (2022) menunjukkan bahwa transfer learning menghasilkan performa lebih baik daripada pelatihan dari awal pada 4.003 radiograf panoramik dengan rentang usia 6–22,9 tahun. Ciconelle et al. (2023) kemudian menganalisis 207.946 radiograf dari 15 pusat klinis dan empat perangkat; abstraknya melaporkan bahwa akurasi dipengaruhi oleh resolusi citra, usia, jenis kelamin, dan jenis dentisi. Temuan tersebut menunjukkan bahwa performa tidak hanya merupakan sifat arsitektur, tetapi juga berkaitan dengan distribusi dan kondisi data.

EfficientNet-B4 dipilih dalam penelitian ini sebagai arsitektur yang ditetapkan untuk diuji, bukan sebagai model yang diasumsikan paling unggul. EfficientNet menggunakan compound scaling untuk menyeimbangkan kedalaman, lebar, dan resolusi jaringan (Tan & Le, 2019). Pemilihan B4 memberikan kasus eksperimen yang jelas untuk dianalisis, sedangkan ResNet-50 digunakan sebagai baseline CNN yang mapan. Pemilihan arsitektur tidak menjadi kontribusi utama karena penelitian terdahulu telah menggunakan keluarga EfficientNet untuk sex/age estimation pada radiograf panoramik. Hougaz et al. (2023), misalnya, melaporkan bahwa EfficientNet-B0 dapat menghasilkan F1 yang mendekati EfficientNetV2-Large dengan arsitektur yang lebih ringan.

Masalah ilmiah yang menjadi fokus penelitian ini adalah generalisasi model ketika cohort pengujian berbeda dari cohort pelatihan. Perbedaan perangkat, manufacturer, protokol akuisisi, resolusi, kompresi, kualitas citra, preprocessing, distribusi usia dan jenis kelamin, serta proses seleksi pasien dapat menyebabkan domain shift. Karena itu, performa pada split internal tidak cukup untuk menyimpulkan bahwa model dapat dipindahkan ke sumber data lain. External validation pada AI radiologi juga masih jarang dalam literatur umum dan kinerja sering menurun pada dataset eksternal (Yu et al., 2022), sehingga evaluasi lintas sumber menjadi bagian penting dalam menilai keterbatasan generalisasi.

Penelitian ini menggunakan dua cohort OPG dewasa yang direncanakan berasal dari Fakultas Kedokteran Gigi Universitas Brawijaya dan Kulliyyah of Dentistry, International Islamic University Malaysia. Istilah utama yang digunakan adalah **lintas cohort** atau **lintas dataset** karena kedua sumber berbeda pada lebih dari satu dimensi. Istilah cross-population hanya digunakan secara hati-hati sebagai konteks, bukan sebagai bukti efek etnis. Perbedaan performa antara UB dan IIUM dapat dijelaskan oleh kombinasi faktor site, perangkat, protokol, komposisi pasien, dan karakteristik populasi; penelitian ini tidak dapat mengisolasi efek etnis jika data individual dan desain yang diperlukan tidak tersedia.

Dengan demikian, penelitian ini tidak terutama menyelidiki apakah EfficientNet-B4 mengalahkan arsitektur lain. Penelitian ini menyelidiki bagaimana performa model sex classification berbasis OPG berubah antara evaluasi internal dan evaluasi lintas cohort, dengan patient-level split, aturan pemilihan model yang tidak menggunakan external test, serta analisis error dan saliency. Grad-CAM digunakan hanya sebagai analisis kualitatif/eksploratif terhadap region salient pada prediksi benar dan salah (Selvaraju et al., 2017). Hasil penelitian diharapkan memberikan bukti empiris mengenai kemampuan transfer model pada dua sumber data dan batas interpretasinya, bukan validasi klinis atau bukti mekanisme biologis.

## 1.2 Rumusan Masalah

Rumusan masalah dalam penelitian ini adalah sebagai berikut.

1. Bagaimana performa EfficientNet-B4 dan ResNet-50 pada evaluasi internal berbasis patient-level split untuk dua cohort OPG, yaitu UB dan IIUM?
2. Bagaimana perubahan performa kedua model ketika model yang dilatih pada satu cohort diuji pada cohort lainnya tanpa retraining dan tanpa tuning menggunakan data uji eksternal?
3. Karakteristik data dan pola kesalahan apa yang secara deskriptif berasosiasi dengan perbedaan performa internal dan lintas cohort, sejauh metadata yang tersedia memungkinkan analisis?
4. Pola region salient apa yang tampak pada Grad-CAM untuk prediksi benar dan salah pada masing-masing cohort, dan bagaimana pola tersebut digunakan untuk mengeksplorasi failure cases?

## 1.3 Tujuan

Tujuan penelitian ini adalah sebagai berikut.

1. Mengukur performa EfficientNet-B4 dan ResNet-50 pada evaluasi internal UB dan IIUM dengan pemisahan data pada tingkat pasien.
2. Mengukur perubahan performa kedua model pada pengujian UB→IIUM dan IIUM→UB menggunakan protokol eksternal yang tidak melibatkan tuning pada data uji.
3. Menganalisis secara eksploratif pola kesalahan dan metadata yang tersedia sebagai kemungkinan konteks perbedaan performa, tanpa mengatribusikannya secara kausal pada etnis atau populasi.
4. Mengeksplorasi pola region salient pada prediksi benar dan salah menggunakan Grad-CAM sebagai analisis interpretabilitas kualitatif.

## 1.4 Manfaat

Manfaat yang diharapkan dari penelitian ini adalah sebagai berikut.

1. **Manfaat akademik:** menyediakan analisis mengenai penerapan deep learning pada radiograf panoramik untuk estimasi jenis kelamin biologis serta perubahan performa pada pengujian lintas cohort/dataset.
2. **Manfaat metodologis:** memberikan rancangan evaluasi yang memperhatikan patient-level split, pengujian eksternal, ketidakseimbangan kelas, metrik beragam, dan analisis kinerja komputasi.
3. **Manfaat praktis:** memberikan bukti awal mengenai potensi dan keterbatasan model computer vision sebagai alat bantu analisis pada bidang kedokteran gigi forensik.
4. **Manfaat bagi penelitian lanjutan:** menyediakan dasar untuk penelitian dengan jumlah data lebih besar, anotasi region of interest, validasi populasi tambahan, atau evaluasi oleh ahli.

## 1.5 Batasan Masalah

Batasan masalah penelitian ini adalah sebagai berikut.

1. Data penelitian berupa radiograf panoramik gigi dewasa yang berasal dari UB dan IIUM. Jumlah pasien, jumlah citra, rentang usia, distribusi kelas, serta karakteristik perangkat akan dituliskan setelah audit dataset `[PERLU DIKONFIRMASI: berapa pasien unik dan citra pada masing-masing cohort?]`.
2. Label yang digunakan adalah jenis kelamin biologis biner sebagaimana tercatat pada metadata sumber data. Definisi label dan konsistensi pencatatannya akan diverifikasi sebelum pelatihan `[PERLU DIKONFIRMASI]`.
3. Penentuan kriteria inklusi dan eksklusi dilakukan berdasarkan usia, kualitas citra, kelengkapan metadata, duplikasi citra, serta kondisi citra yang dapat mengganggu analisis `[PERLU DIKONFIRMASI]`.
4. Pembagian data wajib dilakukan pada tingkat pasien. Jika patient identifier tidak tersedia atau satu pasien dapat memiliki beberapa OPG, validitas split harus dikaji bersama pengelola data `[PERLU DIKONFIRMASI: apakah patient identifier tersedia dan apakah satu pasien dapat memiliki lebih dari satu OPG?]`.
5. EfficientNet-B4 digunakan sebagai model utama. ResNet-50 digunakan sebagai baseline CNN yang ditetapkan untuk membandingkan pola generalisasi, bukan sebagai model yang harus dikalahkan.
6. Metrik utama adalah balanced accuracy dan AUROC, dilengkapi sensitivity, specificity, F1-score, confusion matrix, serta confidence interval bila ukuran cohort mendukung. Accuracy dilaporkan sebagai metrik tambahan, bukan satu-satunya dasar kesimpulan `[PERLU DIKONFIRMASI setelah distribusi kelas diketahui]`.
7. Evaluasi lintas cohort dibatasi pada UB→IIUM dan IIUM→UB. Hasil tidak digunakan untuk menyimpulkan efek etnis, representasi seluruh populasi Indonesia/Malaysia, atau hubungan kausal antara cohort dan performa.
8. Grad-CAM digunakan sebagai visualisasi region salient dan analisis failure cases. Hasilnya tidak dianggap sebagai bukti kausal, validasi klinis, atau bukti bahwa model menggunakan fitur anatomis tertentu.
9. Penelitian ini tidak ditujukan untuk diagnosis klinis, identifikasi individu secara tunggal, atau penggunaan operasional tanpa validasi dan pengawasan ahli.

## 1.6 Sistematika Pembahasan

Proposal ini terdiri atas tiga bab. Bab 1 Pendahuluan menjelaskan latar belakang, rumusan masalah, tujuan, manfaat, batasan masalah, dan sistematika pembahasan. Bab 2 Landasan Kepustakaan menjelaskan teori, konsep, metode, penelitian terdahulu, dan celah penelitian yang menjadi dasar penelitian. Bab 3 Metodologi menjelaskan tipe penelitian, sumber data, tahapan penelitian, preprocessing, model, rancangan eksperimen, teknik evaluasi, analisis kinerja komputasi, Grad-CAM, perangkat pendukung, dan jadwal penelitian.

Pada laporan akhir, bab selanjutnya akan memuat hasil eksperimen, pembahasan, kesimpulan, dan saran. Penamaan dan jumlah bab hasil dapat disesuaikan dengan karakter penelitian serta arahan pembimbing.

# BAB 2 LANDASAN KEPUSTAKAAN

## 2.1 Radiograf Panoramik Gigi

Radiograf panoramik gigi adalah citra radiografi yang menampilkan struktur gigi dan rahang dalam area pandang yang luas. Citra ini dapat memuat gigi anterior dan posterior, rahang atas, rahang bawah, serta struktur pendukung lain yang terlihat pada proses akuisisi. Informasi yang luas tersebut membuat OPG dapat digunakan sebagai sumber data untuk analisis berbasis citra.

Karakteristik OPG dipengaruhi oleh posisi pasien, gerakan selama akuisisi, perangkat, resolusi, intensitas, kontras, serta kondisi anatomi dan patologis. Faktor tersebut perlu diperhatikan dalam quality control dan preprocessing karena perubahan yang tidak dikendalikan dapat memengaruhi distribusi data.

## 2.2 Estimasi Jenis Kelamin Biologis dalam Kedokteran Gigi Forensik

Estimasi jenis kelamin biologis merupakan proses memperkirakan karakteristik biologis berdasarkan bukti yang tersedia. Dalam konteks kedokteran gigi forensik, gigi dan rahang dapat dianalisis melalui ukuran, bentuk, serta karakteristik morfologi. Khamis et al. (2014) menunjukkan adanya variasi odontometrik yang dapat digunakan dalam estimasi jenis kelamin pada populasi tertentu. Namun, pola dimorfisme biologis dapat berbeda antar-populasi, sehingga model atau aturan yang diperoleh dari satu populasi perlu diuji sebelum diterapkan pada populasi lain.

Penelitian ini menggunakan istilah estimasi jenis kelamin biologis karena label berasal dari catatan biologis pada data. Istilah tersebut dibedakan dari gender yang memiliki makna identitas sosial dan tidak menjadi variabel yang dianalisis dalam penelitian ini.

## 2.3 Deep Learning dan Convolutional Neural Network

Deep learning merupakan pendekatan pembelajaran mesin yang menggunakan jaringan saraf dengan banyak lapisan untuk mempelajari representasi data. CNN dirancang untuk data berbentuk grid, seperti citra, dengan memanfaatkan operasi konvolusi untuk mengekstraksi pola lokal. Lapisan awal CNN umumnya mempelajari pola sederhana seperti tepi dan tekstur, sedangkan lapisan yang lebih dalam dapat mempelajari representasi yang lebih kompleks.

Pada penelitian ini, CNN digunakan untuk mempelajari hubungan antara citra OPG dan label jenis kelamin biologis. Pembelajaran dilakukan menggunakan data pelatihan, sementara data validasi digunakan untuk pemantauan dan pemilihan model. Data pengujian tidak digunakan untuk tuning agar estimasi performa tetap independen.

## 2.4 Transfer Learning

Transfer learning menggunakan pengetahuan yang telah dipelajari model dari dataset sumber untuk membantu pembelajaran pada dataset target. Dalam penelitian citra medis, transfer learning dapat membantu ketika jumlah data target lebih terbatas daripada dataset umum berskala besar. Tahap awal dapat dilakukan dengan membekukan sebagian backbone, kemudian melakukan fine-tuning pada sebagian atau seluruh lapisan dengan learning rate yang sesuai.

Pada penelitian ini, bobot pretrained `[sumber bobot: PERLU DIKONFIRMASI]` digunakan sebagai inisialisasi. Perbedaan antara citra sumber dan OPG target perlu dipertimbangkan, khususnya terkait citra grayscale, resolusi, dan pola anatomi.

## 2.5 EfficientNet dan EfficientNet-B4

EfficientNet merupakan keluarga arsitektur CNN yang menggunakan compound scaling untuk mengatur kedalaman, lebar, dan resolusi jaringan secara bersamaan. Pendekatan tersebut bertujuan memperoleh keseimbangan antara akurasi dan penggunaan sumber daya (Tan & Le, 2019). EfficientNet-B4 merupakan salah satu varian dengan kapasitas dan resolusi input yang lebih besar dibandingkan varian awal.

Dalam penelitian ini, EfficientNet-B4 digunakan sebagai model utama dengan ukuran masukan yang mengikuti konfigurasi model `[380 × 380 piksel, perlu dikonfirmasi terhadap pipeline final]`. Lapisan klasifikasi pada bagian akhir disesuaikan menjadi keluaran biner. Konfigurasi freezing, fine-tuning, dropout, optimizer, learning rate, batch size, epoch, dan scheduler akan ditetapkan melalui rancangan eksperimen yang terdokumentasi.

## 2.6 ResNet-50 sebagai Model Pembanding

ResNet menggunakan residual connection untuk membantu pelatihan jaringan yang lebih dalam. ResNet-50 dipilih sementara sebagai model pembanding karena merupakan arsitektur CNN yang umum digunakan dan memiliki pipeline transfer learning yang dapat disejajarkan dengan EfficientNet-B4. Perbandingan ini digunakan untuk melihat apakah hasil yang diperoleh berkaitan dengan pilihan arsitektur tertentu atau menunjukkan pola yang lebih umum pada CNN.

Model pembanding tidak ditujukan untuk membuktikan bahwa satu arsitektur terbaik secara universal. Kesimpulan dibatasi pada dataset, preprocessing, konfigurasi, dan skema pengujian penelitian ini.

## 2.7 Preprocessing dan Augmentasi Citra

Preprocessing dilakukan untuk memastikan citra memiliki format yang konsisten dan dapat diproses model. Tahapan yang direncanakan meliputi quality control, cropping yang konsisten, penyesuaian ukuran, penanganan kanal grayscale, dan normalisasi sesuai backbone pretrained. Aspect ratio OPG perlu dipertahankan atau diubah dengan strategi yang tidak menghilangkan struktur anatomi penting.

Augmentasi hanya diterapkan pada data pelatihan. Transformasi yang dipertimbangkan adalah rotasi kecil, translasi ringan, perubahan kontras/intensitas yang realistis, dan noise terbatas. Horizontal flip tidak langsung digunakan karena perlu dievaluasi dampaknya terhadap orientasi serta struktur anatomi.

## 2.8 Metrik Evaluasi Klasifikasi

Evaluasi menggunakan confusion matrix yang terdiri atas true positive, true negative, false positive, dan false negative. Accuracy mengukur proporsi prediksi benar secara keseluruhan. Precision mengukur proporsi prediksi positif yang benar, sedangkan recall atau sensitivity mengukur proporsi subjek positif yang berhasil dikenali. Specificity mengukur kemampuan mengenali kelas negatif. F1-score merupakan rata-rata harmonik precision dan recall. Balanced accuracy digunakan ketika distribusi kelas tidak seimbang. AUROC mengukur kemampuan diskriminasi pada berbagai threshold, sedangkan AUPRC dapat digunakan ketika kelas positif atau distribusi data tidak seimbang.

Pemilihan threshold, distribusi kelas, dan confidence interval perlu dilaporkan agar angka performa tidak ditafsirkan tanpa konteks. Confidence interval akan dihitung dengan metode yang sesuai, dengan resampling pada tingkat pasien bila bootstrap digunakan.

## 2.9 Validasi Lintas Cohort dan Domain Shift

Evaluasi internal mengukur performa ketika data pelatihan dan pengujian berasal dari cohort yang sama, sedangkan pengujian eksternal/lintas dataset menguji model pada sumber yang tidak digunakan untuk pelatihan dan pemilihan model. Perbedaan performa dapat merepresentasikan perubahan populasi, perangkat, protokol, kualitas citra, preprocessing, atau seleksi pasien. Literatur AI radiologi menekankan bahwa external validation diperlukan untuk menilai generalisasi dan bahwa performa internal dapat terlalu optimistis jika hanya diuji pada data yang serupa.

Penelitian ini menggunakan dua arah pengujian: UB sebagai sumber pelatihan dan IIUM sebagai sumber pengujian, serta IIUM sebagai sumber pelatihan dan UB sebagai sumber pengujian. Kedua arah tersebut disebut **cross-cohort** atau **cross-dataset**. Istilah cross-population hanya digunakan sebagai deskripsi konteks jika informasi populasi tersedia. Penurunan performa tidak diinterpretasikan sebagai pengaruh etnis karena site, perangkat, protokol, distribusi usia/jenis kelamin, dan seleksi pasien dapat menjadi penjelasan alternatif.

## 2.10 Grad-CAM

Grad-CAM menghasilkan peta aktivasi yang menunjukkan area citra yang berkaitan dengan keluaran kelas tertentu melalui gradien pada feature map konvolusional (Selvaraju et al., 2017). Pada penelitian ini, Grad-CAM digunakan pada layer konvolusional terakhir yang dipilih secara eksplisit. Heatmap akan dioverlay pada citra OPG dan dianalisis pada prediksi benar serta salah.

Interpretasi heatmap bersifat indikatif. Heatmap tidak membuktikan hubungan kausal, tidak otomatis menunjukkan region anatomi yang benar, dan dapat dipengaruhi oleh resolusi feature map, preprocessing, serta keputusan model. Bila anotasi atau penilaian ahli tersedia, analisis ROI atau occlusion dapat digunakan sebagai penguatan.

## 2.11 Penelitian Terdahulu dan Posisi Penelitian

Penelitian terdahulu menunjukkan bahwa CNN dapat digunakan untuk analisis dimorfisme seksual pada radiograf panoramik, tetapi cohort dan task-nya beragam. Franco et al. (2022) menggunakan 4.003 radiograf dengan subjek usia 6–22,9 tahun dan membandingkan transfer learning dengan pelatihan dari awal. Ciconelle et al. (2023) menggunakan 207.946 radiograf dari 15 pusat dan empat perangkat, serta menunjukkan pengaruh resolusi, usia, jenis kelamin, dan dentisi terhadap performa. Hougaz et al. (2023) membandingkan EfficientNetV2-Large dan EfficientNet-B0, sehingga penggunaan keluarga EfficientNet bukan celah novelty yang cukup. Park et al. (2024) menggunakan cohort Korea yang diseimbangkan menurut usia dan jenis kelamin dengan jaringan multi-task berbasis EfficientNet-B3. Khamis et al. (2014) memberikan konteks odontometrik pada 400 dewasa muda Malaysia, tetapi bukan studi OPG deep learning. Bukti-bukti tersebut menunjukkan potensi task, sekaligus memperlihatkan bahwa hasil sangat terikat pada cohort, usia, perangkat, dan rancangan evaluasi.

Dengan demikian, celah yang diteliti bukan “belum ada EfficientNet-B4 untuk sex classification”. Celahnya adalah terbatasnya bukti empiris mengenai transfer performa model antara dua cohort OPG independen yang diperoleh dari institusi berbeda, dengan protokol patient-level dan analisis yang membedakan observasi cross-dataset dari klaim efek etnis. Penelitian ini menempatkan EfficientNet-B4 sebagai arsitektur yang diuji dan ResNet-50 sebagai baseline, sementara kontribusi analitiknya adalah membandingkan performa internal dan lintas cohort, mengukur ketidakpastian dan failure cases, serta mengeksplorasi saliency secara hati-hati.

**Tabel 2.1 Rancangan sintesis penelitian terdahulu**

| Peneliti | Data/populasi | Metode | Evaluasi | Keterbatasan yang menjadi dasar penelitian |
|---|---|---|---|---|
| Franco et al. (2022) | 4.003 radiograf; usia 6–22,9 tahun | CNN; transfer learning vs from scratch | Accuracy dan AUC | Cohort usia muda dan tidak menguji transfer UB–IIUM |
| Ciconelle et al. (2023) | 207.946 radiograf; 15 pusat; 4 perangkat di São Paulo | CNN dan ResNet | Accuracy/AUC; analisis usia, resolusi, dentisi | Menunjukkan ketergantungan performa pada faktor data; bukan cohort UB–IIUM |
| Hougaz et al. (2023) | Dataset publik terbesar yang dilaporkan penulis | EfficientNetV2-Large dan EfficientNet-B0 | F1 dan analisis statistik | Melemahkan novelty arsitektur EfficientNet; tidak menguji UB–IIUM |
| Park et al. (2024) | 13.200 radiograf; cohort Korea usia 15–80 | ForensicNet multi-task dengan EfficientNet-B3 | Sex dan age estimation | Cohort diseimbangkan; transfer lintas site/populasi bukan fokus utama |
| Khamis et al. (2014) | 400 dewasa muda Malaysia | Odontometri | Model prediksi berbasis ukuran gigi | Bukan OPG deep learning; berguna untuk konteks variasi populasi |
| Penelitian ini | UB dan IIUM; ukuran dan metadata `[PERLU DIKONFIRMASI]` | EfficientNet-B4 dan ResNet-50 | Internal, UB→IIUM, IIUM→UB, error, saliency | Tidak mengisolasi efek etnis dari site/device/populasi |

## 2.12 Kerangka Pemikiran

Permasalahan penelitian berupa ketidakpastian transfer performa model sex classification dari satu cohort OPG ke cohort lain. Data UB dan IIUM diaudit untuk mengetahui unit pasien, distribusi label, kualitas, dan metadata site. EfficientNet-B4 dan ResNet-50 dilatih dengan aturan pemilihan model yang sama. Performa diukur pada evaluasi internal dan dua arah cross-dataset. Perbedaan performa diringkas sebagai observed transfer gap dan dianalisis bersama metadata/failure cases yang tersedia, tanpa menyimpulkan penyebab kausal. Grad-CAM digunakan sebagai analisis saliency eksploratif untuk prediksi benar dan salah.

## 2.13 Hipotesis atau Dugaan Analitik

1. EfficientNet-B4 dan ResNet-50 dapat menghasilkan performa klasifikasi yang terukur pada evaluasi internal data OPG dewasa.
2. Performa model pada cohort eksternal dapat berbeda dari performa internal; perbedaan tersebut merupakan observed transfer gap yang dapat dipengaruhi oleh domain shift.
3. Pola saliency Grad-CAM pada prediksi benar dan salah dapat berbeda, tetapi tidak membuktikan bahwa model menggunakan fitur anatomi tertentu secara kausal.

Hipotesis ini merupakan dugaan analitik dan tidak menyatakan arah atau besar perbedaan sebelum eksperimen dilakukan.

# BAB 3 METODOLOGI

## 3.1 Tipe Penelitian

Penelitian ini merupakan penelitian nonimplementatif dengan pendekatan analitik dan strategi eksperimen. Fokus penelitian adalah menganalisis performa dan generalisasi model deep learning dalam mengestimasi jenis kelamin biologis berdasarkan OPG dewasa. EfficientNet-B4 dan ResNet-50 berfungsi sebagai metode atau instrumen analisis, sedangkan artefak utama penelitian adalah hasil investigasi dan analisis eksperimen.

## 3.2 Strategi dan Tahapan Penelitian

Tahapan penelitian terdiri atas studi literatur dan konstruksi kasus, audit data dan persiapan etik, quality control, pemeriksaan unit pasien dan duplikasi, pembagian data level pasien, preprocessing, pelatihan model, evaluasi internal, evaluasi lintas cohort, analisis error dan metadata, analisis saliency Grad-CAM, dan penyusunan kesimpulan. Analisis kinerja komputasi dicatat sebagai informasi pendukung reproducibility dan perbandingan efisiensi, bukan sebagai task penelitian tersendiri.

**Gambar 3.1 Diagram alir penelitian** `[diagram dibuat pada versi dokumen]`

Alur penelitian dimulai dari identifikasi masalah dan kajian literatur. Selanjutnya, data dari UB dan IIUM diperiksa berdasarkan kriteria inklusi, eksklusi, kualitas, duplikasi, kelengkapan label, dan ketersediaan patient identifier. Setelah itu dilakukan patient-level split untuk mencegah kebocoran data. Tahap berikutnya adalah preprocessing dan augmentasi pada data pelatihan, pelatihan kedua model, evaluasi internal dan lintas cohort, analisis ketidakpastian dan error, pengukuran efisiensi komputasi, serta analisis Grad-CAM secara eksploratif.

## 3.3 Objek Penelitian dan Sumber Data

Objek penelitian adalah radiograf panoramik gigi dewasa dengan label jenis kelamin biologis. Sumber data yang direncanakan adalah Fakultas Kedokteran Gigi Universitas Brawijaya dan Kulliyyah of Dentistry, International Islamic University Malaysia.

Karakteristik data yang akan dicatat meliputi jumlah pasien unik, jumlah citra, distribusi label, usia atau rentang usia, perangkat radiografi, manufacturer, resolusi, format citra, waktu akuisisi bila tersedia, dan informasi kualitas. Nilai aktual akan diisi setelah audit dataset `[PERLU DIKONFIRMASI: jumlah pasien/citra, label, usia, device, dan metadata site]`.

Kriteria inklusi sementara adalah citra OPG subjek dewasa, memiliki label yang dapat diverifikasi, dapat dibaca dengan baik, dan memiliki izin penggunaan sesuai prosedur institusi. Kriteria eksklusi sementara adalah citra rusak atau tidak terbaca, duplikasi, citra tanpa label yang valid, serta citra yang tidak memenuhi definisi OPG penelitian. Keputusan akhir mengenai citra dengan implan, kehilangan gigi, lesi, atau artefak akan ditetapkan bersama pembimbing dan pengelola data.

## 3.4 Etik, Anonimisasi, dan Keamanan Data

Data harus dianonimkan sebelum digunakan dalam proses penelitian. Identitas langsung pasien tidak disertakan dalam dataset kerja. Pemetaan antara identitas dan kode penelitian, bila ada, dikelola oleh pihak yang berwenang dan tidak digunakan dalam pelatihan model. Status persetujuan etik, izin pemanfaatan data, perjanjian penggunaan data, serta lokasi penyimpanan akan dicatat sebelum eksperimen dimulai `[PERLU DIKONFIRMASI]`.

## 3.5 Pembagian Data dan Pencegahan Data Leakage

Pembagian data dilakukan pada tingkat pasien. Jika satu pasien memiliki lebih dari satu citra, seluruh citra pasien tersebut ditempatkan pada subset yang sama. Jika patient identifier atau informasi pengulangan citra tidak tersedia, klaim evaluasi bebas leakage tidak dapat dibuat sebelum prosedur deduplikasi dan validasi unit analisis disepakati. Pembagian internal dilakukan secara stratifikasi berdasarkan label pasien bila jumlah data memungkinkan. Data validasi digunakan untuk pemilihan konfigurasi dan pemantauan pelatihan, sedangkan data uji hanya digunakan setelah konfigurasi ditetapkan.

Rancangan evaluasi mencakup:

1. **Evaluasi internal UB:** pelatihan, validasi, dan pengujian pada data UB dengan pemisahan level pasien.
2. **Evaluasi internal IIUM:** pelatihan, validasi, dan pengujian pada data IIUM dengan pemisahan level pasien.
3. **Cross-dataset UB→IIUM:** model dilatih dan dipilih menggunakan data UB, kemudian diuji satu kali pada data IIUM yang tidak digunakan dalam pelatihan maupun tuning.
4. **Cross-dataset IIUM→UB:** model dilatih dan dipilih menggunakan data IIUM, kemudian diuji satu kali pada data UB yang tidak digunakan dalam pelatihan maupun tuning.

Proporsi split dan strategi repeated runs `[PERLU DIKONFIRMASI setelah jumlah data dan patient identifier diketahui]`. Pengujian eksternal tidak digunakan untuk tuning hyperparameter, pemilihan threshold, atau pemilihan checkpoint. Jika jumlah data memungkinkan, bootstrap pada tingkat pasien digunakan untuk confidence interval; jika tidak, hasil dilaporkan dengan keterbatasan ketidakpastian yang jelas.

## 3.6 Preprocessing dan Augmentasi

Tahapan preprocessing yang direncanakan adalah sebagai berikut.

1. Memeriksa format, keterbacaan, artefak, duplikasi, dan kelengkapan label.
2. Menghapus informasi identitas yang masih tertanam pada citra bila diperlukan sesuai izin penggunaan data.
3. Melakukan cropping atau padding secara konsisten dengan tetap mempertahankan struktur gigi dan rahang yang relevan.
4. Mengubah ukuran citra ke ukuran masukan model `[380 × 380 untuk EfficientNet-B4, perlu dikonfirmasi]` dengan strategi yang meminimalkan distorsi aspect ratio.
5. Menangani citra grayscale dengan replikasi kanal atau strategi lain yang ditetapkan berdasarkan arsitektur.
6. Melakukan normalisasi sesuai konfigurasi bobot pretrained.

Augmentasi diterapkan hanya pada data pelatihan. Jenis augmentasi, seperti rotasi kecil, translasi ringan, perubahan kontras/intensitas, dan noise terbatas, dipilih agar tidak menghasilkan anatomi yang tidak realistis. Setiap transformasi dicatat dalam konfigurasi eksperimen.

## 3.7 Model dan Pelatihan

### 3.7.1 EfficientNet-B4

EfficientNet-B4 digunakan sebagai arsitektur utama yang telah ditetapkan pada praproposal. Bobot awal menggunakan bobot pretrained `[PERLU DIKONFIRMASI: sumber bobot]`, kemudian classifier head disesuaikan untuk klasifikasi biner. Tahap pelatihan dapat terdiri atas pembekuan backbone pada fase awal dan fine-tuning bertahap. Konfigurasi final meliputi classifier head, dropout, loss, optimizer, learning rate, batch size, jumlah epoch, scheduler, early stopping, dan checkpoint `[PERLU DIKONFIRMASI melalui pilot experiment yang hanya menggunakan training/validation set]`. Penelitian tidak mengasumsikan EfficientNet-B4 sebagai model terbaik; hasil yang bermakna tetap dapat diperoleh jika baseline memiliki performa lebih baik, selama pola generalisasi dan keterbatasannya dianalisis.

### 3.7.2 ResNet-50

ResNet-50 digunakan sebagai model pembanding. Modifikasi classifier head, preprocessing, pembagian data, dan prosedur evaluasi dibuat sebanding dengan EfficientNet-B4. Perbedaan hasil dibahas sebagai perbedaan yang teramati pada eksperimen ini, bukan sebagai peringkat universal arsitektur.

### 3.7.3 Reproducibility

Eksperimen mencatat seed, versi framework dan library, spesifikasi perangkat keras, konfigurasi model, waktu pelatihan, checkpoint terbaik, dan kode preprocessing. Konfigurasi disimpan agar eksperimen dapat diulang.

## 3.8 Teknik Evaluasi

Metrik utama yang direncanakan adalah balanced accuracy dan AUROC karena penelitian membandingkan performa pada cohort yang mungkin memiliki distribusi kelas berbeda. Metrik pendukung mencakup sensitivity, specificity, F1-score, accuracy, dan confusion matrix. Precision-recall curve atau AUPRC hanya digunakan bila distribusi kelas cukup tidak seimbang untuk membuatnya informatif. Metrik dilaporkan per cohort dan per arah transfer.

Perbandingan model dilakukan pada split dan kondisi eksperimen yang sama. Perubahan performa dari evaluasi internal ke evaluasi cross-dataset diringkas sebagai observed transfer gap untuk metrik utama. Istilah ini adalah ukuran deskriptif, bukan estimasi efek kausal cohort atau etnis. Confidence interval 95% dihitung dengan bootstrap pada tingkat pasien bila jumlah pasien memadai. Threshold tidak dioptimalkan pada external test set; metode penentuan threshold dan checkpoint ditetapkan dari data training/validation.

Analisis error mencakup false positive, false negative, confidence prediksi, dan subgroup yang tersedia seperti usia, sex, kualitas citra, device, atau site. Subgroup hanya dianalisis jika jumlah sampel memadai dan metadata valid.

## 3.9 Analisis Kinerja Komputasi

Analisis kinerja komputasi digunakan sebagai informasi pendukung perbandingan model dan reproducibility, bukan untuk mengklaim kesiapan deployment. Parameter yang dianalisis meliputi:

1. durasi pelatihan;
2. waktu inferensi per citra dan/atau batch;
3. penggunaan memori GPU/CPU;
4. jumlah parameter dan ukuran model bila tersedia;
5. spesifikasi perangkat keras dan perangkat lunak saat pengukuran.

Pengukuran dilakukan menggunakan prosedur yang konsisten pada kedua model. Warm-up, ukuran batch, jumlah pengulangan, dan cara menghitung waktu akan dituliskan agar perbandingan dapat direproduksi.

## 3.10 Analisis Grad-CAM

Grad-CAM diterapkan pada layer konvolusional terakhir yang ditetapkan untuk masing-masing model. Heatmap dibuat untuk prediksi benar dan salah pada sampel terpilih. Heatmap kemudian dioverlay pada OPG dan dikelompokkan secara deskriptif berdasarkan area yang tampak disorot, seperti gigi, mandibula, maksila, atau background.

Analisis dapat membandingkan pola saliency antara UB dan IIUM serta antara kelas label, terutama pada sampel prediksi benar dan salah yang dipilih dengan aturan yang ditentukan sebelum inspeksi. Bila anotasi ROI atau penilaian ahli tersedia, proporsi aktivasi di ROI dan background atau analisis occlusion dapat ditambahkan. Bila tidak tersedia, hasil dibatasi pada deskripsi visual, tidak digunakan untuk menentukan region anatomi yang “paling berkontribusi” secara definitif, dan tidak digunakan untuk menyatakan kausalitas.

## 3.11 Perangkat Pendukung

Perangkat pendukung yang direncanakan meliputi bahasa pemrograman Python, framework deep learning `[PyTorch/TensorFlow perlu dikonfirmasi]`, library pengolahan citra, library evaluasi, library visualisasi, dan perangkat keras komputasi dengan GPU `[spesifikasi perlu dikonfirmasi]`. Versi library, driver, sistem operasi, dan perangkat keras akan dicatat pada laporan akhir.

## 3.12 Jadwal Penelitian

Jadwal penelitian disusun untuk satu semester sesuai kerangka waktu panduan Filkom UB. Minggu dan tanggal aktual disesuaikan dengan kalender akademik dan milestone fakultas `[PERLU DIKONFIRMASI]`.

| Kegiatan | Bulan 1 | Bulan 2 | Bulan 3 | Bulan 4 | Bulan 5 | Bulan 6 |
|---|---:|---:|---:|---:|---:|---:|
| Studi literatur dan finalisasi proposal | ✓ | ✓ |  |  |  |  |
| Perizinan, etik, dan audit dataset | ✓ | ✓ |  |  |  |  |
| Quality control dan preprocessing |  | ✓ | ✓ |  |  |  |
| Implementasi pipeline dan pilot experiment |  |  | ✓ |  |  |  |
| Pelatihan dan evaluasi model |  |  | ✓ | ✓ |  |  |
| Analisis cross-dataset, error, dan komputasi |  |  |  | ✓ | ✓ |  |
| Grad-CAM, analisis, dan penulisan hasil |  |  |  |  | ✓ | ✓ |
| Revisi, seminar hasil, dan penyelesaian |  |  |  |  |  | ✓ |

# DAFTAR REFERENSI

Ciconelle, A. C. M., da Silva, R. L. B., Kim, J. H., Rocha, B. A., dos Santos, D. G., Vianna, L. G. R., Gomes Ferreira, L. G., Pereira dos Santos, V. H., Costa, J. O., & Vicente, R. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376

Franco, A., Porto, L., Heng, D., Murray, J., Lygate, A., Franco, R., Bueno, J., Sobania, M., Costa, M. M., Paranhos, L. R., Manica, S., & Abade, A. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, Article 17230. https://doi.org/10.1038/s41598-022-21294-1

Heng, D., Manica, S., & Franco, A. (2022). Forensic dentistry as an analysis tool for sex estimation: A review of current techniques. *Research and Reports in Forensic Medical Science, 12*, 25–39. https://doi.org/10.2147/RRFMS.S334796

Hougaz, A. B., Lima, D., Peters, B., Cury, P., & Oliveira, L. (2023). Sex estimation on panoramic dental radiographs: A methodological approach. *Anais do XXIII Simpósio Brasileiro de Computação Aplicada à Saúde*, 115–125. https://doi.org/10.5753/sbcas.2023.229563

Hirunchavarod, N., Phuphatham, P., Sributsayakarn, N., Prathansap, N., Pornprasertsuk-Damrongsri, S., Jirarattanasopha, V., & Intharah, T. (2024). DeepToothDuo: Multi-task age-sex estimation and understanding via panoramic radiograph. In *2024 IEEE International Symposium on Biomedical Imaging (ISBI)* (pp. 1–5). IEEE. https://doi.org/10.1109/ISBI56570.2024.10635634

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Park, S.-J., Yang, S., Kim, J. M., Kang, J. H., Kim, J. E., Huh, K. H., Lee, S. S., Yi, W. J., & Heo, M. S. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*(4), 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Yu, A. C., Mohajer, B., & Eng, J. (2022). External validation of deep learning algorithms for radiologic diagnosis: A systematic review. *Radiology: Artificial Intelligence, 4*(3), e210064. https://doi.org/10.1148/ryai.210064

Lukacs, J. R., & Kuswandari, S. (2022). Crown dimensions of Malay deciduous teeth: Sex dimorphism and tooth size in Asia. *Archives of Oral Biology, 141*, 105481. https://doi.org/10.1016/j.archoralbio.2022.105481
