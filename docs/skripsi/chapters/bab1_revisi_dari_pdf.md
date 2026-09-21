# BAB 1 — ekstraksi dan revisi dari PDF proposal

> Sumber: `Skripsi_FatoniMurfidSyaafii_235150207111014_Proposal.pdf` (versi 20 September 2026), halaman tercetak 1–4. Ini draf kerja hasil ekstraksi PDF dan revisi metodologi; angka dataset final serta beberapa rincian protokol masih menunggu keputusan. Gambar sumber tetap merujuk ke PDF karena ekstraksi teks tidak menyertakan citra.

<!-- PDF halaman tercetak 1 -->

## BAB 1 PENDAHULUAN

### 1.1 Latar Belakang

Identifikasi forensik menempatkan determinasi jenis kelamin sebagai salah satu tahap penting, terutama pada peristiwa bencana massal ketika kondisi jenazah tidak memungkinkan pemeriksaan visual secara utuh. Gigi dapat menjadi indikator biologis yang penting karena relatif tahan terhadap dekomposisi, panas, dan benturan fisik dibandingkan jaringan tubuh lainnya (Heng et al., 2022). Informasi dari gigi dan struktur dentomaksilofasial dapat digunakan sebagai informasi pendukung dalam penyusunan profil biologis seseorang. Meskipun demikian, estimasi jenis kelamin bersifat probabilistik dan tidak dapat digunakan sebagai satu-satunya dasar identifikasi individu.

Radiograf panoramik gigi atau orthopantomogram (OPG) merupakan citra radiografi ekstraoral yang menampilkan gigi, rahang, dan struktur dentomaksilofasial dalam satu bidang pandang. Cakupan anatomi tersebut membuat OPG berpotensi digunakan untuk menganalisis karakteristik yang berkaitan dengan jenis kelamin secara lebih efisien. Metode konvensional umumnya menggunakan pengukuran morfometrik manual, seperti dimensi mahkota gigi atau ukuran rahang. Proses tersebut membutuhkan keahlian khusus, waktu, dan kalibrasi pemeriksa, serta dapat menghasilkan variasi antar-pengamat (Heng et al., 2022). Oleh karena itu, diperlukan pendekatan otomatis yang dapat membantu mengestimasi jenis kelamin dari citra OPG secara cepat dan konsisten.

Perkembangan deep learning, khususnya convolutional neural network (CNN), memungkinkan model mempelajari representasi visual secara langsung dari citra. Arsitektur CNN dapat mempelajari pola bertingkat, mulai dari pola tepi dan tekstur hingga representasi bentuk yang lebih kompleks. Dalam penelitian ini digunakan EfficientNet-B4 sebagai arsitektur klasifikasi. EfficientNet menggunakan pendekatan compound scaling untuk menyeimbangkan kedalaman, lebar, dan resolusi jaringan (Tan & Le, 2019). Dengan ukuran masukan 380 × 380 piksel dan dukungan transfer learning, EfficientNet-B4 diharapkan mampu mempelajari pola morfologi dental yang berkaitan dengan klasifikasi jenis kelamin dengan kebutuhan komputasi yang masih dapat dikelola.

Penelitian terdahulu telah menunjukkan penggunaan deep learning untuk analisis jenis kelamin dan usia berdasarkan radiograf panoramik. Ciconelle et al. (2023) menerapkan model deep learning pada radiograf panoramik dalam jumlah besar, sedangkan Hirunchavarod et al. (2024) mengembangkan pendekatan multitugas untuk estimasi usia dan jenis kelamin. Park et al. (2024) juga mengembangkan model multitugas pada populasi Korea. Hasil penelitian tersebut menunjukkan potensi radiograf panoramik sebagai sumber informasi untuk klasifikasi biologis, tetapi performa model dapat dipengaruhi oleh karakteristik populasi, perangkat, kualitas citra, dan komposisi data pelatihan.

Variasi karakteristik antar-populasi perlu diperhatikan karena dimorfisme seksual pada gigi dapat berbeda pada kelompok populasi tertentu. Khamis et al. (2014) menunjukkan adanya variasi ukuran gigi yang dapat digunakan untuk prediksi jenis kelamin pada populasi Malaysia. Perbedaan karakteristik tersebut menimbulkan kebutuhan untuk menguji kemampuan generalisasi model pada sumber data yang berbeda. Penelitian ini menggunakan radiograf panoramik dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Pengujian antara kedua sumber tersebut digunakan sebagai evaluasi lintas sumber untuk melihat perubahan performa ketika model dilatih pada satu institusi dan diuji pada institusi lain. Evaluasi ini mendeskripsikan generalisasi lintas sumber, bukan menyimpulkan pengaruh etnis atau populasi secara kausal.

Kebaruan penelitian ini berfokus pada dua hal. Pertama, penelitian mengevaluasi generalisasi EfficientNet-B4 secara lintas sumber menggunakan data OPG dewasa dari FKG UB dan IIUM. Kedua, penelitian menggunakan Gradient-weighted Class Activation Mapping (Grad-CAM) sebagai pendekatan *explainable artificial intelligence* (XAI). Grad-CAM menghasilkan peta aktivasi berbasis gradien untuk membantu melihat area citra yang berkaitan dengan prediksi kelas (Selvaraju et al., 2017). Melalui visualisasi tersebut, penelitian mendeskripsikan area fokus model, termasuk apakah perhatian tampak pada struktur anatomis atau pada bagian nonanatomi. Analisis Grad-CAM bersifat interpretatif dan tidak digunakan sebagai bukti tunggal hubungan biologis antara struktur anatomi dan jenis kelamin.

Data penelitian dibatasi pada subjek dewasa dengan usia lebih dari atau sama dengan 18,0 tahun. Pada tahap proposal, versi data *cleaned* sementara memuat 319 citra FKG UB dan 1.294 citra IIUM, atau 1.613 citra bila dihitung sebagai total administratif kedua sumber; angka ini **belum merupakan jumlah final setelah adjudikasi QC manusia**. Pembersihan awal mengidentifikasi citra non-panoramik, citra kosong atau rusak, salinan identik, serta pengambilan berulang pada kunjungan yang sama. Satu baris data merepresentasikan satu citra; kelompok subjek diperiksa agar citra yang mungkin berkaitan tidak tersebar tanpa kendali antarbagian data. Data kedua sumber tidak akan digabung untuk melatih model ketiga.

Berdasarkan uraian tersebut, penelitian ini mengusulkan klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa menggunakan EfficientNet-B4. Fokus penelitian adalah penerapan arsitektur, pengukuran performa klasifikasi internal dan lintas sumber FKG UB–IIUM, serta analisis fokus visual model menggunakan Grad-CAM.

### 1.2 Rumusan Masalah

Berdasarkan pengantar dan pembahasan latar belakang maka dapat dibentuk rumusan masalah sebagai berikut:

1. Bagaimana arsitektur *deep learning* EfficientNet-B4 dapat diterapkan untuk mengklasifikasikan jenis kelamin berdasarkan citra radiograf panoramik (OPG) gigi dewasa?
2. Bagaimana performa model EfficientNet-B4 dalam mengklasifikasikan jenis kelamin berdasarkan citra OPG gigi dewasa pada pengujian internal dan lintas sumber FKG UB–IIUM?
3. Area citra apa yang tampak menjadi fokus model dalam klasifikasi jenis kelamin berdasarkan visualisasi Grad-CAM?

<!-- PDF halaman tercetak 3 -->

### 1.3 Tujuan

1. Menerapkan arsitektur *deep learning* EfficientNet-B4 untuk mengklasifikasikan jenis kelamin berdasarkan citra radiograf panoramik gigi dewasa.
2. Mengevaluasi performa EfficientNet-B4 pada pengujian internal dan lintas sumber FKG UB–IIUM, serta membandingkan konfigurasi baseline dengan hasil *hyperparameter tuning* sebagai analisis pendukung.
3. Mendeskripsikan area citra yang tampak menjadi fokus model berdasarkan visualisasi Grad-CAM, tanpa menafsirkan peta tersebut sebagai bukti kausal atau validasi klinis.

### 1.4 Manfaat

Secara akademik, penelitian ini diharapkan dapat menambah kajian mengenai penerapan *deep learning*, khususnya EfficientNet-B4, untuk klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa. Penelitian ini juga dapat memberikan gambaran mengenai perubahan performa model saat diuji pada sumber data yang berbeda, tanpa mengisolasi pengaruh satu faktor populasi tertentu.

Secara metodologis, penelitian ini diharapkan dapat memberikan rancangan evaluasi yang melibatkan data dari dua sumber, pengujian lintas sumber, pembandingan baseline–tuned, dan penggunaan Grad-CAM untuk membantu interpretasi prediksi model. Informasi tersebut dapat menjadi dasar bagi penelitian selanjutnya yang menggunakan jumlah data lebih besar, validasi eksternal pada institusi lain, dan anotasi *region of interest* (ROI) oleh ahli.

Secara praktis, hasil penelitian diharapkan dapat menjadi bukti awal mengenai potensi EfficientNet-B4 dalam membantu klasifikasi jenis kelamin dari radiograf panoramik gigi dewasa. Hasil penelitian tidak dimaksudkan sebagai alat identifikasi forensik tunggal, melainkan sebagai informasi pendukung untuk penelitian lanjutan dalam bidang kedokteran gigi forensik dan analisis citra medis.

### 1.5 Batasan Masalah

Pada penelitian ini terdapat batasan masalah yang menjadi fokus pengerjaan, yaitu:

1. Penelitian terbatas pada klasifikasi jenis kelamin menggunakan EfficientNet-B4 dan evaluasi generalisasi lintas sumber/institusi; tidak diterapkan algoritme *domain generalization* khusus. Data berupa citra OPG dari subjek berusia ≥18,0 tahun, termasuk tepat 18,0 tahun.
2. Evaluasi lintas sumber dilakukan dalam dua arah, FKG UB → IIUM dan IIUM → FKG UB, disertai pengujian internal pada masing-masing sumber. Hasilnya tidak digunakan untuk menyimpulkan pengaruh etnis, populasi, perangkat, atau institusi secara kausal.
3. Penelitian tidak merencanakan *oversampling*, *undersampling*, SMOTE, atau pembobotan kelas pada fungsi *loss*; distribusi kelas dan kinerja per kelas tetap dilaporkan. **[PERLU DIKUNCI]** Kebijakan ini dikonfirmasi sesudah komposisi dataset final diketahui, sebelum pelatihan.

### 1.6 Sistematika Pembahasan

Bab 1: Pendahuluan membahas latar belakang, rumusan masalah, tujuan, manfaat, batasan masalah, dan sistematika pembahasan penelitian.

Bab 2: Landasan Kepustakaan membahas penelitian terdahulu, teori radiograf panoramik gigi, klasifikasi jenis kelamin, CNN, *transfer learning*, EfficientNet-B4, fungsi *binary cross-entropy*, metode evaluasi, pengujian lintas sumber, dan Grad-CAM.

Bab 3: Metodologi Penelitian menjelaskan tahapan penelitian, sumber dan karakteristik data, kriteria inklusi/eksklusi, praproses, perancangan EfficientNet-B4, pembagian data, baseline dan tuning, empat skenario pengujian, evaluasi lintas sumber, serta analisis Grad-CAM. Sistematika ini mengikuti cakupan proposal Bab I–III; struktur skripsi final melanjutkan ke Bab IV Perancangan, Bab V Implementasi, Bab VI Hasil dan Pembahasan, dan Bab VII Penutup sesuai persetujuan pembimbing serta pedoman fakultas.
