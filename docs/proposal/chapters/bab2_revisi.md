# BAB 2
# LANDASAN KEPUSTAKAAN

Bab ini menyajikan teori yang mendasari penelitian berjudul *Klasifikasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4*. Pembahasan disusun dari penelitian terdahulu, pembelajaran mesin, dan *deep learning* menuju konteks radiograf panoramik serta tantangan klasifikasi jenis kelamin berbasis citra. Selanjutnya, Bab 2 menjelaskan EfficientNet-B4 sebagai arsitektur utama, prinsip praproses dan integritas data, fungsi *loss*, metode evaluasi, pengujian lintas sumber, serta Grad-CAM. Rincian operasional seperti konfigurasi praproses, pembagian data, dan pengaturan pelatihan ditempatkan pada Bab 3 agar Bab 2 tetap berfungsi sebagai landasan konseptual.

## 2.1 Penelitian Terdahulu

Penelitian mengenai estimasi jenis kelamin dari radiograf panoramik telah dilakukan menggunakan berbagai arsitektur *deep learning*, rentang usia, sumber data, dan rancangan evaluasi. Studi-studi tersebut menunjukkan bahwa citra *orthopantomogram* (OPG) dapat digunakan sebagai masukan komputasional untuk mempelajari pola yang berkaitan dengan label jenis kelamin biologis. Namun, perbedaan karakteristik citra, komposisi subjek, perangkat akuisisi, serta protokol pembagian data membuat angka performa antarpenelitian tidak dapat dibandingkan secara langsung. Tabel 2.1 merangkum penelitian yang menjadi konteks bagi posisi penelitian ini.

**Tabel 2.1 Ringkasan penelitian terdahulu**

| Penelitian | Data atau populasi | Metode | Temuan utama | Relevansi dan batas bagi penelitian ini |
|---|---|---|---|---|
| Franco et al. (2022) | 4.003 radiograf panoramik usia 6–22,9 tahun | CNN dari awal dan *transfer learning* | *Transfer learning* menunjukkan kinerja yang lebih baik pada konfigurasi yang diuji; usia memengaruhi performa. | Mendukung penggunaan bobot pralatih, tetapi sampel tidak khusus dewasa. |
| Ciconelle et al. (2023) | 207.946 radiograf panoramik dari 15 pusat klinis dan empat perangkat | CNN dan ResNet | Performa dipengaruhi model, usia, jenis kelamin, dentisi, resolusi, dan perangkat. | Menunjukkan pentingnya audit data dan evaluasi pada sumber yang berbeda. |
| Hougaz et al. (2023) | Radiograf panoramik dental pada dataset publik | Perbandingan EfficientNetV2-Large dan EfficientNet-B0 | Varian EfficientNet dapat digunakan untuk estimasi jenis kelamin. | EfficientNet bukan kebaruan arsitektur; EfficientNet-B4 perlu diuji pada konteks data penelitian ini. |
| Park et al. (2024) | 13.200 OPG populasi Korea | Jaringan multitugas dengan *backbone* EfficientNet-B3 | Model mengestimasi jenis kelamin dan usia dari OPG. | Berbeda pada tugas, arsitektur, sumber data, dan populasi penelitian. |
| Hirunchavaro et al. (2024) | Radiograf panoramik untuk estimasi usia dan jenis kelamin | Model multitugas dengan komponen pemahaman visual | Menunjukkan kelayakan estimasi usia–jenis kelamin serta visualisasi interpretatif pada OPG. | Mendukung penggunaan Grad-CAM secara eksploratif, bukan sebagai bukti kausal. |
| Kim et al. (2025) | 2.067 OPG usia 3–89 tahun | Jaringan multitugas berbasis VGG dan perbandingan dengan prediksi manusia | Estimasi jenis kelamin dapat dilakukan dari OPG pada rentang usia luas. | Menjadi konteks terkini, tetapi data tidak khusus dewasa dan tidak menggunakan EfficientNet-B4. |
| Yu et al. (2022) | *Systematic review* algoritme *deep learning* radiologi | Tinjauan validasi eksternal | Performa model dapat berubah ketika diuji pada data dari sumber lain. | Menjadi dasar bagi evaluasi internal dan lintas sumber tanpa klaim generalisasi berlebihan. |

Tabel tersebut memperlihatkan dua hal penting. Pertama, *deep learning* telah menunjukkan kelayakan untuk mempelajari pola yang berkaitan dengan jenis kelamin pada citra panoramik, tetapi usia, dentisi, resolusi, kualitas citra, perangkat, dan rancangan eksperimen dapat berhubungan dengan perubahan performa model. Kedua, penggunaan arsitektur EfficientNet pada penelitian terdahulu tidak menjadikan EfficientNet-B4 sebagai kebaruan arsitektur secara umum. Posisi penelitian ini adalah menguji arsitektur tersebut pada data OPG dewasa dengan prosedur evaluasi yang transparan, bukan menyatakan bahwa satu arsitektur akan unggul pada seluruh konteks data.

Berdasarkan studi yang ditelaah, penelitian ini memusatkan perhatian pada radiograf panoramik subjek dewasa berusia lebih dari atau sama dengan 18,0 tahun, termasuk subjek berusia tepat 18,0 tahun. Data berasal dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Model dievaluasi pada skenario internal, gabungan, dan lintas sumber dua arah. Gap tersebut dibatasi pada kombinasi ruang lingkup, data, dan evaluasi yang digunakan dalam penelitian ini; gap tidak dimaksudkan sebagai klaim bahwa tidak ada penelitian serupa di seluruh dunia. Grad-CAM digunakan untuk membantu membaca fokus visual model secara terbatas, bukan untuk menetapkan hubungan biologis atau kausal secara definitif.

## 2.2 Pembelajaran Mesin

Pembelajaran mesin adalah pendekatan komputasional yang membentuk aturan prediksi dari pola pada data. Dalam pembelajaran terawasi, setiap contoh pelatihan terdiri atas masukan dan label yang telah diketahui. Model mempelajari parameter fungsi prediksi agar keluaran yang dihasilkan mendekati label pada data pelatihan, kemudian dievaluasi pada data yang tidak digunakan untuk membentuk parameter tersebut. Pada klasifikasi citra, masukan dapat berupa matriks piksel, sedangkan label mewakili kategori yang hendak diprediksi. Tujuan utama bukan hanya memperoleh kecocokan pada data pelatihan, melainkan memperoleh kemampuan generalisasi pada data baru yang masih berada dalam batas skenario penelitian (Goodfellow et al., 2016).

Pada penelitian ini, masalah pembelajaran mesin dirumuskan sebagai klasifikasi biner terhadap label perempuan dan laki-laki yang tersedia dalam metadata. Citra OPG berperan sebagai masukan, sedangkan keluaran model berupa skor probabilitas untuk salah satu kelas yang telah ditetapkan. Kerangka tersebut tidak berarti bahwa model mengukur satu ciri anatomis secara langsung. Model hanya mempelajari hubungan statistik antara pola piksel dan label dalam data pelatihan. Karena itu, kualitas label, konsistensi praproses, pemisahan data, serta evaluasi pada data yang tidak dilihat saat pelatihan menentukan apakah hasil prediksi dapat ditafsirkan secara wajar.

## 2.3 Deep Learning dan Convolutional Neural Network

*Deep learning* merupakan bagian dari pembelajaran mesin yang menggunakan jaringan saraf berlapis untuk membentuk representasi data secara bertahap. Berbeda dari pendekatan yang seluruh fiturnya dirancang secara manual, jaringan saraf dapat mempelajari representasi yang berguna dari data melalui proses optimisasi. Pada citra, lapisan awal dapat merespons pola sederhana seperti tepi, kontras, atau tekstur, sedangkan lapisan yang lebih dalam menggabungkan pola tersebut menjadi representasi visual yang lebih abstrak. Kemampuan pembelajaran representasi inilah yang membuat *deep learning* sesuai untuk pengolahan citra radiograf yang memiliki banyak variasi intensitas dan struktur (Goodfellow et al., 2016).

*Convolutional neural network* (CNN) merupakan arsitektur *deep learning* yang memanfaatkan operasi konvolusi untuk menghasilkan *feature map* dari citra. Filter konvolusi diterapkan berulang pada area lokal citra sehingga jaringan dapat mengenali pola visual tanpa harus mendefinisikan fitur secara manual satu per satu. Ketika informasi melewati beberapa blok jaringan, representasi yang terbentuk menjadi semakin kompleks dan kemudian dipetakan oleh lapisan klasifikasi menjadi keluaran untuk tugas tertentu. EfficientNet-B4 yang digunakan dalam penelitian ini termasuk keluarga CNN, sehingga konsep konvolusi dan pembelajaran representasi menjadi dasar untuk memahami cara kerja arsitektur tersebut.

Kemampuan CNN untuk mempelajari fitur secara otomatis tidak menjamin bahwa semua fitur yang digunakan memiliki makna anatomis atau biologis. Model dapat pula merespons penanda citra, tepi, artefak, pola kompresi, atau karakteristik sumber data yang kebetulan berkorelasi dengan label. Oleh sebab itu, perancangan model perlu disertai audit data, pembagian data yang menjaga independensi evaluasi, pelaporan metrik yang lengkap, dan interpretasi visual yang hati-hati. Pertimbangan tersebut mengarahkan pembahasan dari teori CNN umum ke konteks OPG, variasi antar-sumber, dan arsitektur EfficientNet-B4 yang digunakan pada penelitian ini.

## 2.4 Radiograf Panoramik dan Estimasi Jenis Kelamin pada Dewasa

Radiograf panoramik atau OPG merupakan citra radiografi ekstraoral yang memperlihatkan gigi, mandibula, maksila, sendi temporomandibular, sinus maksilaris, dan sebagian struktur kraniofasial dalam satu bidang pandang. Cakupan anatomi yang luas membuat OPG dapat memuat informasi visual dari gigi dan struktur pendukungnya secara bersamaan. Namun, pembentukan citra panoramik melibatkan gerak sumber sinar-X dan reseptor mengelilingi kepala pasien. Kesalahan posisi atau pergerakan pasien dapat menimbulkan pembesaran, distorsi, *ghost image*, *blur*, dan ketidaktajaman, sehingga OPG perlu dibaca sebagai citra dengan karakteristik teknis yang beragam (Rondon et al., 2014).

Dalam kedokteran gigi forensik, estimasi jenis kelamin merupakan salah satu bagian dari penyusunan profil biologis. Informasi dental dapat digunakan sebagai bukti pendukung bersama sumber bukti forensik lain, bukan sebagai dasar tunggal untuk menetapkan identitas seseorang (Heng et al., 2022). Studi odontometri pada dewasa muda Malaysia juga menunjukkan bahwa pola ukuran dental dapat bervariasi menurut jenis kelamin pada sampel yang diteliti (Khamis et al., 2014). Temuan tersebut memberikan konteks bahwa struktur dentomaksilofasial dapat mengandung informasi yang berkaitan dengan label jenis kelamin, tetapi tidak membuktikan bahwa satu pola berlaku sama pada seluruh individu atau seluruh sumber data.

Penelitian ini menggunakan OPG utuh dan dua label metadata, yaitu perempuan serta laki-laki. Subjek dibatasi pada usia lebih dari atau sama dengan 18,0 tahun agar ruang lingkup penelitian berada pada kelompok dewasa; usia tepat 18,0 tahun tetap termasuk. Keluaran EfficientNet-B4 harus dipahami sebagai estimasi statistik terhadap label yang tersedia pada data penelitian, bukan sebagai bukti identitas individu maupun penjelasan langsung mengenai mekanisme biologis. Penggunaan dua kelas mencerminkan struktur metadata penelitian dan tidak dimaksudkan untuk menyederhanakan seluruh variasi biologis manusia menjadi dua kategori.

## 2.5 Tantangan Klasifikasi Jenis Kelamin Berbasis Radiograf Panoramik

Salah satu tantangan utama pada klasifikasi berbasis OPG adalah adanya variasi citra yang tidak selalu berkaitan dengan label target. Perbedaan perangkat, resolusi, pengaturan akuisisi, posisi pasien, rentang intensitas, maupun artefak dapat mengubah tampilan citra. Ciconelle et al. (2023) melaporkan bahwa performa model klasifikasi jenis kelamin pada radiograf panoramik dapat berhubungan dengan faktor seperti usia, dentisi, resolusi, dan perangkat. Dengan demikian, model yang dilatih pada satu kumpulan citra dapat mempelajari sinyal yang tidak sepenuhnya dipertahankan ketika diuji pada kumpulan citra dari sumber lain.

Perbedaan antara FKG UB dan IIUM dalam penelitian ini diperlakukan sebagai perbedaan sumber data yang mungkin melibatkan lebih dari satu faktor sekaligus. Hasil evaluasi lintas sumber tidak digunakan untuk mengisolasi atau membuktikan pengaruh etnisitas, populasi, institusi, maupun satu faktor klinis tertentu. Tinjauan Yu et al. (2022) menunjukkan bahwa perubahan performa pada validasi eksternal masih menjadi persoalan penting dalam pengembangan algoritme *deep learning* radiologi. Oleh karena itu, pengujian lintas sumber pada penelitian ini digunakan untuk mendeskripsikan perubahan kinerja ketika model berpindah dari satu sumber ke sumber lain yang tidak digunakan untuk pelatihan.

Tantangan lain adalah risiko model memperoleh informasi yang seharusnya tidak tersedia selama pelatihan atau pemilihan model. Contohnya meliputi berkas duplikat, pengambilan berulang dari subjek yang sama, atau transformasi data yang menggunakan informasi dari subset pengujian. Kondisi tersebut dikenal sebagai *data leakage* dan dapat membuat kinerja tampak lebih baik daripada kemampuan model pada data baru. Prinsip pencegahan *data leakage* dalam penelitian ini adalah menjaga pemisahan data sebelum pelatihan, memeriksa kemungkinan keterkaitan antar-citra, dan tidak menggunakan data uji untuk memilih konfigurasi model. Rincian pelaksanaan prinsip tersebut dijelaskan pada Bab 3.

## 2.6 EfficientNet-B4

EfficientNet adalah keluarga CNN yang dirancang untuk meningkatkan kapasitas model dengan mempertimbangkan keseimbangan antara kedalaman jaringan, lebar jaringan, dan resolusi masukan. Tan dan Le (2019) menyebut pendekatan tersebut sebagai *compound scaling*. EfficientNet-B4 merupakan salah satu varian yang dikembangkan dari arsitektur dasar EfficientNet dan memiliki kapasitas lebih besar dibandingkan varian awalnya. Dalam penelitian ini, EfficientNet-B4 dipilih sebagai arsitektur utama untuk menguji kemampuan klasifikasi pada OPG dewasa; pemilihan tersebut tidak dimaksudkan sebagai klaim bahwa EfficientNet-B4 merupakan arsitektur terbaik untuk seluruh data radiograf.

### 2.6.1 Compound Scaling

Pada banyak arsitektur CNN, peningkatan kapasitas dapat dilakukan dengan menambah jumlah lapisan, jumlah kanal, atau ukuran citra masukan. EfficientNet menggabungkan ketiga arah peningkatan tersebut secara terkoordinasi agar pengembangan satu dimensi tidak menjadi tidak seimbang dengan dimensi lain. Secara konseptual, kedalaman $d$, lebar $w$, dan resolusi $r$ dapat ditulis sebagai:

$$
d=\alpha^\phi, \qquad w=\beta^\phi, \qquad r=\gamma^\phi.
$$

Pada persamaan tersebut, $\phi$ adalah koefisien skala, sedangkan $\alpha$, $\beta$, dan $\gamma$ mengatur pertumbuhan kedalaman, lebar, dan resolusi. Prinsip *compound scaling* memungkinkan keluarga EfficientNet menyediakan beberapa varian dengan kebutuhan komputasi yang berbeda sambil mempertahankan pola penskalaan yang sama. Bagi penelitian ini, konsep tersebut menjelaskan alasan EfficientNet-B4 dipilih sebagai *backbone* yang cukup dalam dan luas untuk mempelajari representasi citra, tetapi tetap memiliki rancangan efisiensi yang eksplisit (Tan & Le, 2019).

### 2.6.2 MBConv dan Squeeze-and-Excitation

Blok utama pada EfficientNet menggunakan *mobile inverted bottleneck convolution* (MBConv). Pada prinsipnya, blok ini memperluas kanal fitur, menerapkan *depthwise convolution*, lalu memproyeksikan kembali fitur ke dimensi yang lebih ringkas. Rancangan tersebut berkaitan dengan konsep *inverted residual* dan *linear bottleneck* pada MobileNetV2, yang bertujuan mempertahankan representasi sambil menekan biaya komputasi dibandingkan konvolusi penuh pada setiap kanal (Sandler et al., 2018). EfficientNet menggunakan blok MBConv sebagai unit berulang untuk membangun representasi visual dari tingkat sederhana hingga tingkat yang lebih abstrak.

Selain MBConv, EfficientNet memanfaatkan mekanisme *squeeze-and-excitation* untuk memberikan perhatian adaptif pada kanal fitur. Mekanisme ini merangkum informasi tiap kanal, membentuk bobot kanal, dan kemudian mengalikan bobot tersebut pada fitur yang diteruskan ke tahap berikutnya. Dengan cara tersebut, jaringan dapat memperkuat kanal yang dinilai lebih informatif untuk tugas klasifikasi tanpa harus menyatakan bahwa kanal tersebut berkaitan langsung dengan satu struktur anatomis tertentu (Hu et al., 2018). Pembahasan MBConv dan *squeeze-and-excitation* diperlukan karena kedua komponen tersebut menjelaskan bagaimana EfficientNet-B4 membentuk dan menimbang representasi fitur, bukan sekadar memperbesar jumlah lapisan CNN.

### 2.6.3 Transfer Learning dan Kepala Klasifikasi Biner

*Transfer learning* memanfaatkan pengetahuan yang diperoleh dari satu tugas atau domain sebagai titik awal untuk pembelajaran pada tugas lain. Pada klasifikasi citra, bobot pralatih dapat membantu model memulai dari filter visual yang telah mempelajari pola umum seperti tepi, tekstur, dan bentuk. Bobot tersebut bukan bukti bahwa fitur dari citra alami akan otomatis sesuai dengan citra radiograf; penyesuaian dan evaluasi pada data target tetap diperlukan (Pan & Yang, 2010). Dalam penelitian ini, EfficientNet-B4 digunakan dengan bobot pralatih sebagai inisialisasi dan kemudian disesuaikan melalui proses *fine-tuning* pada data OPG dewasa.

Bagian klasifikasi akhir arsitektur disesuaikan untuk menghasilkan satu skor yang kemudian dipetakan menjadi probabilitas dengan fungsi sigmoid. Probabilitas tersebut merepresentasikan kecenderungan prediksi terhadap salah satu kelas berdasarkan pengodean label yang ditetapkan, bukan tingkat kepastian klinis maupun identitas seseorang. Kombinasi *backbone* EfficientNet-B4, bobot pralatih, *fine-tuning*, dan kepala klasifikasi biner membentuk rancangan model penelitian. Konfigurasi pelatihan dan parameter implementasinya dibahas secara khusus pada Bab 3.

## 2.7 Praproses Citra dan Integritas Pembagian Data

Praproses citra bertujuan membentuk masukan yang konsisten bagi model tanpa mengubah informasi visual secara berlebihan. Tahap konseptualnya meliputi pemeriksaan keterbacaan berkas, kesesuaian jenis citra, validitas label, orientasi, serta konsistensi ukuran dan kanal citra. Penyesuaian ukuran perlu mempertimbangkan rasio aspek agar bentuk global OPG tidak berubah secara tidak proporsional. Normalisasi dilakukan agar rentang nilai masukan konsisten dengan kebutuhan model, sedangkan transformasi acak hanya layak diterapkan pada data pelatihan untuk memperluas variasi yang masih realistis.

Augmentasi harus diposisikan sebagai upaya meningkatkan keragaman masukan pelatihan, bukan sebagai cara menciptakan informasi anatomis baru. Transformasi yang terlalu kuat dapat mengubah orientasi, geometri, atau karakter citra sedemikian rupa sehingga tidak lagi merepresentasikan OPG yang wajar. Sebaliknya, data validasi dan pengujian membutuhkan praproses deterministik agar metrik merefleksikan evaluasi yang konsisten. Prinsip ini membantu membedakan perubahan yang berasal dari model dengan perubahan yang semata-mata berasal dari transformasi citra.

Integritas pembagian data sama pentingnya dengan praproses. Citra dari subjek, kunjungan, atau berkas yang berkaitan tidak seharusnya tersebar tanpa pengendalian ke subset pelatihan dan pengujian karena kondisi tersebut dapat meningkatkan estimasi performa secara tidak realistis. Pembagian yang menjaga keterpisahan data, pemeriksaan duplikasi, dan penggunaan data validasi untuk pemilihan model diperlukan untuk menjaga independensi data uji. Penelitian ini menerapkan prinsip tersebut pada masing-masing sumber data; proporsi subset dan langkah pemeriksaannya diuraikan pada Bab 3.

## 2.8 Fungsi Loss

Fungsi *loss* mengukur perbedaan antara keluaran model dan label sebenarnya selama proses pelatihan. Untuk klasifikasi biner dengan keluaran sigmoid, fungsi yang digunakan adalah *binary cross-entropy* (BCE). Dalam penelitian ini, label laki-laki dikodekan sebagai $1$ dan label perempuan dikodekan sebagai $0$. Pengodean tersebut merupakan konvensi komputasional untuk membentuk fungsi *loss* dan tidak menunjukkan prioritas salah satu kelas. Jika $y_i$ menyatakan label sebenarnya dan $\hat{y}_i$ menyatakan probabilitas keluaran model pada sampel ke-$i$, BCE dapat ditulis sebagai:

$$
\mathcal{L}_{BCE}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)\right].
$$

Nilai BCE akan meningkat ketika model memberikan probabilitas tinggi pada kelas yang tidak sesuai dengan label sebenarnya, sehingga optimisasi berupaya memperbaiki parameter model agar probabilitas keluaran mendekati label. BCE dipilih karena tugas penelitian terdiri atas dua kelas dengan satu keluaran probabilitas sigmoid. Bab ini tidak menambahkan fungsi *loss* lain sebagai metode yang digunakan; konfigurasi optimisasi dan pengaturan pelatihan dijelaskan pada Bab 3 (Goodfellow et al., 2016).

## 2.9 Metode Evaluasi

Evaluasi model tidak cukup dilakukan dengan satu angka performa karena kesalahan prediksi dapat tersebar berbeda pada kelas perempuan dan laki-laki. Oleh karena itu, penelitian ini menggunakan *confusion matrix*, *accuracy*, *precision*, *recall*, F1-*score*, serta kurva ROC dan AUC-ROC. Metrik-metrik tersebut dihitung pada data uji yang dipisahkan dari proses pelatihan dan dilaporkan per kelas apabila relevan. Uraian berikut menjelaskan makna tiap metrik, sedangkan skenario penerapannya pada data FKG UB dan IIUM dijelaskan pada Bagian 2.10.

### 2.9.1 Confusion Matrix

*Confusion matrix* merangkum jumlah prediksi benar dan salah dengan membandingkan label sebenarnya terhadap label prediksi. Dalam pengodean laki-laki sebagai kelas positif, *true positive* (TP) adalah jumlah laki-laki yang diprediksi laki-laki, *true negative* (TN) adalah jumlah perempuan yang diprediksi perempuan, *false positive* (FP) adalah jumlah perempuan yang diprediksi laki-laki, dan *false negative* (FN) adalah jumlah laki-laki yang diprediksi perempuan. Matriks ini merupakan dasar untuk membaca pola kesalahan model dan menghitung metrik klasifikasi lain (Caelen, 2017; Düntsch & Gediga, 2019).

| Label sebenarnya / Prediksi | Perempuan | Laki-laki |
|---|---:|---:|
| Perempuan | TN | FP |
| Laki-laki | FN | TP |

Dalam penelitian ini, matriks kebingungan disajikan dengan baris sebagai label sebenarnya dan kolom sebagai label prediksi. Selain pembacaan berdasarkan kelas positif, hasil juga perlu disajikan per kelas agar kesalahan terhadap perempuan maupun laki-laki dapat terlihat secara setara. Matriks tersebut membantu menghindari penafsiran performa yang hanya berfokus pada jumlah prediksi benar secara keseluruhan.

### 2.9.2 Accuracy

*Accuracy* menunjukkan proporsi seluruh prediksi yang sesuai dengan label sebenarnya. Nilai ini memberikan gambaran umum mengenai berapa banyak citra yang diklasifikasikan dengan benar dari seluruh data uji. Rumus *accuracy* adalah:

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}.
$$

Walaupun mudah dipahami, *accuracy* tidak menjelaskan jenis kesalahan yang terjadi pada masing-masing kelas. Oleh sebab itu, nilainya perlu dibaca bersama *confusion matrix*, *precision*, *recall*, dan F1-*score*. Pembacaan beberapa metrik secara bersamaan membantu menilai apakah perubahan *accuracy* diikuti perubahan yang serupa pada kemampuan model mengenali tiap kelas (Sokolova & Lapalme, 2009).

### 2.9.3 Precision

*Precision* mengukur proporsi prediksi positif yang benar. Pada pengodean laki-laki sebagai kelas positif, metrik ini menjawab seberapa banyak citra yang diprediksi laki-laki memang berlabel laki-laki. Rumusnya adalah:

$$
Precision=\frac{TP}{TP+FP}.
$$

Nilai *precision* yang tinggi menunjukkan bahwa prediksi positif model relatif jarang salah arah, tetapi tidak secara otomatis menunjukkan bahwa seluruh sampel positif telah ditemukan. Karena definisi kelas positif merupakan konvensi pengodean, *precision* juga perlu dilaporkan dari sudut pandang kelas perempuan melalui perhitungan per kelas. Penafsiran tersebut sejalan dengan pembahasan probabilistik mengenai *precision* dan F-*score* oleh Goutte dan Gaussier (2005).

### 2.9.4 Recall

*Recall* mengukur proporsi sampel positif yang berhasil dikenali oleh model. Dalam pengodean penelitian ini, *recall* laki-laki menjelaskan proporsi citra berlabel laki-laki yang diprediksi sebagai laki-laki. Rumus *recall* adalah:

$$
Recall=\frac{TP}{TP+FN}.
$$

Metrik ini memberi perhatian pada kesalahan *false negative*, yaitu kondisi ketika sampel positif tidak dikenali sebagai positif. Sebagaimana *precision*, nilai *recall* harus dibaca per kelas karena suatu model dapat memiliki kemampuan pengenalan yang berbeda terhadap perempuan dan laki-laki. Sokolova dan Lapalme (2009) serta Powers (2011) menjelaskan bahwa *recall* perlu ditafsirkan bersama ukuran kesalahan lain agar evaluasi klasifikasi tidak bergantung pada satu perspektif saja.

### 2.9.5 F1-Score

F1-*score* merupakan rerata harmonik antara *precision* dan *recall*. Metrik ini bernilai tinggi ketika kedua ukuran tersebut sama-sama tinggi dan akan turun jika salah satunya rendah. Rumus F1-*score* adalah:

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}.
$$

F1-*score* berguna untuk merangkum hubungan antara ketepatan prediksi positif dan kemampuan menemukan seluruh sampel positif, tetapi tetap tidak menggantikan pembacaan *confusion matrix*. Nilai F1 per kelas memungkinkan perbedaan performa terhadap perempuan dan laki-laki dilihat secara lebih jelas. Penggunaan dan keterbatasan F-*measure* dibahas oleh Goutte dan Gaussier (2005), Powers (2011), serta Christen et al. (2024).

### 2.9.6 Kurva ROC dan AUC-ROC

Kurva *receiver operating characteristic* (ROC) menggambarkan perubahan *true positive rate* terhadap *false positive rate* pada berbagai ambang keputusan probabilitas. *Area under the ROC curve* (AUC-ROC) merangkum kemampuan model membedakan dua kelas di seluruh rentang ambang tersebut. Nilai AUC yang lebih tinggi menunjukkan bahwa, secara umum, model lebih mampu memberi skor lebih tinggi pada sampel dari kelas positif dibandingkan sampel dari kelas negatif (Fawcett, 2006).

AUC-ROC tidak menggantikan metrik berbasis satu ambang seperti *precision*, *recall*, atau F1-*score*. AUC mengevaluasi pemisahan skor pada berbagai ambang, sedangkan *confusion matrix* dan metrik turunannya menggambarkan konsekuensi prediksi pada ambang yang digunakan dalam evaluasi. Oleh karena itu, AUC-ROC dilaporkan bersama metrik lain agar hasil penelitian tidak bergantung pada satu bentuk ringkasan kinerja.

## 2.10 Pengujian Internal, Gabungan, dan Lintas Sumber

Evaluasi internal dilakukan dengan melatih dan menguji model pada subset terpisah yang berasal dari sumber data yang sama. Skenario tersebut memberikan gambaran kinerja EfficientNet-B4 ketika data pelatihan dan data uji memiliki asal sumber yang sama, tetapi tetap dipisahkan sebelum pelatihan. Evaluasi gabungan menggunakan data FKG UB dan IIUM dalam satu kumpulan pengembangan serta pengujian yang tetap terpisah. Kedua skenario tersebut tidak bertujuan membuktikan keunggulan satu sumber data, melainkan mendeskripsikan kinerja model pada rancangan data yang telah ditetapkan.

Evaluasi lintas sumber dilakukan dalam dua arah, yaitu model yang dikembangkan pada FKG UB dan diuji pada IIUM, serta model yang dikembangkan pada IIUM dan diuji pada FKG UB. Pada skenario tersebut, data dari sumber target tidak digunakan untuk melatih, memilih, atau menyesuaikan model. Perbedaan hasil antara evaluasi internal dan lintas sumber dapat digunakan untuk mendeskripsikan perubahan performa ketika asal data berubah. Namun, perubahan tersebut tidak dapat langsung diatribusikan kepada satu faktor seperti populasi, etnisitas, perangkat, atau institusi karena beberapa faktor dapat berubah secara bersamaan.

## 2.11 Grad-CAM dan Batas Interpretasi

*Gradient-weighted Class Activation Mapping* (Grad-CAM) adalah metode visualisasi yang menggunakan gradien terhadap lapisan konvolusional untuk membentuk peta aktivasi kelas. Peta tersebut kemudian diproyeksikan kembali ke citra sehingga area yang paling berkontribusi terhadap skor kelas dapat diamati secara kualitatif. Grad-CAM dapat membantu menelaah contoh prediksi benar dan salah, termasuk kemungkinan fokus model pada area dentoalveolar, mandibula, maksila, tepi citra, penanda, atau latar belakang (Selvaraju et al., 2017).

Pada penelitian ini, keluaran Grad-CAM didokumentasikan bersama citra asli, *heatmap*, citra *overlay*, label sebenarnya, prediksi, skor probabilitas, status benar atau salah, dan sumber data. Penggunaan tersebut bersifat eksploratif untuk membantu analisis kesalahan dan pemeriksaan kemungkinan fokus pada informasi nonanatomi. Karena penelitian tidak menggunakan anotasi *region of interest* maupun verifikasi pakar anatomi terhadap tiap peta aktivasi, Grad-CAM tidak digunakan untuk menetapkan lokasi anatomis secara definitif, membuktikan hubungan biologis, atau menyatakan sebab dari prediksi model.

## 2.12 Kerangka Pemikiran

Kerangka pemikiran penelitian menghubungkan konteks OPG dewasa, variasi antar-sumber data, pemilihan EfficientNet-B4, serta evaluasi kuantitatif dan interpretatif. Data dari FKG UB dan IIUM terlebih dahulu melalui audit dan pengelolaan yang menjaga kualitas serta keterpisahan subset. EfficientNet-B4 kemudian digunakan untuk membentuk prediksi kelas perempuan atau laki-laki. Hasilnya dievaluasi pada skenario internal, gabungan, dan lintas sumber menggunakan metrik klasifikasi serta diperiksa secara kualitatif dengan Grad-CAM. Alur tersebut ditunjukkan pada Gambar 2.1.

~~~mermaid
flowchart TD
    A[OPG dewasa usia ≥ 18,0 tahun] --> B[Data FKG UB dan IIUM]
    B --> C[Audit kualitas dan integritas data]
    C --> D[Praproses dan pembagian data]
    D --> E[EfficientNet-B4 dengan transfer learning]
    E --> F1[Evaluasi internal dan gabungan]
    E --> F2[Evaluasi lintas sumber]
    F1 --> G[Metrik klasifikasi dan Grad-CAM]
    F2 --> G
    G --> H[Kesimpulan sesuai data dan keterbatasan]
~~~

**Gambar 2.1 Kerangka pemikiran penelitian**

Kerangka tersebut menempatkan Grad-CAM setelah proses prediksi dan evaluasi, sehingga visualisasi tidak digunakan sebagai masukan pelatihan maupun dasar tunggal untuk menarik kesimpulan. Kesimpulan penelitian dibatasi pada data OPG dewasa yang digunakan, arsitektur EfficientNet-B4, serta skenario evaluasi yang benar-benar dilaksanakan. Dengan demikian, kerangka pemikiran membantu menjaga keterkaitan antara landasan teori, prosedur pada Bab 3, dan batas interpretasi hasil penelitian.

## Daftar Referensi Bab 2

Caelen, O. (2017). A Bayesian interpretation of the confusion matrix. *Annals of Mathematics and Artificial Intelligence, 81*(3–4), 429–450. https://doi.org/10.1007/s10472-017-9564-8

Christen, P., Hand, D. J., & Kirielle, N. (2024). A review of the F-measure: Its history, properties, criticism, and alternatives. *ACM Computing Surveys, 56*(3), 1–24. https://doi.org/10.1145/3606367

Ciconelle, A. C. M., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376

Düntsch, I., & Gediga, G. (2019). Confusion matrices and rough set data analysis. *Journal of Physics: Conference Series, 1229*(1), 012055. https://doi.org/10.1088/1742-6596/1229/1/012055

Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010

Franco, A., et al. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, 17279. https://doi.org/10.1038/s41598-022-21294-1

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/

Goutte, C., & Gaussier, E. (2005). A probabilistic interpretation of precision, recall and F-score, with implication for evaluation. In *Advances in Information Retrieval* (pp. 345–359). Springer. https://doi.org/10.1007/978-3-540-31865-1_25

Heng, D., Manica, S., & Franco, A. (2022). Forensic dentistry as an analysis tool for sex estimation: A review of current techniques. *Research and Reports in Forensic Medical Science, 12*, 25–39. https://doi.org/10.2147/RRFMS.S334796

Hirunchavaro, N., et al. (2024). Deeptoothduo: Multi-task age-sex estimation and understanding via panoramic radiograph. *2024 IEEE International Symposium on Biomedical Imaging* (ISBI), 1–5.

Hougaz, A. B., Lima, D., Peters, B., Cury, P., & Oliveira, L. (2023). Sex estimation on panoramic dental radiographs: A methodological approach. *Anais do XXIII Simpósio Brasileiro de Computação Aplicada à Saúde*, 115–125. https://doi.org/10.5753/sbcas.2023.229563

Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-excitation networks. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 7132–7141). https://doi.org/10.1109/CVPR.2018.00745

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Kim, I., Yang, S., Choi, Y., Kwon, H., Lee, C., & Park, W. (2025). Automated sex and age estimation from orthopantomograms using deep learning: A comparison with human predictions. *Forensic Science International, 374*, 112531. https://doi.org/10.1016/j.forsciint.2025.112531

Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering, 22*(10), 1345–1359. https://doi.org/10.1109/TKDE.2009.191

Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Powers, D. M. W. (2011). Evaluation: From precision, recall and F-measure to ROC, informedness, markedness and correlation. *Journal of Machine Learning Technologies, 2*(1), 37–63.

Rondon, R. H. N., Pereira, Y. C. L., & Nascimento, G. C. (2014). Common positioning errors in panoramic radiography: A review. *Imaging Science in Dentistry, 44*(1), 1–6. https://doi.org/10.5624/isd.2014.44.1.1

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 4510–4520). https://doi.org/10.1109/CVPR.2018.00474

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management, 45*(4), 427–437. https://doi.org/10.1016/j.ipm.2009.03.002

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Yu, A. C., Mohajer, B., & Eng, J. (2022). External validation of deep learning algorithms for radiologic diagnosis: A systematic review. *Radiology: Artificial Intelligence, 4*(3), e210064. https://doi.org/10.1148/ryai.210064
