# BAB 2
# LANDASAN KEPUSTAKAAN

Bab ini menyajikan landasan kepustakaan yang mendukung klasifikasi jenis kelamin biologis berdasarkan radiograf panoramik gigi dewasa. Pembahasan diawali dengan penelitian terdahulu untuk menunjukkan posisi penelitian, kemudian bergerak dari teori radiograf panoramik, klasifikasi jenis kelamin, pembelajaran mendalam, dan EfficientNet-B4 hingga teori praproses, evaluasi lintas sumber (*cross-population*), serta Grad-CAM. Istilah *cross-population* digunakan secara operasional untuk menyebut pengujian antar dua sumber data dalam penelitian ini dan bukan untuk menyimpulkan perbedaan populasi secara kausal. Susunan tersebut membentuk dasar konseptual bagi metodologi pada Bab 3.

## 2.1 Penelitian Terdahulu

Penelitian mengenai estimasi jenis kelamin dari radiograf panoramik telah dilakukan dengan berbagai arsitektur *deep learning*, rentang usia, sumber data, dan protokol evaluasi. Studi-studi tersebut menunjukkan bahwa citra OPG dapat digunakan sebagai masukan komputasional untuk mempelajari pola yang berkaitan dengan label jenis kelamin biologis. Namun, perbedaan karakteristik data dan rancangan eksperimen menyebabkan hasil antarpenelitian tidak dapat dibandingkan hanya berdasarkan satu angka performa. Ringkasan studi yang relevan ditunjukkan pada Tabel 2.1 sebagai dasar untuk menempatkan fokus penelitian ini.

**Tabel 2.1 Ringkasan penelitian terdahulu**

| Penelitian | Data atau populasi | Metode | Temuan utama | Relevansi dan batas bagi penelitian ini |
|---|---|---|---|---|
| Franco et al. (2022) | 4.003 radiograf panoramik usia 6–22,9 tahun | CNN dari awal dan *transfer learning* | *Transfer learning* menunjukkan kinerja yang lebih baik pada konfigurasi yang diuji; usia memengaruhi performa. | Mendukung penggunaan bobot pralatih, tetapi sampel tidak khusus dewasa. |
| Ciconelle et al. (2023) | 207.946 radiograf panoramik dari 15 pusat klinis dan empat perangkat | CNN dan ResNet | Performa dipengaruhi model, usia, jenis kelamin, dentisi, resolusi, dan perangkat. | Menunjukkan pentingnya audit data dan pengujian pada sumber yang berbeda. |
| Hougaz et al. (2023) | Radiograf panoramik dental pada dataset publik | Perbandingan EfficientNetV2-Large dan EfficientNet-B0 | Varian EfficientNet dapat digunakan untuk estimasi jenis kelamin. | EfficientNet bukan kebaruan arsitektur; EfficientNet-B4 perlu diuji pada konteks data penelitian ini. |
| Park et al. (2024) | 13.200 OPG populasi Korea | Jaringan multitugas dengan *backbone* EfficientNet-B3 | Model mengestimasi jenis kelamin dan usia dari OPG. | Berbeda pada tugas, arsitektur, sumber data, dan populasi penelitian. |
| Hirunchavaro et al. (2024) | Radiograf panoramik untuk estimasi usia dan jenis kelamin | Model multitugas dengan komponen pemahaman visual | Menunjukkan kelayakan estimasi usia-jenis kelamin serta visualisasi interpretatif pada OPG. | Mendukung penggunaan Grad-CAM secara eksploratif, bukan sebagai bukti kausal. |
| Kim et al. (2025) | 2.067 OPG usia 3–89 tahun | Jaringan multitugas berbasis VGG dan perbandingan dengan prediksi manusia | Estimasi jenis kelamin dapat dilakukan dari OPG pada rentang usia luas. | Menjadi konteks terkini, tetapi data tidak khusus dewasa dan tidak menggunakan EfficientNet-B4. |
| Yu et al. (2022) | *Systematic review* algoritme *deep learning* radiologi | Tinjauan validasi eksternal | Performa model dapat berubah ketika diuji pada data dari sumber lain. | Menjadi dasar evaluasi internal dan *cross-population* tanpa klaim generalisasi berlebihan. |

Studi-studi tersebut menunjukkan bahwa citra radiograf panoramik mengandung pola yang dapat dipelajari untuk klasifikasi jenis kelamin. Namun, hasilnya dipengaruhi oleh perbedaan rentang usia, komposisi kelas, perangkat akuisisi, kualitas citra, ukuran data, dan rancangan evaluasi. Angka performa yang dilaporkan oleh satu studi karena itu tidak dapat dipindahkan secara langsung ke dataset lain dengan karakteristik yang berbeda. Oleh karena itu, penelitian ini tidak memosisikan EfficientNet-B4 sebagai arsitektur baru atau arsitektur terbaik secara umum.

Berdasarkan studi pada Tabel 2.1, kombinasi OPG dewasa berusia lebih dari atau sama dengan 18,0 tahun, EfficientNet-B4 sebagai model klasifikasi biner, dua sumber data FKG UB–IIUM, serta evaluasi internal, gabungan, dan lintas sumber dua arah belum dibahas secara langsung dalam satu rancangan yang sama. Pernyataan tersebut merupakan gap yang terbatas pada cakupan studi yang ditelaah dan tidak dimaksudkan sebagai klaim bahwa pendekatan serupa belum pernah dilakukan secara global. Oleh karena itu, penelitian ini menerapkan EfficientNet-B4 pada data Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM) untuk mendeskripsikan performa pada skenario tersebut. Grad-CAM digunakan untuk membantu interpretasi visual prediksi dan untuk memeriksa kemungkinan fokus pada area nonanatomi, tetapi *heatmap* tidak digunakan untuk menetapkan hubungan biologis atau kausal secara definitif.

## 2.2 Radiograf Panoramik Gigi

Radiograf panoramik gigi atau *orthopantomogram* (OPG) merupakan citra radiografi ekstraoral yang memperlihatkan gigi, mandibula, maksila, sendi temporomandibular, sinus maksilaris, dan sebagian struktur kraniofasial dalam satu bidang pandang (Rondon et al., 2014). Dibandingkan radiograf intraoral, OPG memiliki cakupan anatomi yang lebih luas sehingga dapat memberikan informasi global mengenai area dentomaksilofasial. Cakupan tersebut memungkinkan model menerima pola pada gigi dan struktur pendukungnya secara bersamaan. Karakteristik ini mendukung penggunaan OPG sebagai masukan model klasifikasi citra dalam penelitian.

Pembentukan OPG melibatkan pergerakan sumber sinar-X dan reseptor mengelilingi kepala pasien. Posisi atau pergerakan pasien yang tidak sesuai dapat menghasilkan pembesaran, distorsi, *ghost image*, *blur*, dan ketidaktajaman pada citra (Rondon et al., 2014). Variasi perangkat, resolusi, dan karakteristik data juga dapat memengaruhi performa model; Ciconelle et al. (2023) melaporkan bahwa resolusi citra merupakan salah satu faktor yang berpengaruh dalam klasifikasi jenis kelamin. Dalam penelitian ini, karakteristik tersebut diperlakukan sebagai kemungkinan perbedaan antar-sumber yang perlu diaudit, bukan sebagai informasi biologis yang diasumsikan relevan. Oleh sebab itu, audit citra dan pengujian pada sumber data yang berbeda menjadi bagian penting dalam rancangan penelitian.

OPG pada penelitian ini digunakan sebagai citra utuh. Pendekatan tersebut memungkinkan model mempelajari informasi dari gigi dan struktur di sekitarnya tanpa penentuan *region of interest* (ROI) secara manual. Konsekuensinya, model juga menerima area nonanatomi, tepi citra, penanda, dan artefak yang dapat memengaruhi prediksi. Oleh karena itu, proses audit data dan interpretasi hasil perlu memperhatikan kemungkinan model menggunakan informasi yang tidak berkaitan dengan struktur anatomis.

## 2.3 Klasifikasi Jenis Kelamin Biologis dalam Kedokteran Gigi Forensik

Jenis kelamin biologis merupakan salah satu komponen profil biologis dalam proses identifikasi forensik. Dalam kedokteran gigi, estimasi dapat menggunakan dimensi, morfologi, dan hubungan spasial gigi maupun rahang. Heng et al. (2022) menjelaskan bahwa struktur dental dapat menjadi sumber informasi pendukung pada estimasi jenis kelamin, tetapi hasilnya tetap perlu dibaca bersama sumber bukti forensik lain. Khamis et al. (2014) juga menunjukkan adanya variasi odontometri antara perempuan dan laki-laki pada sampel dewasa muda Malaysia.

Klasifikasi berbasis OPG tidak mengukur satu karakteristik anatomi secara eksplisit. Model menerima keseluruhan pola piksel dan mempelajari kombinasi fitur yang membantu membedakan label pada data pelatihan. Dengan demikian, keluaran model harus dipahami sebagai prediksi statistik terhadap label pada metadata, bukan bukti langsung mengenai mekanisme biologis atau identitas individu. Interpretasi terhadap hasil model juga perlu dibatasi karena satu nilai prediksi tidak menjelaskan secara mandiri struktur apa yang mendasari keputusan tersebut.

Penelitian ini menggunakan dua kelas, yaitu perempuan dan laki-laki, sesuai metadata yang tersedia. Istilah jenis kelamin biologis dibedakan dari gender sebagai identitas sosial. Subjek dewasa pada penelitian ini didefinisikan berusia lebih dari atau sama dengan 18,0 tahun sehingga subjek yang tepat berusia 18,0 tahun tetap termasuk. Batas dua kelas tersebut mencerminkan struktur label penelitian dan tidak dimaksudkan untuk menyederhanakan seluruh variasi biologis manusia menjadi dua kategori.

## 2.4 Deep Learning dan Convolutional Neural Network

*Deep learning* menggunakan jaringan saraf dengan banyak lapisan untuk mempelajari representasi data. Pada data citra, *convolutional neural network* (CNN) memanfaatkan operasi konvolusi untuk menghasilkan *feature map* dari pola visual yang terdapat pada citra. Lapisan awal umumnya merespons pola sederhana seperti tepi, orientasi, dan tekstur, sedangkan lapisan yang lebih dalam menggabungkan pola tersebut menjadi representasi yang lebih abstrak. Proses pembelajaran bertingkat ini membuat CNN sesuai untuk tugas klasifikasi berbasis citra radiograf (Goodfellow et al., 2016).

Komponen CNN dapat meliputi lapisan konvolusi, fungsi aktivasi, normalisasi, *pooling*, dan lapisan klasifikasi. Setelah melalui tahap ekstraksi, representasi fitur dipetakan oleh lapisan klasifikasi menjadi keluaran untuk tugas yang didefinisikan. Pada klasifikasi biner, keluaran tersebut diubah menjadi probabilitas melalui fungsi sigmoid. Nilai probabilitas selanjutnya digunakan untuk memprediksi salah satu dari dua kelas penelitian dan dihitung kesalahannya menggunakan fungsi *loss* yang sesuai.

Kemampuan CNN mempelajari fitur secara otomatis tidak menghilangkan kebutuhan akan desain eksperimen yang hati-hati. Model dapat mempelajari artefak, penanda perangkat, pola kompresi, atau karakteristik sumber data yang tidak berkaitan dengan struktur biologis. Oleh karena itu, kualitas label, pembagian data, praproses, pemilihan metrik, dan analisis kesalahan menentukan apakah performa yang dilaporkan dapat ditafsirkan secara wajar.

## 2.5 Transfer Learning dan Fine-Tuning

*Transfer learning* menggunakan pengetahuan yang diperoleh dari suatu dataset untuk membantu pembelajaran pada dataset target. Model klasifikasi citra sering diinisialisasi menggunakan bobot hasil pelatihan ImageNet. Meskipun citra alami pada ImageNet berbeda dari radiograf, filter awal yang mempelajari tepi, tekstur, dan bentuk dasar dapat menjadi titik awal yang lebih baik daripada inisialisasi acak, terutama ketika dataset target terbatas (Goodfellow et al., 2016). Dengan demikian, bobot pralatih dipakai sebagai titik awal pembelajaran, bukan sebagai pengganti evaluasi pada data OPG penelitian.

Penggunaan bobot pralatih dapat dilakukan melalui ekstraksi fitur atau *fine-tuning*. Pada ekstraksi fitur, sebagian besar *backbone* dibekukan dan hanya lapisan klasifikasi yang dilatih, sedangkan pada *fine-tuning* sebagian atau seluruh *backbone* diperbarui menggunakan data target. Penelitian ini merencanakan *fine-tuning* EfficientNet-B4 agar representasinya dapat menyesuaikan diri dengan karakteristik OPG dewasa. Bobot ImageNet tetap hanya berfungsi sebagai inisialisasi dan bukan jaminan bahwa fitur yang dipelajari relevan secara anatomis. Karena itu, evaluasi pada data yang dipisahkan secara benar diperlukan untuk mengukur performa model pada data penelitian.

## 2.6 EfficientNet-B4

EfficientNet dikembangkan dengan gagasan *compound scaling*, yaitu meningkatkan kedalaman jaringan, lebar jaringan, dan resolusi input secara bersama-sama (Tan & Le, 2019). Pendekatan ini berupaya meningkatkan kapasitas jaringan secara seimbang, bukan hanya memperbesar satu dimensi model. Secara konseptual, skala ketiga dimensi dapat ditulis sebagai:

$$
d=\alpha^\phi, \qquad w=\beta^\phi, \qquad r=\gamma^\phi,
$$

Dalam persamaan tersebut, $d$ menyatakan kedalaman, $w$ menyatakan lebar, $r$ menyatakan resolusi, dan $\phi$ merupakan koefisien skala. Koefisien $\alpha$, $\beta$, dan $\gamma$ dipilih untuk menyeimbangkan peningkatan kapasitas model dengan kebutuhan komputasi. Prinsip ini menjadi dasar adanya beberapa varian EfficientNet dengan ukuran dan kebutuhan sumber daya yang berbeda.

Blok utama EfficientNet menggunakan *mobile inverted bottleneck convolution* (MBConv) dan mekanisme *squeeze-and-excitation*. MBConv mengatur perluasan kanal, *depthwise convolution*, dan proyeksi kanal untuk memperoleh representasi dengan komputasi yang efisien. Mekanisme *squeeze-and-excitation* memberi bobot adaptif terhadap kanal fitur sehingga jaringan dapat menekankan kanal yang dianggap relevan. Kombinasi kedua komponen tersebut memungkinkan EfficientNet membangun representasi citra secara efisien pada berbagai tingkat kedalaman jaringan.

EfficientNet-B4 pada konfigurasi ImageNet umumnya menggunakan masukan 380 × 380 piksel. Pada penelitian ini, bobot pralatih digunakan sebagai inisialisasi, sedangkan *classification head* bawaan diganti dengan keluaran biner untuk membedakan kelas perempuan dan laki-laki. Arsitektur ini digunakan sebagai model utama pada seluruh skenario pengujian yang telah ditetapkan agar hasil internal, gabungan, dan *cross-population* dapat dibandingkan dalam kerangka model yang sama. Pemilihan tersebut tidak dimaksudkan untuk menyatakan bahwa EfficientNet-B4 merupakan arsitektur terbaik di luar kondisi penelitian ini.

## 2.7 Praproses dan Augmentasi Citra OPG

Praproses bertujuan membentuk masukan yang konsisten tanpa mengubah informasi penting secara berlebihan. Tahap awal mencakup pemeriksaan keterbacaan file, format citra, orientasi, label, sumber data, serta keberadaan informasi yang tidak sesuai dengan izin penggunaan data. Citra rusak, bukan OPG, tidak memiliki label valid, atau tidak memenuhi kriteria usia dikeluarkan sebelum pembagian data. Langkah tersebut dilakukan sebelum pelatihan agar data yang digunakan sesuai dengan definisi subjek dan rancangan penelitian.

OPG umumnya memiliki bidang pandang yang lebih lebar daripada tinggi. Penyesuaian area citra dilakukan dengan aturan yang konsisten, kemudian *padding* simetris digunakan untuk mempertahankan rasio aspek sebelum citra diubah ukurannya menjadi 380 × 380 piksel. Citra *grayscale* direplikasi menjadi tiga kanal agar sesuai dengan masukan bobot ImageNet, lalu dinormalisasi menggunakan statistik yang menyertai bobot pralatih. Penggunaan aturan yang sama pada seluruh subset menjaga agar perubahan ukuran dan intensitas tidak menjadi sumber perbedaan yang tidak terkontrol.

Augmentasi hanya diterapkan pada data pelatihan untuk menambah variasi yang masih realistis terhadap citra OPG. Transformasi yang digunakan dapat berupa rotasi ringan, translasi terbatas, serta perubahan *brightness* dan *contrast*. Data validasi dan pengujian hanya menerima praproses deterministik agar evaluasi dilakukan pada kondisi yang konsisten. Sebagai keputusan desain penelitian, *horizontal flip* dan perubahan geometri besar tidak diterapkan agar orientasi kiri-kanan serta susunan visual citra sumber tidak diubah secara agresif. Parameter augmentasi dicatat bersama konfigurasi pelatihan agar prosesnya dapat direproduksi.

## 2.8 Data Leakage dan Pembagian Data

*Data leakage* terjadi ketika informasi dari data validasi atau pengujian memengaruhi proses pelatihan dan pemilihan model. Pada penelitian citra medis, salah satu bentuknya adalah citra dari subjek yang sama tersebar pada subset berbeda. Bentuk lain meliputi duplikasi file, pengambilan berulang, normalisasi berdasarkan seluruh dataset, dan keputusan model yang dibuat setelah melihat data uji. Kondisi tersebut dapat menghasilkan estimasi performa yang terlalu optimistis karena model memperoleh informasi yang seharusnya tidak tersedia pada tahap pelatihan.

Pemeriksaan *hash* SHA-256, kemiripan visual, dan `subject_group_id` digunakan untuk menandai kemungkinan citra yang berkaitan agar tidak tersebar pada subset berbeda. `subject_group_id` diperlakukan sebagai pengelompokan konservatif lokal-sumber yang diinferensikan dari metadata sumber dan bukan sebagai pengenal pasien otoritatif yang telah diverifikasi secara independen. Karena itu, pemeriksaan tersebut mengurangi, tetapi tidak sepenuhnya meniadakan, risiko kebocoran akibat rekaman dari subjek atau kunjungan yang sama. Pembagian dilakukan secara terstratifikasi berdasarkan label dengan proporsi 70% data pelatihan, 15% data validasi, dan 15% data pengujian, menggunakan *random seed* 42 untuk membentuk pembagian tetap yang dapat direproduksi.

Pembagian dilakukan secara terpisah pada masing-masing sumber data FKG UB dan IIUM. Dataset gabungan kemudian dibentuk dengan menggabungkan subset pelatihan FKG UB dan IIUM yang bersesuaian, demikian pula untuk subset validasi dan subset pengujian. Folder gabungan tidak dimuat bersamaan dengan kedua folder sumber pada satu skenario pelatihan karena tindakan tersebut akan menghitung observasi yang sama lebih dari satu kali. Aturan ini memastikan setiap citra hanya memiliki satu peran pada setiap skenario eksperimen.

## 2.9 Binary Cross-Entropy

Pada klasifikasi biner, model menghasilkan nilai prediksi $\hat{y}_i$ melalui fungsi sigmoid dengan rentang 0 hingga 1. Nilai tersebut menyatakan kecenderungan model terhadap kelas yang telah didefinisikan sebagai keluaran positif. Untuk menjaga keterulangan eksperimen, label laki-laki dikodekan sebagai 1 (kelas positif) dan label perempuan sebagai 0. Pengodean ini hanya merupakan konvensi komputasional untuk fungsi *loss* dan tidak menunjukkan prioritas salah satu kelas. Ketidaksesuaian antara label sebenarnya $y_i$ dan nilai prediksi dihitung menggunakan *binary cross-entropy*. Fungsi ini memberi nilai kerugian lebih besar ketika probabilitas prediksi berbeda jauh dari label sebenarnya:

$$
\mathcal{L}_{BCE}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)\right].
$$

Fungsi *loss* ini digunakan bersama optimizer Adam dengan *learning rate* awal 1 × 10⁻⁴ sebagaimana rancangan pada Bab 3. Distribusi kelas dipertahankan sesuai kondisi dataset. Penelitian ini tidak menerapkan *oversampling*, *undersampling*, SMOTE, atau pembobotan kelas pada fungsi *loss*. Konsekuensinya, distribusi label serta metrik untuk kelas perempuan dan laki-laki perlu dilaporkan secara transparan.

## 2.10 Metrik Evaluasi

Evaluasi klasifikasi menggunakan *confusion matrix* yang merangkum prediksi benar dan salah pada kedua kelas. Pada penelitian ini, baris matriks menunjukkan label sebenarnya dan kolom menunjukkan label prediksi, dengan urutan label perempuan kemudian laki-laki. Dari matriks tersebut dapat dihitung *accuracy*, *precision*, *recall*, dan F1-*score*. *Accuracy* menunjukkan proporsi seluruh prediksi yang benar, sehingga memberi gambaran umum mengenai kinerja model. Metrik ini tetap perlu dibaca bersama metrik lain karena proporsi kelas pada dataset tidak sama:

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}.
$$

*Precision* mengukur proporsi prediksi positif yang benar, sedangkan *recall* mengukur proporsi sampel positif yang dikenali dengan benar. Dalam notasi rumus berikut, kelas positif merujuk pada pengodean laki-laki sebagai 1 pada fungsi sigmoid. Namun, *precision*, *recall*, dan F1-*score* tetap dilaporkan secara terpisah untuk kelas perempuan dan laki-laki agar interpretasi tidak hanya bergantung pada satu kelas positif. Rumus *precision* dan *recall* adalah sebagai berikut:

$$
Precision=\frac{TP}{TP+FP}, \qquad Recall=\frac{TP}{TP+FN}.
$$

F1-*score* menggabungkan *precision* dan *recall* melalui rerata harmonik. Nilai ini membantu merangkum keseimbangan kedua metrik ketika salah satu kelas tidak boleh diabaikan. Pelaporan per kelas memungkinkan nilai F1 untuk perempuan dan laki-laki dibaca bersama tanpa menyembunyikan perbedaan kesalahan di antara keduanya. Rumus F1-*score* adalah sebagai berikut:

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}.
$$

AUC-ROC mengukur kemampuan model membedakan kelas pada berbagai nilai ambang, sehingga tidak hanya menggambarkan hasil pada satu ambang keputusan. Metrik tersebut dibaca bersama *confusion matrix*, *accuracy*, *precision*, *recall*, dan F1-*score* agar performa pada kelas perempuan maupun laki-laki dapat ditafsirkan secara lebih lengkap. Distribusi label pada setiap subset dan metrik per kelas disajikan bersama hasil utama untuk menjaga transparansi tanpa mengubah distribusi data melalui penyeimbangan kelas. Pelaporan seluruh metrik tersebut bertujuan menunjukkan pola kesalahan model secara transparan, bukan hanya menyajikan satu nilai kinerja.

## 2.11 Evaluasi Internal, Gabungan, dan Lintas Sumber (*Cross-Population*)

Evaluasi internal mengukur performa model pada data uji dari sumber yang sama dengan data pelatihan. Evaluasi tersebut menggambarkan kemampuan model pada distribusi yang relatif serupa, tetapi tidak menjamin performa yang sama pada sumber data lain. Dalam penelitian ini, istilah *cross-population* digunakan secara operasional untuk evaluasi lintas dua sumber data, yaitu FKG UB dan IIUM, bukan untuk mengatribusikan hasil pada etnis atau populasi tertentu. Yu et al. (2022) menunjukkan bahwa validasi eksternal tetap penting karena perubahan sumber data dapat memengaruhi performa algoritme *deep learning* radiologi. Oleh sebab itu, penelitian ini memisahkan evaluasi internal, gabungan, dan lintas sumber sebagai konteks pembacaan hasil yang berbeda.

Skenario evaluasi disusun untuk membedakan kemampuan model pada sumber yang sama dan pada sumber target yang tidak digunakan selama pelatihan. Selain dua skenario internal dan satu skenario gabungan, penelitian ini menerapkan pengujian lintas sumber dalam dua arah. Matriks pelatihan dan pengujian tersebut ditunjukkan pada Tabel 2.2.

**Tabel 2.2 Matriks pelatihan dan pengujian**

| Skenario | Data pelatihan | Data validasi | Data pengujian | Jenis analisis |
|---|---|---|---|---|
| Internal FKG UB | 70% FKG UB | 15% FKG UB | 15% FKG UB | Internal FKG UB |
| Internal IIUM | 70% IIUM | 15% IIUM | 15% IIUM | Internal IIUM |
| Gabungan | 70% FKG UB + 70% IIUM | 15% FKG UB + 15% IIUM | 15% FKG UB + 15% IIUM | Evaluasi gabungan |
| FKG UB → IIUM | 70% FKG UB | 15% FKG UB | 15% IIUM (subset uji tetap) | Lintas sumber FKG UB → IIUM |
| IIUM → FKG UB | 70% IIUM | 15% IIUM | 15% FKG UB (subset uji tetap) | Lintas sumber IIUM → FKG UB |

Pada skenario lintas sumber, model dilatih dan dipilih hanya menggunakan subset pelatihan serta validasi dari sumber asal. Pengujian menggunakan hanya subset uji tetap sebesar 15% dari sumber target, sedangkan subset pelatihan dan validasi sumber target tidak digunakan pada pemilihan model maupun penetapan ambang. Tidak dilakukan pelatihan ulang, *fine-tuning*, normalisasi ulang berdasarkan target, atau pemilihan ambang berdasarkan data uji. Perubahan performa kemudian dianalisis secara deskriptif dengan membandingkan metrik pada tiap skenario.

Perbedaan hasil lintas sumber tidak digunakan untuk menyimpulkan pengaruh etnis, populasi, perangkat, atau institusi secara kausal. Hasil hanya menunjukkan bagaimana model yang dikembangkan pada satu sumber bekerja ketika diterapkan pada subset uji sumber data lain dalam penelitian ini. Dengan batas tersebut, istilah lintas sumber digunakan sebagai istilah utama dalam pembahasan hasil, sedangkan *cross-population* dipertahankan sebagai istilah operasional sesuai rancangan penelitian.

## 2.12 Grad-CAM dan Batas Interpretasi

*Gradient-weighted Class Activation Mapping* (Grad-CAM) menghasilkan peta lokasi berdasarkan gradien skor kelas terhadap *feature map* pada lapisan konvolusional (Selvaraju et al., 2017). Pada penelitian ini, Grad-CAM diterapkan pada lapisan konvolusional terakhir EfficientNet-B4 untuk menghasilkan visualisasi bagi prediksi yang dianalisis. Metode ini digunakan untuk menggambarkan area citra yang secara relatif memberi kontribusi positif terhadap skor kelas, bukan untuk menetapkan struktur anatomi secara definitif. Untuk kelas $c$ dan *feature map* $A^k$, bobot kanal dapat dihitung melalui *global average pooling* terhadap gradien:

$$
\alpha_k^c=\frac{1}{Z}\sum_i\sum_j\frac{\partial y^c}{\partial A_{ij}^k}.
$$

Bobot kanal tersebut kemudian digunakan untuk membentuk peta Grad-CAM bagi kelas yang dianalisis. Peta ini merangkum kontribusi positif antar-kanal pada lokasi spasial yang sama. Peta Grad-CAM dirumuskan sebagai:

$$
L_{Grad-CAM}^{c}=ReLU\left(\sum_k\alpha_k^c A^k\right).
$$

Peta beresolusi rendah tersebut diubah ukurannya ke dimensi citra dan ditumpangkan pada OPG untuk membentuk *heatmap*. Informasi yang dicatat meliputi citra asli, *heatmap*, citra *overlay*, label sebenarnya, prediksi model, skor probabilitas, status prediksi benar atau salah, serta sumber data. Fokus visual dapat dideskripsikan secara kualitatif sebagai area citra yang tampak disorot, misalnya area yang berdekatan dengan struktur dentoalveolar, mandibula, maksila, tepi citra, atau latar belakang. Penyebutan tersebut merupakan deskripsi visual peneliti dan bukan anotasi atau penetapan region anatomis secara manual. Pencatatan konteks tersebut membantu membedakan pola visual pada prediksi yang benar dan yang salah tanpa mengubah visualisasi menjadi bukti klinis.

Grad-CAM memiliki keterbatasan karena hasilnya bergantung pada lapisan yang dipilih dan tidak selalu mencerminkan hubungan kausal. Tanpa anotasi ROI dan penilaian ahli, visualisasi tersebut tidak digunakan untuk menetapkan region anatomis secara definitif atau untuk membuktikan dasar biologis suatu prediksi. Dengan demikian, Grad-CAM pada penelitian ini diposisikan sebagai analisis interpretatif kualitatif yang mendampingi, bukan menggantikan, evaluasi kuantitatif.

## 2.13 Kerangka Pemikiran

Kerangka pemikiran penelitian menggambarkan keterkaitan antara data, pengembangan model, skenario evaluasi, dan penarikan kesimpulan. Kerangka ini juga menunjukkan bahwa interpretasi Grad-CAM dilakukan setelah hasil prediksi diperoleh, sehingga tidak berfungsi sebagai masukan tambahan bagi pelatihan model. Alur lengkap penelitian ditunjukkan pada Gambar 2.1.

```mermaid
flowchart TD
    A[OPG dewasa usia ≥ 18,0 tahun] --> B[Data FKG UB dan IIUM]
    B --> C[Audit, pembersihan, dan pemeriksaan duplikasi]
    C --> D[Praproses dan pembagian data 70:15:15]
    D --> E[EfficientNet-B4 dengan transfer learning]
    E --> F1[Evaluasi internal dan gabungan]
    E --> F2[Evaluasi lintas sumber FKG UB → IIUM dan IIUM → FKG UB]
    F1 --> G[Metrik klasifikasi dan Grad-CAM]
    F2 --> G
    G --> H[Kesimpulan sesuai data dan keterbatasan]
```

**Gambar 2.1 Kerangka pemikiran penelitian**

Kerangka tersebut dimulai dari data OPG dewasa dari FKG UB dan IIUM yang telah melalui audit dan pembersihan. Citra kemudian dipraproses serta dibagi menjadi data pelatihan, validasi, dan pengujian sesuai aturan yang konsisten. EfficientNet-B4 digunakan untuk mempelajari pola yang berkaitan dengan label jenis kelamin biologis pada data pelatihan. Hasilnya dievaluasi melalui pengujian internal, gabungan, dan lintas sumber, kemudian diinterpretasikan menggunakan metrik klasifikasi serta Grad-CAM dengan batasan yang telah ditetapkan. Kesimpulan yang ditarik dibatasi pada data, metode, dan skenario evaluasi yang benar-benar diuji.

## Daftar Referensi Bab 2

Ciconelle, A. C. M., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376

Franco, A., et al. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, 17279. https://doi.org/10.1038/s41598-022-21294-1

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/

Heng, D., Manica, S., & Franco, A. (2022). Forensic dentistry as an analysis tool for sex estimation: A review of current techniques. *Research and Reports in Forensic Medical Science, 12*, 25–39. https://doi.org/10.2147/RRFMS.S334796

Hirunchavaro, N., et al. (2024). Deeptoothduo: Multi-task age-sex estimation and understanding via panoramic radiograph. *2024 IEEE International Symposium on Biomedical Imaging* (ISBI), 1–5.

Hougaz, A. B., Lima, D., Peters, B., Cury, P., & Oliveira, L. (2023). Sex estimation on panoramic dental radiographs: A methodological approach. *Anais do XXIII Simpósio Brasileiro de Computação Aplicada à Saúde*, 115–125. https://doi.org/10.5753/sbcas.2023.229563

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Kim, I., Yang, S., Choi, Y., Kwon, H., Lee, C., & Park, W. (2025). Automated sex and age estimation from orthopantomograms using deep learning: A comparison with human predictions. *Forensic Science International, 374*, 112531. https://doi.org/10.1016/j.forsciint.2025.112531

Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Rondon, R. H. N., Pereira, Y. C. L., & Nascimento, G. C. (2014). Common positioning errors in panoramic radiography: A review. *Imaging Science in Dentistry, 44*(1), 1–6. https://doi.org/10.5624/isd.2014.44.1.1

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Yu, A. C., Mohajer, B., & Eng, J. (2022). External validation of deep learning algorithms for radiologic diagnosis: A systematic review. *Radiology: Artificial Intelligence, 4*(3), e210064. https://doi.org/10.1148/ryai.210064
