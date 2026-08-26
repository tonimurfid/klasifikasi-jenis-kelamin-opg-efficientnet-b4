# BAB 2
# LANDASAN KEPUSTAKAAN

## 2.1 Radiograf Panoramik Gigi

Radiograf panoramik gigi atau *orthopantomogram* (OPG) merupakan citra radiografi ekstraoral yang memperlihatkan gigi, mandibula, maksila, sendi temporomandibular, sinus maksilaris, dan sebagian struktur kraniofasial dalam satu bidang pandang. Dibandingkan radiograf intraoral, OPG memiliki cakupan anatomi yang lebih luas sehingga dapat memberikan informasi global mengenai area dentomaksilofasial. Karakteristik tersebut mendukung penggunaan OPG sebagai masukan model klasifikasi citra.

Pembentukan OPG melibatkan pergerakan sumber sinar-X dan reseptor mengelilingi kepala pasien. Proses tersebut dapat menghasilkan pembesaran, distorsi, *ghost image*, *blur*, dan ketidaktajaman apabila posisi atau pergerakan pasien tidak sesuai. Variasi perangkat, protokol akuisisi, resolusi, kedalaman bit, kontras, serta pemrosesan pascaakuisisi juga dapat membentuk karakteristik visual yang berbeda. Dalam pembelajaran mesin, karakteristik tersebut berpotensi dipelajari sebagai jalan pintas (*shortcut*) apabila berkorelasi dengan label atau sumber data. Oleh sebab itu, audit citra dan pengujian per sumber menjadi bagian penting dalam rancangan penelitian.

OPG pada penelitian ini digunakan sebagai citra utuh. Pendekatan tersebut memungkinkan model mempelajari informasi dari gigi dan struktur di sekitarnya tanpa penentuan ROI secara manual. Konsekuensinya, model juga menerima area nonanatomi, tepi citra, marker, dan artefak. Tahap praproses harus mempertahankan struktur utama OPG sekaligus mencegah identitas langsung atau tulisan yang dapat mengungkap label masuk sebagai masukan model.

## 2.2 Klasifikasi Jenis Kelamin Biologis dalam Kedokteran Gigi Forensik

Jenis kelamin biologis merupakan salah satu komponen profil biologis dalam proses identifikasi forensik. Pada kedokteran gigi, estimasi dapat menggunakan dimensi, morfologi, dan hubungan spasial gigi maupun rahang. Khamis et al. (2014) menunjukkan adanya variasi odontometri antara perempuan dan laki-laki pada sampel dewasa muda Malaysia. Temuan tersebut mendukung keberadaan informasi dimorfisme seksual pada struktur dental, tetapi kekuatan pola dapat berbeda menurut karakteristik sampel, usia, metode pengukuran, dan sumber populasi.

Klasifikasi berbasis OPG tidak mengukur satu karakteristik anatomi secara eksplisit. Model menerima keseluruhan pola piksel dan mempelajari kombinasi fitur yang membantu membedakan label. Dengan demikian, keluaran model harus dipahami sebagai prediksi statistik terhadap label pada metadata, bukan bukti langsung mengenai mekanisme biologis. Performa yang baik juga tidak menjadikan model sebagai alat identifikasi tunggal karena identifikasi forensik memerlukan penggabungan berbagai sumber bukti.

Penelitian ini menggunakan dua kelas, yaitu perempuan dan laki-laki, sesuai metadata yang tersedia. Istilah jenis kelamin biologis dibedakan dari gender sebagai identitas sosial. Batasan dua kelas mencerminkan struktur label dataset dan tidak dimaksudkan untuk menyederhanakan seluruh variasi biologis manusia menjadi dua kategori. Subjek dewasa pada penelitian ini didefinisikan berusia lebih dari atau sama dengan 18,0 tahun sehingga subjek yang tepat berusia 18,0 tahun tetap termasuk.

## 2.3 Deep Learning dan Convolutional Neural Network

*Deep learning* menggunakan jaringan saraf dengan banyak lapisan untuk mempelajari representasi data. Pada data citra, CNN memanfaatkan operasi konvolusi untuk menghasilkan *feature map*. Sebuah kernel digunakan berulang pada berbagai posisi sehingga parameter dapat dibagi secara spasial. Lapisan awal umumnya merespons pola sederhana seperti tepi, orientasi, dan tekstur, sedangkan lapisan yang lebih dalam menggabungkan pola tersebut menjadi representasi yang lebih abstrak.

Komponen CNN dapat meliputi lapisan konvolusi, fungsi aktivasi, normalisasi, *pooling*, dan lapisan klasifikasi. Setelah ekstraksi fitur, representasi citra diubah menjadi skor kelas yang disebut logit. Pada klasifikasi dua kelas, penelitian ini menggunakan dua logit, masing-masing untuk kelas perempuan dan laki-laki. Logit digunakan oleh fungsi *cross-entropy* selama pelatihan dan dapat diubah menjadi skor probabilitas menggunakan fungsi *softmax* ketika inferensi.

Kemampuan CNN mempelajari fitur secara otomatis tidak menghilangkan kebutuhan akan desain eksperimen. Model dapat mempelajari artefak, penanda perangkat, pola kompresi, atau karakteristik sumber data yang tidak berkaitan dengan struktur biologis. Oleh karena itu, kualitas label, pembagian data, praproses, pemilihan metrik, dan analisis kesalahan menentukan apakah performa yang dilaporkan dapat ditafsirkan secara wajar.

## 2.4 Transfer Learning dan Fine-Tuning

*Transfer learning* menggunakan pengetahuan yang diperoleh dari suatu dataset untuk membantu pembelajaran pada dataset target. Model klasifikasi citra sering diinisialisasi menggunakan bobot hasil pelatihan ImageNet. Meskipun citra alami pada ImageNet berbeda dari radiograf, filter awal yang mempelajari tepi, tekstur, dan bentuk dasar dapat menjadi titik awal yang lebih baik daripada inisialisasi acak, terutama ketika dataset target terbatas (Goodfellow et al., 2016).

Penggunaan bobot pralatih dapat dilakukan melalui ekstraksi fitur atau *fine-tuning*. Pada ekstraksi fitur, sebagian besar *backbone* dibekukan dan hanya lapisan klasifikasi yang dilatih. Pada *fine-tuning*, sebagian atau seluruh *backbone* diperbarui menggunakan data target. Penelitian ini merencanakan *fine-tuning* seluruh EfficientNet-B4 agar representasinya dapat menyesuaikan diri dengan OPG. Sumber bobot, lapisan yang dilatih, *learning rate*, dan aturan pemilihan *checkpoint* harus dicatat agar eksperimen dapat direproduksi.

Perbedaan domain ImageNet dan OPG tetap menjadi keterbatasan. Bobot ImageNet hanya berfungsi sebagai inisialisasi dan bukan jaminan bahwa fitur yang dipelajari relevan secara anatomis. Evaluasi pada data yang dipisahkan secara benar tetap diperlukan untuk mengukur manfaatnya.

## 2.5 EfficientNet-B4

EfficientNet dikembangkan dengan gagasan *compound scaling*, yaitu meningkatkan kedalaman jaringan, lebar jaringan, dan resolusi input secara bersama-sama (Tan & Le, 2019). Secara konseptual, skala ketiga dimensi dapat ditulis sebagai:

$$
d=\alpha^\phi, \qquad w=\beta^\phi, \qquad r=\gamma^\phi,
$$

dengan $d$ sebagai kedalaman, $w$ sebagai lebar, $r$ sebagai resolusi, dan $\phi$ sebagai koefisien skala. Koefisien $\alpha$, $\beta$, dan $\gamma$ ditentukan untuk menyeimbangkan peningkatan kapasitas dengan kebutuhan komputasi.

Blok utama EfficientNet menggunakan *mobile inverted bottleneck convolution* (MBConv) dan mekanisme *squeeze-and-excitation*. MBConv mengatur perluasan kanal, *depthwise convolution*, dan proyeksi kanal untuk memperoleh representasi dengan komputasi yang efisien. Mekanisme *squeeze-and-excitation* memberi bobot adaptif terhadap kanal fitur sehingga jaringan dapat menekankan kanal yang dianggap relevan.

EfficientNet-B4 merupakan varian yang lebih besar daripada B0 dan pada konfigurasi ImageNet umumnya menggunakan masukan 380×380 piksel serta *dropout* 0,4 pada *classifier*. Dalam penelitian ini, *classifier* bawaan diganti dengan lapisan yang menghasilkan dua logit. Arsitektur *backbone* dipertahankan sama pada konfigurasi *baseline* dan konfigurasi hasil tuning. Dengan demikian, perbandingan tidak menilai dua arsitektur berbeda, tetapi menilai pengaruh pengaturan *hyperparameter* pada EfficientNet-B4 yang sama.

## 2.6 Hyperparameter Tuning dan Random Seed

*Hyperparameter* adalah pengaturan proses pembelajaran yang tidak diperoleh langsung melalui pembaruan gradien. Contohnya meliputi *learning rate*, *weight decay*, *dropout*, dan *batch size*. *Learning rate* menentukan besar langkah pembaruan parameter, *weight decay* memberi regularisasi terhadap bobot, *dropout* menonaktifkan sebagian aktivasi selama pelatihan, dan *batch size* menentukan jumlah sampel pada satu langkah optimisasi.

Konfigurasi *baseline* berfungsi sebagai titik pembanding yang ditetapkan sebelum pengujian. Pada penelitian ini, *baseline* menggunakan *learning rate* `1e-4`, *weight decay* `1e-4`, *dropout* `0.4`, dan *batch size* `8`. Konfigurasi hasil tuning diperoleh menggunakan Optuna dengan *sampler Tree-structured Parzen Estimator* (TPE). TPE membentuk distribusi kandidat berdasarkan riwayat nilai objektif dan memilih kandidat yang diperkirakan lebih menjanjikan (Akiba et al., 2019).

Ruang pencarian yang direncanakan ditunjukkan pada Tabel 2.1.

**Tabel 2.1 Ruang pencarian hyperparameter**

| Hyperparameter | Baseline | Ruang pencarian konfigurasi tuned |
|---|---:|---:|
| *Learning rate* | `1e-4` | `1e-5`–`5e-4`, skala logaritmik |
| *Weight decay* | `1e-4` | `1e-6`–`1e-3`, skala logaritmik |
| *Dropout* | `0.4` | `0.2`–`0.5` |
| *Batch size* | `8` | `{4, 8, 16}` |

Tuning dilakukan sebanyak 15 *trial* secara terpisah pada data Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB), Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM), dan data gabungan keduanya. Nilai objektifnya adalah *balanced accuracy* data validasi. TPE menggunakan *seed* 42. Jika suatu *batch size* tidak dapat dijalankan karena keterbatasan memori, *trial* tersebut dihentikan dan statusnya dicatat; nilai lain tidak diganti secara tersembunyi. Data uji dan data uji *cohort* lain tidak digunakan dalam pemilihan konfigurasi.

*Random seed* diperlukan karena pelatihan jaringan saraf dipengaruhi oleh inisialisasi, urutan *mini-batch*, augmentasi acak, dan implementasi komputasi. Namun, satu *seed* tidak menghilangkan variabilitas eksperimen. Bouthillier et al. (2021) menekankan pentingnya memperhitungkan variasi pada tolok ukur pembelajaran mesin. Penelitian ini membedakan tiga fungsi *seed*: *seed* 42 untuk membentuk pembagian data tetap, *seed* 42 untuk *sampler* Optuna, serta *seed* 42, 123, dan 2026 untuk tiga pengulangan pelatihan akhir. Seluruh hasil pengulangan dilaporkan sehingga kesimpulan tidak hanya bergantung pada satu proses pelatihan yang kebetulan menguntungkan.

## 2.7 Praproses Citra OPG

Praproses bertujuan membentuk masukan yang konsisten tanpa mengubah informasi penting secara berlebihan. Tahap pertama adalah memeriksa keterbacaan file, format citra, orientasi, label, sumber data, dan keberadaan identitas langsung. Citra rusak, bukan OPG, tidak memiliki label valid, atau masih memuat identitas yang tidak dapat ditangani sesuai izin akan dikeluarkan berdasarkan aturan yang ditetapkan sebelum pengujian.

OPG umumnya memiliki bidang pandang yang lebih lebar daripada tinggi. Mengubah ukurannya langsung menjadi persegi dapat mendistorsi proporsi anatomi. Penelitian ini menggunakan *padding* simetris hingga citra memiliki kanvas persegi, kemudian mengubah ukurannya menjadi 380×380 piksel. Strategi ini mempertahankan rasio aspek dan menghindari *cropping* yang dapat membuang struktur di tepi citra. Nilai *padding* dibuat konstan dan tidak mengandung informasi kelas.

Citra OPG yang berupa *grayscale* direplikasi menjadi tiga kanal agar sesuai dengan masukan bobot ImageNet. Selanjutnya, piksel dinormalisasi menggunakan rerata dan simpangan baku ImageNet yang menyertai bobot pralatih. Pipeline deterministik yang sama digunakan pada data pelatihan, validasi, dan pengujian; hanya data pelatihan yang menerima augmentasi acak.

## 2.8 Augmentasi Data

Augmentasi menambahkan variasi transformasi pada data pelatihan untuk mengurangi ketergantungan model terhadap susunan piksel yang sangat spesifik. Transformasi harus tetap realistis terhadap proses akuisisi OPG. Penelitian ini merencanakan rotasi acak antara −5° dan +5°, translasi horizontal dan vertikal maksimal 5%, serta perubahan *brightness* dan *contrast* maksimal 10%.

Augmentasi hanya diterapkan pada subset pelatihan setelah pembagian data. Data validasi dan pengujian hanya menerima praproses deterministik. *Horizontal flip* tidak digunakan karena dapat membalik orientasi, marker, dan pola artefak yang seharusnya diperiksa secara konsisten. Transformasi elastis atau perubahan geometri besar juga tidak digunakan karena dapat menghasilkan struktur dentomaksilofasial yang tidak realistis.

## 2.9 Data Leakage dan Pembagian Data

*Data leakage* terjadi ketika informasi dari data validasi atau pengujian memengaruhi proses pelatihan dan pemilihan model. Pada penelitian citra medis, salah satu bentuknya adalah citra dari pasien yang sama tersebar pada subset berbeda. Bentuk lain meliputi duplikasi file, citra tindak lanjut, normalisasi menggunakan statistik seluruh dataset, pemilihan *threshold* dari data uji, serta tuning berdasarkan hasil pengujian.

Setiap citra pada dataset penelitian ini mewakili satu pasien. Oleh sebab itu, pembagian pada tingkat citra berkorespondensi dengan pembagian pada tingkat pasien. Meskipun demikian, pemeriksaan *hash*, nama sumber, dan kemiripan visual tetap dilakukan untuk mendeteksi kemungkinan duplikasi. Seluruh salinan dari citra yang sama harus ditempatkan pada subset yang sama atau dihapus dari salinan kerja sebelum pelatihan.

Pembagian dilakukan satu kali secara terstratifikasi berdasarkan kelas pada masing-masing *cohort*, dengan proporsi 70% pelatihan, 15% validasi, dan 15% pengujian serta *seed* 42. Subset gabungan dibentuk dengan menyatukan subset FKG UB dan IIUM yang bersesuaian. Folder gabungan tidak dibaca bersamaan dengan kedua folder sumber karena tindakan tersebut akan menggandakan observasi. Statistik bobot kelas dihitung dari data pelatihan. Pemilihan *hyperparameter*, *checkpoint*, dan penghentian dini hanya menggunakan data pelatihan dan validasi. Data uji dibuka setelah seluruh keputusan tersebut dikunci.

## 2.10 Weighted Cross-Entropy

*Cross-entropy* mengukur ketidaksesuaian antara distribusi kelas rujukan dan distribusi skor yang diprediksi model. Untuk sampel ke-$i$ dengan logit $z_{i,c}$ pada kelas $c$, probabilitas *softmax* dirumuskan sebagai:

$$
p_{i,c}=\frac{\exp(z_{i,c})}{\sum_{j=1}^{C}\exp(z_{i,j})}.
$$

Pada klasifikasi dua kelas, $C=2$. Jika label sebenarnya adalah $y_i$, *cross-entropy loss* tanpa pembobotan dirumuskan sebagai:

$$
\mathcal{L}_{CE}=-\frac{1}{N}\sum_{i=1}^{N}\log p_{i,y_i}.
$$

Jumlah citra perempuan dan laki-laki pada dataset tidak seimbang. Agar kontribusi kelas minoritas tidak tertutup oleh kelas mayoritas, penelitian ini menggunakan *weighted cross-entropy*:

$$
\mathcal{L}_{WCE}=-\frac{1}{N}\sum_{i=1}^{N}w_{y_i}\log p_{i,y_i},
$$

dengan bobot kelas:

$$
w_c=\frac{N}{C\,N_c},
$$

dengan $N_c$ sebagai jumlah sampel kelas $c$ pada subset pelatihan. Bobot dihitung ulang untuk setiap rezim dan setiap pembagian pelatihan, tanpa menggunakan distribusi validasi atau pengujian. Konfigurasi *baseline* dan hasil tuning menggunakan rumus bobot yang sama agar fungsi *loss* tidak menjadi faktor pembeda.

Implementasi PyTorch `CrossEntropyLoss` menerima dua logit dan secara internal menggabungkan *log-softmax* dengan *negative log-likelihood*. Oleh karena itu, lapisan *softmax* tidak ditambahkan sebelum fungsi *loss*. Pada tahap inferensi, *softmax* digunakan untuk memperoleh skor kelas dan kelas dengan skor tertinggi dipilih menggunakan `argmax`. Skor maksimum dapat disebut tingkat keyakinan model, tetapi tidak otomatis merupakan probabilitas yang terkalibrasi.

## 2.11 Metrik Evaluasi

Metrik klasifikasi dihitung dari *true positive* (TP), *true negative* (TN), *false positive* (FP), dan *false negative* (FN). Dalam penelitian ini, kelas laki-laki ditetapkan sebagai kelas positif untuk pelaporan *sensitivity* dan *specificity*. Selain itu, metrik per kelas tetap disajikan agar interpretasi tidak bergantung pada satu pilihan kelas positif.

*Accuracy* menunjukkan proporsi seluruh prediksi yang benar:

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}.
$$

*Sensitivity* mengukur proporsi kelas positif yang dikenali dengan benar, sedangkan *specificity* mengukur proporsi kelas negatif yang dikenali dengan benar:

$$
Sensitivity=\frac{TP}{TP+FN}, \qquad Specificity=\frac{TN}{TN+FP}.
$$

*Precision* dan F1-*score* dirumuskan sebagai:

$$
Precision=\frac{TP}{TP+FP},
$$

$$
F1=2\times\frac{Precision\times Sensitivity}{Precision+Sensitivity}.
$$

Karena distribusi kelas tidak seimbang, metrik utama penelitian adalah *balanced accuracy*, yaitu rerata *sensitivity* dan *specificity*:

$$
Balanced\ Accuracy=\frac{Sensitivity+Specificity}{2}.
$$

AUROC mengukur kemampuan model mengurutkan skor positif dan negatif pada berbagai ambang, sedangkan AUPRC merangkum hubungan *precision* dan *recall*. AUPRC sensitif terhadap prevalensi kelas sehingga hasil antar-*cohort* harus dibaca bersama distribusi label. *Confusion matrix*, *accuracy*, *precision*, *sensitivity*, *specificity*, F1-*score*, AUROC, dan AUPRC dilaporkan sebagai metrik pendukung.

Pelatihan akhir diulang menggunakan tiga *seed*. Setiap metrik dilaporkan dalam bentuk rerata dan simpangan baku antar-*seed*. Interval kepercayaan 95% direncanakan menggunakan 2.000 replikasi *bootstrap* pada unit pasien. Karena satu citra mewakili satu pasien, resampling pasien setara dengan resampling observasi pada dataset ini. Perbedaan *baseline* dan hasil tuning dihitung secara berpasangan pada data uji yang sama. Pelaporan tersebut mengikuti prinsip transparansi evaluasi AI citra medis yang ditekankan CLAIM 2024 (Tejani et al., 2024).

## 2.12 Evaluasi Internal, Gabungan, dan Cross-Cohort

Evaluasi internal mengukur model pada data uji dari sumber yang sama dengan data pelatihan. Evaluasi ini menunjukkan performa ketika distribusi pengujian relatif serupa dengan distribusi pengembangan, tetapi tidak menjamin generalisasi ke institusi lain. *Systematic review* oleh Yu et al. (2022) menunjukkan bahwa pengujian eksternal masih menjadi persoalan penting pada algoritme *deep learning* radiologi.

Penelitian ini menggunakan tiga rezim pelatihan dan matriks pengujian pada Tabel 2.2.

**Tabel 2.2 Matriks pelatihan dan pengujian**

| Data pelatihan | Data validasi | Data pengujian | Jenis analisis |
|---|---|---|---|
| FKG UB | FKG UB | FKG UB | Internal FKG UB |
| FKG UB | FKG UB | IIUM | *Cross-cohort* FKG UB→IIUM |
| IIUM | IIUM | IIUM | Internal IIUM |
| IIUM | IIUM | FKG UB | *Cross-cohort* IIUM→FKG UB |
| Gabungan | Gabungan | Gabungan | Pooled keseluruhan |
| Gabungan | Gabungan | FKG UB | Pooled per-*cohort* FKG UB |
| Gabungan | Gabungan | IIUM | Pooled per-*cohort* IIUM |

Data pengujian FKG UB dan IIUM dibuat satu kali dan digunakan bersama pada konfigurasi *baseline* dan hasil tuning. Strategi tersebut memungkinkan perbandingan berpasangan karena seluruh model dinilai pada sampel target yang sama. Model FKG UB tidak menggunakan data IIUM untuk pelatihan, validasi, atau tuning sebelum pengujian FKG UB→IIUM; aturan yang sama berlaku untuk arah sebaliknya.

Perubahan performa lintas sumber dirangkum melalui *transfer gap*. Untuk target IIUM, gap dirumuskan sebagai:

$$
Gap_{IIUM}=BA_{IIUM\rightarrow IIUM}-BA_{UB\rightarrow IIUM},
$$

sedangkan untuk target FKG UB:

$$
Gap_{UB}=BA_{UB\rightarrow UB}-BA_{IIUM\rightarrow UB}.
$$

Kedua selisih membandingkan model internal dan model lintas sumber pada data uji target yang sama. Nilai tersebut bersifat deskriptif dan tidak mengisolasi penyebab perbedaan. Variasi dapat berkaitan dengan komposisi kelas, usia, perangkat, kualitas citra, ukuran data pelatihan, atau faktor lain yang tidak tersedia pada metadata. Oleh karena itu, istilah *cross-cohort* digunakan tanpa membuat klaim kausal mengenai populasi atau etnis.

## 2.13 Grad-CAM dan Analisis Saliency

Grad-CAM menghasilkan peta lokasi berdasarkan gradien skor kelas terhadap *feature map* pada lapisan konvolusional (Selvaraju et al., 2017). Untuk kelas $c$ dan *feature map* $A^k$, bobot kanal dihitung melalui *global average pooling* terhadap gradien:

$$
\alpha_k^c=\frac{1}{Z}\sum_i\sum_j\frac{\partial y^c}{\partial A_{ij}^k}.
$$

Peta Grad-CAM kemudian dirumuskan sebagai:

$$
L_{Grad-CAM}^{c}=ReLU\left(\sum_k\alpha_k^c A^k\right).
$$

Fungsi ReLU mempertahankan bagian yang memberikan kontribusi positif terhadap skor kelas yang dianalisis. Peta beresolusi rendah tersebut diubah ukurannya ke dimensi citra dan dinormalisasi untuk membentuk *heatmap*. *Heatmap* selanjutnya ditumpangkan pada OPG sehingga hubungan spasialnya dapat dilihat.

Informasi yang diambil pada analisis Grad-CAM meliputi:

1. OPG asli dan *overlay heatmap* ternormalisasi;
2. sumber data FKG UB atau IIUM;
3. label sebenarnya, kelas prediksi, dan skor *softmax*;
4. kategori hasil TP, TN, FP, atau FN;
5. deskripsi fokus visual umum, seperti area dentoalveolar, mandibula, maksila, tepi citra, atau latar belakang; dan
6. perbandingan pola pada konfigurasi *baseline* dan hasil tuning untuk citra yang sama.

Analisis utama menggunakan model gabungan pada *seed* 42. Tiga citra dipilih secara acak dengan *seed* tetap dari setiap kelompok TP, TN, FP, dan FN pada masing-masing *cohort*. Jika suatu kelompok memiliki kurang dari tiga citra, seluruh citra pada kelompok tersebut digunakan. Pemilihan kelompok dilakukan berdasarkan keluaran model hasil tuning, kemudian kasus yang sama divisualisasikan pada model *baseline* agar perbandingannya berpasangan.

Grad-CAM memiliki keterbatasan. Peta yang dihasilkan bergantung pada lapisan yang dipilih, memiliki resolusi spasial lebih rendah daripada citra asli, dan tidak selalu mencerminkan hubungan kausal. Tanpa anotasi ROI dan penilaian ahli, kategori fokus visual hanya merupakan deskripsi peneliti. Penelitian tidak menghitung tumpang tindih anatomi, tidak menyatakan area paling penting secara klinis, dan tidak menyimpulkan bahwa model menemukan dasar biologis jenis kelamin.

## 2.14 Penelitian Terdahulu

Penelitian terdahulu yang berkaitan dengan penggunaan radiograf dental untuk klasifikasi jenis kelamin dirangkum pada Tabel 2.3.

**Tabel 2.3 Ringkasan penelitian terdahulu**

| Penelitian | Data dan metode | Relevansi dan perbedaan |
|---|---|---|
| Franco et al. (2022) | 4.003 radiograf panoramik usia 6–22,9 tahun; CNN dari awal dan *transfer learning* | Mendukung kelayakan *transfer learning*, tetapi sampelnya tidak khusus dewasa dan rentang usianya berbeda. |
| Ciconelle et al. (2023) | 207.946 radiograf panoramik dari 15 pusat klinis dan beberapa perangkat | Menunjukkan skala dan heterogenitas data memengaruhi evaluasi; penelitian ini menggunakan dua sumber dengan ukuran jauh lebih kecil. |
| Hougaz et al. (2023) | Perbandingan varian EfficientNet untuk estimasi jenis kelamin pada radiograf panoramik | Menunjukkan keluarga EfficientNet telah digunakan pada tugas serupa; penelitian ini berfokus pada B4 *baseline* vs B4 hasil tuning. |
| Park et al. (2024) | 13.200 OPG; jaringan multitugas EfficientNet-B3 untuk jenis kelamin dan usia | Menggunakan tugas, arsitektur, sumber data, dan komposisi usia yang berbeda. |
| Kim et al. (2025) | 2.067 OPG usia 3–89 tahun; jaringan multitugas berbasis VGG | Menyediakan konteks terkini, tetapi tidak khusus dewasa dan tidak menggunakan EfficientNet-B4. |

Literatur tersebut memperlihatkan bahwa klasifikasi jenis kelamin berdasarkan OPG telah dikerjakan dengan berbagai CNN. Dengan demikian, kebaruan penelitian tidak diletakkan pada penggunaan *deep learning*, EfficientNet, atau Grad-CAM secara terpisah. Posisi penelitian ditentukan oleh pertanyaan yang lebih spesifik mengenai pengaruh tuning pada EfficientNet-B4, evaluasi terkontrol di dua sumber data dewasa, dan analisis tambahan mengenai perpindahan performa antar-*cohort*.

## 2.15 Posisi dan Gap Penelitian

Terdapat tiga landasan untuk merumuskan gap penelitian. Pertama, hasil penelitian terdahulu menunjukkan bahwa OPG mengandung pola yang dapat dipelajari untuk klasifikasi jenis kelamin, tetapi rentang performanya bergantung pada data dan protokol. Kedua, penggunaan EfficientNet tidak menjamin konfigurasi tertentu optimal untuk OPG dewasa. Ketiga, performa internal belum cukup untuk menggambarkan ketahanan model terhadap perubahan sumber data.

Penelitian ini mengisi gap lokal berupa belum tersedianya evaluasi terkontrol EfficientNet-B4 *baseline* dan EfficientNet-B4 hasil tuning pada gabungan data OPG dewasa FKG UB dan IIUM. Kontribusi yang direncanakan mencakup prosedur tuning yang hanya menggunakan pelatihan-validasi, pembagian data tetap, pengulangan tiga *seed*, pelaporan metrik yang mempertimbangkan ketidakseimbangan kelas, evaluasi pooled per-*cohort*, pengujian *cross-cohort* sebagai analisis tambahan, serta analisis Grad-CAM yang dibatasi secara ilmiah.

Gap tersebut tidak digunakan untuk mengklaim bahwa EfficientNet-B4 adalah arsitektur terbaik, bahwa model siap digunakan secara klinis, atau bahwa perbedaan performa membuktikan perbedaan biologis antar-*cohort*. Kesimpulan penelitian hanya berlaku pada data dan rancangan yang benar-benar diuji.

## 2.16 Kerangka Pemikiran

Kerangka pemikiran penelitian ditunjukkan pada Gambar 2.1.

```mermaid
flowchart TD
    A[OPG dewasa usia ≥ 18,0 tahun] --> B[Data FKG UB dan IIUM]
    B --> C[Audit, deduplikasi, dan fixed stratified split]
    C --> D1[Rezim FKG UB]
    C --> D2[Rezim IIUM]
    C --> D3[Rezim gabungan]
    D1 --> E[EfficientNet-B4]
    D2 --> E
    D3 --> E
    E --> F1[Konfigurasi baseline]
    E --> F2[Optuna 15 trial]
    F2 --> F3[Konfigurasi tuned]
    F1 --> G[Pelatihan seed 42, 123, 2026]
    F3 --> G
    G --> H1[Evaluasi internal dan pooled]
    G --> H2[Analisis tambahan cross-cohort]
    H1 --> I[Metrik, error, dan Grad-CAM]
    H2 --> I
    I --> J[Kesimpulan sesuai data dan keterbatasan]
```

**Gambar 2.1 Kerangka pemikiran penelitian**

Kerangka tersebut dimulai dari data OPG dewasa yang dibagi secara tetap pada masing-masing *cohort*. Arsitektur EfficientNet-B4 digunakan pada seluruh rezim data. Konfigurasi *baseline* dibandingkan dengan konfigurasi hasil Optuna, kemudian keduanya dilatih menggunakan tiga *seed*. Evaluasi kuantitatif menjawab pertanyaan mengenai performa dan pengaruh tuning, sedangkan analisis kesalahan serta Grad-CAM digunakan untuk membantu memahami kasus prediksi benar dan salah.

## 2.17 Dugaan Analitik

Dugaan analitik penelitian ini adalah sebagai berikut.

1. EfficientNet-B4 dapat mempelajari pola yang berhubungan dengan label jenis kelamin pada OPG dewasa dan menghasilkan performa klasifikasi yang terukur pada pengujian internal.
2. Konfigurasi hasil *hyperparameter tuning* diperkirakan menghasilkan *balanced accuracy* yang lebih baik atau lebih stabil daripada konfigurasi *baseline*, tetapi arah dan besar perbedaannya harus dibuktikan melalui eksperimen.
3. Performa model diperkirakan berubah ketika sumber data pengujian berbeda dari sumber data pelatihan. Perubahan tersebut bersifat asosiasi terhadap perpindahan dataset dan tidak digunakan sebagai bukti kausal perbedaan populasi.
4. Grad-CAM diperkirakan memperlihatkan variasi pola saliency antara prediksi benar dan salah serta antara konfigurasi *baseline* dan hasil tuning, tetapi pola tersebut tetap bersifat eksploratif.

## Daftar Referensi Bab 2

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). https://doi.org/10.1145/3292500.3330701

Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Sepah, N., Raff, E., Madan, K., Voleti, V., Kahou, S. E., Michalski, V., Arbel, T., Pal, C., Varoquaux, G., & Vincent, P. (2021). Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems, 3*, 747–769. https://proceedings.mlsys.org/paper/2021/hash/c74d97b01eae257e44aa9d5bade97baf-Abstract.html

Ciconelle, A. C. M., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376

Franco, A., et al. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, 17230. https://doi.org/10.1038/s41598-022-21294-1

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/

Hougaz, A. B., Lima, D., Peters, B., Cury, P., & Oliveira, L. (2023). Sex estimation on panoramic dental radiographs: A methodological approach. *Anais do XXIII Simpósio Brasileiro de Computação Aplicada à Saúde*, 115–125. https://doi.org/10.5753/sbcas.2023.229563

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Kim, I., Yang, S., Choi, Y., Kwon, H., Lee, C., & Park, W. (2025). Automated sex and age estimation from orthopantomograms using deep learning: A comparison with human predictions. *Forensic Science International, 374*, 112531. https://doi.org/10.1016/j.forsciint.2025.112531

Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Tejani, A. S., Klontzas, M. E., Gatti, A. A., Mongan, J. T., Moy, L., Park, S. H., Kahn, C. E., & CLAIM 2024 Update Panel. (2024). Checklist for artificial intelligence in medical imaging (CLAIM): 2024 update. *Radiology: Artificial Intelligence, 6*(4), e240300. https://doi.org/10.1148/ryai.240300

Yu, A. C., Mohajer, B., & Eng, J. (2022). External validation of deep learning algorithms for radiologic diagnosis: A systematic review. *Radiology: Artificial Intelligence, 4*(3), e210064. https://doi.org/10.1148/ryai.210064
