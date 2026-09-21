# BAB 2 — ekstraksi dan revisi dari PDF proposal

> Sumber: `Skripsi_FatoniMurfidSyaafii_235150207111014_Proposal.pdf` (versi 20 September 2026), halaman tercetak 5–29. Ini draf kerja hasil ekstraksi PDF dan revisi metodologi; angka dataset final serta beberapa rincian protokol masih menunggu keputusan. Gambar sumber tetap merujuk ke PDF karena ekstraksi teks tidak menyertakan citra.

<!-- PDF halaman tercetak 5 -->

## BAB 2 LANDASAN KEPUSTAKAAN

Bab ini menyajikan landasan konseptual yang digunakan untuk memahami penelitian berjudul Klasifikasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4. Penyusunan pembahasan dilakukan secara bertahap dari konsep yang bersifat umum menuju komponen yang secara langsung digunakan dalam penelitian. Pembahasan diawali dengan penelitian terdahulu untuk menunjukkan posisi penelitian, kemudian dilanjutkan dengan pembelajaran mesin, deep learning, dan convolutional neural network (CNN) sebagai dasar komputasional klasifikasi citra. Setelah itu, pembahasan mengerucut pada karakteristik radiograf panoramik gigi, konteks estimasi jenis kelamin pada subjek dewasa, serta tantangan yang muncul ketika model diterapkan pada citra yang berasal dari sumber data berbeda.

Bagian selanjutnya membahas EfficientNet-B4 sebagai arsitektur utama penelitian. Uraian mencakup prinsip compound scaling, blok mobile inverted bottleneck convolution (MBConv), mekanisme squeeze-and-excitation, transfer learning, serta kepala klasifikasi biner yang digunakan untuk memetakan representasi fitur menjadi probabilitas kelas. Komponen tersebut kemudian dihubungkan dengan prinsip praproses citra, integritas pembagian data, fungsi binary cross-entropy, metrik evaluasi, pengujian internal dan lintas sumber, serta Grad-CAM sebagai metode interpretasi visual. Dengan susunan tersebut, Bab 2 berfungsi sebagai dasar teoretis bagi keputusan metodologis pada Bab 3 tanpa mengambil alih rincian operasional seperti nilai parameter eksperimen, implementasi perangkat lunak, dan prosedur pelatihan yang bersifat spesifik.

### 2.1 Penelitian Terdahulu

Penelitian mengenai estimasi atau klasifikasi jenis kelamin berdasarkan radiograf panoramik telah berkembang seiring meningkatnya pemanfaatan deep learning pada analisis citra medis. Citra orthopantomogram (OPG) memberikan cakupan anatomi yang luas karena memperlihatkan struktur gigi dan rahang dalam satu bidang pandang. Karakteristik tersebut memungkinkan model komputasional mempelajari pola visual yang berkaitan dengan label jenis kelamin tanpa harus bergantung sepenuhnya pada pengukuran morfometrik manual. Meskipun demikian, hasil antarpenelitian tidak dapat dibandingkan hanya dari satu nilai performa karena terdapat perbedaan jumlah data, rentang usia, sumber populasi, perangkat akuisisi, resolusi citra, arsitektur model, serta protokol pelatihan dan pengujian.

Perbedaan rancangan eksperimen tersebut penting karena performa model deep learning tidak hanya dipengaruhi oleh kapasitas arsitektur, tetapi juga oleh karakteristik distribusi data yang digunakan. Sebuah model dapat memperoleh performa tinggi pada data dari sumber yang serupa dengan data pelatihan, namun performanya dapat berubah ketika berhadapan dengan citra dari institusi atau populasi yang berbeda. Oleh sebab itu, penelitian terdahulu dalam penelitian ini tidak digunakan semata-mata untuk membandingkan angka performa, melainkan untuk mengidentifikasi kecenderungan metodologis, keterbatasan, dan ruang

<!-- PDF halaman tercetak 6 -->

evaluasi yang masih relevan terhadap penelitian yang dilakukan. Ringkasan penelitian tersebut ditunjukkan pada Tabel 2.1.

**Tabel 2.1 Ringkasan Penelitian Terdahulu**

| Penelitian | Data atau populasi | Metode | Temuan utama | Relevansi dan batas bagi penelitian ini |
| --- | --- | --- | --- | --- |
| Franco et al. (2022) | 4.003 radiograf panoramik usia 6–22,9 tahun | CNN dari awal dan *transfer learning* | *Transfer learning* menunjukkan kinerja lebih baik pada konfigurasi yang diuji; usia memengaruhi performa. | Mendukung bobot pralatih, tetapi sampel tidak khusus dewasa. |
| Ciconelle et al. (2023) | 207.946 radiograf panoramik dari 15 pusat klinis dan empat perangkat | CNN dan ResNet | Performa dipengaruhi model, usia, jenis kelamin, dentisi, resolusi, dan perangkat. | Menunjukkan pentingnya audit data dan evaluasi pada sumber berbeda. |
| Hougaz et al. (2023) | Radiograf panoramik dental pada dataset publik | Perbandingan EfficientNetV2-Large dan EfficientNet-B0 | Varian EfficientNet dapat digunakan untuk estimasi jenis kelamin. | EfficientNet bukan kebaruan arsitektur; EfficientNet-B4 perlu diuji pada konteks data ini. |
| Park et al. (2024) | 13.200 OPG populasi Korea | Jaringan multitugas dengan *backbone* EfficientNet-B3 | Model mengestimasi jenis kelamin dan usia dari OPG. | Berbeda pada tugas, arsitektur, sumber data, dan populasi penelitian. |
| Hirunchavaro et al. (2024) | Radiograf panoramik untuk estimasi usia dan jenis kelamin | Model multitugas dengan komponen pemahaman visual | Menunjukkan kelayakan estimasi usia–jenis kelamin serta visualisasi interpretatif pada OPG. | Mendukung Grad-CAM secara eksploratif, bukan sebagai bukti kausal. |
| Kim et al. (2025) | 2.067 OPG usia 3–89 tahun | Jaringan multitugas berbasis VGG dan perbandingan dengan prediksi manusia | Estimasi jenis kelamin dapat dilakukan dari OPG pada rentang usia luas. | Konteks terkini, tetapi data tidak khusus dewasa dan tidak menggunakan EfficientNet-B4. |
| Yu et al. (2022) | *Systematic review* algoritme *deep learning* radiologi | Tinjauan validasi eksternal | Performa model dapat berubah ketika diuji pada data dari sumber lain. | Dasar evaluasi internal dan lintas sumber tanpa klaim generalisasi berlebihan. |

<!-- PDF halaman tercetak 7 -->

Franco et al. (2022) mengevaluasi pendekatan CNN pada 4.003 radiograf panoramik dengan rentang usia 6–22,9 tahun. Penelitian tersebut membandingkan pembelajaran dari awal dengan pendekatan *transfer learning* dan menunjukkan keuntungan bobot pralatih pada konfigurasi yang diuji. Usia juga dilaporkan berkaitan dengan perubahan performa. Temuan tersebut mendukung penggunaan bobot pralatih sebagai strategi inisialisasi model, tetapi ruang lingkup datanya mencakup anak dan remaja sehingga tidak secara langsung merepresentasikan populasi dewasa yang menjadi fokus penelitian ini.

Ciconelle et al. (2023) menggunakan jumlah data yang jauh lebih besar, yaitu 207.946 radiograf panoramik yang berasal dari 15 pusat klinis dan empat perangkat. Skala data tersebut memberikan konteks penting mengenai keragaman sumber citra. Penelitian tersebut menunjukkan bahwa performa model berhubungan dengan beberapa faktor, antara lain arsitektur, usia, jenis kelamin, kondisi dentisi, resolusi, dan perangkat. Relevansinya terhadap penelitian ini terletak pada kenyataan bahwa citra radiografi bukan masukan yang sepenuhnya homogen. Perubahan perangkat atau karakteristik subjek dapat menimbulkan variasi tampilan yang kemudian dipelajari oleh model. Dengan demikian, evaluasi lintas sumber diperlukan untuk mengetahui apakah performa yang diperoleh pada satu kumpulan data tetap bertahan pada kumpulan data lain.

Hougaz et al. (2023) membandingkan varian EfficientNet pada estimasi jenis kelamin menggunakan radiograf panoramik. Keberadaan EfficientNetV2-Large dan EfficientNet-B0 dalam penelitian tersebut menunjukkan bahwa keluarga EfficientNet telah digunakan sebelumnya untuk tugas yang berkaitan dengan estimasi jenis kelamin. Konsekuensinya, penggunaan EfficientNet-B4 pada

<!-- PDF halaman tercetak 8 -->

penelitian ini tidak diposisikan sebagai kebaruan arsitektur. Fokus penelitian lebih diarahkan pada penerapan EfficientNet-B4 pada data OPG dewasa dari dua sumber serta pada rancangan evaluasi yang memeriksa perubahan performa internal dan lintas sumber.

Park et al. (2024) menggunakan 13.200 OPG pada populasi Korea dan mengembangkan jaringan multitugas dengan backbone EfficientNet-B3 untuk mengestimasi jenis kelamin serta usia. Penelitian tersebut memperlihatkan bahwa representasi yang dipelajari EfficientNet dapat digunakan untuk lebih dari satu tugas biologis pada citra panoramik. Namun, tugas multitugas dan karakteristik populasi yang digunakan berbeda dari penelitian ini. Penelitian ini hanya berfokus pada klasifikasi jenis kelamin pada subjek dewasa sehingga interpretasi performa tidak dicampurkan dengan tugas prediksi usia.

Hirunchavaro et al. (2024) juga menggunakan pendekatan multitugas untuk estimasi usia dan jenis kelamin serta melibatkan komponen pemahaman visual. Relevansi penelitian tersebut tidak hanya terletak pada kemampuan klasifikasi, tetapi juga pada penggunaan visualisasi untuk membantu memahami pola yang digunakan model. Hal tersebut mendukung posisi Grad-CAM dalam penelitian ini sebagai alat interpretasi tambahan. Meskipun demikian, visualisasi aktivasi tidak diperlakukan sebagai bukti kausal atau sebagai validasi anatomis definitif, terutama ketika tidak tersedia anotasi ROI dan verifikasi pakar untuk setiap peta aktivasi.

Kim et al. (2025) mengevaluasi estimasi usia dan jenis kelamin pada 2.067 OPG dengan rentang usia 3–89 tahun serta membandingkan keluaran jaringan multitugas dengan prediksi manusia. Penelitian tersebut memperkuat konteks bahwa informasi pada OPG dapat digunakan untuk tugas estimasi biologis pada rentang usia yang luas. Namun, perbedaan rentang usia, arsitektur, dan rancangan tugas membuat hasilnya tidak dapat digunakan sebagai pembanding langsung terhadap performa EfficientNet-B4 pada data dewasa FKG UB dan IIUM.

Selain studi yang secara langsung membahas radiograf panoramik, tinjauan sistematis Yu et al. (2022) memberikan konteks yang lebih luas mengenai validasi eksternal algoritme deep learning di bidang radiologi. Tinjauan tersebut menunjukkan bahwa performa model dapat berubah ketika dievaluasi pada data yang berasal dari sumber berbeda. Temuan tersebut relevan terhadap penelitian ini karena perbedaan antara FKG UB dan IIUM diperlakukan sebagai perbedaan sumber data yang harus diuji secara eksplisit, bukan diasumsikan akan menghasilkan performa yang sama.

Berdasarkan penelitian terdahulu tersebut, terdapat beberapa prinsip yang digunakan untuk memosisikan penelitian ini. Pertama, deep learning telah menunjukkan kelayakan untuk mempelajari pola yang berhubungan dengan label jenis kelamin pada OPG. Kedua, penggunaan EfficientNet bukan merupakan kebaruan arsitektur, sehingga kontribusi penelitian tidak didasarkan pada klaim bahwa EfficientNet-B4 adalah model baru. Ketiga, performa dapat dipengaruhi oleh usia, dentisi, resolusi, perangkat, dan sumber data. Keempat, interpretasi visual dapat membantu analisis model, tetapi tidak menggantikan validasi anatomis oleh ahli.

<!-- PDF halaman tercetak 9 -->

Dengan pertimbangan tersebut, penelitian ini memusatkan perhatian pada radiograf panoramik subjek dewasa berusia lebih dari atau sama dengan 18,0 tahun, termasuk usia tepat 18,0 tahun. Data berasal dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Model yang dikembangkan secara terpisah pada masing-masing sumber dievaluasi pada skenario internal dan lintas sumber dua arah; tidak ada model hasil pelatihan pada data gabungan. Posisi penelitian dibatasi pada kombinasi ruang lingkup, data, arsitektur, dan rancangan evaluasi tersebut. Posisi ini tidak dimaksudkan sebagai klaim bahwa tidak terdapat penelitian serupa di seluruh dunia, melainkan sebagai dasar untuk menilai EfficientNet-B4 secara transparan pada dua sumber OPG dewasa yang tersedia dalam penelitian.

### 2.2 Pembelajaran Mesin

Pembelajaran mesin merupakan pendekatan komputasional yang memungkinkan suatu model membentuk aturan prediksi dari pola yang terdapat pada data. Pada pendekatan ini, aturan keputusan tidak ditulis secara eksplisit untuk setiap kemungkinan masukan. Sebaliknya, model memperoleh parameter melalui proses pembelajaran sehingga keluaran yang dihasilkan semakin sesuai dengan target pada data yang digunakan sebagai pengalaman pelatihan. Dalam pembelajaran terawasi, setiap sampel dapat direpresentasikan sebagai pasangan antara masukan dan label. Jika himpunan data terdiri atas N sampel, representasinya dapat ditulis sebagai:

$$\mathcal D=\{(x_i,y_i)\}_{i=1}^{N}.\tag{2.1}$$

Keterangan:

𝒟: himpunan data, N: jumlah sampel, 𝑥𝑖: masukan pada sampel ke-i, 𝑦𝑖: label sebenarnya pada sampel ke-i. Pada klasifikasi citra, $x_i$ dapat berbentuk tensor piksel yang merepresentasikan satu citra, sedangkan $y_i$ merupakan kelas yang diasosiasikan dengan citra tersebut. Model dengan parameter $\theta$ membentuk fungsi $f_{\theta}$ yang memetakan masukan ke keluaran prediksi. Secara umum, proses tersebut dapat dinyatakan sebagai:

$$\hat y_i=f_{\theta}(x_i).\tag{2.2}$$

Keterangan:

$f_{\theta}$: fungsi prediksi dengan parameter $\theta$; $x_i$: masukan sampel ke-i; $\hat y_i$: keluaran prediksi model. Pada penelitian ini, pembelajaran mesin dirumuskan sebagai masalah klasifikasi biner. Citra OPG menjadi masukan, sedangkan label metadata terdiri atas perempuan dan laki-laki. Label laki-laki selanjutnya dikodekan sebagai 1 dan perempuan sebagai 0 untuk kebutuhan komputasional. Dengan pengodean tersebut, keluaran model dapat dinyatakan sebagai probabilitas terhadap kelas bernilai 1 pada interval [0,1]. Probabilitas tersebut kemudian dipetakan menjadi label kelas berdasarkan aturan keputusan yang digunakan pada tahap evaluasi.

<!-- PDF halaman tercetak 10 -->

Tujuan pembelajaran tidak hanya membuat model sesuai dengan data pelatihan, tetapi juga membentuk kemampuan generalisasi terhadap sampel yang tidak digunakan untuk memperbarui parameter. Hal ini membedakan kemampuan mengingat pola pada data latih dengan kemampuan mengenali pola yang relevan pada data baru. Model yang terlalu menyesuaikan diri terhadap rincian khusus data pelatihan dapat mengalami overfitting, sedangkan model yang tidak cukup mampu menangkap struktur data dapat mengalami underfitting (Goodfellow et al., 2016). Kedua kondisi tersebut dapat menyebabkan estimasi performa pada data baru tidak sesuai dengan yang diharapkan.

Dalam konteks penelitian ini, generalisasi memiliki dua tingkatan yang perlu dibedakan. Tingkat pertama adalah generalisasi internal, yaitu kemampuan model bekerja pada data uji yang berasal dari sumber yang sama dengan data pengembangan tetapi tidak digunakan selama pelatihan. Tingkat kedua adalah generalisasi lintas sumber, yaitu kemampuan model mempertahankan pola prediksi ketika sumber citra pengujian berbeda dari sumber citra yang digunakan selama pengembangan. Pemisahan ini penting karena model dapat memiliki performa internal yang baik tetapi tetap mengalami penurunan ketika menghadapi variasi distribusi citra dari institusi yang berbeda.

Kualitas pembelajaran juga bergantung pada integritas data yang digunakan. Jika sampel yang secara langsung atau tidak langsung berkaitan muncul pada data pelatihan dan data pengujian, model dapat memperoleh informasi yang seharusnya tidak tersedia ketika menghadapi sampel baru. Oleh karena itu, pembelajaran mesin pada penelitian ini tidak dapat dipisahkan dari prinsip pembagian data, pemeriksaan duplikasi, pengendalian keterkaitan subjek, dan penggunaan data validasi sebagai dasar pemilihan model. Prinsip tersebut dibahas lebih lanjut pada Bagian 2.7 dan diterapkan secara operasional pada Bab 3.

### 2.3 Deep Learning dan Convolutional Neural Network

Deep learning merupakan bagian dari pembelajaran mesin yang menggunakan jaringan saraf dengan beberapa lapisan untuk membentuk representasi data secara bertingkat. Setiap lapisan menerima representasi dari lapisan sebelumnya, menerapkan transformasi tertentu, dan menghasilkan representasi baru yang diteruskan ke lapisan berikutnya. Pada citra, lapisan awal umumnya merespons pola visual berukuran lokal seperti tepi, perubahan intensitas, dan tekstur, sedangkan lapisan yang lebih dalam menggabungkan pola tersebut menjadi representasi yang lebih abstrak. Proses pembentukan representasi secara bertahap inilah yang memungkinkan jaringan saraf digunakan pada citra radiograf yang memiliki struktur kompleks dan variasi intensitas tinggi (Goodfellow et al., 2016). Secara umum, satu lapisan jaringan dapat dinyatakan sebagai transformasi dari representasi ℎ(𝑙−1) pada lapisan sebelumnya menjadi representasi ℎ(𝑙) pada lapisan saat ini. Bentuk sederhananya dapat ditulis sebagai:

$$h^{(l)}=g\!\left(W^{(l)}h^{(l-1)}+b^{(l)}\right).\tag{2.3}$$

Keterangan:

ℎ(𝑙−1): representasi masukan dari lapisan sebelumnya,

<!-- PDF halaman tercetak 11 -->

𝑊(𝑙): parameter bobot pada lapisan ke-l, 𝑏(𝑙): parameter bias pada lapisan ke-l, g(⋅): fungsi aktivasi atau transformasi nonlinier, ℎ(𝑙): representasi keluaran pada lapisan ke-l. Berbeda dari jaringan fully connected yang menghubungkan setiap elemen masukan dengan setiap unit keluaran, convolutional neural network (CNN) memanfaatkan operasi konvolusi yang bekerja pada area lokal. Konvolusi menggunakan kernel berukuran lebih kecil daripada citra dan menggesernya pada posisi spasial yang berbeda. Dengan cara tersebut, parameter kernel yang sama digunakan kembali di berbagai lokasi citra. Mekanisme parameter sharing ini membuat CNN lebih sesuai untuk citra karena pola visual yang serupa dapat muncul pada lokasi yang berbeda.

Untuk satu kanal masukan, operasi konvolusi dua dimensi secara sederhana dapat direpresentasikan sebagai:

$$Y_{i,j}=\sum_{m=0}^{K_h-1}\sum_{n=0}^{K_w-1}X_{i+m,j+n}W_{m,n}+b.\tag{2.4}$$

Keterangan:

X: matriks masukan, W: kernel atau filter konvolusi, 𝐾ℎ: tinggi kernel, 𝐾𝑤: lebar kernel, b: bias, 𝑌𝑖,𝑗: nilai keluaran pada posisi spasial (i,j). Pada implementasi CNN modern, masukan dan keluaran umumnya memiliki banyak kanal. Setiap kernel memproses kanal masukan dan menghasilkan feature map yang merepresentasikan respons terhadap pola tertentu. Seiring bertambahnya kedalaman jaringan, kumpulan feature map dari beberapa lapisan membentuk representasi yang semakin kaya. Pada OPG, representasi tersebut dapat mencerminkan kombinasi pola intensitas, kontur, tekstur, bentuk, dan hubungan spasial yang ditemukan model dari data pelatihan. Namun, keberadaan aktivasi pada suatu area tidak secara otomatis menunjukkan bahwa area tersebut memiliki hubungan biologis kausal dengan label.

Ukuran keluaran konvolusi dipengaruhi oleh ukuran kernel, stride, dan padding. Secara konseptual, untuk satu dimensi spasial, ukuran keluaran dapat ditulis sebagai:

$$O=\left\lfloor\frac{I+2P-K}{S}\right\rfloor+1.\tag{2.5}$$

Keterangan:

I: ukuran masukan, P: jumlah padding, K: ukuran kernel, S: stride, O: ukuran keluaran. Persamaan tersebut menunjukkan bahwa desain operasi konvolusi tidak hanya menentukan jenis fitur yang dapat dipelajari, tetapi juga bagaimana resolusi spasial berubah sepanjang jaringan. Ketika beberapa blok konvolusi ditumpuk,

<!-- PDF halaman tercetak 12 -->

satu aktivasi pada lapisan yang lebih dalam menerima informasi dari area citra yang semakin luas. Area masukan yang secara efektif memengaruhi suatu aktivasi sering disebut receptive field. Konsep ini relevan pada radiograf panoramik karena model tidak hanya dapat merespons detail lokal gigi, tetapi juga pola yang melibatkan hubungan struktur yang lebih luas ketika representasi telah melewati beberapa tahap ekstraksi fitur.

Setelah representasi visual dibentuk oleh blok konvolusi, jaringan klasifikasi perlu mengubah representasi tersebut menjadi keluaran kelas. EfficientNet menggunakan agregasi fitur sebelum lapisan klasifikasi sehingga informasi spasial dari banyak posisi diringkas menjadi representasi yang lebih kompak. Representasi inilah yang kemudian dipetakan oleh kepala klasifikasi biner pada penelitian ini.

Kemampuan CNN mempelajari fitur secara otomatis harus dibaca bersama risiko pembelajaran fitur yang tidak diinginkan. Model dapat merespons penanda citra, bagian tepi, pola kompresi, variasi kontras, atau karakteristik perangkat yang berkorelasi dengan label pada data pelatihan. Jika korelasi tersebut berbeda pada sumber data lain, performa dapat berubah walaupun struktur biologis yang relevan tetap ada. Oleh sebab itu, penelitian ini menggabungkan evaluasi performa, audit data, evaluasi lintas sumber, dan Grad-CAM untuk memperoleh gambaran yang lebih lengkap mengenai perilaku model.

### 2.4 Radiograf Panoramik dan Estimasi Jenis Kelamin pada Usia Dewasa

**Gambar 2.1 Panoramik Radiograf Gigi.** Sumber: [Dr. J. Robb](https://www.drjrobb.com/blog/843041-what-is-a-panoramic-dental-xray-and-what-is-it-used-for).

Radiograf panoramik atau orthopantomogram (OPG) merupakan citra radiografi ekstraoral yang memperlihatkan gigi, mandibula, maksila, sendi temporomandibular, sinus maksilaris, dan sebagian struktur kraniofasial dalam satu bidang pandang. Berbeda dari citra intraoral yang hanya memperlihatkan area tertentu secara lebih lokal, OPG menyediakan gambaran yang lebih luas terhadap susunan dentomaksilofasial. Cakupan tersebut menjadikan OPG relevan sebagai sumber informasi untuk analisis komputasional yang membutuhkan pola dari banyak bagian rahang dan gigi secara bersamaan.

<!-- PDF halaman tercetak 13 -->

Pembentukan citra panoramik melibatkan pergerakan relatif sumber sinar-X dan reseptor mengelilingi kepala pasien. Karena proses tersebut merupakan proyeksi dua dimensi dari struktur tiga dimensi, tampilan citra dipengaruhi oleh posisi pasien dan geometri akuisisi. Kesalahan posisi dapat menimbulkan pembesaran yang tidak seragam, distorsi, ghost image, blur, ketidaktajaman, atau perubahan bentuk struktur pada area tertentu (Rondon et al., 2014). Dengan demikian, dua OPG dapat memiliki perbedaan tampilan yang tidak seluruhnya berasal dari perbedaan anatomi subjek.

Variasi teknis tersebut penting bagi model deep learning. CNN menerima nilai piksel sebagai masukan dan tidak memiliki pengetahuan bawaan mengenai penyebab suatu pola. Jika karakteristik teknis tertentu konsisten muncul pada kelompok data tertentu, model dapat memanfaatkannya sebagai sinyal prediksi walaupun sinyal tersebut bukan karakteristik biologis yang menjadi fokus penelitian. Oleh karena itu, OPG dalam penelitian ini diperlakukan sebagai citra medis yang memiliki variasi biologis sekaligus variasi teknis. Interpretasi hasil model harus mempertimbangkan kedua sumber variasi tersebut.

Dalam kedokteran gigi forensik, estimasi jenis kelamin merupakan salah satu bagian dari penyusunan profil biologis. Gigi dan struktur dentomaksilofasial memiliki nilai forensik karena dapat tetap tersedia pada kondisi ketika sebagian jaringan tubuh lain mengalami kerusakan. Namun, estimasi jenis kelamin dari karakteristik dental bersifat probabilistik dan seharusnya digunakan sebagai informasi pendukung bersama sumber bukti lainnya, bukan sebagai dasar tunggal untuk menetapkan identitas individu (Heng et al., 2022).

Pendekatan konvensional dalam analisis jenis kelamin dapat memanfaatkan karakteristik morfometrik, misalnya ukuran gigi atau struktur rahang. Khamis et al. (2014) menunjukkan adanya variasi odontometrik menurut jenis kelamin pada sampel populasi Malaysia. Temuan tersebut memberikan dasar bahwa struktur dental dapat membawa informasi yang berkaitan dengan label jenis kelamin. Namun, variasi yang ditemukan pada satu populasi tidak dapat diasumsikan identik pada seluruh populasi. Perbedaan komposisi subjek, usia, kondisi dentisi, dan sumber data dapat memengaruhi pola yang tersedia bagi model.

Penelitian ini menggunakan OPG utuh dan tidak membatasi masukan pada satu gigi atau satu region anatomis tertentu. Dengan menggunakan citra utuh, EfficientNet-B4 diberi kesempatan untuk membentuk representasi berdasarkan berbagai struktur yang tersedia pada OPG. Konsekuensinya, lokasi informasi yang digunakan model tidak ditentukan sebelumnya. Pendekatan Grad-CAM kemudian digunakan setelah prediksi untuk memberikan gambaran area yang lebih dominan berkontribusi terhadap skor kelas pada sampel yang dianalisis.

Subjek penelitian dibatasi pada usia lebih dari atau sama dengan 18,0 tahun. Pembatasan tersebut menempatkan ruang lingkup penelitian pada kelompok dewasa dan mengurangi pencampuran dengan proses perkembangan dentisi yang dominan pada kelompok anak. Meskipun demikian, kelompok dewasa tetap memiliki keragaman yang luas, termasuk kehilangan gigi, restorasi, implan, lesi, serta variasi usia. Karakteristik tersebut tidak otomatis dihilangkan karena merupakan bagian dari variasi OPG dewasa yang tersedia pada data penelitian.

<!-- PDF halaman tercetak 14 -->

Label keluaran yang digunakan terdiri atas perempuan dan laki-laki sesuai metadata sumber. Keluaran model harus dipahami sebagai estimasi statistik terhadap label tersebut. Model tidak melakukan verifikasi identitas individu dan tidak mengukur satu ciri biologis tertentu secara eksplisit. Penggunaan dua kelas mencerminkan struktur metadata penelitian dan tidak dimaksudkan sebagai generalisasi terhadap seluruh konsep identitas gender atau seluruh variasi biologis manusia.

### 2.5 Tantangan Klasifikasi Jenis Kelamin Berbasis Radiograf Panoramik

Klasifikasi jenis kelamin berbasis OPG memiliki tantangan yang berasal dari karakteristik citra, komposisi data, dan proses evaluasi. Tantangan utama adalah bahwa variasi piksel yang diterima model tidak seluruhnya berkaitan dengan label target. Perbedaan perangkat, resolusi, pengaturan akuisisi, posisi pasien, rentang intensitas, kontras, artefak, dan kualitas citra dapat menghasilkan perubahan distribusi masukan. Ciconelle et al. (2023) menunjukkan bahwa performa klasifikasi jenis kelamin pada radiograf panoramik dapat berhubungan dengan faktor seperti usia, dentisi, resolusi, dan perangkat.

Secara konseptual, apabila data dari satu sumber dinyatakan mengikuti distribusi𝑃𝑆(𝑋, 𝑌) dan data dari sumber lain mengikuti distribusi P_T(X,Y), maka perbedaan sumber dapat dinyatakan sebagai kondisi ketika distribusi tersebut tidak sepenuhnya sama:

$$P_S(X,Y)\ne P_T(X,Y).\tag{2.6}$$

Keterangan:

𝑃𝑆(𝑋, 𝑌): distribusi gabungan citra dan label pada sumber S, 𝑃𝑇(𝑋, 𝑌): distribusi gabungan citra dan label pada sumber T, X: variabel citra OPG, Y: label jenis kelamin. Persamaan tersebut tidak menyatakan penyebab perbedaan distribusi. Pada konteks FKG UB dan IIUM, beberapa faktor dapat berubah secara bersamaan, misalnya komposisi subjek, perangkat radiografi, protokol akuisisi, kualitas citra, resolusi, serta karakteristik institusi. Oleh karena itu, perubahan performa lintas sumber hanya dapat digunakan untuk menunjukkan adanya perubahan kemampuan generalisasi pada data yang berbeda, bukan untuk mengisolasi satu faktor penyebab tertentu.

Tantangan berikutnya adalah ketidakseimbangan kelas. Pada data penelitian, jumlah sampel perempuan dan laki-laki tidak identik. Kondisi ini dapat membuat metrik agregat seperti accuracy memberikan gambaran yang tidak cukup lengkap karena jumlah prediksi benar dapat lebih banyak dipengaruhi oleh kelas yang jumlahnya lebih besar. Penelitian ini direncanakan tidak mengubah distribusi kelas melalui *oversampling*, *undersampling*, SMOTE, atau pembobotan kelas pada fungsi *loss*; keputusan akhir akan dikunci setelah komposisi data final diketahui. Konsekuensinya, evaluasi perlu menggunakan beberapa metrik dan *confusion matrix* agar performa terhadap masing-masing kelas dapat diamati secara lebih transparan.

<!-- PDF halaman tercetak 15 -->

Tantangan lain adalah data leakage. Data leakage terjadi ketika informasi dari data yang seharusnya berada di luar proses pelatihan ikut memengaruhi pembentukan atau pemilihan model. Pada citra medis, kebocoran tidak hanya dapat terjadi karena file uji digunakan secara langsung untuk pelatihan, tetapi juga karena duplikasi, pengambilan berulang dari subjek yang sama, atau transformasi praproses yang dihitung menggunakan informasi dari data uji. Kondisi ini dapat menghasilkan estimasi performa yang lebih tinggi daripada kemampuan model pada sampel independen.

Apabila 𝒟𝓉𝓇𝒶𝒾𝓃, 𝒟𝓋𝒶ℓ, dan 𝒟𝓉ℯ𝓈𝓉 masing-masing menyatakan data pelatihan, validasi, dan pengujian, prinsip pemisahan ideal dapat dituliskan sebagai:

$$\mathcal D_{train}\cap\mathcal D_{val}=\varnothing,\quad\mathcal D_{train}\cap\mathcal D_{test}=\varnothing,\quad\mathcal D_{val}\cap\mathcal D_{test}=\varnothing.\tag{2.7–2.9}$$

Keterangan:

𝒟𝓉𝓇𝒶𝒾𝓃: himpunan data pelatihan, 𝒟𝓋𝒶ℓ: himpunan data validasi, 𝒟𝓉ℯ𝓈𝓉: himpunan data pengujian, ∅: himpunan kosong. Dalam praktiknya, pemisahan pada tingkat file belum selalu cukup karena dua file berbeda dapat berasal dari subjek atau kunjungan yang sama. Oleh sebab itu, penelitian ini juga memeriksa keterkaitan antar-citra melalui pengelompokan subjek, hash, dan kemiripan visual sebagaimana dijelaskan pada Bab 3. Tujuannya adalah mengurangi kemungkinan informasi dari subjek yang sama muncul pada bagian data yang berbeda.

Tantangan terakhir berkaitan dengan interpretasi. Nilai performa tinggi tidak menjamin bahwa model menggunakan region anatomis yang masuk akal. Model dapat memperoleh prediksi benar dari korelasi nonanatomi. Oleh sebab itu, Grad- CAM digunakan sebagai pemeriksaan interpretatif untuk melihat apakah aktivasi dominan muncul pada area dentoalveolar, mandibula, maksila, tepi citra, penanda, atau latar belakang. Analisis tersebut melengkapi metrik kuantitatif, tetapi tidak digunakan untuk menetapkan hubungan biologis secara kausal.

### 2.6 EfficientNet-B4

**Gambar 2.2 Arsitektur EfficientNet-B4.** Sumber: [rujukan gambar pada proposal](https://www.researchgate.net/figure/Architecture-of-efficientNet-B4-model_fig2_343654628).

<!-- PDF halaman tercetak 16 -->

EfficientNet adalah keluarga CNN yang dirancang untuk meningkatkan kapasitas jaringan dengan menyeimbangkan tiga dimensi utama, yaitu kedalaman jaringan, lebar jaringan, dan resolusi masukan. Sebelum EfficientNet, peningkatan kapasitas jaringan sering dilakukan dengan memperbesar salah satu dimensi secara terpisah, misalnya menambah jumlah lapisan atau memperbesar jumlah kanal. Tan dan Le (2019) mengusulkan pendekatan compound scaling agar peningkatan ketiga dimensi tersebut dilakukan secara terkoordinasi.

EfficientNet dibangun dari arsitektur dasar yang kemudian diskalakan menjadi beberapa varian. Semakin besar indeks varian, kapasitas komputasi dan jumlah representasi yang dapat dibentuk umumnya juga meningkat. EfficientNet-B4 merupakan salah satu varian yang menggunakan resolusi masukan nominal 380 × 380 piksel. Dalam penelitian ini, ukuran tersebut digunakan sebagai ukuran masukan model setelah proses praproses. Pemilihan EfficientNet-B4 tidak dimaksudkan sebagai klaim bahwa arsitektur ini selalu lebih baik dibandingkan arsitektur lain, melainkan sebagai arsitektur utama yang dievaluasi secara konsisten pada seluruh skenario penelitian.

Secara fungsional, EfficientNet-B4 dapat dipandang sebagai dua bagian besar. Bagian pertama adalah backbone yang menerima citra dan membentuk representasi fitur melalui rangkaian operasi konvolusi dan blok MBConv. Bagian kedua adalah kepala klasifikasi yang memetakan representasi akhir menjadi keluaran untuk tugas klasifikasi. Pada penelitian ini, kepala klasifikasi akhir disesuaikan untuk tugas biner perempuan dan laki-laki.

#### 2.6.1 Compound Scaling

Compound scaling berangkat dari gagasan bahwa peningkatan kapasitas CNN perlu mempertimbangkan keterkaitan antara kedalaman, lebar, dan resolusi. Kedalaman menentukan jumlah transformasi bertingkat yang dapat diterapkan pada representasi, lebar menentukan jumlah kanal atau representasi paralel pada suatu lapisan, sedangkan resolusi menentukan tingkat detail spasial pada masukan. Jika hanya satu dimensi diperbesar secara berlebihan, tambahan biaya komputasi tidak selalu memberikan peningkatan representasi yang seimbang.

Tan dan Le (2019) memformulasikan skala kedalaman d, lebar w, dan resolusi r menggunakan satu koefisien gabungan ϕ sebagai berikut:

$$d=\alpha^{\phi},\qquad w=\beta^{\phi},\qquad r=\gamma^{\phi}.\tag{2.10}$$

Keterangan:

d: faktor skala kedalaman jaringan, w: faktor skala lebar jaringan, r: faktor skala resolusi masukan, ϕ: koefisien skala gabungan, α: konstanta pertumbuhan kedalaman, β: konstanta pertumbuhan lebar, γ: konstanta pertumbuhan resolusi. Karena biaya komputasi konvolusi meningkat terhadap lebar dan resolusi, konstanta tersebut dipilih dengan mempertimbangkan batas komputasi. Secara konseptual, hubungan yang digunakan EfficientNet dapat dituliskan sebagai:

<!-- PDF halaman tercetak 17 -->

$$\alpha\beta^{2}\gamma^{2}\approx2,\qquad\alpha\geq1,\ \beta\geq1,\ \gamma\geq1.\tag{2.11}$$

Hubungan tersebut menunjukkan bahwa peningkatan satu unit $\phi$ diarahkan untuk meningkatkan kebutuhan komputasi secara terkendali sambil tetap memperbesar ketiga dimensi model. Pendekatan ini menghasilkan keluarga EfficientNet dengan rasio peningkatan kapasitas yang konsisten.

Dalam konteks OPG, peningkatan resolusi membantu mempertahankan lebih banyak detail spasial sebelum citra melewati tahap ekstraksi fitur, sedangkan peningkatan kedalaman dan lebar meningkatkan kapasitas jaringan untuk membentuk representasi dari detail tersebut. Namun, peningkatan kapasitas juga meningkatkan kebutuhan komputasi dan risiko penyesuaian berlebihan terhadap data pelatihan. Oleh karena itu, EfficientNet-B4 diperlakukan sebagai satu konfigurasi arsitektur yang perlu dinilai secara empiris pada data penelitian, bukan sebagai jaminan performa.

#### 2.6.2 MBConv dan Squeeze-and-Excitation

Blok utama yang digunakan pada EfficientNet adalah mobile inverted bottleneck convolution (MBConv). Konsep MBConv berkaitan dengan inverted residual dan linear bottleneck yang diperkenalkan pada MobileNetV2 (Sandler et al., 2018). Berbeda dari blok konvolusi konvensional yang mempertahankan banyak kanal sepanjang proses, MBConv terlebih dahulu memperluas jumlah kanal, melakukan operasi konvolusi spasial secara efisien, kemudian memproyeksikan kembali representasi ke dimensi keluaran yang lebih ringkas.

Jika representasi masukan dinyatakan sebagai X, proses MBConv secara konseptual dapat ditulis sebagai rangkaian transformasi:

$$X_{exp}=g(\operatorname{Conv}_{1\times1}(X)).\tag{2.12}$$

$$X_{dw}=\phi(\operatorname{DWConv}(X_{exp})).\tag{2.13}$$

$$X_{proj}=\operatorname{Conv}_{1\times1}(X_{dw}).\tag{2.14}$$

Keterangan:

X: masukan blok MBConv, 𝑋𝑒𝑥𝑝: fitur setelah tahap ekspansi kanal, 𝐶𝑜𝑛𝑣1×1(𝑋): konvolusi titik (pointwise convolution), DWConv: depthwise convolution, 𝑋𝑑𝑤: fitur setelah konvolusi depthwise, 𝑋𝑝𝑟𝑜𝑗: fitur setelah tahap proyeksi, ϕ(⋅): fungsi aktivasi yang digunakan blok. Pada depthwise convolution, setiap kanal diproses secara spasial dengan kernel tersendiri sehingga biaya komputasinya lebih kecil dibandingkan konvolusi penuh yang mencampurkan seluruh kanal pada setiap kernel. Pencampuran informasi antarkanal kemudian dilakukan terutama melalui konvolusi 1\times1. Kombinasi tersebut memungkinkan MBConv mempertahankan kapasitas representasi dengan efisiensi komputasi yang lebih baik.

<!-- PDF halaman tercetak 18 -->

Apabila dimensi masukan dan keluaran memenuhi kondisi tertentu, MBConv juga dapat menggunakan koneksi residual sehingga keluaran transformasi ditambahkan dengan masukan. Secara sederhana, mekanisme residual dapat dinyatakan sebagai:

$$Y=X+F(X).\tag{2.15}$$

Keterangan:

X: masukan blok, F(𝑋): transformasi yang dipelajari blok, Y: keluaran setelah penjumlahan residual. Koneksi residual membantu aliran informasi dan gradien melalui jaringan yang lebih dalam karena blok tidak harus membentuk keseluruhan representasi baru dari awal, tetapi dapat mempelajari perubahan terhadap representasi masukan.

Selain MBConv, EfficientNet menggunakan mekanisme squeeze-and-excitation (SE) untuk menimbang kontribusi kanal fitur (Hu et al., 2018). Mekanisme SE terdiri atas dua tahap utama. Tahap squeeze merangkum informasi spasial pada setiap kanal menjadi satu nilai melalui global average pooling. Untuk feature map kanal ke-c dengan ukuran H\times W, nilai ringkasan kanal dapat ditulis sebagai:

$$z_c=\frac{1}{HW}\sum_{i=1}^{H}\sum_{j=1}^{W}U_c(i,j).\tag{2.16}$$

Keterangan:

𝑈𝑐(𝑖, 𝑗): aktivasi kanal ke-c pada posisi (i,j), H: tinggi feature map, W: lebar feature map, 𝑧𝑐: ringkasan global kanal ke-c. Tahap excitation kemudian mengubah vektor ringkasan z menjadi bobot kanal. Secara konseptual, proses tersebut dapat ditulis sebagai:

$$s=\sigma(W_2\delta(W_1z)).\tag{2.17}$$

Keterangan:

z: vektor hasil squeeze, 𝑊1 dan 𝑊2: parameter transformasi pada mekanisme SE, δ(⋅): fungsi aktivasi antara dua transformasi, σ(⋅): fungsi sigmoid, s: vektor bobot kanal. Bobot kanal tersebut digunakan untuk mengalikan feature map sehingga kanal yang memperoleh bobot lebih besar memiliki kontribusi relatif lebih tinggi pada keluaran blok:

$$\widetilde U_c=s_c U_c.\tag{2.18}$$

Mekanisme SE tidak berarti bahwa kanal tertentu secara langsung merepresentasikan struktur anatomis tertentu. Kanal merupakan representasi laten yang dibentuk jaringan. SE hanya memberikan mekanisme agar jaringan dapat mengatur ulang kontribusi antarrepresentasi tersebut berdasarkan konteks masukan.

Kombinasi ekspansi kanal, depthwise convolution, proyeksi, koneksi residual, dan SE membentuk unit utama ekstraksi fitur EfficientNet-B4. Ketika blok-blok tersebut disusun bertingkat, model dapat mengubah citra OPG dari representasi

<!-- PDF halaman tercetak 19 -->

piksel menjadi feature map yang semakin abstrak sebelum akhirnya diringkas untuk tugas klasifikasi.

#### 2.6.3 Transfer Learning dan Binary Head Classifier

Transfer learning adalah pendekatan yang menggunakan parameter hasil pembelajaran pada tugas sebelumnya sebagai titik awal untuk tugas baru. Pada klasifikasi citra, bobot pralatih umumnya telah mempelajari filter yang merespons pola visual umum seperti tepi, tekstur, dan bentuk. Pengetahuan tersebut tidak identik dengan karakteristik radiograf panoramik, tetapi dapat memberikan inisialisasi yang lebih terstruktur dibandingkan bobot acak. Pan dan Yang (2010) menjelaskan transfer learning sebagai pemanfaatan pengetahuan dari satu domain atau tugas untuk membantu proses pembelajaran pada domain atau tugas lain.

Pada penelitian ini, EfficientNet-B4 menggunakan bobot pralatih sebagai inisialisasi dan kemudian disesuaikan melalui fine-tuning pada citra OPG dewasa. Fine-tuning berarti parameter jaringan tetap dapat diperbarui menggunakan data penelitian sehingga representasi yang sebelumnya dibentuk pada citra umum dapat menyesuaikan diri terhadap pola intensitas dan struktur pada radiograf.

Representasi akhir dari backbone dapat dinyatakan sebagai vektor fitur ℎ𝑖 untuk citra ke-i. Kepala klasifikasi biner memetakan vektor tersebut menjadi satu nilai logit 𝑧𝑖:

$$z_i=w^T h_i+b.\tag{2.19}$$

Keterangan:

ℎ𝑖: vektor fitur citra ke-i dari backbone, w: bobot lapisan klasifikasi, b: bias lapisan klasifikasi, 𝑧𝑖: logit keluaran untuk sampel ke-i. Logit belum merupakan probabilitas karena nilainya tidak dibatasi pada interval tertentu. Untuk klasifikasi biner, logit dapat dipetakan ke interval (0,1) menggunakan fungsi sigmoid:

$$\hat y_i=\sigma(z_i)=\frac{1}{1+e^{-z_i}}.\tag{2.20}$$

Keterangan:

𝑧𝑖: logit sampel ke-i, σ(⋅): fungsi sigmoid, 𝑦𝑖̂: probabilitas keluaran model terhadap kelas yang dikodekan sebagai 1. Dalam penelitian ini, laki-laki dikodekan sebagai 1 dan perempuan sebagai 0. Dengan demikian, nilai 𝑦𝑖̂ yang semakin besar merepresentasikan kecenderungan prediksi ke kelas laki-laki berdasarkan pengodean komputasional tersebut. Pengodean tidak menunjukkan prioritas biologis salah satu kelas. Pada tahap evaluasi, probabilitas diubah menjadi label prediksi berdasarkan ambang keputusan yang digunakan.

Pemisahan antara backbone dan kepala klasifikasi penting untuk memahami aliran model. Backbone bertugas membentuk representasi visual, sedangkan kepala klasifikasi bertugas memetakan representasi tersebut ke ruang keluaran tugas penelitian. Selama fine-tuning, keduanya dioptimalkan menggunakan fungsi

<!-- PDF halaman tercetak 20 -->

loss yang dijelaskan pada Bagian 2.8. Dengan demikian, keluaran akhir merupakan hasil interaksi antara fitur yang dibentuk EfficientNet-B4 dan parameter kepala klasifikasi biner.

### 2.7 Praproses Citra dan Integritas Pembagian Data

Praproses citra bertujuan membentuk masukan yang konsisten bagi model tanpa mengubah struktur OPG secara berlebihan. Citra yang berasal dari sumber berbeda dapat memiliki perbedaan dimensi, format, rentang intensitas, orientasi, atau proporsi. Apabila variasi teknis tersebut tidak dikendalikan, model dapat menerima perbedaan bentuk masukan yang tidak berkaitan langsung dengan tugas klasifikasi. Oleh sebab itu, praproses diperlukan untuk membentuk representasi masukan yang seragam sebelum citra diproses oleh EfficientNet-B4.

Tahap pertama adalah pemeriksaan keterbacaan dan validitas citra. File yang rusak, kosong, atau bukan radiograf panoramik tidak dapat diperlakukan sebagai masukan yang sah. Pemeriksaan metadata juga diperlukan agar label, usia, dan sumber data konsisten dengan kriteria penelitian. Proses tersebut merupakan bagian dari pengendalian kualitas data sebelum transformasi numerik diterapkan.

Penyesuaian area citra dan perubahan ukuran harus mempertimbangkan rasio aspek. OPG memiliki bidang pandang yang lebar sehingga perubahan ukuran langsung ke bentuk persegi tanpa pengendalian dapat menyebabkan struktur anatomi terdistorsi. Penelitian ini menggunakan padding simetris sebelum perubahan ukuran sebagaimana dirinci pada Bab 3. Secara konseptual, tujuan padding adalah menambahkan area pada dimensi yang lebih pendek sehingga perubahan ukuran berikutnya tidak mengubah rasio bentuk asli secara tidak proporsional.

Setelah penyesuaian geometri, citra diubah menjadi ukuran yang diperlukan EfficientNet-B4. Perubahan ukuran menghasilkan jumlah piksel yang konsisten untuk setiap sampel sehingga seluruh citra dapat dibentuk menjadi batch. Karena bobot pralatih menerima masukan tiga kanal, citra grayscale dapat direplikasi menjadi tiga kanal dengan nilai yang sama pada setiap kanal. Replikasi ini tidak menciptakan informasi warna baru, tetapi menyesuaikan dimensi tensor masukan dengan struktur model pralatih.

Normalisasi digunakan untuk menyesuaikan distribusi nilai masukan agar konsisten dengan kebutuhan bobot pralatih. Secara umum, normalisasi pada satu kanal dapat ditulis sebagai:

$$x'=\frac{x-\mu}{\sigma}.\tag{2.21}$$

Keterangan:

x: nilai piksel sebelum normalisasi, μ: rata-rata referensi kanal, σ: standar deviasi referensi kanal, 𝑥′: nilai piksel setelah normalisasi. Normalisasi tidak mengubah hubungan spasial antarstruktur pada citra, tetapi mengubah skala numerik nilai piksel. Nilai μ dan σ yang digunakan secara operasional mengikuti konfigurasi bobot pralatih dan dijelaskan pada implementasi penelitian.

<!-- PDF halaman tercetak 21 -->

Augmentasi diterapkan untuk memperluas variasi data pelatihan melalui transformasi yang masih dianggap realistis. Transformasi seperti rotasi ringan, translasi, serta perubahan brightness dan contrast dapat membantu model menghadapi variasi kecil yang mungkin muncul pada citra. Namun, augmentasi tidak dimaksudkan untuk menciptakan anatomi baru. Transformasi yang terlalu kuat dapat mengubah orientasi atau geometri OPG sehingga pola hasil augmentasi tidak lagi merepresentasikan kondisi citra yang wajar.

Jika transformasi acak dinyatakan sebagai fungsi T, sampel hasil augmentasi dapat ditulis sebagai:

$$\widetilde x_i=T(x_i).\tag{2.22}$$

Keterangan:

𝑥𝑖: citra asli pada data pelatihan, T(⋅): transformasi acak yang diizinkan, 𝑥𝑖̃: citra hasil augmentasi. Transformasi acak hanya diterapkan pada data pelatihan. Data validasi dan pengujian membutuhkan praproses deterministik agar setiap evaluasi menggunakan representasi yang konsisten. Jika transformasi acak diterapkan pada data uji, perubahan metrik dapat berasal dari transformasi tersebut dan bukan semata-mata dari kemampuan model.

Selain transformasi citra, integritas pembagian data merupakan komponen kritis. Data pelatihan digunakan untuk memperbarui parameter, data validasi digunakan untuk menilai proses pengembangan dan pemilihan model, sedangkan data uji digunakan untuk mengukur performa akhir. Ketiga bagian tersebut harus dipisahkan sebelum proses pelatihan agar data uji tidak ikut memengaruhi keputusan model.

Pada citra medis, pemisahan berdasarkan nama file saja belum tentu menjamin independensi. Pengambilan berulang atau file yang merupakan salinan dari citra yang sama dapat memiliki nama berbeda. Oleh karena itu, pemeriksaan hash, kemiripan visual, dan kelompok subjek digunakan untuk mengurangi kemungkinan satu observasi biologis tersebar pada beberapa subset. Apabila 𝐺𝑡𝑟𝑎𝑖𝑛, 𝐺𝑣𝑎𝑙, dan 𝐺𝑡𝑒𝑠𝑡 menyatakan himpunan kelompok subjek, prinsip pemisahan kelompok dapat dinyatakan sebagai:

$$G_{train}\cap G_{val}=G_{train}\cap G_{test}=G_{val}\cap G_{test}=\varnothing.\tag{2.23}$$

Keterangan:

𝐺𝑡𝑟𝑎𝑖𝑛: kelompok subjek pada data pelatihan, 𝐺𝑣𝑎𝑙: kelompok subjek pada data validasi, 𝐺𝑡𝑒𝑠𝑡: kelompok subjek pada data pengujian. Dalam penelitian ini, pengelompokan subjek bersifat konservatif karena metadata tidak menyediakan pengenal pasien otoritatif untuk seluruh data. Oleh sebab itu, pemeriksaan dilakukan sejauh informasi yang tersedia memungkinkan. Keterbatasan tersebut perlu dipertahankan dalam interpretasi hasil agar independensi data tidak dinyatakan lebih kuat daripada bukti yang tersedia.

<!-- PDF halaman tercetak 22 -->

### 2.8 Fungsi Loss

Fungsi loss merupakan fungsi yang mengukur ketidaksesuaian antara keluaran model dan label sebenarnya selama pelatihan. Nilai loss membentuk sinyal yang digunakan algoritme optimisasi untuk memperbarui parameter jaringan. Secara umum, jika model memiliki parameter θ dan fungsi loss per sampel dinyatakan sebagai l, rata-rata loss pada N sampel dapat dituliskan sebagai:

$$\mathcal L(\theta)=\frac{1}{N}\sum_{i=1}^{N}l(y_i,f_{\theta}(x_i)).\tag{2.24}$$

Keterangan:

ℒ(θ): nilai loss rata-rata, N: jumlah sampel, 𝑦𝑖: label sebenarnya sampel ke-i, 𝑓θ(𝑥𝑖): keluaran model, l(⋅): fungsi loss per sampel. Penelitian ini menggunakan klasifikasi biner dengan satu keluaran sigmoid. Fungsi loss yang digunakan adalah binary cross-entropy (BCE). Jika label laki-laki dikodekan sebagai 1 dan perempuan sebagai 0, BCE ditulis sebagai:

$$\mathcal L_{BCE}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(\hat y_i)+(1-y_i)\log(1-\hat y_i)\right].\tag{2.25}$$

Keterangan:

$\mathcal L_{BCE}$: nilai rata-rata *binary cross-entropy*; N: jumlah sampel; $y_i$: label sebenarnya sampel ke-i; $\hat y_i$: probabilitas keluaran model pada sampel ke-i. Persamaan BCE dapat dipahami dengan memisahkan dua kemungkinan nilai label. Jika $y_i=1$, komponen yang tersisa adalah:

$$l_i=-\log(\hat y_i).$$

Sebaliknya, jika $y_i=0$, komponen *loss* menjadi:

$$l_i=-\log(1-\hat y_i).$$

Dengan demikian, model memperoleh penalti kecil ketika memberikan probabilitas tinggi pada kelas yang benar dan penalti yang semakin besar ketika memberikan probabilitas tinggi pada kelas yang salah. Misalnya, untuk sampel dengan label 1, nilai $\hat y_i$ yang mendekati 1 menghasilkan *loss* mendekati nol; jika mendekati nol, $-\log(\hat y_i)$ meningkat tajam.

BCE sesuai dengan rancangan keluaran penelitian karena model menghasilkan satu probabilitas sigmoid untuk dua kelas yang saling eksklusif. Fungsi ini tidak memerlukan dua nilai probabilitas yang dijumlahkan menjadi satu seperti pada formulasi softmax dua kelas. Pengodean laki-laki sebagai 1 dan perempuan sebagai 0 hanya merupakan konvensi komputasional dan tidak memberikan bobot prioritas terhadap salah satu kelas.

Fungsi loss digunakan pada tahap pelatihan, sedangkan metrik seperti accuracy, precision, recall, F1-score, dan AUC-ROC digunakan untuk membaca performa model. Nilai BCE yang lebih rendah pada data pelatihan tidak secara otomatis berarti performa generalisasi lebih baik. Oleh karena itu, pemilihan dan

<!-- PDF halaman tercetak 23 -->

evaluasi model tetap membutuhkan data validasi dan data uji yang terpisah sebagaimana dijelaskan pada Bagian 2.7 dan Bab 3 (Goodfellow et al., 2016).

### 2.9 Metode Evaluasi

Evaluasi klasifikasi bertujuan mengukur kemampuan model pada data yang tidak digunakan untuk memperbarui parameter. Karena penelitian menggunakan dua kelas dengan jumlah sampel yang tidak sama, satu metrik tidak cukup untuk menjelaskan seluruh pola kesalahan. Sebuah model dapat memiliki jumlah prediksi benar yang tinggi secara keseluruhan tetapi tetap memiliki kemampuan yang berbeda dalam mengenali perempuan dan laki-laki. Oleh karena itu, penelitian ini menggunakan *balanced accuracy* sebagai metrik utama, disertai *confusion matrix*, accuracy, precision, recall, F1-score, serta kurva ROC dan AUC-ROC.

Metrik berbasis confusion matrix memerlukan label prediksi diskret. Jika 𝑦𝑖̂ adalah probabilitas keluaran model dan \tau adalah ambang keputusan, label prediksi dapat dinyatakan sebagai:

$$\hat c_i=\begin{cases}1,&\hat y_i\geq\tau,\\0,&\hat y_i<\tau.\end{cases}\tag{2.26}$$

Keterangan:

𝑦𝑖̂: probabilitas keluaran model, τ: ambang keputusan, 𝑐𝑖̂: label prediksi diskret. Metrik seperti accuracy, precision, recall, dan F1-score kemudian dihitung berdasarkan label diskret tersebut. Sebaliknya, ROC dan AUC-ROC memanfaatkan skor probabilitas pada berbagai ambang sehingga memberikan sudut pandang yang berbeda terhadap kemampuan pemisahan kelas.

#### 2.9.1 Confusion Matrix

Confusion matrix merangkum hubungan antara label sebenarnya dan label prediksi. Pada pengodean laki-laki sebagai kelas positif, true positive (TP) adalah jumlah sampel laki-laki yang diprediksi laki-laki, true negative (TN) adalah jumlah sampel perempuan yang diprediksi perempuan, false positive (FP) adalah jumlah sampel perempuan yang diprediksi laki-laki, dan false negative (FN) adalah jumlah sampel laki-laki yang diprediksi perempuan.

Jenis *confusion matrix* yang digunakan adalah klasifikasi biner pada Tabel 2.2. Baris menunjukkan label sebenarnya dan kolom menunjukkan prediksi; laki-laki adalah kelas positif (`P`) dan perempuan kelas negatif (`N`). Orientasi ini digunakan secara konsisten pada seluruh perhitungan metrik.

**Tabel 2.2 Confusion Matrix Dua Kelas**

| Label sebenarnya / prediksi | Positif (P) | Negatif (N) |
| --- | ---: | ---: |
| Positif (P) | True positive (TP) | False negative (FN) |
| Negatif (N) | False positive (FP) | True negative (TN) |

<!-- PDF halaman tercetak 24 -->

Jika label sebenarnya dinyatakan sebagai 𝑦𝑖∈{0,1} dan label prediksi sebagai 𝑐𝑖̂ ∈{0,1}, komponen confusion matrix dapat diformulasikan menggunakan fungsi indikator \mathbb{I}(\cdot) sebagai:

$$TP=\sum_{i=1}^{N}\mathbf 1(y_i=1\land\hat c_i=1),\qquad TN=\sum_{i=1}^{N}\mathbf 1(y_i=0\land\hat c_i=0),$$
$$FP=\sum_{i=1}^{N}\mathbf 1(y_i=0\land\hat c_i=1),\qquad FN=\sum_{i=1}^{N}\mathbf 1(y_i=1\land\hat c_i=0).\tag{2.27–2.30}$$

Keterangan:

N: jumlah sampel pengujian, 𝑦𝑖: label sebenarnya, 𝑐𝑖̂: label prediksi, I(⋅): fungsi indikator yang bernilai 1 jika kondisi benar dan 0 jika kondisi salah. Keempat nilai tersebut membentuk dasar untuk membaca jenis kesalahan yang dilakukan model. Dua model dengan accuracy sama dapat memiliki distribusi FP dan FN yang berbeda sehingga dampaknya terhadap masing-masing kelas juga berbeda. Oleh sebab itu, confusion matrix merupakan bagian penting dalam evaluasi penelitian ini dan tidak hanya berfungsi sebagai sumber nilai bagi metrik lain (Caelen, 2017; Düntsch & Gediga, 2019).

Dalam pelaporan, baris confusion matrix ditetapkan sebagai label sebenarnya dan kolom sebagai label prediksi. Konsistensi orientasi ini penting karena pertukaran baris dan kolom dapat mengubah interpretasi FP dan FN. Selain pembacaan dengan laki-laki sebagai kelas positif sesuai pengodean model, performa kedua kelas tetap perlu dibaca secara setara melalui laporan metrik per kelas apabila relevan.

#### 2.9.2 Accuracy

Accuracy mengukur proporsi seluruh sampel yang diprediksi dengan benar. Prediksi benar terdiri atas TP dan TN, sedangkan jumlah seluruh sampel merupakan penjumlahan TP, TN, FP, dan FN. Rumus accuracy adalah:

$$\operatorname{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}.\tag{2.31}$$

Keterangan:

TP: jumlah true positive, TN: jumlah true negative, FP: jumlah false positive, FN: jumlah false negative. Nilai accuracy berada pada rentang [0,1]. Nilai yang mendekati 1 menunjukkan bahwa proporsi prediksi benar terhadap seluruh data semakin besar. Meskipun mudah dipahami, accuracy tidak menunjukkan distribusi kesalahan pada masing- masing kelas. Pada data dengan jumlah kelas yang tidak seimbang, nilai accuracy dapat didominasi oleh kelas yang lebih banyak. Oleh karena itu, penelitian ini tidak membaca accuracy secara terpisah, tetapi bersama precision, recall, F1-score, dan confusion matrix (Sokolova & Lapalme, 2009).

<!-- PDF halaman tercetak 25 -->

#### 2.9.3 Precision

Precision mengukur proporsi prediksi positif yang benar. Dengan laki-laki sebagai kelas positif, precision menjawab pertanyaan: dari seluruh citra yang diprediksi laki-laki, berapa bagian yang benar-benar berlabel laki-laki. Rumusnya adalah:

$$\operatorname{Precision}=\frac{TP}{TP+FP}.\tag{2.32}$$

Keterangan:

TP: jumlah laki-laki yang diprediksi laki-laki, FP: jumlah perempuan yang diprediksi laki-laki. Nilai precision akan menurun ketika jumlah FP meningkat. Oleh karena itu, metrik ini sensitif terhadap kondisi ketika model terlalu sering memberikan prediksi positif pada sampel negatif. Nilai precision tinggi menunjukkan bahwa prediksi positif relatif bersih dari kesalahan, tetapi tidak menunjukkan berapa banyak sampel positif sebenarnya yang terlewat.

Karena kelas positif merupakan konvensi pengodean, interpretasi terhadap kelas perempuan dapat dilakukan dengan memperlakukan perempuan sebagai kelas yang sedang dievaluasi dan menghitung metrik dari sudut pandang kelas tersebut. Pelaporan per kelas membantu mencegah evaluasi yang hanya berfokus pada kelas yang kebetulan dikodekan sebagai 1. Penggunaan precision bersama metrik lain dijelaskan oleh Goutte dan Gaussier (2005).

#### 2.9.4 Recall

Recall mengukur proporsi sampel positif sebenarnya yang berhasil dikenali sebagai positif. Dengan laki-laki sebagai kelas positif, recall menunjukkan bagian dari seluruh citra laki-laki yang diprediksi dengan benar sebagai laki-laki. Rumusnya adalah:

$$\operatorname{Recall}=\frac{TP}{TP+FN}.\tag{2.33}$$

Keterangan:

TP: jumlah laki-laki yang diprediksi laki-laki, FN: jumlah laki-laki yang diprediksi perempuan. Berbeda dari precision yang berfokus pada seluruh prediksi positif, recall berfokus pada seluruh sampel positif sebenarnya. Nilainya akan menurun ketika model menghasilkan lebih banyak FN. Dengan demikian, sebuah model dapat memiliki precision tinggi tetapi recall rendah apabila hanya memberikan prediksi positif pada sedikit sampel yang sangat diyakininya.

Interpretasi recall juga perlu dilakukan per kelas karena model dapat memiliki sensitivitas yang berbeda terhadap perempuan dan laki-laki. Pembacaan tersebut membantu mengetahui apakah performa agregat yang baik disertai kemampuan pengenalan yang seimbang atau justru menutupi kesalahan yang lebih besar pada salah satu kelas (Sokolova & Lapalme, 2009; Powers, 2011).

#### 2.9.5 F1-Score

F1-score menggabungkan precision dan recall menggunakan rata-rata harmonik. Rumusnya adalah:

<!-- PDF halaman tercetak 26 -->

$$F_1=2\frac{\operatorname{Precision}\operatorname{Recall}}{\operatorname{Precision}+\operatorname{Recall}}.\tag{2.34}$$

Jika precision dan recall dituliskan langsung menggunakan komponen confusion matrix, persamaan tersebut dapat disederhanakan menjadi:

$$F_1=\frac{2TP}{2TP+FP+FN}.\tag{2.35}$$

Keterangan:

TP: jumlah true positive, FP: jumlah false positive, FN: jumlah false negative. Penggunaan rata-rata harmonik membuat F1-score lebih sensitif ketika salah satu dari precision atau recall rendah. Sebagai contoh, precision yang sangat tinggi tidak dapat sepenuhnya menutupi recall yang sangat rendah. Karakteristik ini membuat F1-score berguna sebagai ringkasan hubungan antara ketepatan prediksi positif dan kemampuan menemukan sampel positif.

Meskipun demikian, F1-score tidak memperhitungkan TN secara langsung sehingga tidak menggantikan pembacaan confusion matrix dan accuracy. Penelitian ini menggunakan F1-score bersama metrik lainnya agar evaluasi tidak bergantung pada satu ringkasan angka. Nilai F1 per kelas juga dapat digunakan untuk melihat apakah keseimbangan precision dan recall berbeda antara perempuan dan laki-laki (Goutte & Gaussier, 2005; Powers, 2011; Christen et al., 2024).

#### 2.9.6 Kurva ROC dan AUC-ROC

Kurva receiver operating characteristic (ROC) mengevaluasi perilaku model pada berbagai ambang keputusan. Setiap ambang menghasilkan pasangan true positive rate (TPR) dan false positive rate (FPR). TPR ekuivalen dengan recall terhadap kelas positif dan dirumuskan sebagai:

$$TPR=\frac{TP}{TP+FN}.\tag{2.36}$$

Sementara itu, FPR merupakan proporsi sampel negatif yang salah diprediksi sebagai positif:

$$FPR=\frac{FP}{FP+TN}.\tag{2.37}$$

Keterangan:

TPR: true positive rate, FPR: false positive rate, TP, TN, FP, FN: komponen confusion matrix pada ambang tertentu. Ketika nilai ambang τ diubah dari tinggi ke rendah, jumlah sampel yang diklasifikasikan sebagai positif juga berubah. Perubahan tersebut menghasilkan pasangan (FPR,TPR) yang membentuk kurva ROC. Model dengan kemampuan pemisahan kelas yang lebih baik cenderung menghasilkan TPR tinggi dengan FPR yang relatif rendah pada berbagai ambang.

AUC-ROC adalah luas area di bawah kurva ROC. Secara konseptual, luas tersebut dapat dinyatakan sebagai integral TPR terhadap FPR:

$$AUC=\int_{0}^{1}TPR(FPR)\,d(FPR).\tag{2.38}$$

<!-- PDF halaman tercetak 27 -->

Nilai AUC mendekati 1 menunjukkan kemampuan pemeringkatan yang lebih baik antara kelas positif dan negatif, sedangkan nilai mendekati 0,5 menunjukkan pemisahan yang mendekati acak pada konteks klasifikasi biner (Fawcett, 2006). AUC-ROC menggunakan informasi skor pada banyak ambang sehingga berbeda dari metrik seperti precision, recall, atau F1-score yang dihitung pada satu ambang keputusan. AUC-ROC tidak menggantikan metrik berbasis confusion matrix. Dua model dapat memiliki AUC yang mirip tetapi menghasilkan distribusi FP dan FN yang berbeda pada ambang yang dipilih untuk penggunaan tertentu. Oleh karena itu, penelitian ini melaporkan AUC-ROC sebagai pelengkap terhadap metrik berbasis ambang dan bukan sebagai satu-satunya ukuran performa.

#### 2.9.7 Balanced Accuracy

*Balanced accuracy* menghitung rerata sensitivitas pada kedua kelas sehingga kontribusi setiap kelas sama besar tanpa mengubah jumlah sampel asli. Dengan laki-laki sebagai kelas positif dan perempuan sebagai kelas negatif, rumusnya adalah:

$$
\operatorname{BA}=\frac{1}{2}\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right).
$$

Komponen pertama adalah *sensitivity* atau recall laki-laki, sedangkan komponen kedua adalah *specificity* atau recall perempuan. Metrik ini dipilih sebagai ringkasan utama karena jumlah label kedua kelas dapat berbeda dan komposisinya mungkin berubah antar-sumber; accuracy saja dapat didominasi kelas yang lebih banyak. Namun, *balanced accuracy* tidak menunjukkan precision dan tidak menggantikan F1-score, AUC-ROC, metrik per kelas, atau *confusion matrix*. Jika salah satu kelas tidak ada pada subset uji, metrik ini tidak terdefinisi dan dilaporkan `NA`, bukan nol.

### 2.10 Pengujian Internal dan Lintas Sumber

Rancangan evaluasi membedakan pengujian internal dan pengujian lintas sumber. Pengujian internal menilai model pada data uji yang berasal dari institusi yang sama dengan data pengembangannya, sedangkan pengujian lintas sumber menilai model pada institusi lain tanpa adaptasi. FKG UB dan IIUM mempunyai subset train, validasi, dan test masing-masing yang saling terpisah. Arsip gabungan kedua sumber digunakan untuk inventarisasi saja; **tidak** ada skenario pelatihan pada subset gabungan.

$$
\mathcal{D}_{FKG}=\mathcal{D}_{train}^{FKG}\cup\mathcal{D}_{val}^{FKG}\cup\mathcal{D}_{test}^{FKG},\qquad
\mathcal{D}_{IIUM}=\mathcal{D}_{train}^{IIUM}\cup\mathcal{D}_{val}^{IIUM}\cup\mathcal{D}_{test}^{IIUM}.
$$

Pada evaluasi internal FKG UB, parameter model dibentuk dari $\mathcal{D}_{train}^{FKG}$, sedangkan pemilihan konfigurasi, *checkpoint*, dan bila diperlukan ambang prediksi hanya menggunakan $\mathcal{D}_{val}^{FKG}$. Performa akhir dihitung pada $\mathcal{D}_{test}^{FKG}$. Prosedur identik diterapkan pada IIUM. Pengujian lintas sumber kemudian menggunakan model FKG UB yang sama pada $\mathcal{D}_{test}^{IIUM}$ dan model IIUM yang sama pada $\mathcal{D}_{test}^{FKG}$, tanpa *fine-tuning*, pemilihan model, penyesuaian normalisasi dari data tujuan, atau pemilihan ambang menggunakan data uji.

Empat kombinasi tersebut adalah FKG UB → FKG UB, FKG UB → IIUM, IIUM → IIUM, dan IIUM → FKG UB. Setiap kombinasi dilaporkan untuk baseline dan hasil tuning, dengan seed final yang sama secara berpasangan. Perbandingan *balanced accuracy* internal dan lintas sumber pada tiap arah disebut *transfer gap* deskriptif. Karena set uji berbeda dalam jumlah dan komposisi kasus, selisih itu tidak membuktikan penyebab kausal perubahan performa. Istilah *cross-population* pada PDF sumber merujuk evaluasi lintas sumber tersebut; kesimpulan tidak diatribusikan secara khusus kepada etnisitas, perangkat, atau institusi.

### 2.11 Grad-CAM dan Batas Interpretasi

*Gradient-weighted Class Activation Mapping* (Grad-CAM) adalah metode visualisasi yang menggunakan gradien terhadap lapisan konvolusional untuk membentuk peta aktivasi kelas. Peta tersebut kemudian diproyeksikan kembali ke citra sehingga area yang berkaitan dengan skor kelas dapat diamati secara kualitatif. Grad-CAM dapat membantu menelaah contoh prediksi benar dan salah, termasuk kemungkinan fokus model pada area dentoalveolar, mandibula, maksila, tepi citra, penanda, atau latar belakang (Selvaraju et al., 2017). Pada penelitian ini, keluaran Grad-CAM didokumentasikan bersama citra asli, *heatmap*, citra *overlay*, label sebenarnya, prediksi, skor probabilitas, status benar atau salah, dan sumber data. Penggunaan tersebut bersifat eksploratif untuk membantu analisis kesalahan dan pemeriksaan kemungkinan fokus pada informasi nonanatomi. Karena penelitian tidak menggunakan anotasi *region of interest* maupun verifikasi pakar anatomi terhadap tiap peta aktivasi, Grad-CAM tidak digunakan untuk menetapkan lokasi anatomis secara definitif, membuktikan hubungan biologis, atau menyatakan sebab prediksi model.
