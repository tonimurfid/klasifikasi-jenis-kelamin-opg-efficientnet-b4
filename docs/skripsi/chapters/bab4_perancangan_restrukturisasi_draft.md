# BAB IV PERANCANGAN

Bab ini menjelaskan penyiapan data, perancangan sistem klasifikasi, aliran komputasi EfficientNet-B4, serta rancangan pelatihan dan pengujian. Urutan pembahasan bergerak dari data dan model menuju propagasi maju, propagasi mundur, prediksi, evaluasi, lalu contoh perhitungan. EfficientNet-B4 digunakan sebagai arsitektur yang sudah tersedia dan disesuaikan pada kepala klasifikasi biner; penelitian ini tidak merancang arsitektur baru. Contoh perhitungan menggunakan jaringan berdimensi kecil untuk menunjukkan jenis operasi yang digunakan, bukan untuk menggantikan seluruh ukuran dan pengulangan blok EfficientNet-B4. Implementasi perangkat lunak dijelaskan pada Bab V, sedangkan skor dan analisis hasil eksperimen ditempatkan pada Bab VI.

## 4.1 Pengumpulan, Pembersihan, dan Praproses Dataset

### 4.1.1 Sumber dan Karakteristik Data

Data penelitian berupa radiograf panoramik gigi dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Kedua sumber digunakan secara terpisah sebagai sumber pengembangan model dan sebagai sumber pengujian. Unit yang dihitung adalah citra, bukan pasien unik. Label perempuan diberi kode 0 dan laki-laki diberi kode 1 mengikuti metadata yang tersedia; penelitian tidak menetapkan label jenis kelamin melalui pembacaan citra. Citra yang termasuk dalam penelitian berasal dari subjek berusia sekurang-kurangnya 18,0 tahun, sehingga usia tepat 18,0 tahun termasuk. Ringkasan komposisi akhir disajikan pada **Tabel 4.1** dan sejalan dengan **Tabel 3.1**.

**Tabel 4.1 Komposisi Radiograf Panoramik Dewasa Setelah Seleksi**

| Sumber | Perempuan | Laki-laki | Jumlah citra |
| --- | ---: | ---: | ---: |
| FKG UB | 195 | 118 | 313 |
| IIUM | 802 | 458 | 1.260 |
| Jumlah untuk inventarisasi | 997 | 576 | 1.573 |

Jumlah gabungan pada **Tabel 4.1** hanya menunjukkan inventaris citra yang tersedia. Tidak ada model ketiga yang dilatih menggunakan gabungan FKG UB dan IIUM. Dua institusi menggunakan model perangkat radiografi panoramik yang berbeda. Oleh karena itu, pemindahan model dari satu sumber ke sumber lain dapat memperlihatkan perubahan kinerja pada data dengan karakteristik akuisisi yang tidak sama. Akan tetapi, rancangan ini tidak memisahkan pengaruh perangkat dari perbedaan protokol, karakteristik subjek, distribusi kelas, atau mutu citra. Perbandingan lintas sumber karenanya bersifat deskriptif, bukan pembuktian sebab-akibat.

### 4.1.2 Pemeriksaan Kelayakan dan Pembersihan Data

Penyiapan dimulai dengan pemeriksaan keterhubungan antara citra dan metadata, termasuk asal sumber, label, serta informasi usia. Kriteria umur diterapkan sebelum pengembangan model: citra dengan usia kurang dari 18,0 tahun tidak masuk, sedangkan citra berusia tepat 18,0 tahun tetap masuk. Berkas yang tidak sesuai ruang lingkup radiograf panoramik atau tidak dapat digunakan menurut kriteria mutu yang telah ditetapkan dikeluarkan dari kumpulan penelitian. Citra yang ditandai untuk peninjauan mutu, baik berasal dari FKG UB maupun IIUM, ditelaah oleh pihak FKG UB. Pemeriksaan metadata, termasuk asal sumber, label, dan usia, tetap dilakukan menurut kriteria penelitian. Kehilangan sebagian gigi, tambalan, mahkota, jembatan, atau implan yang lazim tidak otomatis menjadi alasan eksklusi. Dengan demikian, seleksi mutu tidak ditujukan untuk menghasilkan citra gigi yang seragam atau sempurna, melainkan untuk menjaga keterbacaan dan kesesuaian data dengan tujuan penelitian.

Pembersihan juga menangani berkas yang identik secara tepat. Jika beberapa berkas mempunyai isi citra yang sama, hanya satu salinan yang dipertahankan. Citra yang hampir sama tidak otomatis dikeluarkan; keterkaitannya dicatat untuk pembagian data agar anggota kelompok tidak tersebar di bagian latih, validasi, dan uji. Alasan eksklusi ditelusuri terhadap daftar pemeriksaan mutu, bukan ditentukan dari prediksi model. Seleksi dan jumlah tahapannya pada **Tabel 4.2** menjelaskan asal angka akhir pada **Tabel 4.1**, tanpa menyatakan bahwa setiap citra sama dengan satu pasien berbeda.

**Tabel 4.2 Aliran Jumlah Citra Dewasa pada Tahap Penyiapan**

| Tahap | FKG UB | IIUM | Jumlah |
| --- | ---: | ---: | ---: |
| Inventaris awal citra dewasa | 319 | 1.421 | 1.740 |
| Sesudah pembersihan awal | 319 | 1.294 | 1.613 |
| Sesudah seleksi lanjutan | 313 | 1.260 | 1.573 |

Selisih 127 citra antara inventaris awal dan hasil pembersihan awal berasal dari IIUM, sedangkan seleksi lanjutan mengeluarkan 6 citra FKG UB dan 34 citra IIUM. **Tabel 4.2** menyajikan aliran jumlah, bukan daftar diagnosis atau alasan spesifik setiap berkas. Penyajian terperinci alasan eksklusi harus mengikuti catatan pemeriksaan per citra; jumlah tahap saja tidak cukup untuk menyimpulkan kategori eksklusi. Data yang dipertahankan selanjutnya menjadi dasar pembagian dan pengujian pada bagian berikut, tanpa pembersihan ulang berdasarkan kinerja model.

### 4.1.3 Praproses Citra

Setiap citra yang dipertahankan disiapkan menjadi masukan tiga kanal berukuran 380 × 380 piksel. Pemeriksaan orientasi, penambahan *padding* simetris, perubahan ukuran, replikasi intensitas *grayscale*, dan normalisasi mengikuti aturan yang sama pada kedua sumber. Penambahan *padding* ditujukan untuk mempertahankan cakupan anatomi tanpa pemotongan pusat secara otomatis. Aturan interpolasi, intensitas *padding*, dan statistik normalisasi yang sesuai bobot pralatih ditetapkan sebelum model pembanding dikembangkan. Seluruh transformasi diterapkan pada masukan model; berkas citra asal tetap dipertahankan untuk penelusuran.

Setelah data dibagi sebagaimana ditetapkan pada §4.2.2, augmentasi ringan hanya diterapkan pada bagian latih. Rotasi, translasi, serta perubahan kecerahan dan kontras dibatasi agar tidak menghasilkan tampilan radiograf yang menyimpang secara berlebihan. Rentang, peluang, dan urutan augmentasi ditetapkan sebelum pelatihan *baseline* dan penyesuaian hiperparameter, lalu dipertahankan untuk kedua sumber serta semua *seed* pembanding. Bagian validasi dan uji menerima transformasi deterministik yang sama tanpa augmentasi acak. Perbedaan perlakuan itu diringkas pada **Tabel 4.3** dan mencegah data uji ikut menentukan parameter transformasi.

**Tabel 4.3 Aturan Transformasi Menurut Bagian Data**

| Tahap | Latih | Validasi | Uji |
| --- | --- | --- | --- |
| Pemeriksaan orientasi, *padding*, perubahan ukuran 380 × 380 | Ya | Ya | Ya |
| Replikasi *grayscale* menjadi tiga kanal dan normalisasi | Ya | Ya | Ya |
| Rotasi, translasi, dan perubahan intensitas ringan | Ya | Tidak | Tidak |

## 4.2 Perancangan Alur Sistem dan Arsitektur Model

### 4.2.1 Alur Pengembangan Dua Model Sumber

Alur sistem pada **Gambar 4.1** dimulai dari radiograf yang telah diseleksi, dilanjutkan dengan pemeriksaan keterkaitan citra, pembagian data, serta pengembangan dua model yang terpisah. Model FKG UB hanya menggunakan data latih dan validasi FKG UB untuk pembaruan parameter serta pemilihan konfigurasi, sedangkan model IIUM mengikuti aturan yang sama pada sumber IIUM. Setelah keputusan pengembangan kedua jalur selesai, masing-masing model digunakan pada bagian uji sumber sendiri dan bagian uji sumber lainnya. Hasilnya adalah empat skenario internal dan lintas sumber, bukan satu model yang dilatih pada campuran kedua sumber.

```mermaid
flowchart TD
    A[Citra OPG dewasa setelah seleksi] --> B[Pemeriksaan hubungan citra dan pembagian kelompok]
    B --> C[Bagian latih validasi dan uji FKG UB]
    B --> D[Bagian latih validasi dan uji IIUM]
    C --> E[Pengembangan model sumber FKG UB]
    D --> F[Pengembangan model sumber IIUM]
    E --> G[Checkpoint FKG UB]
    F --> H[Checkpoint IIUM]
    G --> I[E1 internal FKG UB dan E2 lintas ke IIUM]
    H --> J[E3 internal IIUM dan E4 lintas ke FKG UB]
    C --> I
    D --> I
    C --> J
    D --> J
    I --> K[Metrik dan visualisasi]
    J --> K
```

**Gambar 4.1 Rancangan Alur Pengembangan dan Pengujian Model Menurut Sumber**

Panah yang menghubungkan bagian data uji dengan pengujian pada **Gambar 4.1** menunjukkan penggunaan bagian uji yang sama pada model internal dan model lintas sumber, bukan pemanfaatannya untuk memilih bobot. Sebelum hasil pengujian dibuka, aturan pembagian, transformasi, pelatihan, penyesuaian hiperparameter, pemilihan *checkpoint*, metrik, serta contoh Grad-CAM harus telah ditetapkan. Tidak ada pelatihan ulang pada sumber tujuan selama pengujian lintas sumber. Kedua jalur model memakai kelas positif dan ambang prediksi yang sama agar perbandingan tidak mencampur perbedaan rancangan dengan perbedaan sumber data.

### 4.2.2 Perancangan Pembagian Data

Pembagian telah dibekukan pada masing-masing sumber dengan sasaran 70% data latih, 15% data validasi, dan 15% data uji. Stratifikasi dilakukan menurut label pada tingkat kelompok citra, bukan pengacakan citra satu per satu, menggunakan *seed* pembagian 20260929. Citra identik telah disisihkan; citra terkait yang dipertahankan tidak melintasi bagian latih, validasi, dan uji. Pada kumpulan ini terdapat 1.505 kelompok dan tidak ditemukan kelompok yang mencampur sumber atau label. FKG UB dibagi menjadi 219 citra latih (137 perempuan, 82 laki-laki), 47 validasi (29 perempuan, 18 laki-laki), serta 47 uji (29 perempuan, 18 laki-laki). IIUM dibagi menjadi 882 citra latih (562 perempuan, 320 laki-laki), 189 validasi (120 perempuan, 69 laki-laki), serta 189 uji (120 perempuan, 69 laki-laki). Kelompok citra bukan bukti jumlah pasien unik; keterkaitan baru yang ditemukan sebelum eksperimen harus ditangani melalui pembekuan versi baru, bukan pemindahan citra berdasarkan skor model. Pembagian yang sama dipakai untuk semua konfigurasi dan *seed* pelatihan. Setelah pembagian, transformasi pada **Tabel 4.3** diterapkan sesuai peran tiap bagian data.

### 4.2.3 Arsitektur EfficientNet-B4 untuk Klasifikasi Biner

EfficientNet-B4 dipakai dengan inisialisasi bobot pralatih dan penyesuaian kepala klasifikasi menjadi satu *logit*. Model ini mempertahankan rangkaian konvolusi awal, blok MBConv, konvolusi akhir, serta agregasi fitur, sedangkan kepala akhirnya disesuaikan untuk dua label penelitian. Penyesuaian kepala bukan rancangan arsitektur baru. Seluruh parameter jaringan dan kepala direncanakan menerima pembaruan selama *fine-tuning*. Pemilihan B4 dan prinsip penskalaan kedalaman, lebar, serta resolusi mengacu pada [Tan dan Le (2019)](https://proceedings.mlr.press/v97/tan19a.html); detail modul dan kepala mengacu pada [implementasi resmi Torchvision](https://docs.pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html).

**Tabel 4.4 Ringkasan Aliran Tensor pada EfficientNet-B4**

| Tahap | Keluaran untuk masukan 380 × 380 | Peran utama |
| --- | --- | --- |
| Masukan | 3 × 380 × 380 | Tensor citra terpraproses |
| Konvolusi awal | 48 × 190 × 190 | Ekstraksi fitur tingkat awal |
| Tujuh kelompok MBConv | 24 × 190 × 190 hingga 448 × 12 × 12 | Ekstraksi fitur bertingkat; sebagian blok memakai sambungan residual |
| Konvolusi akhir | 1.792 × 12 × 12 | Fitur sebelum agregasi spasial |
| Agregasi, *dropout*, kepala linear | 1.792 fitur menjadi satu *logit* | Keluaran klasifikasi biner |

**Tabel 4.4** adalah ringkasan bentuk, bukan daftar lengkap setiap blok. Jumlah blok, jumlah kanal, ukuran kernel, dan sambungan residual harus diperiksa pada versi perangkat lunak yang benar-benar digunakan. Kepala mengikuti urutan *adaptive average pooling*, *flatten*, *dropout*, dan pemetaan linear. Probabilitas *dropout* 0,4 dipertimbangkan sebagai titik awal sesuai konfigurasi B4, bukan hasil pencarian pada data penelitian. Sigmoid tidak diletakkan sebelum fungsi objektif BCE yang menerima *logit*; sigmoid diterapkan saat probabilitas diperlukan untuk prediksi dan evaluasi.

## 4.3 Propagasi Maju Model

Propagasi maju memetakan citra $x$ menjadi satu *logit* $z=f_{\theta}(x)$. Setelah konvolusi awal, setiap kelompok MBConv memproses peta fitur dengan kombinasi ekspansi kanal bila diperlukan, konvolusi *depthwise*, normalisasi, aktivasi SiLU, pembobotan kanal melalui *squeeze-and-excitation* (SE), dan proyeksi. Pada blok yang *stride*-nya satu dan jumlah kanal masukan sama dengan keluaran, keluaran cabang tersebut dijumlahkan dengan masukan melalui sambungan residual. Ketika bentuk berubah, penjumlahan identitas tidak dilakukan. Uraian ini mengikuti susunan [MBConv dalam Torchvision](https://docs.pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html) dan menjelaskan alur komputasi, bukan hasil dari citra penelitian.

Pada tahap akhir, konvolusi menghasilkan peta fitur spasial yang diringkas dengan *adaptive average pooling* menjadi satu nilai per kanal. Setelah *flatten* dan *dropout* pada mode pelatihan, kepala linear menghasilkan $z$. Bila label acuan $y\in\{0,1\}$ tersedia, fungsi objektif BCE berbasis *logit* dihitung tanpa pembobotan kelas. Dalam bentuk matematis untuk satu sampel, $L(z,y)=\log(1+e^z)-yz$; implementasi yang dipakai harus menggunakan bentuk stabil secara numerik seperti [BCEWithLogitsLoss](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html). Bentuk probabilitas $p=1/(1+e^{-z})$ dipakai untuk interpretasi keluaran, tetapi tidak dimasukkan lagi melalui sigmoid sebelum BCE berbasis *logit*. Alur konseptual ini akan dijabarkan dengan contoh angka kecil pada §4.9 setelah lembar perhitungan diperiksa.

## 4.4 Propagasi Mundur Model

Propagasi mundur dimulai dari turunan fungsi objektif terhadap *logit*. Untuk BCE berbasis *logit*, turunan satu sampel adalah $\partial L/\partial z=\sigma(z)-y$. Gradien ini melewati kepala linear dan, bila pada mode pelatihan, melewati realisasi *dropout* yang sama dengan propagasi maju. Dari keluaran agregasi, gradien dibagi ke lokasi spasial yang berkontribusi terhadap rerata. Gradien kemudian merambat melalui SiLU, normalisasi, proyeksi, pembobotan SE, konvolusi *depthwise*, ekspansi, dan konvolusi awal. Parameter yang dapat dilatih pada setiap tahap menerima akumulasi gradien sesuai aturan rantai.

Pada MBConv dengan residual, gradien keluaran memiliki dua jalur menuju masukan: jalur identitas dan jalur cabang transformasi. Pada SE, gradien juga melalui dua jalur, yaitu perkalian langsung terhadap peta fitur serta pengaruh peta fitur terhadap nilai pengali kanal. Keduanya harus dijumlahkan; mengabaikan salah satu jalur akan menghasilkan turunan yang tidak sesuai dengan model. Normalisasi pada mode pelatihan mempunyai ketergantungan antarposisi karena rerata dan varians dihitung dari himpunan aktivasi kanal. Oleh karena itu, contoh numerik pada §4.9 akan mempertahankan *mask* acak dan statistik pelatihan yang sama saat nilai gradien diperiksa. Masukan citra dapat mempunyai gradien untuk menelusuri propagasi, tetapi piksel citra bukan parameter yang diperbarui oleh pengoptimasi penelitian.

## 4.5 Perancangan Pelatihan Model

Pelatihan dilakukan terpisah untuk sumber FKG UB dan IIUM, masing-masing dengan konfigurasi *baseline* dan hasil penyesuaian hiperparameter. Bobot awal pralatih, arsitektur, praproses, aturan augmentasi, serta pembagian data dibuat sebanding di kedua sumber. Pengoptimasi yang direncanakan adalah Adam; fungsi objektifnya BCE tanpa pembobotan kelas. Pelatihan menggunakan data latih dari sumber terkait, sedangkan data validasi sumber dipakai untuk pemilihan *checkpoint* dan konfigurasi. Data uji kedua sumber tetap tertutup hingga seluruh keputusan pengembangan selesai. GPU NVIDIA L40 tersedia untuk pelatihan, tetapi batas komputasi dan nilai operasional belum menjadi hasil eksperimen.

**Tabel 4.5 Parameter Pelatihan Tetap dan Nilai Awal yang Masih Perlu Ditetapkan**

| Komponen | Aturan atau nilai awal | Kedudukan |
| --- | --- | --- |
| Model dan keluaran | EfficientNet-B4 pralatih, satu *logit* | Tetap sesuai proposal |
| Fungsi objektif dan pengoptimasi | BCE tanpa bobot kelas, Adam | Tetap sesuai proposal |
| Metrik pemilihan | *Balanced accuracy* validasi sumber | Tetap sesuai proposal |
| Ambang prediksi | 0,5 | Tetap sesuai proposal |
| Ukuran *batch* | Awal 16; pemeriksaan kapasitas pada 8 dan 32 | Keputusan sebelum pelatihan pembanding |
| Batas *epoch* dan penghentian dini | Awal 25 *epoch* dan *patience* 5 | Keputusan sebelum pencarian |
| *Learning rate* dan *weight decay baseline* | Awal $10^{-4}$ dan 0 | Keputusan sebelum pencarian |
| Ruang pencarian awal | *Learning rate* $\{3\times10^{-5},10^{-4}\}$ dan *weight decay* $\{0,10^{-4}\}$ | Empat kandidat per sumber, belum hasil pencarian |
| Pengulangan final | Tiga *seed* 1103, 2207, 3301 pada pembagian tetap | Telah ditetapkan sebelum pelatihan |
| Pencarian konfigurasi | *Seed* 8128 untuk setiap kandidat dan kedua sumber | Telah ditetapkan sebelum pencarian |

**Tabel 4.5** membedakan rancangan yang ditetapkan dari nilai yang baru berupa titik awal. Uji kapasitas perangkat dapat membantu menetapkan ukuran *batch*, tetapi tidak menggunakan data uji untuk memilih pengaturan yang memberi skor tertinggi. *Checkpoint* pada setiap percobaan dipilih berdasarkan *balanced accuracy* validasi sumber, dengan BCE validasi yang lebih rendah lalu *epoch* lebih awal sebagai rancangan pemecah seri. Konfigurasi hasil pencarian dipilih pada validasi sumber yang sama, tanpa informasi dari sumber tujuan. *Seed* pencarian 8128 diterapkan sama pada semua kandidat di kedua sumber. Aturan percobaan gagal, urutan kandidat, serta parameter operasional lain yang memengaruhi perbandingan masih harus dibekukan sebelum pencarian dimulai.

Sesudah konfigurasi dipilih per sumber, *baseline* dan konfigurasi terpilih direncanakan dilatih dari inisialisasi pralatih pada tiga *seed* final 1103, 2207, dan 3301 di pembagian yang sama. Penetapan *seed* dilakukan sebelum hasil model diketahui dan diterapkan pula pada urutan data, augmentasi, serta komponen acak jaringan dalam tiap run. Jika hasil pencarian memilih parameter yang identik dengan *baseline*, dua run yang identik tidak boleh disajikan sebagai metode berbeda atau sebagai bukti peningkatan. Dua sumber, dua konfigurasi, dan tiga *seed* menghasilkan rencana 12 pelatihan final dan 24 evaluasi skenario; angka ini adalah rencana, bukan jumlah pelatihan yang sudah berhasil dilakukan. Hasil pengukuran durasi, memori, kurva pelatihan, dan skor tetap menjadi materi Bab V–VI.

## 4.6 Prediksi Menggunakan Model

Setelah *checkpoint* terpilih dimuat, model diatur ke mode evaluasi sehingga *dropout* dan *stochastic depth* tidak lagi memakai *mask* acak pelatihan, sedangkan normalisasi menggunakan statistik tersimpan. Citra uji diproses dengan transformasi deterministik yang sama seperti validasi. Untuk setiap citra, model menghasilkan *logit* $z$, kemudian probabilitas kelas laki-laki dihitung sebagai $p=\sigma(z)$. Prediksi menjadi laki-laki bila $p\geq0{,}5$ dan perempuan bila $p<0{,}5$. Ambang tersebut tetap pada pengujian internal dan lintas sumber; tidak ada kalibrasi ulang memakai label sumber tujuan.

**Tabel 4.6 Skenario Penggunaan *Checkpoint* dan Bagian Uji**

| Skenario | Sumber pengembangan model | Bagian uji | Jenis |
| --- | --- | --- | --- |
| E1 | FKG UB | FKG UB | Internal |
| E2 | FKG UB | IIUM | Lintas sumber |
| E3 | IIUM | IIUM | Internal |
| E4 | IIUM | FKG UB | Lintas sumber |

Pada pasangan E1–E2, bobot model, konfigurasi, *seed*, dan ambang yang dipakai sama; hanya sumber bagian uji yang berubah. Ketentuan serupa berlaku untuk E3–E4. Bagian uji FKG UB pada E1 adalah bagian uji yang sama dengan E4, dan bagian uji IIUM pada E2 sama dengan E3. Penggunaan pasangan ini memungkinkan perbandingan deskriptif yang lebih jelas tanpa menganggap kedua institusi dapat dipertukarkan secara kausal. Probabilitas merupakan keluaran model terhadap label metadata; tanpa penelitian kalibrasi tersendiri, angka tersebut tidak boleh ditafsirkan sebagai peluang klinis yang telah terkalibrasi.

## 4.7 Perancangan Evaluasi

Evaluasi menggunakan *balanced accuracy* sebagai metrik utama karena rerata sensitivitas dan spesifisitas memberikan kontribusi pada kedua kelas meskipun jumlah citranya berbeda. *Accuracy*, *precision*, *recall* atau sensitivitas, spesifisitas, F1-*score*, AUC-ROC, serta matriks kebingungan menjadi ukuran pelengkap. Baris matriks kebingungan menunjukkan label acuan, kolom menunjukkan prediksi, dan laki-laki berkode 1 menjadi kelas positif. Metrik berbasis label menggunakan ambang tetap 0,5, sedangkan AUC-ROC menggunakan skor probabilitas sebelum diambangkan. Jumlah data uji per kelas dilaporkan agar metrik dapat dibaca bersama dukungannya.

**Tabel 4.7 Rancangan Pencatatan Keluaran Evaluasi**

| Identitas skenario | Konfigurasi dan *seed* | Jumlah uji per kelas | Metrik utama | Metrik pelengkap |
| --- | --- | --- | --- | --- |
| E1, E2, E3, atau E4 | *Baseline* atau terpilih; *seed* final | Perempuan dan laki-laki | *Balanced accuracy* | *Accuracy*, *precision*, *recall*, spesifisitas, F1, AUC-ROC, TP, FP, FN, TN |

Untuk tiap konfigurasi dan *seed* yang sama, selisih *balanced accuracy* E1–E2 dan E3–E4 menunjukkan perubahan dari uji internal ke uji lintas sumber. Nilai tiap skenario dan selisih berpasangan diringkas dengan rerata serta simpangan baku tiga *seed*. Ringkasan itu menggambarkan variasi pelatihan pada satu pembagian data, bukan ketidakpastian seluruh kemungkinan sampel atau bukti signifikansi statistik. Perbandingan konfigurasi *baseline* dan hasil penyesuaian juga bersifat deskriptif. Jika penyebut suatu metrik nol atau salah satu kelas tidak terwakili, nilai yang tidak terdefinisi diberi tanda NA disertai sebabnya, bukan diam-diam dianggap nol.

## 4.8 Perancangan Visualisasi Grad-CAM

Grad-CAM digunakan untuk menampilkan wilayah peta fitur yang berkaitan dengan skor kelas target pada lapisan konvolusional terakhir yang masih mempertahankan informasi spasial. Gradien skor kelas terhadap peta fitur dirata-ratakan per kanal untuk memperoleh bobot, kemudian kombinasi tertimbangnya diproses dengan ReLU dan dipetakan ke ukuran citra. Skor target pada kepala satu *logit* adalah $z$ untuk kelas laki-laki dan $-z$ untuk kelas perempuan. Gradien yang dipakai untuk Grad-CAM adalah gradien skor kelas, bukan gradien BCE pelatihan; tidak ada pembaruan bobot ketika visualisasi dihitung ([Selvaraju et al., 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)).

Sesudah bagian uji ditetapkan tetapi sebelum prediksi dilihat, dari masing-masing sumber dipilih dua citra perempuan dan dua citra laki-laki dengan urutan deterministik berdasarkan SHA-256 identitas sumber dan citra. Delapan citra unik itu telah ditetapkan sebelum pelatihan dan tetap sama untuk perbandingan kedua model dan dua konfigurasi, memakai *seed* pelatihan pertama yang telah ditentukan. Kelas target mengikuti label acuan, sehingga pada citra yang salah diklasifikasikan peta tidak otomatis menjadi penjelasan kelas prediksi. Lapisan target, interpolasi, rentang warna, transparansi *overlay*, dan penempatan ulang ke citra praproses ditetapkan secara konsisten saat implementasi. Tanpa anotasi anatomis dan penilaian pakar, peta Grad-CAM bukan bukti lokasi biologis penentu jenis kelamin maupun penjelasan kausal perbedaan perangkat.

## 4.9 Manualisasi

Manualisasi menggunakan jaringan ilustratif berdimensi kecil untuk menunjukkan hubungan antara rumus, nilai antara, dan keluaran. Lembar kerja berformula menghubungkan masukan, parameter, propagasi maju, BCE, gradien sampai masukan, dan satu langkah pembaruan bobot; nilai representatifnya disajikan berikut ini. Contoh memakai tiga kanal masukan $4\times4$, satu kanal konvolusi awal, satu blok MBConv dengan ekspansi menjadi dua kanal, dua kanal konvolusi akhir, dan satu *logit*. Seluruh angka bersifat sintetis: bukan radiograf penelitian, bobot pralatih yang sesungguhnya, ataupun skor E1–E4. Satu blok perwakilan dipakai untuk menguraikan jenis operasi EfficientNet-B4, bukan menyatakan bahwa seluruh blok B4 dihitung satu per satu.

### 4.9.1 Propagasi Maju

#### 4.9.1.1 Konvolusi Awal

Setiap kanal masukan memiliki baris pertama $(0{,}1,0{,}2,0{,}3,0{,}4)$, dan nilainya bertambah $0{,}4$ pada baris berikutnya. Kernel $3\times3$ pada ketiga kanal bernilai $1/30$ per elemen, dengan *stride* 2 dan *padding* berisi nol selebar satu piksel. Sebagai contoh, posisi kiri atas hanya menerima bagian valid $2\times2$ dari setiap kanal, sehingga $u_{1,1}=3(0{,}1+0{,}2+0{,}5+0{,}6)/30=0{,}14$. Hasil seluruh posisi adalah $U=\left[\begin{smallmatrix}0{,}14&0{,}30\\0{,}57&0{,}99\end{smallmatrix}\right]$. Ketiga kanal dijumlahkan sebelum normalisasi; ukuran kecil ini hanya memudahkan penelusuran dan tidak mengganti ukuran citra penelitian pada §4.1.3.

#### 4.9.1.2 Normalisasi *Batch* dan Aktivasi SiLU

Normalisasi *batch* pada contoh dihitung dari empat lokasi kanal tunggal, dengan rerata $\mu=0{,}50$, varians populasi $v=0{,}10365$, $\gamma=1$, $\beta=0$, dan $\varepsilon=10^{-5}$. Untuk lokasi kiri atas, $\hat u=(0{,}14-0{,}50)/\sqrt{0{,}10365+10^{-5}}=-1{,}118142$. Aktivasi SiLU kemudian memberi $B_{1,1}=\hat u/(1+e^{-\hat u})=-0{,}275461$. Rerata dan varians ini berasal dari keadaan pelatihan pada contoh; statistik tersimpan untuk inferensi penuh tidak disimulasikan. Pemisahan keduanya penting agar gradien pada §4.9.2 tidak dihitung dengan asumsi normalisasi yang berbeda.

#### 4.9.1.3 Blok MBConv: Ekspansi, *Depthwise*, dan SE

Ekspansi $1\times1$ memakai bobot $0{,}8$ dan $1{,}2$ pada kanal masukan $B$. Pada kanal pertama, lokasi kiri atas menghasilkan $-0{,}220369$ sebelum normalisasi dan $-0{,}248895$ setelah normalisasi serta SiLU. Konvolusi *depthwise* $3\times3$ dengan *padding* satu piksel memberi nilai sebelum normalisasi $-0{,}180165$ dan nilai sesudah SiLU $D_{1,1,1}=-0{,}261757$. Rerata spasial kedua kanal $D$ adalah $s=(0{,}213604,0{,}214802)$. Dengan bobot reduksi $(0{,}4,-0{,}2)$ dan bias $0{,}1$, diperoleh $r=0{,}4s_1-0{,}2s_2+0{,}1=0{,}142481$, lalu $\operatorname{SiLU}(r)=0{,}076307$. Ekspansi SE dan sigmoid menghasilkan pengali $g=(0{,}522024,0{,}481785)$; karena itu, contoh lokasi kanal pertama setelah pembobotan ialah $T_{1,1,1}=D_{1,1,1}g_1=-0{,}136643$. Seluruh tahap menggunakan nilai sel tahap sebelumnya, bukan nilai antara yang dimasukkan ulang sebagai konstanta.

#### 4.9.1.4 Proyeksi, Residual, dan Konvolusi Akhir

Proyeksi $1\times1$ menggabungkan kanal $T$ memakai bobot $(0{,}7,-0{,}4)$. Pada posisi kiri atas, $P_{1,1}=0{,}7(-0{,}136643)-0{,}4(-0{,}093803)=-0{,}058129$. Setelah normalisasi tanpa aktivasi, cabang MBConv menjadi $Q_{1,1}=-0{,}752306$. Realisasi *stochastic depth* mempertahankan cabang dengan peluang $0{,}8$, sehingga $R_{1,1}=B_{1,1}+Q_{1,1}/0{,}8=-1{,}215844$; jalur identitas $B$ dan cabang $Q/0{,}8$ tetap dapat dibedakan. Konvolusi akhir, normalisasi, dan SiLU menghasilkan dua kanal peta fitur $A$ berukuran $2\times2$. **Tabel 4.8** merangkum titik sambung pada propagasi maju; nilai dibulatkan enam desimal, sedangkan lembar kerja mempertahankan presisi perhitungannya.

**Tabel 4.8 Jejak Nilai Contoh Propagasi Maju pada Lokasi Kiri Atas**

| Tahap | Nilai |
| --- | ---: |
| Konvolusi awal $U_{1,1}$ | 0,140000 |
| Normalisasi awal $\hat U_{1,1}$ | −1,118142 |
| SiLU awal $B_{1,1}$ | −0,275461 |
| Ekspansi kanal pertama sebelum normalisasi | −0,220369 |
| *Depthwise* kanal pertama sebelum normalisasi | −0,180165 |
| *Depthwise* kanal pertama setelah SiLU $D_{1,1,1}$ | −0,261757 |
| Pengali SE kanal pertama $g_1$ | 0,522024 |
| Hasil pembobotan $T_{1,1,1}$ | −0,136643 |
| Proyeksi sesudah normalisasi $Q_{1,1}$ | −0,752306 |
| Residual $R_{1,1}$ | −1,215844 |
| Peta akhir kanal pertama $A_{1,1,1}$ | −0,227733 |

#### 4.9.1.5 Agregasi, *Dropout*, dan Kepala Klasifikasi

Rerata empat lokasi pada masing-masing kanal $A$ menghasilkan $h=(0{,}258503,0{,}158502)$. Pada contoh pelatihan, *dropout* mempunyai peluang dipertahankan $0{,}6$ dan realisasi *mask* $(1,0)$, sehingga $h'=(h_1/0{,}6,0)=(0{,}430839,0)$. Dengan bobot kepala $(0{,}8,-0{,}5)$ dan bias $0{,}1$, *logit* menjadi $z=0{,}8(0{,}430839)-0{,}5(0)+0{,}1=0{,}444671$. Hubungan itu menunjukkan bahwa kanal kedua tidak menyumbang nilai atau gradien kepala pada realisasi *dropout* ini, walaupun kanal tersebut tetap terlibat dalam keadaan jaringan sebelum *dropout*. Sigmoid hanya dipakai untuk membaca probabilitas dan tidak disisipkan di depan fungsi BCE berbasis *logit*.

#### 4.9.1.6 Fungsi Objektif BCE

Label ilustratif adalah $y=1$. Sigmoid dari *logit* pada §4.9.1.5 memberi $p=1/(1+e^{-0{,}444671})=0{,}609371$. BCE satu sampel adalah $L=-\log p=0{,}495327$; bentuk BCE berbasis *logit* yang stabil secara numerik memberikan nilai yang sama. Perhitungan ini memakai satu objektif saja, tanpa *loss* entropi domain, label semu, atau gabungan beberapa *loss*. Keluaran $z$, $p$, dan $L$ ditelusuri dari masukan dan bobot yang sama pada lembar kerja, sehingga angka tersebut merupakan contoh aritmetika, bukan capaian akurasi model penelitian.

### 4.9.2 Propagasi Mundur

#### 4.9.2.1 Gradien Kepala dan Agregasi

Turunan BCE terhadap *logit* ialah $\delta_z=\sigma(z)-y=0{,}609371-1=-0{,}390629$. Karena $h'=(0{,}430839,0)$, gradien bobot kepala adalah $\partial L/\partial w_1=\delta_z h'_1=-0{,}168298$ dan $\partial L/\partial w_2=0$, sedangkan gradien bias ialah $-0{,}390629$. Gradien terhadap $h'$ adalah $(-0{,}312503,0{,}195314)$, tetapi *mask* yang sama memberi gradien terhadap $h$ sebesar $(-0{,}520838,0)$: komponen kedua terhenti pada *dropout*. Dari rerata empat lokasi, masing-masing lokasi kanal pertama $A$ menerima $-0{,}520838/4=-0{,}130210$. Perbedaan antara gradien sebelum dan sesudah *dropout* ini ditampilkan agar nilai nol tidak ditafsirkan sebagai seluruh cabang jaringan mempunyai gradien nol.

#### 4.9.2.2 Gradien MBConv dan Normalisasi

Gradien dari konvolusi akhir melewati residual, proyeksi, SE, *depthwise*, ekspansi, dan konvolusi awal. Pada residual $R=B+Q/0{,}8$, turunan menuju $B$ mencakup jalur identitas $\partial L/\partial R$ dan jalur transformasi melalui $Q$, bukan salah satunya saja. Pada SE, bila $T_{cij}=D_{cij}g_c$ dan $s_c=\sum_{ij}D_{cij}/4$, turunannya mempunyai dua kontribusi: $\partial L/\partial D_{cij}=g_c(\partial L/\partial T_{cij})+(\partial L/\partial s_c)/4$. Sebagai pemeriksaan numerik untuk kanal pertama lokasi kiri atas, $0{,}522024(0{,}007991929)+0{,}00000834665/4=0{,}004174067$, sama dengan gradien yang diteruskan ke $D_{1,1,1}$. Untuk normalisasi mode pelatihan, rerata dan varians ikut diturunkan; dengan $m=4$, rumus ringkasnya adalah $\partial L/\partial x_i=\gamma[m\delta_i-\sum_j\delta_j-\hat x_i\sum_j(\delta_j\hat x_j)]/[m\sqrt{v+\varepsilon}]$. Hasil ujung-ke-ujung menghasilkan gradien kernel awal pusat $-0{,}000613077$, sehingga propagasi tidak berhenti pada kepala. Lembar kerja juga menelusuri gradien sampai piksel masukan, tetapi piksel bukan parameter yang diperbarui. Semua 125 gradien masukan/parameter pada contoh diperiksa dengan beda hingga pusat; selisih absolut terbesarnya $1{,}35\times10^{-10}$.

### 4.9.3 Pembaruan Bobot

Satu langkah Adam dihitung pada bobot pusat kernel awal $\theta_0=0{,}033333333$ dengan gradien $g_1=-0{,}000613077$. Untuk momen awal nol, $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\eta=10^{-4}$, dan $\varepsilon=10^{-8}$, berlaku $m_1=(1-\beta_1)g_1$, $v_1=(1-\beta_2)g_1^2$, $\hat m_1=m_1/(1-\beta_1)$, serta $\hat v_1=v_1/(1-\beta_2)$. Substitusi ke $\theta_1=\theta_0-\eta\hat m_1/(\sqrt{\hat v_1}+\varepsilon)$ memberi $\theta_1=0{,}033433332$ ([Kingma dan Ba, 2015](https://arxiv.org/abs/1412.6980)). Lembar Adam merujuk langsung gradien pada lembar propagasi mundur, sehingga parameter tidak diperbarui di tengah penghitungan gradien lain. Nilai contoh bukan hiperparameter optimal penelitian.

### 4.9.4 Prediksi Label

Lembar prediksi memakai $h=(0{,}258503,0{,}158502)$ dari contoh pelatihan sebagai fitur tetap, lalu menghitung **hanya kepala lokal tanpa *dropout***: $z_{\mathrm{lokal}}=0{,}8(0{,}258503)-0{,}5(0{,}158502)+0{,}1=0{,}227551$. Dengan ambang 0,5, $\sigma(z_{\mathrm{lokal}})>0{,}5$ menghasilkan label contoh 1. Perhitungan ini bukan inferensi ulang seluruh jaringan karena peta fitur tetap berasal dari normalisasi mode pelatihan; angka $0{,}227551$ tidak boleh diperlakukan sebagai *logit* inferensi penuh. Pada eksperimen sebenarnya, model harus berpindah ke mode evaluasi untuk menonaktifkan *dropout* dan *stochastic depth* acak serta memakai statistik normalisasi tersimpan sebelum setiap pengujian.

### 4.9.5 Evaluasi

#### 4.9.5.1 Matriks Kebingungan

Sepuluh pasangan label dan skor sintetis dipakai terpisah dari satu contoh jaringan: empat skor kelas positif $(0{,}90,0{,}80,0{,}70,0{,}30)$ dan enam skor kelas negatif $(0{,}60,0{,}55,0{,}40,0{,}20,0{,}10,0{,}05)$. Pada ambang $0{,}5$, tiga skor positif diprediksi benar, satu menjadi negatif palsu, dua skor negatif menjadi positif palsu, dan empat diprediksi negatif benar. Dengan baris label acuan $(0,1)$ dan kolom prediksi $(0,1)$, matriksnya adalah $\left[\begin{smallmatrix}TN&FP\\FN&TP\end{smallmatrix}\right]=\left[\begin{smallmatrix}4&2\\1&3\end{smallmatrix}\right]$. Setiap elemen berasal dari penghitungan skor contoh, bukan dari hasil E1–E4.

#### 4.9.5.2 *Accuracy* dan *Balanced Accuracy*

*Accuracy* contoh adalah $(3+4)/10=0{,}700000$. *Balanced accuracy* memberi kontribusi setara pada kedua kelas, yakni $\tfrac12[3/(3+1)+4/(4+2)]=0{,}708333$. Perbedaan ini kecil pada data sintetis, tetapi menunjukkan bahwa kedua ukuran tidak identik ketika dukungan kelas berbeda. Pada data penelitian, penyebut nol akan diberi penanda tidak terdefinisi dan sebabnya dilaporkan, bukan diganti nol secara diam-diam.

#### 4.9.5.3 *Precision*, *Recall*, Spesifisitas, dan F1-*Score*

Dengan laki-laki sebagai kelas positif, *precision* $=3/(3+2)=0{,}600000$, *recall* $=3/(3+1)=0{,}750000$, dan spesifisitas $=4/(4+2)=0{,}666667$. F1-*score* $=2TP/(2TP+FP+FN)=6/9=0{,}666667$. Semua nilai berasal dari matriks kebingungan yang sama; perhitungan tidak membalik kelas positif ketika membahas data FKG UB atau IIUM. Aturan NA pada penyebut nol tetap berlaku untuk evaluasi penelitian sebenarnya.

#### 4.9.5.4 AUC-ROC

AUC-ROC dihitung dari 4 skor positif dan 6 skor negatif sebelum ambang diterapkan. Dari $4\times6=24$ pasangan positif–negatif, 21 memiliki skor positif lebih tinggi daripada skor negatif, tanpa skor seri; karena itu AUC $=21/24=0{,}875000$. Lembar pasangan memperlihatkan kontribusi setiap perbandingan, sehingga nilai tidak diturunkan dari prediksi biner. AUC melengkapi metrik pada ambang $0{,}5$, tetapi tidak menggantikan *balanced accuracy* sebagai metrik utama. Bila salah satu kelas tidak ada, AUC penelitian dinyatakan tidak terdefinisi.

### 4.9.6 Visualisasi Grad-CAM

Contoh Grad-CAM juga memakai peta fitur tetap $A$ dari contoh pelatihan dan **kepala inferensi lokal**, bukan inferensi ulang seluruh jaringan. Untuk kelas target 1, skor lokal ialah $z_{\mathrm{lokal}}=0{,}227551$, sehingga pada empat lokasi spasial tiap kanal berlaku $\partial z_{\mathrm{lokal}}/\partial A_{1ij}=0{,}8/4=0{,}2$ dan $\partial z_{\mathrm{lokal}}/\partial A_{2ij}=-0{,}5/4=-0{,}125$. Rerata gradien per kanal memberi bobot $\alpha=(0{,}2,-0{,}125)$. Peta kombinasi sebelum ReLU ialah $\left[\begin{smallmatrix}-0{,}101457&-0{,}066194\\-0{,}049198&0{,}344400\end{smallmatrix}\right]$; sesudah ReLU dan normalisasi maksimum menjadi $\left[\begin{smallmatrix}0&0\\0&1\end{smallmatrix}\right]$. Gradien ini berasal dari skor kelas target, **bukan** dari BCE. Lokasi terang pada kisi sintetis tidak mewakili anatomi atau bukti biologis penentu jenis kelamin.
