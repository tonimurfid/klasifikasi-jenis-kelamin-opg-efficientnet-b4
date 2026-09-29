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

Manualisasi menggunakan contoh sintetis yang sengaja kecil agar aliran perhitungan dapat diikuti tanpa menyalin seluruh arsitektur EfficientNet-B4 ke lembar kerja. Masukan contoh berupa satu kanal $5\times5$; satu blok MBConv ilustratif memuat ekspansi menjadi dua kanal, konvolusi *depthwise* berkernel $5\times5$, SE, proyeksi, dan residual. Jumlah kanal, ukuran, serta *stride* contoh disederhanakan dan tidak diklaim sama dengan setiap tahap B4. Semua bobot, *mask*, dan label pada contoh ditetapkan untuk ilustrasi, bukan diambil dari model yang telah dilatih. Sesudah itu, dua kanal fitur diproses oleh agregasi, *dropout*, kepala satu *logit*, dan BCE. Lembar kerja menampilkan nama setiap lapisan, rumus, hasil contoh, serta tautan ke sel rumusnya. Propagasi mundur numerik sengaja dibatasi pada kepala klasifikasi, agregasi, dan satu langkah Adam; mekanisme gradien bagian awal dijelaskan secara konseptual pada §4.4. Contoh ini bukan radiograf penelitian, bobot pralatih, maupun skor E1–E4, dan tidak menyatakan bahwa semua blok EfficientNet-B4 dihitung numerik.

### 4.9.1 Propagasi Maju

#### 4.9.1.1 Konvolusi Awal

Masukan $5\times5$ berisi deret $0{,}1$ sampai $2{,}5$ dengan kenaikan $0{,}1$ menurut urutan baris. Konvolusi awal memakai kernel $3\times3$ berbobot $0{,}2$ di pusat dan $0{,}05$ pada empat tetangga langsung, dengan *stride* 1 dan *padding* nol selebar satu piksel. Di posisi tengah, jendela masukan $3\times3$ mempunyai pusat $1{,}3$ dan empat tetangga $0{,}8$, $1{,}2$, $1{,}4$, dan $1{,}8$. Karena itu, $u_{3,3}=0{,}2(1{,}3)+0{,}05(0{,}8+1{,}2+1{,}4+1{,}8)=0{,}52$. Nilai lain dihitung dengan aturan sama, sementara ukuran citra penelitian tetap mengikuti §4.1.3.

#### 4.9.1.2 Normalisasi *Batch* dan Aktivasi SiLU

Normalisasi *batch* contoh menggunakan 25 nilai peta konvolusi awal, bukan hanya posisi tengah: reratanya $\mu=0{,}468$, varians populasinya $v=0{,}056056$, dan konstanta stabilisasi $\varepsilon=10^{-5}$. Dengan $\gamma=1$ dan $\beta=0$, nilai tengah terstandar ialah $\hat u_{3,3}=(0{,}52-0{,}468)/\sqrt{0{,}056056+10^{-5}}=0{,}219611$. Aktivasi $\operatorname{SiLU}(u)=u/(1+e^{-u})$ menghasilkan $B_{3,3}=0{,}121814$. Statistik ini menggambarkan normalisasi keadaan pelatihan pada contoh; statistik tersimpan untuk inferensi penuh tidak disimulasikan.

#### 4.9.1.3 Blok MBConv: Ekspansi, *Depthwise*, dan SE

Ekspansi $1\times1$ memakai bobot $0{,}8$ dan $1{,}2$, sehingga nilai tengah kanal pertama sebelum normalisasi ialah $0{,}8B_{3,3}=0{,}097451$. Setelah normalisasi dan SiLU, nilainya menjadi $-0{,}090165$. Masing-masing kanal kemudian mempunyai kernel *depthwise* $5\times5$ sendiri dengan *padding* dua piksel. Untuk posisi tengah kanal pertama, seluruh 25 nilai kanal ekspansi dikalikan dengan 25 bobot kernel yang bersesuaian dan dijumlahkan. Sebagai contoh, baris tengah peta ekspansi bernilai $(-0{,}23696,-0{,}15896,-0{,}09017,0{,}01134,-0{,}09017)$ dan baris kernel yang sesuai bernilai $(0{,}02,0{,}05,0{,}40,0{,}05,0{,}02)$. Jumlah lima hasil kali pada baris ini adalah sekitar $-0{,}049989$; kontribusi kelima baris ditunjukkan pada **Tabel 4.8**. Penjumlahan seluruhnya memberi $0{,}054301$ sebelum normalisasi dan $D_{1,3,3}=-0{,}120069$ sesudah BN dan SiLU. Pembulatan pada tabel hanya untuk tampilan; rumus lembar kerja memakai nilai sel berpresisi lebih tinggi.

**Tabel 4.8 Kontribusi Setiap Baris pada Konvolusi *Depthwise* 5 × 5 di Posisi Tengah Kanal Pertama**

| Baris jendela dan kernel | Jumlah hasil kali pada baris |
| --- | ---: |
| 1 | −0,010776 |
| 2 | −0,028457 |
| 3 | −0,049989 |
| 4 | 0,087425 |
| 5 | 0,056098 |
| Total sebelum BN | 0,054301 |

SE merangkum 25 posisi tiap kanal *depthwise* menjadi $s=(0{,}214677,0{,}214563)$. Reduksi berbobot $(0{,}4,-0{,}2)$ dengan bias $0{,}1$ menghasilkan $r=0{,}142958$, kemudian $\operatorname{SiLU}(r)=0{,}076580$. Ekspansi SE dan sigmoid menghasilkan $g=(0{,}522058,0{,}481765)$; karena itu, nilai tengah kanal pertama setelah pembobotan adalah $T_{1,3,3}=D_{1,3,3}g_1=-0{,}062683$. Semua nilai tersebut merujuk ke keluaran tahap sebelumnya, bukan konstanta yang dimasukkan ulang demi mencocokkan hasil.

#### 4.9.1.4 Proyeksi, Residual, dan Konvolusi Akhir

Proyeksi $1\times1$ menggabungkan dua kanal berbobot $(0{,}7,-0{,}4)$ menjadi satu peta. Nilai tengah sebelum normalisasi ialah $P_{3,3}=-0{,}022472$, sedangkan BN proyeksi **tanpa SiLU** memberi $Q_{3,3}=-0{,}516937$. Pada contoh, cabang *stochastic depth* dipertahankan dengan peluang $0{,}8$, maka residual tengah adalah $R_{3,3}=B_{3,3}+Q_{3,3}/0{,}8=-0{,}524357$. Jalur identitas dan jalur transformasi tetap ditunjukkan secara terpisah. Konvolusi akhir, BN, dan SiLU membentuk dua kanal peta fitur $5\times5$. **Tabel 4.9** merangkum titik perhitungan pada posisi tengah, dibulatkan enam desimal.

**Tabel 4.9 Jejak Nilai Contoh Propagasi Maju pada Lokasi Tengah**

| Tahap | Nilai |
| --- | ---: |
| Konvolusi awal $U_{3,3}$ | 0,520000 |
| Normalisasi awal $\hat U_{3,3}$ | 0,219611 |
| SiLU awal $B_{3,3}$ | 0,121814 |
| Ekspansi kanal pertama sebelum normalisasi | 0,097451 |
| *Depthwise* kanal pertama sebelum normalisasi | 0,054301 |
| *Depthwise* kanal pertama setelah SiLU $D_{1,3,3}$ | −0,120069 |
| Pengali SE kanal pertama $g_1$ | 0,522058 |
| Hasil pembobotan $T_{1,3,3}$ | −0,062683 |
| Proyeksi sesudah normalisasi $Q_{3,3}$ | −0,516937 |
| Residual $R_{3,3}$ | −0,524357 |
| Peta akhir kanal pertama $A_{1,3,3}$ | −0,170289 |

#### 4.9.1.5 Agregasi, *Dropout*, dan Kepala Klasifikasi

Rerata 25 lokasi tiap kanal peta akhir menghasilkan $h=(0{,}208078,0{,}208077)$. Pada contoh pelatihan, *dropout* memiliki peluang dipertahankan $0{,}6$ dan realisasi *mask* $(1,0)$, sehingga $h'=(h_1/0{,}6,0)=(0{,}346797,0)$. Dengan bobot kepala $(0{,}8,-0{,}5)$ dan bias $0{,}1$, *logit* menjadi $z=0{,}8(0{,}346797)-0{,}5(0)+0{,}1=0{,}377438$. Kanal kedua tidak menyumbang nilai pada kepala untuk realisasi *mask* ini, walaupun tetap ada pada peta fitur sebelum *dropout*. Probabilitas sigmoid dihitung untuk penafsiran keluaran, bukan sebagai lapisan tambahan sebelum BCE berbasis *logit* pada implementasi penelitian.

#### 4.9.1.6 Fungsi Objektif BCE

Label ilustratif ialah $y=1$. Sigmoid dari *logit* pada §4.9.1.5 memberi $p=1/(1+e^{-0{,}377438})=0{,}593255$. Untuk contoh kecil ini, BCE satu sampel dihitung sebagai $L=-\log p=0{,}522131$. Implementasi pelatihan sebenarnya tetap memakai BCE berbasis *logit* yang lebih stabil secara numerik; kedua bentuk menyatakan objektif yang sama pada angka contoh ini. Tidak ada *loss* domain atau label semu. Hasil ini hanya aritmetika contoh, bukan capaian model pada radiograf penelitian.

### 4.9.2 Propagasi Mundur

#### 4.9.2.1 Gradien Kepala dan Agregasi

Turunan BCE terhadap *logit* adalah $\delta_z=\sigma(z)-y=0{,}593255-1=-0{,}406745$. Karena $h'=(0{,}346797,0)$, gradien bobot kepala pertama $\partial L/\partial w_1=\delta_z h'_1=-0{,}141058$, gradien bobot kedua nol, dan gradien bias $-0{,}406745$. Melalui *mask dropout* yang sama, gradien terhadap $h_1$ menjadi $\delta_z(0{,}8)/0{,}6=-0{,}542327$, sedangkan gradien terhadap $h_2$ nol. Agregasi rerata membagi gradien kanal pertama ke 25 lokasi, yakni $\partial L/\partial A_{1ij}=-0{,}542327/25=-0{,}021693$ untuk setiap lokasi. Lembar kerja menghitung nilai ini dan satu langkah Adam agar jalur dari BCE ke pembaruan bobot kepala dapat ditelusuri tanpa tabel gradien seluruh jaringan.

#### 4.9.2.2 Gradien MBConv dan Normalisasi

Versi ringkas tidak menguraikan gradien numerik semua bobot MBConv. Namun, rancangan propagasi mundurnya tetap mengikuti aturan rantai sebagaimana §4.4: residual $R=B+Q/0{,}8$ menyalurkan gradien ke jalur identitas dan cabang proyeksi, sementara SE menyalurkan gradien langsung melalui perkalian $T_{cij}=D_{cij}g_c$ serta tidak langsung melalui pembentukan $g_c$ dari rerata 25 lokasi. Normalisasi mode pelatihan juga menurunkan ketergantungan rerata dan varians terhadap posisi lain; memperlakukan kedua statistik itu sebagai konstanta akan keliru. Pembatasan angka sampai kepala klasifikasi adalah pilihan penyajian agar pembaca memahami prinsipnya, bukan pernyataan bahwa pelatihan EfficientNet-B4 hanya memperbarui kepala. Pada pelatihan sebenarnya, seluruh parameter yang tidak dibekukan menerima gradien otomatis sesuai arsitektur yang dipakai.

### 4.9.3 Pembaruan Bobot

Satu langkah Adam dihitung pada bobot kepala pertama $\theta_0=0{,}8$ dengan gradien $g_1=-0{,}141058$. Untuk momen awal nol, $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\eta=10^{-4}$, dan $\varepsilon=10^{-8}$, berlaku $m_1=(1-\beta_1)g_1$, $v_1=(1-\beta_2)g_1^2$, $\hat m_1=m_1/(1-\beta_1)$, serta $\hat v_1=v_1/(1-\beta_2)$. Substitusi ke $\theta_1=\theta_0-\eta\hat m_1/(\sqrt{\hat v_1}+\varepsilon)$ menghasilkan $\theta_1=0{,}800100$ ([Kingma dan Ba, 2015](https://arxiv.org/abs/1412.6980)). Nilai contoh hanya memperagakan satu pembaruan, bukan hasil pelatihan atau hiperparameter optimal penelitian.

### 4.9.4 Prediksi Label

Lembar prediksi memakai $h=(0{,}208078,0{,}208077)$ dari contoh pelatihan sebagai fitur tetap, lalu menghitung **hanya kepala lokal tanpa *dropout***: $z_{\mathrm{lokal}}=0{,}8(0{,}208078)-0{,}5(0{,}208077)+0{,}1=0{,}162424$. Sigmoid menghasilkan $0{,}540517$, sehingga ambang $0{,}5$ memberikan label contoh 1. Ini bukan inferensi ulang seluruh jaringan karena fitur tetap berasal dari normalisasi mode pelatihan; angka tersebut tidak boleh diperlakukan sebagai *logit* inferensi penuh. Pada eksperimen sebenarnya, model diatur ke mode evaluasi untuk menonaktifkan *dropout* dan *stochastic depth* acak serta memakai statistik normalisasi tersimpan.

### 4.9.5 Evaluasi

#### 4.9.5.1 Matriks Kebingungan

Sepuluh pasangan label dan skor sintetis dipakai terpisah dari satu contoh jaringan: empat skor kelas positif $(0{,}90,0{,}80,0{,}70,0{,}30)$ dan enam skor kelas negatif $(0{,}60,0{,}55,0{,}40,0{,}20,0{,}10,0{,}05)$. Pada ambang $0{,}5$, tiga skor positif diprediksi benar, satu menjadi negatif palsu, dua skor negatif menjadi positif palsu, dan empat diprediksi negatif benar. Dengan baris label acuan $(0,1)$ dan kolom prediksi $(0,1)$, matriksnya adalah $\left[\begin{smallmatrix}TN&FP\\FN&TP\end{smallmatrix}\right]=\left[\begin{smallmatrix}4&2\\1&3\end{smallmatrix}\right]$. Setiap elemen berasal dari penghitungan skor contoh, bukan dari hasil E1–E4.

#### 4.9.5.2 *Accuracy* dan *Balanced Accuracy*

*Accuracy* contoh adalah $(3+4)/10=0{,}700000$. *Balanced accuracy* memberi kontribusi setara pada kedua kelas, yakni $\tfrac12[3/(3+1)+4/(4+2)]=0{,}708333$. Perbedaan ini kecil pada data sintetis, tetapi menunjukkan bahwa kedua ukuran tidak identik ketika dukungan kelas berbeda. Pada data penelitian, penyebut nol akan diberi penanda tidak terdefinisi dan sebabnya dilaporkan, bukan diganti nol secara diam-diam.

#### 4.9.5.3 *Precision*, *Recall*, Spesifisitas, dan F1-*Score*

Dengan laki-laki sebagai kelas positif, *precision* $=3/(3+2)=0{,}600000$, *recall* $=3/(3+1)=0{,}750000$, dan spesifisitas $=4/(4+2)=0{,}666667$. F1-*score* $=2TP/(2TP+FP+FN)=6/9=0{,}666667$. Semua nilai berasal dari matriks kebingungan yang sama; perhitungan tidak membalik kelas positif ketika membahas data FKG UB atau IIUM. Aturan NA pada penyebut nol tetap berlaku untuk evaluasi penelitian sebenarnya.

#### 4.9.5.4 AUC-ROC

AUC-ROC dihitung dari 4 skor positif dan 6 skor negatif sebelum ambang diterapkan. Dari $4\times6=24$ pasangan positif–negatif, 21 memiliki skor positif lebih tinggi daripada skor negatif, tanpa skor seri; karena itu AUC $=21/24=0{,}875000$. Perbandingan setiap pasangan dapat ditelusuri dari daftar skor pada §4.9.5.1; nilai AUC tidak diturunkan dari prediksi biner. AUC melengkapi metrik pada ambang $0{,}5$, tetapi tidak menggantikan *balanced accuracy* sebagai metrik utama. Bila salah satu kelas tidak ada, AUC penelitian dinyatakan tidak terdefinisi.

### 4.9.6 Visualisasi Grad-CAM

Contoh Grad-CAM memakai peta fitur tetap $A$ dari contoh pelatihan dan **kepala inferensi lokal**, bukan inferensi ulang seluruh jaringan. Untuk kelas target 1, skor lokal adalah $z_{\mathrm{lokal}}=0{,}162424$; pada 25 posisi setiap kanal, gradien skor terhadap peta fitur masing-masing adalah $0{,}8/25=0{,}032$ dan $-0{,}5/25=-0{,}020$. Setelah kombinasi berbobot, ReLU, dan normalisasi maksimum $0{,}078550$, posisi tengah mempunyai peta mentah $-0{,}010699$ sehingga tampil sebagai nol. Nilai maksimum pada kisi menjadi satu setelah normalisasi. Gradien ini berasal dari skor kelas target, **bukan** dari BCE. Posisi terang pada kisi sintetis tidak mewakili anatomi atau bukti biologis penentu jenis kelamin.
