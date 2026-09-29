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

Setelah data dibagi sebagaimana dirancang pada §4.2.2, augmentasi ringan hanya diterapkan pada bagian latih. Rotasi, translasi, serta perubahan kecerahan dan kontras dibatasi agar tidak menghasilkan tampilan radiograf yang menyimpang secara berlebihan. Rentang, peluang, dan urutan augmentasi ditetapkan sebelum pelatihan *baseline* dan penyesuaian hiperparameter, lalu dipertahankan untuk kedua sumber serta semua *seed* pembanding. Bagian validasi dan uji menerima transformasi deterministik yang sama tanpa augmentasi acak. Perbedaan perlakuan itu diringkas pada **Tabel 4.3** dan mencegah data uji ikut menentukan parameter transformasi.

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

Pembagian dirancang pada masing-masing sumber dengan sasaran 70% data latih, 15% data validasi, dan 15% data uji. Citra identik telah disisihkan pada pembersihan, sedangkan citra hampir sama yang dipertahankan harus berada dalam bagian yang sama. Jika identitas atau hubungan citra dapat ditelusuri melintasi sumber, hubungan itu juga menjadi batas kelompok pembagian. Distribusi label diupayakan tetap terwakili, tetapi integritas kelompok lebih penting daripada tercapainya persentase yang tepat. Pembagian tersebut belum dinyatakan sebagai hasil yang telah dijalankan; jumlah per bagian, nilai *seed* pembagian, dan pemeriksaan kebocoran dicatat saat implementasi. Bagian uji tidak digunakan untuk memilih pembagian ulang akibat skor model yang rendah. Setelah pembagian ditetapkan, transformasi menurut **Tabel 4.3** diterapkan sesuai peran tiap bagian data.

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
| Pengulangan final | Tiga *seed* pada pembagian yang tetap | Nilai *seed* ditetapkan sebelum pelatihan |

**Tabel 4.5** membedakan rancangan yang ditetapkan oleh proposal dari nilai yang baru berupa titik awal. Uji kapasitas perangkat dapat membantu menetapkan ukuran *batch*, tetapi tidak menggunakan data uji untuk memilih pengaturan yang memberi skor tertinggi. *Checkpoint* pada setiap percobaan dipilih berdasarkan *balanced accuracy* validasi sumber, dengan BCE validasi yang lebih rendah lalu *epoch* lebih awal sebagai rancangan pemecah seri. Konfigurasi hasil pencarian dipilih pada validasi sumber yang sama, tanpa informasi dari sumber tujuan. Aturan percobaan gagal, daftar kandidat, *seed* pencarian, urutan kandidat, serta seluruh parameter lain yang memengaruhi perbandingan harus dibekukan sebelum pencarian dimulai.

Sesudah konfigurasi dipilih per sumber, *baseline* dan konfigurasi terpilih direncanakan dilatih dari inisialisasi pralatih pada tiga *seed* final di pembagian yang sama. Jika hasil pencarian memilih parameter yang identik dengan *baseline*, dua run yang identik tidak boleh disajikan sebagai metode berbeda atau sebagai bukti peningkatan. Dua sumber, dua konfigurasi, dan tiga *seed* menghasilkan rencana 12 pelatihan final dan 24 evaluasi skenario; angka ini adalah rencana, bukan jumlah pelatihan yang sudah berhasil dilakukan. Hasil pengukuran durasi, memori, kurva pelatihan, dan skor tetap menjadi materi Bab V–VI.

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

Sesudah bagian uji ditetapkan tetapi sebelum prediksi dilihat, dari masing-masing sumber dipilih dua citra perempuan dan dua citra laki-laki dengan urutan deterministik berdasarkan SHA-256 identitas sumber dan citra. Delapan citra unik itu tetap sama untuk perbandingan kedua model dan dua konfigurasi, memakai *seed* pelatihan pertama yang telah ditentukan. Kelas target mengikuti label acuan, sehingga pada citra yang salah diklasifikasikan peta tidak otomatis menjadi penjelasan kelas prediksi. Lapisan target, interpolasi, rentang warna, transparansi *overlay*, dan penempatan ulang ke citra praproses ditetapkan secara konsisten saat implementasi. Tanpa anotasi anatomis dan penilaian pakar, peta Grad-CAM bukan bukti lokasi biologis penentu jenis kelamin maupun penjelasan kausal perbedaan perangkat.

## 4.9 Manualisasi

Manualisasi menggunakan satu jaringan ilustratif berdimensi kecil untuk memperlihatkan hubungan antara rumus, nilai antara, dan keluaran. Urutan perhitungan dibuat sesuai urutan data pada propagasi maju, kemudian gradien propagasi mundur ditelusuri pada realisasi parameter dan *mask* yang sama. Angka masukan, bobot, statistik antara, gradien, dan keluaran akhir harus dihitung dalam lembar kerja berformula serta diperiksa ulang sebelum dipindahkan ke tabel dan persamaan bagian ini. Contoh numerik tidak memakai radiograf penelitian, bobot pralatih sebenarnya, atau skor pengujian. Perhitungan satu blok perwakilan tidak menyatakan bahwa seluruh blok EfficientNet-B4 telah dihitung angka demi angka.

### 4.9.1 Propagasi Maju

#### 4.9.1.1 Konvolusi Awal

Masukan ilustratif terdiri atas tiga kanal berukuran kecil dengan kernel dan *stride* yang ditentukan sebelum penghitungan. Setiap elemen keluaran diperoleh dari penjumlahan perkalian nilai jendela masukan dan kernel, dengan aturan *padding* yang dinyatakan secara eksplisit. Lembar perhitungan perlu menunjukkan sekurang-kurangnya satu lokasi secara terurai, kemudian menampilkan keseluruhan peta keluaran agar hasil berikutnya dapat ditelusuri ke nilai yang sama. Ukuran kecil dipilih hanya untuk kelayakan manualisasi; ukuran masukan model penelitian tetap mengikuti §4.1.3.

#### 4.9.1.2 Normalisasi *Batch* dan Aktivasi SiLU

Untuk setiap kanal, lembar perhitungan memuat rerata, varians, konstanta stabilisasi, skala, dan geser normalisasi. Nilai terstandar dihitung dari seluruh lokasi yang digunakan pada mode pelatihan, bukan dari satu piksel secara terpisah. Keluaran aktivasi kemudian dihitung melalui $\operatorname{SiLU}(u)=u\sigma(u)$. Penyajian nilai harus membedakan varians yang dipakai pada propagasi maju dari statistik tersimpan untuk inferensi. Perbedaan ini diperlukan agar contoh propagasi mundur pada §4.9.2 memakai keadaan komputasi yang sama dan tidak mencampur normalisasi pelatihan dengan inferensi.

#### 4.9.1.3 Blok MBConv: Ekspansi, *Depthwise*, dan SE

Pada contoh MBConv, bobot ekspansi 1 × 1 membentuk kanal antara, konvolusi *depthwise* memproses tiap kanal, lalu agregasi spasial SE menghasilkan nilai masukan untuk pengali kanal. Pengali tersebut diperoleh dari reduksi, aktivasi SiLU, ekspansi, dan sigmoid; peta fitur sebelum proyeksi merupakan hasil perkalian peta *depthwise* dengan pengalinya. Lembar kerja perlu menghubungkan setiap peta hasil ke peta masukan melalui referensi sel, sehingga tidak ada angka antara yang ditentukan ulang secara terpisah hanya agar hasil akhirnya cocok. Rasio ekspansi dan jumlah kanal contoh adalah penyederhanaan ilustratif, bukan pengganti konfigurasi B4.

#### 4.9.1.4 Proyeksi, Residual, dan Konvolusi Akhir

Proyeksi 1 × 1 menggabungkan kanal keluaran SE, kemudian normalisasi tanpa aktivasi menghasilkan cabang MBConv. Jika bentuk masukan dan keluaran contoh sama, cabang tersebut dapat dijumlahkan dengan masukan blok melalui residual. Pada mode pelatihan, faktor *stochastic depth* mengikuti realisasi *mask* dan peluang dipertahankan yang telah ditetapkan. Konvolusi akhir, normalisasi, dan SiLU kemudian menghasilkan peta fitur untuk agregasi. Tabel manualisasi akan menunjukkan kedua suku penjumlahan residual secara terpisah agar jalur identitas tidak tertukar dengan cabang transformasi.

#### 4.9.1.5 Agregasi, *Dropout*, dan Kepala Klasifikasi

Rerata tiap kanal peta akhir menjadi komponen vektor fitur. Setelah *flatten*, realisasi *mask dropout* pelatihan diterapkan dengan skala yang sesuai peluang dipertahankan. Kepala linear mengalikan komponen fitur dengan bobot dan menambah bias untuk memperoleh satu *logit*. Untuk menjamin keterlacakan, *logit* pada tabel harus dapat dihitung ulang langsung dari rerata kanal, *mask*, bobot, dan bias yang tertulis pada lembar kerja. Probabilitas sigmoid tidak dimasukkan di antara kepala dan BCE berbasis *logit*.

#### 4.9.1.6 Fungsi Objektif BCE

Dengan label ilustratif $y\in\{0,1\}$, BCE dihitung dari *logit* yang diperoleh pada §4.9.1.5. Lembar kerja menampilkan nilai sigmoid untuk memahami probabilitas, kemudian menghitung BCE dan membandingkannya dengan bentuk berbasis *logit*. Kesamaan kedua bentuk pada presisi yang memadai digunakan sebagai pemeriksaan aritmetika, bukan sebagai dua fungsi objektif berbeda. Tidak ada *loss* entropi domain, *loss* label semu, atau penjumlahan beberapa *loss* seperti pada penelitian yang memakai arsitektur domain generalization; penelitian ini menggunakan satu objektif BCE.

### 4.9.2 Propagasi Mundur

#### 4.9.2.1 Gradien Kepala dan Agregasi

Turunan BCE terhadap *logit* menjadi titik awal. Gradien bobot dan bias kepala dihitung dari fitur sesudah *dropout*, lalu gradien fitur ditelusuri kembali melalui *mask* yang sama. Dari rerata spasial, gradien dibagikan ke setiap lokasi peta fitur sebelum konvolusi akhir. Lembar kerja menampilkan nilai antara secara cukup rinci agar gradien yang nol akibat *mask* tidak disalahartikan sebagai gradien nol pada semua cabang sebelumnya.

#### 4.9.2.2 Gradien MBConv dan Normalisasi

Propagasi dari konvolusi akhir melewati residual dan proyeksi ke hasil SE. Pada SE, turunan kontribusi langsung dan turunan melalui pembentukan pengali kanal ditambahkan. Pada residual, gradien jalur identitas dan cabang transformasi juga ditambahkan pada masukan blok. Turunan normalisasi mempertimbangkan ketergantungan rerata dan varians terhadap semua posisi kanal; penggunaan turunan seolah rerata/varians adalah konstanta dapat menghasilkan angka yang keliru. Setelah ekspansi dan konvolusi awal, contoh memperlihatkan sekurang-kurangnya satu gradien kernel awal dan gradien masukan untuk memastikan jalur propagasi telah lengkap.

### 4.9.3 Pembaruan Bobot

Satu parameter yang dapat dilatih dipilih dari contoh propagasi mundur. Gradiennya dipakai untuk menghitung momen pertama, momen kedua, koreksi bias, dan nilai parameter setelah satu langkah Adam ([Kingma dan Ba, 2015](https://arxiv.org/abs/1412.6980)). Nilai *learning rate*, koefisien momen, dan konstanta stabilisasi dinyatakan pada lembar kerja; nilai contoh tidak diperlakukan sebagai hiperparameter optimal penelitian. Pembaruan dilakukan setelah seluruh gradien pada keadaan propagasi maju yang sama dihitung, bukan dengan memperbarui satu bobot di tengah perhitungan gradien bobot lain.

### 4.9.4 Prediksi Label

Prediksi contoh dihitung dari *logit* model pada mode inferensi. Sigmoid memetakan *logit* menjadi probabilitas kelas laki-laki, kemudian ambang 0,5 menghasilkan label 0 atau 1. Mode inferensi menonaktifkan *dropout* dan *stochastic depth* acak, serta memakai statistik normalisasi tersimpan. Karena itu, angka prediksi inferensi tidak boleh begitu saja disamakan dengan angka *logit* yang dihitung untuk satu realisasi pelatihan pada §4.9.1. Bila contoh menggunakan peta fitur pelatihan sebagai masukan tetap ke kepala inferensi lokal, keterbatasan itu harus disebutkan dengan jelas dan tidak diberi judul seolah seluruh jaringan dihitung ulang.

### 4.9.5 Evaluasi

#### 4.9.5.1 Matriks Kebingungan

Sejumlah label acuan dan skor probabilitas sintetis disiapkan secara terpisah dari satu contoh jaringan agar keempat kemungkinan TP, FP, FN, dan TN dapat diperlihatkan. Untuk setiap sampel, prediksi ditentukan terlebih dahulu oleh ambang 0,5. Matriks kebingungan kemudian dihitung dengan baris sebagai label acuan dan kolom sebagai prediksi. Jumlah tiap sel harus sama dengan hitungan langsung dari tabel sampel; contoh ini tidak mewakili skor E1–E4.

#### 4.9.5.2 *Accuracy* dan *Balanced Accuracy*

*Accuracy* dihitung sebagai $(TP+TN)/(TP+TN+FP+FN)$, sedangkan *balanced accuracy* adalah setengah jumlah $TP/(TP+FN)$ dan $TN/(TN+FP)$. Keduanya ditampilkan agar perbedaan bobot kelas pada metrik utama dan metrik keseluruhan tampak dari hitungan yang sama. Penyebut nol diberi penanda tidak terdefinisi, bukan diisi angka nol tanpa penjelasan.

#### 4.9.5.3 *Precision*, *Recall*, Spesifisitas, dan F1-*Score*

*Precision* dihitung sebagai $TP/(TP+FP)$, *recall* sebagai $TP/(TP+FN)$, spesifisitas sebagai $TN/(TN+FP)$, dan F1-*score* sebagai $2TP/(2TP+FP+FN)$. Nilai-nilai tersebut harus berasal dari matriks kebingungan yang sama. Penyebut nol diperiksa secara eksplisit agar hasil contoh tidak menyamarkan keadaan metrik yang tidak terdefinisi. Pemilihan laki-laki sebagai kelas positif dijaga tetap pada seluruh perhitungan.

#### 4.9.5.4 AUC-ROC

AUC-ROC dihitung dari skor probabilitas sebelum ambang diterapkan. Contoh lembar kerja dapat menampilkan urutan skor, titik pada kurva ROC, dan luas trapesium atau peringkat pasangan positif–negatif yang memberi nilai setara. Angka AUC tidak dihitung dari label prediksi biner saja. Jika tidak ada salah satu kelas pada himpunan contoh, AUC dinyatakan tidak terdefinisi. Perhitungan ini melengkapi metrik berbasis satu ambang, tetapi tidak menggantikan *balanced accuracy* sebagai metrik utama penelitian.

### 4.9.6 Visualisasi Grad-CAM

Contoh Grad-CAM memakai peta fitur kecil dan skor kelas target yang dihitung dalam keadaan inferensi, atau menyatakan secara eksplisit bila hanya kepala inferensi lokal yang dihitung pada peta fitur tetap. Untuk tiap kanal, gradien skor kelas pada lokasi spasial dirata-ratakan menjadi bobot kanal; kombinasi berbobot melewati ReLU sebelum dinormalisasi untuk tampilan. Lembar kerja harus memperlihatkan skor target, gradien spasial, bobot kanal, peta sebelum ReLU, dan peta sesudah ReLU agar setiap nilai dapat ditelusuri. Gradien BCE tidak menggantikan gradien skor target. Koordinat bernilai besar pada grid sintetis bukan lokasi anatomis dan tidak boleh dipakai untuk menarik kesimpulan biologis.
