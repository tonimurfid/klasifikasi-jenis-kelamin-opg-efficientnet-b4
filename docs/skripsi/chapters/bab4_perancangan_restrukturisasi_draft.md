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

Pada akhir seleksi, setiap citra yang digunakan perlu dapat ditelusuri melalui identitas berkas, asal institusi, label metadata, keputusan kelayakan, dan penempatan bagian data. Pemeriksaan kelayakan citra mencakup kesesuaian sebagai radiograf panoramik, ketercakupan anatomi, keterbacaan, serta gangguan teknis yang dapat menghalangi penilaian citra. Temuan yang meragukan tidak disamakan dengan keputusan eksklusi otomatis. Ketentuan ini penting karena variasi klinis gigi dewasa dapat muncul secara alami, sedangkan mutu teknis yang buruk dapat mengubah karakter masukan model. Peninjauan mutu dilakukan sebelum pembagian dibekukan dan tidak memakai hasil prediksi ataupun peta aktivasi untuk memutuskan apakah suatu berkas dipertahankan.

### 4.1.3 Praproses Citra

Setiap citra yang dipertahankan disiapkan menjadi masukan tiga kanal berukuran 380 × 380 piksel. Pemeriksaan orientasi, penambahan *padding* simetris, perubahan ukuran, replikasi intensitas *grayscale*, dan normalisasi mengikuti aturan yang sama pada kedua sumber. Penambahan *padding* ditujukan untuk mempertahankan cakupan anatomi tanpa pemotongan pusat secara otomatis. Aturan interpolasi, intensitas *padding*, dan statistik normalisasi yang sesuai bobot pralatih ditetapkan sebelum model pembanding dikembangkan. Seluruh transformasi diterapkan pada masukan model; berkas citra asal tetap dipertahankan untuk penelusuran.

Transformasi baku bobot EfficientNet-B4 di Torchvision menggunakan perubahan ukuran yang diikuti pemotongan pusat. Penelitian ini memilih *padding* simetris sebelum perubahan ukuran agar tepi radiograf panoramik tidak terpotong hanya karena rasio aspek citra berbeda. Dengan demikian, penggunaan bobot pralatih tidak berarti seluruh transformasi bawaan disalin tanpa perubahan ([Torchvision, tanpa tahun](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b4.html)). Nilai piksel setelah replikasi kanal harus mengikuti skala dan normalisasi yang sesuai dengan bobot tersebut; statistiknya tidak dihitung dari bagian uji. Teks, bingkai, atau penanda nonanatomi yang mungkin terbawa dari proses akuisisi juga perlu diperiksa sebagai potensi *shortcut* sehingga perhatian model tidak keliru dianggap selalu tertuju pada anatomi.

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

Rasio 70:15:15 adalah sasaran pembagian, bukan jaminan setiap kelas mempunyai pecahan persis sama karena satu kelompok terkait harus ditempatkan utuh. Stratifikasi membantu mempertahankan proporsi label di dalam tiap sumber, sementara pengelompokan mengurangi risiko citra yang sama atau hampir sama muncul di kedua sisi evaluasi. Pembagian ini tidak dapat dianggap sebagai pemisahan pasien penuh bila identitas pasien tidak tersedia atau belum dapat diverifikasi. Manifest pembagian dibekukan sebelum percobaan model; *seed* pelatihan yang berbeda mengubah proses optimisasi, bukan keanggotaan bagian uji.

### 4.2.3 Arsitektur EfficientNet-B4 untuk Klasifikasi Biner

EfficientNet-B4 dipakai dengan inisialisasi bobot pralatih dan penyesuaian kepala klasifikasi menjadi satu *logit*. Model ini mempertahankan rangkaian konvolusi awal, blok MBConv, konvolusi akhir, serta agregasi fitur, sedangkan kepala akhirnya disesuaikan untuk dua label penelitian. Penyesuaian kepala bukan rancangan arsitektur baru. Seluruh parameter jaringan dan kepala direncanakan menerima pembaruan selama *fine-tuning*. Pemilihan B4 dan prinsip penskalaan kedalaman, lebar, serta resolusi mengacu pada [Tan dan Le (2019)](https://proceedings.mlr.press/v97/tan19a.html); detail modul dan kepala mengacu pada [implementasi resmi Torchvision](https://docs.pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html).

**Tabel 4.4 Pemetaan Tahap EfficientNet-B4 untuk Masukan 380 × 380**

| Tahap | Operasi utama | Rasio ekspansi | Kernel | *Stride* blok pertama | Pengulangan | Keluaran C × H × W |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Masukan | Tensor citra | — | — | — | — | 3 × 380 × 380 |
| Konvolusi awal | Konvolusi, BN, SiLU | — | 3 × 3 | 2 | 1 | 48 × 190 × 190 |
| Kelompok 1 | MBConv | 1 | 3 × 3 | 1 | 2 | 24 × 190 × 190 |
| Kelompok 2 | MBConv | 6 | 3 × 3 | 2 | 4 | 32 × 95 × 95 |
| Kelompok 3 | MBConv | 6 | 5 × 5 | 2 | 4 | 56 × 48 × 48 |
| Kelompok 4 | MBConv | 6 | 3 × 3 | 2 | 6 | 112 × 24 × 24 |
| Kelompok 5 | MBConv | 6 | 5 × 5 | 1 | 6 | 160 × 24 × 24 |
| Kelompok 6 | MBConv | 6 | 5 × 5 | 2 | 8 | 272 × 12 × 12 |
| Kelompok 7 | MBConv | 6 | 3 × 3 | 1 | 2 | 448 × 12 × 12 |
| Konvolusi akhir | Konvolusi, BN, SiLU | — | 1 × 1 | 1 | 1 | 1.792 × 12 × 12 |
| Agregasi dan kepala | *Pooling*, *flatten*, *dropout*, linear | — | — | — | — | Vektor 1.792 → satu *logit* |

**Tabel 4.4** menunjukkan keluaran setelah seluruh blok dalam satu kelompok; *stride* pada tabel berlaku untuk blok pertamanya, sedangkan blok berikutnya mempertahankan resolusi kelompok. Jumlah pengulangan 2, 4, 4, 6, 6, 8, dan 2 menunjukkan 32 blok MBConv keseluruhan. Kanal tiap kelompok merupakan hasil penskalaan lebar B4, sementara jumlah ulangannya mengikuti penskalaan kedalaman. Rasio ekspansi satu pada kelompok pertama berarti konvolusi ekspansi tambahan dapat dilewati. Residual hanya berlaku pada blok yang *stride*-nya satu dan jumlah kanal masuk sama dengan jumlah kanal keluar. Angka bentuk tensor ini adalah spesifikasi rancangan yang perlu diverifikasi terhadap versi Torchvision saat implementasi, bukan hasil pelatihan.

Kepala mengikuti urutan *adaptive average pooling*, *flatten*, *dropout*, lalu pemetaan linear. Probabilitas *dropout* 0,4 dipertimbangkan sebagai titik awal sesuai konfigurasi B4, bukan hasil pencarian pada data penelitian. Dimensi linear akhir diganti menjadi satu *logit*; bobot lapisan pengganti diinisialisasi untuk tugas ini, sedangkan ekstraktor fitur memulai dari bobot pralatih. Sigmoid tidak diletakkan sebelum fungsi objektif BCE yang menerima *logit*; sigmoid diterapkan saat probabilitas diperlukan untuk prediksi dan evaluasi. Identitas bobot pralatih, versi Torchvision, dan kompatibilitas transformasi dicatat ketika model benar-benar dijalankan agar rancangan dapat direproduksi.

## 4.3 Propagasi Maju Model

Propagasi maju memetakan citra $x$ menjadi satu *logit* $z=f_{\theta}(x)$. Setelah konvolusi awal, setiap kelompok MBConv memproses peta fitur dengan kombinasi ekspansi kanal bila diperlukan, konvolusi *depthwise*, normalisasi, aktivasi SiLU, pembobotan kanal melalui *squeeze-and-excitation* (SE), dan proyeksi. Pada blok yang *stride*-nya satu dan jumlah kanal masukan sama dengan keluaran, keluaran cabang tersebut dijumlahkan dengan masukan melalui sambungan residual. Ketika bentuk berubah, penjumlahan identitas tidak dilakukan. Uraian ini mengikuti susunan [MBConv dalam Torchvision](https://docs.pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html) dan menjelaskan alur komputasi, bukan hasil dari citra penelitian.

Pada tahap akhir, konvolusi menghasilkan peta fitur spasial yang diringkas dengan *adaptive average pooling* menjadi satu nilai per kanal. Setelah *flatten* dan *dropout* pada mode pelatihan, kepala linear menghasilkan $z$. Bila label acuan $y\in\{0,1\}$ tersedia, fungsi objektif BCE berbasis *logit* dihitung tanpa pembobotan kelas. Dalam bentuk matematis untuk satu sampel, $L(z,y)=\log(1+e^z)-yz$; implementasi yang dipakai harus menggunakan bentuk stabil secara numerik seperti [BCEWithLogitsLoss](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html). Bentuk probabilitas $p=1/(1+e^{-z})$ dipakai untuk interpretasi keluaran, tetapi tidak dimasukkan lagi melalui sigmoid sebelum BCE berbasis *logit*. Alur konseptual ini akan dijabarkan dengan contoh angka kecil pada §4.9 setelah lembar perhitungan diperiksa.

Secara umum, konvolusi pada lokasi $(i,j)$ menjumlahkan hasil kali elemen jendela masukan dengan bobot kernel. Konvolusi biasa menggabungkan kanal masukan, sedangkan konvolusi *depthwise* menggunakan satu kernel spasial untuk setiap kanal secara terpisah. Normalisasi *batch* selanjutnya menstandarkan aktivasi per kanal dan menerapkan parameter skala serta geser, lalu SiLU memberikan transformasi nonlinear $\operatorname{SiLU}(u)=u\sigma(u)$. Dalam MBConv, proyeksi akhir tidak diikuti SiLU agar keluaran cabang dapat dijumlahkan dengan jalur identitas tanpa aktivasi tambahan. Urutan ini penting: membalik posisi SE, proyeksi, atau residual akan mengubah fungsi yang dihitung oleh blok dan tidak lagi cocok dengan konfigurasi pada **Tabel 4.4**.

Untuk peta fitur $D\in\mathbb{R}^{C\times H\times W}$, SE mula-mula meringkas setiap kanal menjadi $s_c=(HW)^{-1}\sum_{i,j}D_{cij}$. Ringkasan itu melalui pemetaan reduksi, SiLU, pemetaan ekspansi, lalu sigmoid untuk menghasilkan bobot kanal $g_c$; keluarannya ialah $T_{cij}=D_{cij}g_c$. Jika bentuk mengizinkan residual, keluaran blok saat pelatihan dapat ditulis $R=X+M F(X)/q$, dengan $F$ cabang MBConv, $M\in\{0,1\}$ *mask stochastic depth*, dan $q$ peluang cabang dipertahankan. Pada evaluasi, cabang digunakan tanpa pengacakan. Rumus $M/q$ menyatakan penskalaan pada contoh dan berlaku saat blok memang mempunyai residual; ia tidak ditempelkan pada blok yang mengubah ukuran atau jumlah kanal.

Peta fitur akhir $A\in\mathbb{R}^{C\times H\times W}$ menjadi vektor $h_c=(HW)^{-1}\sum_{i,j}A_{cij}$. Pada pelatihan, *dropout* mengalikan fitur dengan *mask* dan membaginya dengan peluang dipertahankan, sedangkan pada evaluasi vektor diteruskan tanpa pengacakan. Kepala menghasilkan $z=\sum_c w_ch'_c+b$. Untuk satu *batch*, fungsi objektif dihitung sebagai rerata BCE setiap sampel sesuai pengaturan reduksi yang dipakai. Karena itu, angka gradien contoh satu sampel pada §4.9 tidak boleh langsung dianggap sama dengan gradien satu *batch* nyata berisi banyak citra.

Pemisahan jalur setelah *logit* diperjelas pada **Gambar 4.2**. Jalur pelatihan menggunakan label acuan untuk menghitung BCE dan gradien, sedangkan jalur prediksi mengubah *logit* menjadi probabilitas dan kelas dengan ambang tetap. Pada saat model dievaluasi, bobot tidak diperbarui; ketika Grad-CAM dibuat, gradien skor kelas boleh dihitung untuk visualisasi tanpa memanggil langkah pengoptimasi. Ketiga penggunaan keluaran model ini memiliki tujuan berbeda dan tidak boleh dicampur. Khususnya, probabilitas hasil sigmoid pada jalur prediksi tidak dimasukkan kembali ke BCE berbasis *logit*.

```mermaid
flowchart TD
    X[Tensor OPG 3 x 380 x 380] --> F[Konvolusi awal dan tujuh kelompok MBConv]
    F --> H[Konvolusi akhir, agregasi, dan kepala linear]
    H --> Z[Satu logit]
    Z --> L[BCE berbasis logit pada pelatihan]
    Y[Label acuan] --> L
    L --> O[Gradien dan pembaruan bobot]
    Z --> P[Sigmoid pada prediksi]
    P --> T[Ambang 0,5 dan kelas prediksi]
    Z --> G[Gradien skor kelas untuk Grad-CAM]
    H --> G
    G --> M[Peta aktivasi tanpa pembaruan bobot]
```

**Gambar 4.2 Pemisahan Jalur Pelatihan, Prediksi, dan Visualisasi Grad-CAM**

## 4.4 Propagasi Mundur Model

Propagasi mundur dimulai dari turunan fungsi objektif terhadap *logit*. Untuk BCE berbasis *logit*, turunan satu sampel adalah $\partial L/\partial z=\sigma(z)-y$. Gradien ini melewati kepala linear dan, bila pada mode pelatihan, melewati realisasi *dropout* yang sama dengan propagasi maju. Dari keluaran agregasi, gradien dibagi ke lokasi spasial yang berkontribusi terhadap rerata. Gradien kemudian merambat melalui SiLU, normalisasi, proyeksi, pembobotan SE, konvolusi *depthwise*, ekspansi, dan konvolusi awal. Parameter yang dapat dilatih pada setiap tahap menerima akumulasi gradien sesuai aturan rantai.

Pada MBConv dengan residual, gradien keluaran memiliki dua jalur menuju masukan: jalur identitas dan jalur cabang transformasi. Pada SE, gradien juga melalui dua jalur, yaitu perkalian langsung terhadap peta fitur serta pengaruh peta fitur terhadap nilai pengali kanal. Keduanya harus dijumlahkan; mengabaikan salah satu jalur akan menghasilkan turunan yang tidak sesuai dengan model. Normalisasi pada mode pelatihan mempunyai ketergantungan antarposisi karena rerata dan varians dihitung dari himpunan aktivasi kanal. Oleh karena itu, contoh numerik pada §4.9 akan mempertahankan *mask* acak dan statistik pelatihan yang sama saat nilai gradien diperiksa. Masukan citra dapat mempunyai gradien untuk menelusuri propagasi, tetapi piksel citra bukan parameter yang diperbarui oleh pengoptimasi penelitian.

Untuk kepala $z=w^\top h'+b$, bila $\delta_z=\partial L/\partial z$ maka $\partial L/\partial w_c=\delta_z h'_c$, $\partial L/\partial b=\delta_z$, dan $\partial L/\partial h'_c=\delta_z w_c$. Gradien melalui *dropout* memakai *mask* dari propagasi maju yang sama; melalui *average pooling*, setiap lokasi pada kanal $c$ menerima bagian $\partial L/\partial h_c$ sebesar $1/(HW)$. Pada residual $R=X+MF(X)/q$, gradien terhadap $X$ adalah jumlah kontribusi langsung dari identitas dan kontribusi turunan $F$. Karena itu, jalur identitas menjaga aliran gradien tetapi tidak berarti gradien cabang dapat diabaikan. Ketika $M=0$ pada pelatihan, cabang tersebut tidak menerima gradien dari sampel itu; pada evaluasi *stochastic depth* tidak mengacak cabang.

Untuk pembobotan SE $T_{cij}=D_{cij}g_c(D)$, turunan terhadap $D$ memuat suku langsung $g_c$ dan suku tidak langsung dari perubahan $g_c$ melalui rerata spasial serta kedua pemetaan SE. Demikian pula pada BN mode pelatihan, setiap aktivasi ikut memengaruhi rerata dan varians kanal; memakai turunan sederhana $\gamma/\sqrt{v+\varepsilon}$ sambil membekukan statistik hanya cocok untuk keadaan statistik yang memang tetap, bukan BN pelatihan. Pada implementasi B4, diferensiasi otomatis menghitung seluruh jalur sesuai grafik komputasi. Manualisasi ringkas memperlihatkan numerik sampai kepala dan agregasi serta memberi persamaan jalur lebih awal tanpa mengklaim telah mengalikan seluruh matriks Jacobian B4.

## 4.5 Perancangan Pelatihan Model

Pelatihan dilakukan terpisah untuk sumber FKG UB dan IIUM, masing-masing dengan konfigurasi *baseline* dan hasil penyesuaian hiperparameter. Bobot awal pralatih, arsitektur, praproses, aturan augmentasi, serta pembagian data dibuat sebanding di kedua sumber. Pengoptimasi yang direncanakan adalah Adam; fungsi objektifnya BCE tanpa pembobotan kelas. Pelatihan menggunakan data latih dari sumber terkait, sedangkan data validasi sumber dipakai untuk pemilihan *checkpoint* dan konfigurasi. Data uji kedua sumber tetap tertutup hingga seluruh keputusan pengembangan selesai. GPU NVIDIA L40 tersedia untuk pelatihan, tetapi batas komputasi dan nilai operasional belum menjadi hasil eksperimen.

Sebelum *baseline* dijalankan, satu uji teknis menggunakan bagian latih memeriksa bahwa citra dapat dibaca, dimensi dan label benar, satu langkah propagasi maju–mundur berjalan, serta kapasitas memori cukup. Ukuran *batch* awal 16 dapat diperiksa bersama 8 dan 32; hasil uji perangkat menetapkan satu ukuran bersama bagi kedua sumber, bukan memilih ukuran yang menguntungkan pada data uji. *Automatic mixed precision* dapat diuji untuk efisiensi bila stabil pada perangkat dan pustaka yang dipakai ([PyTorch, tanpa tahun](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)). Keputusan itu, bersama urutan augmentasi dan perlakuan saat pelatihan terhenti, harus dibekukan sebelum percobaan pembanding sehingga perubahan operasional tidak tersembunyi sebagai hasil tuning.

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

Alur pemilihan terdiri dari dua tingkat. Di dalam satu percobaan, setiap *epoch* menghasilkan *checkpoint* kandidat; yang dipertahankan ialah *checkpoint* dengan *balanced accuracy* validasi tertinggi. Jika nilai utama seri, BCE validasi yang lebih rendah didahulukan; jika masih seri, *epoch* lebih awal dipilih. Di antara empat kombinasi *learning rate* dan *weight decay* pada **Tabel 4.5**, masing-masing dijalankan dari inisialisasi pralatih dengan *seed* pencarian yang sama. Konfigurasi yang dipilih adalah konfigurasi milik *checkpoint* terbaik menurut aturan validasi tadi; seri antar-konfigurasi dipecahkan terlebih dahulu oleh BCE validasi, lalu urutan kandidat yang dibekukan. Penghentian dini membaca perkembangan validasi, bukan data uji. Nilai *batch*, batas *epoch*, dan *patience* pada tabel masih rancangan awal sehingga belum boleh dilaporkan sebagai setelan yang telah terbukti optimal.

Sesudah konfigurasi dipilih per sumber, *baseline* dan konfigurasi terpilih direncanakan dilatih dari inisialisasi pralatih pada tiga *seed* final 1103, 2207, dan 3301 di pembagian yang sama. Penetapan *seed* dilakukan sebelum hasil model diketahui dan diterapkan pula pada urutan data, augmentasi, serta komponen acak jaringan dalam tiap run. Jika hasil pencarian memilih parameter yang identik dengan *baseline*, dua run yang identik tidak boleh disajikan sebagai metode berbeda atau sebagai bukti peningkatan. Dua sumber, dua konfigurasi, dan tiga *seed* menghasilkan rencana 12 pelatihan final dan 24 evaluasi skenario; angka ini adalah rencana, bukan jumlah pelatihan yang sudah berhasil dilakukan. Hasil pengukuran durasi, memori, kurva pelatihan, dan skor tetap menjadi materi Bab V–VI.

Pada setiap *run* final, keadaan acak yang berkaitan dengan inisialisasi kepala, pengacakan urutan data, dan augmentasi dibuat terikat pada *seed* run tersebut. Bobot pralatih dan keanggotaan bagian data tetap, sehingga perbedaan hasil antarrun merefleksikan variasi pelatihan dalam rancangan ini. Pencatatan harus mencakup konfigurasi, *seed*, *epoch checkpoint*, skor validasi, serta sebab run gagal apabila ada. Percobaan yang gagal karena masalah komputasi tidak diberi skor nol dan tidak boleh diam-diam diganti hanya pada konfigurasi yang menguntungkan. Prosedur pemulihan atau pengulangan run harus seragam serta diputuskan sebelum hasil uji dibuka.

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

Satu baris keluaran prediksi mencatat identitas citra, sumber uji, label acuan, identitas *checkpoint*, konfigurasi, *seed*, *logit*, probabilitas, dan kelas prediksi. Dari baris-baris tersebut, matriks kebingungan serta metrik dihitung ulang untuk setiap E1–E4 secara terpisah. Penyimpanan *logit* dan probabilitas memungkinkan verifikasi penerapan sigmoid dan ambang yang konsisten. Pada pasangan internal–lintas sumber, hanya prediksi bagian uji yang dibandingkan; data latih atau validasi sumber tujuan tidak dipakai untuk mengalibrasi ambang atau menyesuaikan statistik normalisasi. Prosedur ini membuat evaluasi lintas sumber benar-benar menguji *checkpoint* yang dikembangkan tanpa melihat label tujuan.

## 4.7 Perancangan Evaluasi

Evaluasi menggunakan *balanced accuracy* sebagai metrik utama karena rerata sensitivitas dan spesifisitas memberikan kontribusi pada kedua kelas meskipun jumlah citranya berbeda. *Accuracy*, *precision*, *recall* atau sensitivitas, spesifisitas, F1-*score*, AUC-ROC, serta matriks kebingungan menjadi ukuran pelengkap. Baris matriks kebingungan menunjukkan label acuan, kolom menunjukkan prediksi, dan laki-laki berkode 1 menjadi kelas positif. Metrik berbasis label menggunakan ambang tetap 0,5, sedangkan AUC-ROC menggunakan skor probabilitas sebelum diambangkan. Jumlah data uji per kelas dilaporkan agar metrik dapat dibaca bersama dukungannya.

**Tabel 4.7 Rancangan Pencatatan Keluaran Evaluasi**

| Identitas skenario | Konfigurasi dan *seed* | Jumlah uji per kelas | Metrik utama | Metrik pelengkap |
| --- | --- | --- | --- | --- |
| E1, E2, E3, atau E4 | *Baseline* atau terpilih; *seed* final | Perempuan dan laki-laki | *Balanced accuracy* | *Accuracy*, *precision*, *recall*, spesifisitas, F1, AUC-ROC, TP, FP, FN, TN |

Untuk tiap konfigurasi dan *seed* yang sama, selisih *balanced accuracy* E1–E2 dan E3–E4 menunjukkan perubahan dari uji internal ke uji lintas sumber. Nilai tiap skenario dan selisih berpasangan diringkas dengan rerata serta simpangan baku tiga *seed*. Ringkasan itu menggambarkan variasi pelatihan pada satu pembagian data, bukan ketidakpastian seluruh kemungkinan sampel atau bukti signifikansi statistik. Perbandingan konfigurasi *baseline* dan hasil penyesuaian juga bersifat deskriptif. Jika penyebut suatu metrik nol atau salah satu kelas tidak terwakili, nilai yang tidak terdefinisi diberi tanda NA disertai sebabnya, bukan diam-diam dianggap nol.

Dengan kelas positif laki-laki, $TP$ berarti citra berlabel 1 diprediksi 1; $FN$ berlabel 1 diprediksi 0; $FP$ berlabel 0 diprediksi 1; dan $TN$ berlabel 0 diprediksi 0. Dari empat hitungan itu diperoleh $\mathrm{accuracy}=(TP+TN)/N$, sensitivitas $=TP/(TP+FN)$, spesifisitas $=TN/(TN+FP)$, dan *balanced accuracy* $=(\text{sensitivitas}+\text{spesifisitas})/2$. *Precision* dihitung sebagai $TP/(TP+FP)$ dan F1 langsung sebagai $2TP/(2TP+FP+FN)$. Penulisan F1 dalam bentuk hitungan membantu membedakan nilai nol yang sah dari keadaan penyebut nol. AUC-ROC menggunakan seluruh skor probabilitas dan mencerminkan pemeringkatan pasangan kelas, sehingga tidak dihitung dari satu matriks kebingungan pada ambang 0,5. Contoh angka dan penanganan penyebut nol ditunjukkan pada §4.9.5.

Besaran penurunan lintas sumber ditulis eksplisit sebagai $\Delta_{\mathrm{FKG}}=\mathrm{BA}(E1)-\mathrm{BA}(E2)$ dan $\Delta_{\mathrm{IIUM}}=\mathrm{BA}(E3)-\mathrm{BA}(E4)$ untuk konfigurasi serta *seed* yang sama. Nilai positif menyatakan metrik internal lebih tinggi, bukan besaran pengaruh kausal perangkat. Pembandingan dua konfigurasi juga dibuat pada bagian uji dan *seed* yang sama, sehingga perubahan angka tidak tertukar dengan perubahan himpunan pengujian. Selain skor agregat, perbedaan jenis kesalahan FN dan FP dicatat; pada uji FKG UB yang terdiri atas 47 citra, perubahan satu atau dua prediksi dapat menggeser metrik secara nyata. Oleh sebab itu, dukungan kelas dan hitungan mentah selalu disajikan di samping rerata.

## 4.8 Perancangan Visualisasi Grad-CAM

Grad-CAM digunakan untuk menampilkan wilayah peta fitur yang berkaitan dengan skor kelas target pada lapisan konvolusional terakhir yang masih mempertahankan informasi spasial. Gradien skor kelas terhadap peta fitur dirata-ratakan per kanal untuk memperoleh bobot, kemudian kombinasi tertimbangnya diproses dengan ReLU dan dipetakan ke ukuran citra. Skor target pada kepala satu *logit* adalah $z$ untuk kelas laki-laki dan $-z$ untuk kelas perempuan. Gradien yang dipakai untuk Grad-CAM adalah gradien skor kelas, bukan gradien BCE pelatihan; tidak ada pembaruan bobot ketika visualisasi dihitung ([Selvaraju et al., 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)).

Sesudah bagian uji ditetapkan tetapi sebelum prediksi dilihat, dari masing-masing sumber dipilih dua citra perempuan dan dua citra laki-laki dengan urutan deterministik berdasarkan SHA-256 identitas sumber dan citra. Delapan citra unik itu telah ditetapkan sebelum pelatihan dan tetap sama untuk perbandingan kedua model dan dua konfigurasi, memakai *seed* pelatihan pertama yang telah ditentukan. Kelas target mengikuti label acuan, sehingga pada citra yang salah diklasifikasikan peta tidak otomatis menjadi penjelasan kelas prediksi. Lapisan target, interpolasi, rentang warna, transparansi *overlay*, dan penempatan ulang ke citra praproses ditetapkan secara konsisten saat implementasi. Tanpa anotasi anatomis dan penilaian pakar, peta Grad-CAM bukan bukti lokasi biologis penentu jenis kelamin maupun penjelasan kausal perbedaan perangkat.

Untuk peta aktivasi target $A^k$ pada kanal $k$ dan skor kelas target $s$, bobot Grad-CAM adalah $\alpha_k=(HW)^{-1}\sum_{i,j}\partial s/\partial A^k_{ij}$. Peta kasar diperoleh dari $\operatorname{ReLU}(\sum_k\alpha_kA^k)$ lalu diinterpolasi ke ukuran masukan dan dinormalisasi untuk ditampilkan. Model berada pada mode evaluasi agar perilaku *dropout*, *stochastic depth*, dan BN sesuai inferensi, tetapi pencatatan gradien diaktifkan khusus untuk menghitung peta; tidak dilakukan langkah Adam. Kelas target dan skor yang digunakan harus disebutkan pada setiap gambar, terutama ketika model salah memprediksi. Citra hasil praproses, peta, dan *overlay* ditampilkan bersama label acuan, prediksi, probabilitas, sumber, konfigurasi, serta *seed*. Intensitas peta yang tinggi hanya menunjukkan atribusi metode tersebut pada contoh tertentu. Area nonanatomi yang terang perlu dilaporkan sebagai indikasi yang harus diperiksa, bukan ditafsirkan sebagai struktur penentu jenis kelamin.

## 4.9 Manualisasi

Manualisasi menggunakan contoh sintetis yang sengaja kecil agar aliran perhitungan dapat diikuti tanpa menyalin seluruh arsitektur EfficientNet-B4 ke lembar kerja. Masukan contoh berupa satu kanal $5\times5$; satu blok MBConv ilustratif memuat ekspansi menjadi dua kanal, konvolusi *depthwise* berkernel $5\times5$, SE, proyeksi, dan residual. Jumlah kanal, ukuran, serta *stride* contoh disederhanakan dan tidak diklaim sama dengan setiap tahap B4. Semua bobot, *mask*, dan label pada contoh ditetapkan untuk ilustrasi, bukan diambil dari model yang telah dilatih. Sesudah itu, dua kanal fitur diproses oleh agregasi, *dropout*, kepala satu *logit*, dan BCE. Lembar kerja menampilkan nama setiap lapisan, rumus, hasil contoh, serta tautan ke sel rumusnya. Propagasi mundur numerik sengaja dibatasi pada kepala klasifikasi, agregasi, dan satu langkah Adam; mekanisme gradien bagian awal dijelaskan secara konseptual pada §4.4. Contoh ini bukan radiograf penelitian, bobot pralatih, maupun skor E1–E4, dan tidak menyatakan bahwa semua blok EfficientNet-B4 dihitung numerik.

Urutan contoh adalah masukan sintetis → konvolusi awal 3 × 3, BN, SiLU → ekspansi 1 × 1, BN, SiLU → *depthwise* 5 × 5, BN, SiLU → SE → proyeksi 1 × 1 dan BN linear → residual → konvolusi akhir 1 × 1, BN, SiLU → agregasi rerata → *dropout* → kepala linear → BCE. Susunan jenis operasi ini sengaja mengikuti satu jalur perwakilan B4 pada **Tabel 4.4**, tetapi ukuran tetap 5 × 5 karena *stride* contoh dibuat satu. BN pada contoh memakai statistik 25 lokasi per kanal dalam satu sampel agar aritmetika dapat diikuti; pada pelatihan B4 nyata, BN menghitung statistik aktivasi sesuai bentuk *batch* yang masuk. Peluang cabang residual dipertahankan sebesar 0,8 dan peluang fitur kepala dipertahankan sebesar 0,6 hanya untuk satu realisasi contoh; keduanya berbeda dari probabilitas *dropout* kepala B4 yang direncanakan sebesar 0,4.

### 4.9.1 Propagasi Maju

#### 4.9.1.1 Konvolusi Awal

Masukan $5\times5$ berisi deret $0{,}1$ sampai $2{,}5$ dengan kenaikan $0{,}1$ menurut urutan baris. Konvolusi awal memakai kernel $3\times3$ berbobot $0{,}2$ di pusat dan $0{,}05$ pada empat tetangga langsung, dengan *stride* 1 dan *padding* nol selebar satu piksel. Di posisi tengah, jendela masukan $3\times3$ mempunyai pusat $1{,}3$ dan empat tetangga $0{,}8$, $1{,}2$, $1{,}4$, dan $1{,}8$. Karena itu, $u_{3,3}=0{,}2(1{,}3)+0{,}05(0{,}8+1{,}2+1{,}4+1{,}8)=0{,}52$. Nilai lain dihitung dengan aturan sama, sementara ukuran citra penelitian tetap mengikuti §4.1.3.

Matriks masukan dan kernel awalnya dapat dituliskan sebagai berikut. Nol pada sudut kernel tidak memberi kontribusi, sedangkan *padding* nol hanya berpengaruh pada jendela di tepi; posisi tengah memiliki sembilan nilai masukan asli. Penulisan matriks ini memungkinkan pembaca memeriksa sendiri hasil $0{,}52$ sebelum mengikuti keluaran BN.

$$
X=\begin{bmatrix}0{,}1&0{,}2&0{,}3&0{,}4&0{,}5\\0{,}6&0{,}7&0{,}8&0{,}9&1{,}0\\1{,}1&1{,}2&1{,}3&1{,}4&1{,}5\\1{,}6&1{,}7&1{,}8&1{,}9&2{,}0\\2{,}1&2{,}2&2{,}3&2{,}4&2{,}5\end{bmatrix},\quad
K_{\mathrm{awal}}=\begin{bmatrix}0&0{,}05&0\\0{,}05&0{,}2&0{,}05\\0&0{,}05&0\end{bmatrix}.
$$

#### 4.9.1.2 Normalisasi *Batch* dan Aktivasi SiLU

Normalisasi *batch* contoh menggunakan 25 nilai peta konvolusi awal, bukan hanya posisi tengah: reratanya $\mu=0{,}468$, varians populasinya $v=0{,}056056$, dan konstanta stabilisasi $\varepsilon=10^{-5}$. Dengan $\gamma=1$ dan $\beta=0$, nilai tengah terstandar ialah $\hat u_{3,3}=(0{,}52-0{,}468)/\sqrt{0{,}056056+10^{-5}}=0{,}219611$. Aktivasi $\operatorname{SiLU}(u)=u/(1+e^{-u})$ menghasilkan $B_{3,3}=0{,}121814$. Statistik ini menggambarkan normalisasi keadaan pelatihan pada contoh; statistik tersimpan untuk inferensi penuh tidak disimulasikan.

Secara umum, untuk 25 aktivasi $u_{ij}$ dalam satu kanal, contoh memakai $\mu=\tfrac1{25}\sum_{i,j}u_{ij}$ dan $v=\tfrac1{25}\sum_{i,j}(u_{ij}-\mu)^2$. Transformasi BN ialah $\gamma(u_{ij}-\mu)/\sqrt{v+\varepsilon}+\beta$. Perhitungan $v$ dengan pembagi 25 di sini adalah varians yang dipakai untuk menstandarkan kumpulan aktivasi contoh, bukan penaksiran varians sampel yang disajikan sebagai statistik penelitian. SiLU kemudian diterapkan pada keluaran BN, bukan pada konvolusi mentah. Karena SiLU tidak memaksa semua nilai negatif menjadi nol, keluaran tahap berikutnya masih dapat bernilai negatif tanpa menunjukkan kesalahan hitung.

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

Pada kanal pertama, rumus nilai tengah *depthwise* ialah $V_{1,3,3}=\sum_{a=1}^{5}\sum_{b=1}^{5}K^{(1)}_{ab}E_{1,ab}$; tidak ada penjumlahan lintas kanal pada tahap ini. Kanal kedua memakai kernel 5 × 5 miliknya sendiri, sehingga keduanya baru kembali bercampur pada proyeksi 1 × 1. Setelah BN dan SiLU per kanal, SE menghitung $s_c=\tfrac1{25}\sum_{i,j}D_{cij}$, $a=\operatorname{SiLU}(0{,}4s_1-0{,}2s_2+0{,}1)$, $g_1=\sigma(0{,}5a+0{,}05)$, dan $g_2=\sigma(-0{,}3a-0{,}05)$. Rumus ini menjelaskan mengapa pengali SE kanal pertama dan kedua berbeda walaupun nilai rerata kedua kanal hampir sama: bobot ekspansi serta biasnya tidak sama.

#### 4.9.1.4 Proyeksi, Residual, dan Konvolusi Akhir

Proyeksi $1\times1$ menggabungkan dua kanal berbobot $(0{,}7,-0{,}4)$ menjadi satu peta. Nilai tengah sebelum normalisasi ialah $P_{3,3}=-0{,}022472$, sedangkan BN proyeksi **tanpa SiLU** memberi $Q_{3,3}=-0{,}516937$. Pada contoh, cabang *stochastic depth* dipertahankan dengan peluang $0{,}8$, maka residual tengah adalah $R_{3,3}=B_{3,3}+Q_{3,3}/0{,}8=-0{,}524357$. Jalur identitas dan jalur transformasi tetap ditunjukkan secara terpisah. Konvolusi akhir, BN, dan SiLU membentuk dua kanal peta fitur $5\times5$. **Tabel 4.9** merangkum titik perhitungan pada posisi tengah, dibulatkan enam desimal.

Proyeksi dilakukan di setiap posisi sebagai $P_{ij}=0{,}7T_{1ij}-0{,}4T_{2ij}$. Keluaran BN proyeksi tidak melalui SiLU karena proyeksi MBConv bersifat linear; SiLU baru muncul lagi sesudah konvolusi akhir contoh. Jika penjumlahan residual dilakukan sebelum BN proyeksi, nilai $R$ dan semua hasil berikutnya akan berubah. Pada realisasi lain ketika cabang *stochastic depth* mati, $R=B$ untuk contoh tersebut. Rumus cabang berskala $1/0{,}8$ dipakai hanya saat pelatihan dengan *mask* hidup, bukan untuk prediksi pada mode evaluasi.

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

Konvolusi akhir contoh memetakan residual satu kanal menjadi dua kanal melalui bobot $0{,}9$ dan $-0{,}6$. Sesudah BN dan SiLU masing-masing kanal, *global average pooling* menghitung $h_c=\tfrac1{25}\sum_{i,j}A_{cij}$; *flatten* hanya menyusun kedua angka itu menjadi vektor dan tidak mempunyai parameter yang dipelajari. Pada contoh, nilai $h_1$ dan $h_2$ hampir sama, tetapi realisasi *dropout* membuat hanya kanal pertama memengaruhi *logit* pelatihan. Ini memperlihatkan perbedaan antara nilai fitur yang ada dalam peta $A$ dan nilai fitur yang benar-benar diteruskan ke kepala pada satu langkah pelatihan.

#### 4.9.1.6 Fungsi Objektif BCE

Label ilustratif ialah $y=1$. Sigmoid dari *logit* pada §4.9.1.5 memberi $p=1/(1+e^{-0{,}377438})=0{,}593255$. Untuk contoh kecil ini, BCE satu sampel dihitung sebagai $L=-\log p=0{,}522131$. Implementasi pelatihan sebenarnya tetap memakai BCE berbasis *logit* yang lebih stabil secara numerik; kedua bentuk menyatakan objektif yang sama pada angka contoh ini. Tidak ada *loss* domain atau label semu. Hasil ini hanya aritmetika contoh, bukan capaian model pada radiograf penelitian.

Rumus umum satu sampel ialah $L=-y\log p-(1-y)\log(1-p)$, yang dapat dihitung dari *logit* sebagai $L=\log(1+e^z)-yz$ dalam notasi matematis. Untuk $y=1$, suku kedua bentuk probabilitas yang memuat $(1-y)$ bernilai nol; untuk $y=0$, yang tersisa adalah $-\log(1-p)$. Pelatihan pada banyak citra menggunakan reduksi rerata sesuai implementasi fungsi objektif, sehingga bobot kelas tidak berubah hanya karena jumlah perempuan dan laki-laki berbeda. Perbedaan dukungan kelas ditangani dalam pelaporan metrik, bukan dengan menyatakan bahwa fungsi objektif contoh telah diseimbangkan.

### 4.9.2 Propagasi Mundur

#### 4.9.2.1 Gradien Kepala dan Agregasi

Turunan BCE terhadap *logit* adalah $\delta_z=\sigma(z)-y=0{,}593255-1=-0{,}406745$. Karena $h'=(0{,}346797,0)$, gradien bobot kepala pertama $\partial L/\partial w_1=\delta_z h'_1=-0{,}141058$, gradien bobot kedua nol, dan gradien bias $-0{,}406745$. Melalui *mask dropout* yang sama, gradien terhadap $h_1$ menjadi $\delta_z(0{,}8)/0{,}6=-0{,}542327$, sedangkan gradien terhadap $h_2$ nol. Agregasi rerata membagi gradien kanal pertama ke 25 lokasi, yakni $\partial L/\partial A_{1ij}=-0{,}542327/25=-0{,}021693$ untuk setiap lokasi. Lembar kerja menghitung nilai ini dan satu langkah Adam agar jalur dari BCE ke pembaruan bobot kepala dapat ditelusuri tanpa tabel gradien seluruh jaringan.

Dengan $z=w_1h'_1+w_2h'_2+b$, arah perubahan bobot pertama dapat diperiksa dari tanda gradiennya: karena label ilustratif 1 dan $p<1$, gradien terhadap *logit* negatif. Fitur pertama sesudah *dropout* positif, maka gradien $w_1$ juga negatif; langkah optimisasi dengan *learning rate* positif akan menaikkan $w_1$. Bobot kedua menerima gradien nol pada realisasi *mask* ini, tetapi itu bukan berarti bobot kedua selalu tetap selama pelatihan. Pada *batch* dan *mask* lain, kanal kedua dapat berkontribusi. Bias tetap menerima $\delta_z$ karena turunan $z$ terhadap bias sama dengan satu. Nilai $-0{,}021693$ pada setiap lokasi kanal pertama berasal dari satu rerata spasial; jika ukuran peta fitur berubah, penyebut pembagiannya juga berubah.

#### 4.9.2.2 Gradien MBConv dan Normalisasi

Versi ringkas tidak menguraikan gradien numerik semua bobot MBConv. Namun, rancangan propagasi mundurnya tetap mengikuti aturan rantai sebagaimana §4.4: residual $R=B+Q/0{,}8$ menyalurkan gradien ke jalur identitas dan cabang proyeksi, sementara SE menyalurkan gradien langsung melalui perkalian $T_{cij}=D_{cij}g_c$ serta tidak langsung melalui pembentukan $g_c$ dari rerata 25 lokasi. Normalisasi mode pelatihan juga menurunkan ketergantungan rerata dan varians terhadap posisi lain; memperlakukan kedua statistik itu sebagai konstanta akan keliru. Pembatasan angka sampai kepala klasifikasi adalah pilihan penyajian agar pembaca memahami prinsipnya, bukan pernyataan bahwa pelatihan EfficientNet-B4 hanya memperbarui kepala. Pada pelatihan sebenarnya, seluruh parameter yang tidak dibekukan menerima gradien otomatis sesuai arsitektur yang dipakai.

Secara lebih rinci, pada contoh dengan cabang hidup, gradien dari $R$ menuju $B$ melalui jalur identitas sama dengan gradien keluaran, sedangkan gradien menuju $Q$ berskala $1/0{,}8$. Sesudah BN proyeksi, gradien kanal SE terhubung ke bobot proyeksi $0{,}7$ dan $-0{,}4$. Turunan pada $T_{cij}=D_{cij}g_c$ kemudian bercabang: suku pertama menurunkan $D_{cij}$ dengan $g_c$ tetap, suku kedua menurunkan $g_c$ dan kembali ke semua posisi $D$ lewat proses *squeeze*. Kedua kontribusi bertemu lagi pada peta *depthwise*. Konvolusi *depthwise* menurunkan bobot kernel dari pasangan nilai jendela ekspansi dan gradien posisi keluaran; konvolusi ekspansi selanjutnya membawa gradien ke fitur awal. Penjelasan jalur ini memperlihatkan cakupan propagasi mundur penuh tanpa menyajikan angka hasil turunan yang tidak dihitung dalam workbook ringkas.

### 4.9.3 Pembaruan Bobot

Satu langkah Adam dihitung pada bobot kepala pertama $\theta_0=0{,}8$ dengan gradien $g_1=-0{,}141058$. Untuk momen awal nol, $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\eta=10^{-4}$, dan $\varepsilon=10^{-8}$, berlaku $m_1=(1-\beta_1)g_1$, $v_1=(1-\beta_2)g_1^2$, $\hat m_1=m_1/(1-\beta_1)$, serta $\hat v_1=v_1/(1-\beta_2)$. Substitusi ke $\theta_1=\theta_0-\eta\hat m_1/(\sqrt{\hat v_1}+\varepsilon)$ menghasilkan $\theta_1=0{,}800100$ ([Kingma dan Ba, 2015](https://arxiv.org/abs/1412.6980)). Nilai contoh hanya memperagakan satu pembaruan, bukan hasil pelatihan atau hiperparameter optimal penelitian.

Pada langkah pertama dengan momen awal nol, koreksi bias menghasilkan $\hat m_1=g_1$ dan $\hat v_1=g_1^2$. Karena gradien negatif, pecahan Adam juga negatif dan pengurangannya menaikkan bobot dari 0,8 menjadi sekitar 0,8001. Perhitungan ini sengaja hanya menampilkan satu parameter agar hubungan antara BCE, gradien, momen, dan parameter baru terlihat jelas. Dalam pelatihan sebenarnya, momen disimpan untuk setiap parameter yang dilatih serta diperbarui berulang pada setiap *batch*. Pilihan *weight decay* pada pencarian mengubah aturan pembaruan dan tidak disimulasikan pada contoh dengan *weight decay* nol ini.

### 4.9.4 Prediksi Label

Lembar prediksi memakai $h=(0{,}208078,0{,}208077)$ dari contoh pelatihan sebagai fitur tetap, lalu menghitung **hanya kepala lokal tanpa *dropout***: $z_{\mathrm{lokal}}=0{,}8(0{,}208078)-0{,}5(0{,}208077)+0{,}1=0{,}162424$. Sigmoid menghasilkan $0{,}540517$, sehingga ambang $0{,}5$ memberikan label contoh 1. Ini bukan inferensi ulang seluruh jaringan karena fitur tetap berasal dari normalisasi mode pelatihan; angka tersebut tidak boleh diperlakukan sebagai *logit* inferensi penuh. Pada eksperimen sebenarnya, model diatur ke mode evaluasi untuk menonaktifkan *dropout* dan *stochastic depth* acak serta memakai statistik normalisasi tersimpan.

Perbedaan *logit* pelatihan $0{,}377438$ dan *logit* lokal $0{,}162424$ terutama menunjukkan bahwa realisasi *dropout* yang dipakai saat menghitung BCE tidak dipakai pada kepala lokal. Perbandingan ini tidak mengukur perubahan akibat perpindahan sumber atau perbedaan kemampuan generalisasi. Untuk prediksi E1–E4, seluruh citra melewati semua lapisan pada mode evaluasi, sehingga peta fitur dapat berbeda dari peta yang dihasilkan oleh BN pada contoh pelatihan. Pemisahan istilah “kepala lokal” menjaga pembaca agar tidak menganggap dua angka sintetis tersebut sebagai sepasang prediksi klinis.

### 4.9.5 Evaluasi

#### 4.9.5.1 Matriks Kebingungan

Sepuluh pasangan label dan skor sintetis dipakai terpisah dari satu contoh jaringan: empat skor kelas positif $(0{,}90,0{,}80,0{,}70,0{,}30)$ dan enam skor kelas negatif $(0{,}60,0{,}55,0{,}40,0{,}20,0{,}10,0{,}05)$. Pada ambang $0{,}5$, tiga skor positif diprediksi benar, satu menjadi negatif palsu, dua skor negatif menjadi positif palsu, dan empat diprediksi negatif benar. Dengan baris label acuan $(0,1)$ dan kolom prediksi $(0,1)$, matriksnya adalah $\left[\begin{smallmatrix}TN&FP\\FN&TP\end{smallmatrix}\right]=\left[\begin{smallmatrix}4&2\\1&3\end{smallmatrix}\right]$. Setiap elemen berasal dari penghitungan skor contoh, bukan dari hasil E1–E4.

Untuk menelusuri asal setiap elemen, **Tabel 4.10** menuliskan semua skor, keputusan pada ambang, dan jenis hasil. Baris diurutkan per label untuk kemudahan pemeriksaan, bukan menurut urutan akuisisi. Sepuluh skor itu tidak diperoleh dari satu masukan 5 × 5 sebelumnya; contoh klasifikasi tunggal dan contoh evaluasi banyak sampel merupakan dua ilustrasi yang terpisah.

**Tabel 4.10 Label, Skor, dan Jenis Prediksi pada Sepuluh Sampel Sintetis**

| Sampel | Label acuan | Skor kelas 1 | Prediksi pada 0,5 | Jenis |
| --- | ---: | ---: | ---: | --- |
| 1 | 1 | 0,90 | 1 | TP |
| 2 | 1 | 0,80 | 1 | TP |
| 3 | 1 | 0,70 | 1 | TP |
| 4 | 1 | 0,30 | 0 | FN |
| 5 | 0 | 0,60 | 1 | FP |
| 6 | 0 | 0,55 | 1 | FP |
| 7 | 0 | 0,40 | 0 | TN |
| 8 | 0 | 0,20 | 0 | TN |
| 9 | 0 | 0,10 | 0 | TN |
| 10 | 0 | 0,05 | 0 | TN |

#### 4.9.5.2 *Accuracy* dan *Balanced Accuracy*

*Accuracy* contoh adalah $(3+4)/10=0{,}700000$. *Balanced accuracy* memberi kontribusi setara pada kedua kelas, yakni $\tfrac12[3/(3+1)+4/(4+2)]=0{,}708333$. Perbedaan ini kecil pada data sintetis, tetapi menunjukkan bahwa kedua ukuran tidak identik ketika dukungan kelas berbeda. Pada data penelitian, penyebut nol akan diberi penanda tidak terdefinisi dan sebabnya dilaporkan, bukan diganti nol secara diam-diam.

#### 4.9.5.3 *Precision*, *Recall*, Spesifisitas, dan F1-*Score*

Dengan laki-laki sebagai kelas positif, *precision* $=3/(3+2)=0{,}600000$, *recall* $=3/(3+1)=0{,}750000$, dan spesifisitas $=4/(4+2)=0{,}666667$. F1-*score* $=2TP/(2TP+FP+FN)=6/9=0{,}666667$. Semua nilai berasal dari matriks kebingungan yang sama; perhitungan tidak membalik kelas positif ketika membahas data FKG UB atau IIUM. Aturan NA pada penyebut nol tetap berlaku untuk evaluasi penelitian sebenarnya.

#### 4.9.5.4 AUC-ROC

AUC-ROC dihitung dari 4 skor positif dan 6 skor negatif sebelum ambang diterapkan. Dari $4\times6=24$ pasangan positif–negatif, 21 memiliki skor positif lebih tinggi daripada skor negatif, tanpa skor seri; karena itu AUC $=21/24=0{,}875000$. Perbandingan setiap pasangan dapat ditelusuri dari daftar skor pada §4.9.5.1; nilai AUC tidak diturunkan dari prediksi biner. AUC melengkapi metrik pada ambang $0{,}5$, tetapi tidak menggantikan *balanced accuracy* sebagai metrik utama. Bila salah satu kelas tidak ada, AUC penelitian dinyatakan tidak terdefinisi.

Jumlah pasangan yang benar untuk skor positif 0,90, 0,80, dan 0,70 masing-masing enam karena ketiganya berada di atas seluruh skor negatif. Skor positif 0,30 hanya melebihi tiga skor negatif, yakni 0,20, 0,10, dan 0,05. Penjumlahan $6+6+6+3=21$ menjelaskan nilai AUC tanpa menggambar kurva ROC secara manual. Apabila terdapat skor seri pada suatu pasangan, pendekatan berbasis pasangan memberi setengah kredit pada pasangan itu; contoh ini tidak memuat seri. Dengan demikian, AUC mengukur kemampuan pengurutan skor, sedangkan *balanced accuracy* pada §4.9.5.2 mengukur keputusan pada satu ambang yang telah dikunci.

### 4.9.6 Visualisasi Grad-CAM

Contoh Grad-CAM memakai peta fitur tetap $A$ dari contoh pelatihan dan **kepala inferensi lokal**, bukan inferensi ulang seluruh jaringan. Untuk kelas target 1, skor lokal adalah $z_{\mathrm{lokal}}=0{,}162424$; pada 25 posisi setiap kanal, gradien skor terhadap peta fitur masing-masing adalah $0{,}8/25=0{,}032$ dan $-0{,}5/25=-0{,}020$. Setelah kombinasi berbobot, ReLU, dan normalisasi maksimum $0{,}078550$, posisi tengah mempunyai peta mentah $-0{,}010699$ sehingga tampil sebagai nol. Nilai maksimum pada kisi menjadi satu setelah normalisasi. Gradien ini berasal dari skor kelas target, **bukan** dari BCE. Posisi terang pada kisi sintetis tidak mewakili anatomi atau bukti biologis penentu jenis kelamin.

Karena $z_{\mathrm{lokal}}=0{,}8h_1-0{,}5h_2+0{,}1$ dan $h_c$ adalah rerata 25 lokasi, gradien skor per lokasi konstan pada kanal yang sama. Bobot Grad-CAM $\alpha_1=0{,}032$ dan $\alpha_2=-0{,}020$ menghasilkan peta mentah $M_{ij}=0{,}032A_{1ij}-0{,}020A_{2ij}$. ReLU mempertahankan hanya posisi dengan $M_{ij}>0$, lalu normalisasi membagi dengan maksimum positif pada kisi. Untuk target kelas 0, skor yang dipakai ialah $-z_{\mathrm{lokal}}$ sehingga tanda kedua bobot berbalik sebelum ReLU; peta target 0 tidak boleh disamakan dengan peta target 1. Pada radiograf sebenarnya, peta dihitung dari model utuh pada mode evaluasi dengan lapisan target yang sama untuk semua pembanding, bukan dari fitur sintetis tetap ini.
