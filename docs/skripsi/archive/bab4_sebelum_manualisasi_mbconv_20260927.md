# BAB 4 PERANCANGAN

Bab ini menjabarkan rancangan sistem klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa menggunakan EfficientNet-B4. Pembahasan pada Bab III menjadi dasar penentuan sumber data, ruang lingkup, dan skenario penelitian, sedangkan bab ini menjelaskan hubungan antarkomponen, aliran data, serta aturan operasional pelatihan dan pengujian. Penelitian menggunakan arsitektur yang telah tersedia dengan penyesuaian kepala klasifikasi, bukan mengusulkan arsitektur baru. Dua jalur pengembangan model dirancang untuk pengujian internal dan lintas sumber. Pembahasan dibagi menjadi perancangan alur sistem dan perhitungan manual ilustratif. Implementasi perangkat lunak dijelaskan pada Bab V, sementara nilai kinerja, visualisasi hasil, dan analisis eksperimen ditempatkan pada Bab VI.

## 4.1 Perancangan Alur Sistem

### 4.1.1 Gambaran Umum Sistem

Masukan sistem berupa citra radiograf panoramik gigi atau *orthopantomogram* (OPG) yang memenuhi kriteria usia ≥18,0 tahun, termasuk tepat 18,0 tahun, serta memiliki label jenis kelamin pada metadata sumber. Setelah pembersihan dan seleksi, data penelitian terdiri atas 1.573 citra, yaitu 313 citra dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan 1.260 citra dari Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Komposisi kelas dan rentang usia mengacu pada **Tabel 3.1**. Jumlah tersebut merupakan jumlah citra, bukan jumlah pasien unik, sehingga hubungan antarcitra tetap perlu diperhatikan ketika pembagian data dilakukan.

Kedua sumber memiliki peran yang simetris dalam rancangan eksperimen. Model pertama dikembangkan menggunakan data latih dan validasi FKG UB, kemudian diuji pada data uji FKG UB serta IIUM. Model kedua dikembangkan dengan arah sebaliknya. Arsitektur, pengodean label, dan aturan transformasi dipertahankan agar perbandingan tidak dipengaruhi oleh perubahan kerangka model yang tidak direncanakan. Kedua institusi menggunakan model perangkat radiografi panoramik yang berbeda, sehingga pengujian lintas sumber digunakan untuk mendeskripsikan perubahan performa ketika sumber pengujian berubah. Perbedaan perangkat bukan satu-satunya faktor yang mungkin berperan; rancangan ini tidak mengisolasi pengaruh perangkat, protokol akuisisi, atau karakteristik subjek secara kausal.

Aliran utama ditunjukkan pada **Gambar 4.1**. Data yang telah dipilih diperiksa keterkaitannya sebelum dipisahkan menjadi bagian latih, validasi, dan uji. Dua jalur pengembangan model kemudian dijalankan secara terpisah, masing-masing mencakup konfigurasi *baseline* dan penyesuaian hiperparameter. Data uji tidak melewati tahap pembaruan parameter atau pemilihan konfigurasi. Sesudah konfigurasi dan aturan analisis kedua jalur ditetapkan, *checkpoint* terpilih digunakan untuk menghasilkan prediksi pada empat skenario. Keluaran sistem mencakup probabilitas kelas, label prediksi, metrik klasifikasi, serta visualisasi Grad-CAM. Tidak terdapat model ketiga yang dilatih dengan menggabungkan kedua sumber.

```mermaid
flowchart TD
    A[Data OPG dewasa yang telah dipilih] --> B[Pemeriksaan keterkaitan citra pada kedua sumber]
    B --> C[Pembagian berkelompok dengan target 70 / 15 / 15]
    C --> F[Latih dan validasi FKG UB]
    C --> I[Latih dan validasi IIUM]
    C --> TF[Uji FKG UB dengan transformasi deterministik]
    C --> TI[Uji IIUM dengan transformasi deterministik]
    F --> MF[Praproses dan pengembangan model FKG UB]
    I --> MI[Praproses dan pengembangan model IIUM]
    MF --> CF[Checkpoint berdasarkan validasi FKG UB]
    MI --> CI[Checkpoint berdasarkan validasi IIUM]
    CF --> E12[E1 dan E2 menggunakan checkpoint FKG UB]
    CI --> E34[E3 dan E4 menggunakan checkpoint IIUM]
    CF -. Kesiapan jalur FKG UB .-> G[Keputusan kedua jalur selesai sebelum pengujian]
    CI -. Kesiapan jalur IIUM .-> G
    G -. Izin memulai evaluasi .-> E12
    G -. Izin memulai evaluasi .-> E34
    TF --> E12
    TI --> E12
    TF --> E34
    TI --> E34
    E12 --> O[Metrik klasifikasi dan Grad-CAM]
    E34 --> O
```

**Gambar 4.1 Rancangan Alur Pengembangan dan Pengujian Dua Model Sumber**

Pada **Gambar 4.1**, panah penuh menunjukkan aliran data atau penggunaan model, sedangkan panah putus-putus menunjukkan ketergantungan keputusan sebelum evaluasi dimulai. Kedua *checkpoint* tetap menuju pasangan pengujiannya masing-masing; simpul kesiapan tidak menggabungkan bobot model atau data pelatihan. Setiap jalur pengembangan mencakup *baseline* dan konfigurasi hasil penyesuaian hiperparameter yang akan diulang pada tiga *seed* final. Rincian pengulangan tidak digambarkan sebagai kotak model terpisah agar diagram tetap memperlihatkan hubungan utama. Data uji menerima transformasi deterministik yang sama dengan data validasi dan tidak terhubung ke proses pemilihan konfigurasi.

### 4.1.2 Perancangan Pembagian dan Praproses Data

Penyiapan data diawali dengan pemeriksaan konsistensi pengenal citra, asal sumber, label, usia, dan keterbacaan berkas terhadap daftar citra yang telah dipilih. Salinan berkas identik telah dikeluarkan pada tahap pembersihan, sedangkan keterkaitan antarcitra yang dipertahankan menjadi batasan pembagian data. Citra yang hampir sama atau memiliki keterkaitan subjek yang dapat ditelusuri ditempatkan dalam kelompok yang sama. Kelompok tersebut digunakan untuk mengurangi risiko kebocoran informasi, bukan untuk menyatakan bahwa seluruh identitas pasien telah terverifikasi. Pemeriksaan juga mencakup petunjuk nonanatomi, seperti teks label atau identitas yang masih tampak. Temuan yang memerlukan penanganan tambahan ditelaah sebelum penggunaan data, tanpa menentukan kelayakan citra dari prediksi model.

Pembagian direncanakan secara berkelompok dengan target 70% untuk pelatihan, 15% untuk validasi, dan 15% untuk pengujian pada masing-masing sumber. Distribusi kelas diupayakan tetap terwakili, tetapi integritas kelompok didahulukan daripada persentase tepat. Seluruh anggota kelompok harus berada pada bagian yang sama, termasuk ketika keterkaitannya melintasi dua sumber. Aturan pembagian dan *seed* pembagian akan ditetapkan sebelum pelatihan, lalu digunakan secara tetap untuk seluruh konfigurasi dan *seed* pelatihan. Jumlah citra per bagian belum ditentukan pada tahap perancangan. Sesudah pembagian, pemeriksaan harus memastikan tidak ada citra atau kelompok yang melintasi batas latih, validasi, dan uji. Dukungan kedua kelas juga diperiksa sebelum model dikembangkan; pembagian tidak dipilih ulang karena skor model tidak sesuai harapan.

Transformasi citra dirancang menghasilkan masukan tiga kanal berukuran 380 × 380 piksel tanpa memotong anatomi secara otomatis. Setelah orientasi diperiksa, *padding* simetris digunakan untuk mempertahankan rasio aspek, kemudian citra diubah ukurannya. Citra *grayscale* direplikasi menjadi tiga kanal dan intensitas dinormalisasi sesuai bobot pralatih. Transformasi bawaan bobot EfficientNet-B4 memuat pemotongan pusat; penelitian ini tidak menerapkannya secara langsung karena menggunakan penyesuaian bidang citra dengan *padding*. Perbedaan itu merupakan pilihan praproses penelitian, bukan penggunaan identik seluruh transformasi bawaan ([Torchvision, tanpa tahun](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b4.html)). Aturan transformasi menurut bagian data ditunjukkan pada **Tabel 4.1**.

**Tabel 4.1 Rancangan Transformasi Citra Menurut Bagian Data**

| Transformasi | Data latih | Data validasi | Data uji |
| --- | --- | --- | --- |
| Pemeriksaan orientasi dan area citra dengan aturan yang sama | Ya | Ya | Ya |
| *Padding* simetris dan perubahan ukuran menjadi 380 × 380 piksel | Ya | Ya | Ya |
| Replikasi *grayscale* menjadi tiga kanal dan normalisasi bobot pralatih | Ya | Ya | Ya |
| Rotasi dan translasi ringan | Ya | Tidak | Tidak |
| Penyesuaian kecerahan dan kontras ringan | Ya | Tidak | Tidak |

Augmentasi pada **Tabel 4.1** hanya diterapkan pada data latih. Rotasi, translasi, dan perubahan intensitas dibatasi agar tidak menghasilkan tampilan yang menyimpang secara berlebihan dari citra asal. Urutan, rentang, dan peluang augmentasi akan ditetapkan melalui pemeriksaan contoh hasil transformasi data latih sebelum pelatihan *baseline* dan pencarian hiperparameter dimulai. Aturan itu dibekukan untuk kedua sumber, seluruh kandidat pencarian, dan tiga *seed* final. Data validasi dan uji menerima transformasi deterministik yang sama, tanpa augmentasi acak atau penyesuaian statistik normalisasi dari data uji. Interpolasi, intensitas *padding*, dan statistik normalisasi juga ditetapkan sebelum pipeline pembanding digunakan. Seluruh transformasi dijalankan pada masukan model; berkas citra asal tetap dipertahankan sebagai sumber penelusuran.

### 4.1.3 Perancangan Model Klasifikasi EfficientNet-B4

EfficientNet-B4 digunakan sebagai ekstraktor fitur dengan inisialisasi bobot pralatih ImageNet. Arsitektur ini menerapkan prinsip *compound scaling*, yaitu penyeimbangan kedalaman, lebar, dan resolusi jaringan, sebagaimana dibahas pada Bab II ([Tan dan Le, 2019](https://proceedings.mlr.press/v97/tan19a.html)). Kerangka ekstraksi fitur dipertahankan, sedangkan lapisan klasifikasi akhirnya disesuaikan untuk tugas biner. Model menerima tensor citra tiga kanal dan menghasilkan representasi fitur yang diteruskan ke kepala klasifikasi dengan satu keluaran *logit*. Seluruh parameter ekstraktor fitur dan kepala klasifikasi direncanakan turut diperbarui melalui *fine-tuning*. Penyesuaian ini merupakan penerapan model pralatih pada tugas penelitian, bukan pembentukan arsitektur atau algoritme generalisasi domain baru.

Agregasi fitur dirancang menggunakan *adaptive average pooling* dengan keluaran spasial 1 × 1, kemudian *flatten* membentuk vektor sepanjang jumlah kanal akhir. Kepala klasifikasi menggunakan *dropout* dan satu lapisan linear menuju satu *logit*, mengikuti susunan akhir implementasi Torchvision ([Torchvision, tanpa tahun](https://docs.pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html)). Probabilitas *dropout* 0,4 direncanakan sebagai nilai awal bawaan B4, bukan hasil tuning. Nilai itu dikonfirmasi sebelum pencarian dan dipertahankan sama pada seluruh konfigurasi pembanding. Dimensi fitur akhir serta identitas bobot dan versi pustaka diverifikasi pada implementasi. Tidak ada sigmoid pada kepala yang digunakan untuk menghitung BCE berbasis *logit*.

Hubungan keluaran model, fungsi objektif, dan inferensi ditunjukkan pada **Gambar 4.2**. Saat pelatihan, *logit* dan label digunakan untuk menghitung BCE tanpa pembobotan kelas. Gradien fungsi objektif menjadi dasar pembaruan parameter oleh Adam. Saat inferensi, pembaruan parameter tidak dilakukan; *logit* dipetakan menjadi probabilitas menggunakan sigmoid dan dibandingkan dengan ambang tetap 0,5. Pemisahan kedua jalur penting agar keluaran probabilitas tidak diperlakukan sebagai masukan fungsi objektif berbasis *logit* atau menyebabkan penerapan sigmoid dua kali. Pengodean label mengikuti Bab III, yaitu perempuan sebagai 0 dan laki-laki sebagai 1. Pengodean itu merupakan konvensi komputasi yang dipertahankan pada seluruh model.

```mermaid
flowchart TD
    X[Tensor OPG 3 x 380 x 380] --> F[Ekstraksi fitur EfficientNet-B4]
    F --> P[Adaptive average pooling 1 x 1 dan flatten]
    P --> H[Dropout dan lapisan linear biner]
    H --> Z[Satu logit]
    Z --> L[BCE berbasis logit saat pelatihan]
    Y[Label acuan] --> L
    L --> A[Gradien dan pembaruan parameter oleh Adam]
    A -. Pembaruan bobot model .-> F
    A -. Pembaruan bobot kepala .-> H
    Z --> S[Sigmoid saat inferensi]
    S --> T[Ambang tetap 0,5]
    T --> K[Prediksi perempuan atau laki-laki]
```

**Gambar 4.2 Aliran Fitur, Fungsi Objektif, dan Prediksi Kelas**

Untuk citra $x_i$, keluaran model dinyatakan sebagai $z_i=f_{\theta}(x_i)$ dan probabilitas kelas laki-laki sebagai $p_i=\sigma(z_i)$. Nilai $p_i\geq0{,}5$ menghasilkan prediksi laki-laki, sedangkan nilai yang lebih kecil menghasilkan prediksi perempuan. Dalam PyTorch, BCE dirancang dihitung langsung melalui fungsi BCE berbasis *logit*, yang menggabungkan sigmoid dan BCE secara stabil ([PyTorch, tanpa tahun](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html)). Sigmoid terpisah hanya digunakan ketika probabilitas diperlukan untuk inferensi atau evaluasi. Keluaran tersebut merupakan skor model terhadap label metadata, bukan pengukuran biologis langsung atau probabilitas klinis yang telah dikalibrasi. Perhitungan numerik ilustratif dipisahkan dari uraian alur agar tidak disamakan dengan hasil pengujian.

### 4.1.4 Perancangan Pelatihan dan Penyesuaian Hiperparameter

Pelatihan direncanakan menggunakan GPU NVIDIA L40 yang tersedia pada server FILKOM. Sebelum pelatihan *baseline* dan pencarian hiperparameter, uji singkat pada data latih akan digunakan untuk mengukur kebutuhan memori, waktu pemrosesan, serta keterbacaan aliran masukan. Pengukuran ini bertujuan menetapkan konfigurasi komputasi yang dapat dijalankan secara konsisten, bukan memilih konfigurasi berdasarkan data uji. *Batch size* awal 16 akan dibandingkan dengan ukuran 8 dan 32 sepanjang kapasitas perangkat memungkinkan. Penggunaan *automatic mixed precision* juga akan diuji sebagai pilihan efisiensi implementasi ([PyTorch, tanpa tahun](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)). Ukuran yang dipilih dibekukan setelah uji perangkat dan digunakan bersama pada kedua sumber, seluruh kandidat pencarian, serta tiga *seed* final.

Konfigurasi *baseline* berfungsi sebagai acuan yang ditentukan sebelum pencarian hiperparameter. Rancangan awal menggunakan Adam dengan *learning rate* $10^{-4}$, tanpa *weight decay*, batas 25 *epoch*, serta penghentian dini ketika skor validasi tidak membaik selama lima *epoch*. Nilai itu merupakan titik awal rancangan, bukan hasil penentuan konfigurasi terbaik pada data OPG penelitian. **Tabel 4.2** memisahkan komponen yang ditetapkan oleh proposal dari komponen numerik yang masih perlu dikonfirmasi. Batas *epoch* dan *patience* harus ditetapkan sebelum pencarian dimulai dan tidak diubah setelah melihat skor uji. Perhatian khusus diberikan kepada validasi FKG UB yang relatif kecil, sehingga perubahan beberapa prediksi dapat memengaruhi skor secara nyata.

**Tabel 4.2 Parameter Tetap dan Rancangan Awal Pelatihan**

| Komponen | Nilai atau aturan | Kedudukan dalam rancangan |
| --- | --- | --- |
| Arsitektur dan inisialisasi | EfficientNet-B4 pralatih ImageNet dengan satu *logit* | Tetap sesuai proposal |
| Ukuran masukan | Tiga kanal, 380 × 380 piksel | Tetap sesuai proposal |
| Optimisasi dan fungsi objektif | Adam dan BCE tanpa pembobotan kelas | Tetap sesuai proposal |
| Metrik pemilihan | *Balanced accuracy* validasi sumber pelatihan | Tetap sesuai proposal |
| Ambang prediksi | 0,5 | Tetap sesuai proposal |
| Kepala klasifikasi | Agregasi rata-rata adaptif, *flatten*, *dropout*, dan linear satu *logit* | Rancangan penerapan model pralatih |
| Probabilitas *dropout* | 0,4 | Rancangan awal; tetap pada konfigurasi pembanding |
| *Learning rate baseline* | $10^{-4}$ | Rancangan awal |
| *Weight decay baseline* | 0 | Rancangan awal |
| *Batch size* | 16; pembanding uji perangkat 8 dan 32 | Dikonfirmasi melalui uji perangkat |
| Batas pelatihan dan *patience* | 25 *epoch* dan 5 *epoch* | Rancangan awal; ditetapkan sebelum pencarian |
| Ruang pencarian awal | *Learning rate* $\{3\times10^{-5},10^{-4}\}$ dan *weight decay* $\{0,10^{-4}\}$ | Empat kandidat per sumber; belum hasil pencarian |
| Pengulangan final | Tiga *seed* pelatihan pada pembagian tetap | Tetap sesuai proposal; nilai *seed* ditetapkan sebelum pelatihan |

Penyesuaian hiperparameter dirancang menggunakan ruang pencarian terbatas pada **Tabel 4.2**. Setiap kandidat dimulai dari bobot pralatih yang sama dan dikembangkan hanya pada data latih sumber yang bersangkutan. Data validasi sumber digunakan untuk menilai kandidat, sedangkan data dari sumber tujuan tidak dijadikan sinyal pemilihan model. *Seed* pencarian, jumlah pengulangan pencarian, anggaran percobaan, serta aturan pemecah seri akan ditetapkan sebelum pencarian dijalankan. Ruang pencarian tidak diperluas berdasarkan hasil uji. Jika konfigurasi *baseline* tetap menjadi pilihan terbaik, hasil itu dilaporkan secara terbuka; istilah hasil penyesuaian hiperparameter tidak berarti peningkatan kinerja pasti terjadi.

Pemilihan model dibedakan menjadi pemilihan *checkpoint* dalam satu percobaan dan pemilihan konfigurasi di antara kandidat. Rancangan awal pencarian menggunakan satu *seed* yang sama untuk setiap kandidat pada kedua sumber; nilainya ditetapkan sebelum pencarian dan dibedakan dari daftar tiga *seed* final. Skor kandidat adalah *balanced accuracy* validasi dari *checkpoint* terpilih, bukan skor uji atau skor pelatihan. Konfigurasi dengan skor tertinggi dipilih per sumber. Jika skor sama, BCE validasi dari *checkpoint* tersebut yang lebih rendah didahulukan, kemudian urutan kandidat yang telah ditetapkan sebelum pencarian. Apabila pencarian akhirnya menggunakan beberapa *seed*, pemilihan didasarkan pada rerata skor validasi dari daftar *seed* yang sama; perubahan rancangan itu ditetapkan sebelum pencarian dimulai.

Pada setiap pelatihan, *checkpoint* dipilih berdasarkan *balanced accuracy* validasi sumber tertinggi. Rancangan pemecah seri menggunakan BCE validasi yang lebih rendah, kemudian *epoch* lebih awal jika keduanya sama. Penghentian dini dipantau melalui perbaikan metrik utama, sementara BCE turut dicatat untuk memeriksa kestabilan pelatihan. Aturan tersebut, termasuk penanganan percobaan gagal, akan dikunci sebelum digunakan. Setelah pemilihan konfigurasi, *baseline* dan konfigurasi hasil penyesuaian direncanakan dilatih kembali dari inisialisasi pralatih pada tiga *seed* final. Perubahan *seed* memengaruhi komponen acak pelatihan, bukan pembagian data uji. Seluruh keputusan pengembangan pada kedua sumber harus selesai sebelum prediksi pada data uji diperiksa.

### 4.1.5 Perancangan Pengujian dan Evaluasi

Pengujian dirancang menggunakan empat skenario pada **Tabel 4.3**. Sumber pelatihan menunjukkan institusi asal data latih dan validasi yang akan digunakan untuk mengembangkan model, sedangkan sumber pengujian menunjukkan asal bagian uji yang akan disisihkan melalui pembagian data. Pada pengujian lintas sumber, model tidak menggunakan seluruh koleksi sumber tujuan; model menerima bagian uji sumber tujuan yang sama dengan bagian uji internal model dari sumber tersebut. Dengan demikian, E1 dan E4 menggunakan bagian uji FKG UB yang sama, sedangkan E2 dan E3 menggunakan bagian uji IIUM yang sama. Penggunaan bagian uji bersama tidak mengubah larangan memakainya untuk pemilihan konfigurasi.

**Tabel 4.3 Rancangan Pengujian Internal dan Lintas Sumber**

| Skenario | Sumber pelatihan dan validasi | Bagian data uji | *Checkpoint* yang digunakan | Jenis pengujian |
| --- | --- | --- | --- | --- |
| E1 | FKG UB | Uji FKG UB | Model FKG UB pada konfigurasi dan *seed* tertentu | Internal |
| E2 | FKG UB | Uji IIUM | Sama dengan E1 | Lintas sumber |
| E3 | IIUM | Uji IIUM | Model IIUM pada konfigurasi dan *seed* tertentu | Internal |
| E4 | IIUM | Uji FKG UB | Sama dengan E3 | Lintas sumber |

Untuk setiap konfigurasi dan *seed*, pasangan E1–E2 menggunakan model serta ambang prediksi yang sama; prinsip yang sama berlaku pada E3–E4. Tidak dilakukan pelatihan ulang, *fine-tuning*, perubahan normalisasi berdasarkan sumber tujuan, atau penyesuaian ambang dari data uji. Kombinasi dua sumber pelatihan, dua konfigurasi, dan tiga *seed* menghasilkan rencana 12 pelatihan final serta 24 evaluasi skenario, di luar pencarian hiperparameter. Jika konfigurasi terpilih identik dengan *baseline*, kesamaan itu harus dijelaskan dan tidak diperlakukan sebagai bukti dua metode yang berbeda. Jumlah pelatihan yang benar-benar dilakukan dan berhasil akan dicatat pada implementasi, bukan dinyatakan sebagai hasil pada bab perancangan.

Keluaran evaluasi memuat *balanced accuracy* sebagai metrik utama, disertai *accuracy*, *precision*, *recall/sensitivity*, *specificity*, F1-*score*, AUC-ROC, serta matriks kebingungan. Definisi mengikuti Bab II dan format pencatatan mengacu pada **Tabel 3.2**. Jumlah citra uji per kelas turut dilaporkan agar nilai agregat tidak dibaca tanpa konteks dukungan kelas. AUC-ROC dihitung dari probabilitas, sedangkan metrik berbasis label menggunakan ambang 0,5. Nilai yang tidak terdefinisi dinyatakan NA beserta alasannya. F1 dihitung langsung dari TP, FP, dan FN sehingga nilai nol tidak disamakan dengan kondisi penyebut nol. Ketentuan ini diterapkan secara konsisten pada seluruh skenario.

Analisis utama mendeskripsikan selisih *balanced accuracy* E1–E2 dan E3–E4 pada konfigurasi serta *seed* yang sama. Nilai positif menunjukkan kinerja internal lebih tinggi pada pasangan itu, bukan besarnya efek kausal perpindahan perangkat atau institusi. Perbandingan *baseline* dan hasil penyesuaian menjadi analisis pendukung pada bagian uji yang sama. Metrik setiap skenario dan tiga selisih berpasangan diringkas secara terpisah melalui rerata dan simpangan baku antar-*seed*. Ringkasan itu menggambarkan variasi pelatihan pada satu pembagian tetap, bukan ketidakpastian akibat seluruh kemungkinan pembagian atau sampel populasi. Penelitian tidak menyatakan signifikansi statistik tanpa rancangan inferensi tersendiri. Analisis kesalahan melalui matriks kebingungan melengkapi skor agregat, terutama ketika bagian uji FKG UB memiliki jumlah citra terbatas.

### 4.1.6 Perancangan Visualisasi Grad-CAM

Grad-CAM digunakan untuk menyajikan peta aktivasi yang berkaitan dengan skor kelas pada lapisan konvolusional model. Pendekatan ini memanfaatkan gradien skor target terhadap representasi spasial untuk membentuk visualisasi lokasi secara kasar, sebagaimana dijelaskan oleh [Selvaraju et al. (2017)](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html). Lapisan target dirancang dari bagian konvolusional terakhir yang masih mempertahankan peta spasial. Lapisan yang sama digunakan pada seluruh model agar perbandingan tidak berubah akibat pilihan lokasi ekstraksi. Nama lapisan, interpolasi, skala warna, dan transparansi visualisasi akan ditetapkan pada implementasi. Kesesuaian posisi peta terhadap citra hasil praproses diperiksa sebelum contoh ditampilkan.

Pemilihan contoh akan dilakukan sesudah bagian uji ditetapkan dan sebelum prediksi diperiksa. Dari setiap sumber akan dipilih dua citra perempuan dan dua citra laki-laki berdasarkan urutan SHA-256 yang dihitung dari identitas sumber dan citra, sehingga diperoleh delapan citra unik. Citra yang sama dipakai untuk membandingkan konfigurasi *baseline* dan hasil penyesuaian, serta model dari kedua sumber yang diterapkan pada citra tersebut. Visualisasi menggunakan *seed* pelatihan pertama yang ditetapkan sebelum pelatihan, bukan *seed* yang dipilih karena menghasilkan skor atau peta paling menarik. Kelas target mengikuti label acuan. Pada kepala satu *logit*, skor target dirancang sebagai $z$ untuk laki-laki dan $-z$ untuk perempuan, dengan kesesuaian implementasi diperiksa sebelum analisis.

Setiap contoh akan didokumentasikan bersama citra hasil praproses, peta aktivasi, *overlay*, label acuan, prediksi, probabilitas, sumber, konfigurasi, dan *seed*. Perbandingan utama mempertahankan kelas target yang sama walaupun prediksi antarmodel berbeda; peta kelas acuan pada kasus salah tidak boleh disebut penjelasan kelas yang diprediksi tanpa keterangan tambahan. Interpretasi diarahkan pada area yang tampak memiliki aktivasi, termasuk wilayah anatomi dan bagian nonanatomi. Delapan contoh bersifat ilustratif, bukan dasar untuk menyimpulkan mekanisme anatomis secara umum. Tanpa anotasi struktur atau penilaian pakar, Grad-CAM tidak membuktikan lokasi biologis penentu jenis kelamin, tidak menggantikan pemeriksaan kebocoran informasi, dan tidak membenarkan atribusi kausal perbedaan performa kepada perangkat radiografi.

## 4.2 Perhitungan Manual

Perhitungan manual digunakan untuk menjelaskan hubungan antara representasi fitur, keluaran klasifikasi, fungsi objektif, pembaruan parameter, evaluasi, dan visualisasi. Seluruh angka pada bagian ini merupakan contoh sintetis yang dibuat untuk ilustrasi, bukan keluaran citra penelitian, bobot EfficientNet-B4 yang telah dilatih, atau hasil skenario E1–E4. Dimensi fitur diperkecil agar setiap operasi dapat ditelusuri tanpa menghitung seluruh blok jaringan. Dasar matematis mengacu pada Bab II, sedangkan contoh berikut memperlihatkan penerapannya secara berurutan. Pembulatan digunakan pada penyajian akhir; perhitungan antara menggunakan nilai dengan presisi lebih tinggi agar selisih pembulatan tidak disalahartikan sebagai perbedaan metode.

### 4.2.1 Perhitungan Keluaran Kepala Klasifikasi

Ilustrasi dimulai dari tiga peta fitur berukuran 2 × 2 yang dianggap sebagai keluaran ekstraktor fitur sederhana. Peta tersebut tidak mewakili jumlah kanal atau ukuran spasial EfficientNet-B4 sebenarnya. Agregasi rata-rata mengubah setiap peta menjadi satu nilai, sehingga hasilnya merupakan vektor dengan tiga komponen. Untuk menjaga keterhubungan perhitungan, vektor yang sama digunakan pada contoh kepala klasifikasi dan BCE berikutnya. Operasi *dropout* tidak dimodelkan dalam contoh numerik ini; pemetaan linear dihitung langsung dari vektor agregasi. Penyederhanaan tersebut menjelaskan operasi inti, bukan menyatakan bahwa *dropout* dihapus dari rancangan pelatihan model penelitian.

**Tabel 4.4 Peta Fitur Sintetis dan Hasil Agregasi Rata-Rata**

| Kanal | Nilai pada peta fitur 2 × 2, menurut baris | Jumlah nilai elemen | Rata-rata |
| --- | --- | --- | --- |
| $A^1$ | $(0{,}2;\ 0{,}4)$ dan $(0{,}6;\ 0{,}8)$ | 2,0 | 0,5 |
| $A^2$ | $(0{,}1;\ 0{,}1)$ dan $(0{,}3;\ 0{,}3)$ | 0,8 | 0,2 |
| $A^3$ | $(0{,}4;\ 0{,}8)$ dan $(0{,}8;\ 1{,}2)$ | 3,2 | 0,8 |

Untuk kanal ke-$k$, agregasi rata-rata dinyatakan sebagai:

$$
h_k=\frac{1}{HW}\sum_{r=1}^{H}\sum_{s=1}^{W}A^k_{rs}.
\tag{4.1}
$$

Pada **Tabel 4.4**, $H=W=2$, sehingga setiap jumlah elemen dibagi empat. Hasilnya adalah vektor $\mathbf{h}=(0{,}5;\ 0{,}2;\ 0{,}8)$. Jika bobot kepala ilustratif $\mathbf{w}=(0{,}2;\ -0{,}4;\ 0{,}6)$ dan bias $b=0$, satu *logit* dihitung melalui pemetaan linear:

$$
z=\mathbf{w}^{\mathsf T}\mathbf{h}+b
=(0{,}2\times0{,}5)+(-0{,}4\times0{,}2)+(0{,}6\times0{,}8)
=0{,}5.
\tag{4.2}
$$

Probabilitas kelas positif diperoleh menggunakan sigmoid:

$$
p=\sigma(z)=\frac{1}{1+e^{-z}}
=\frac{1}{1+e^{-0{,}5}}
\approx0{,}622459.
\tag{4.3}
$$

Dengan laki-laki sebagai kelas positif dan ambang 0,5, probabilitas 0,622459 menghasilkan prediksi laki-laki. Keputusan tersebut hanya menunjukkan pemetaan skor ilustratif ke kelas menurut aturan penelitian. Nilai probabilitas tidak menyatakan kepastian biologis atau probabilitas klinis yang telah dikalibrasi. Apabila label acuan contoh ini adalah laki-laki, prediksinya benar, tetapi nilai kesalahannya belum nol karena probabilitas masih berbeda dari label 1. Hubungan antara label, probabilitas, dan besarnya kesalahan diperlihatkan melalui BCE pada bagian berikutnya, tanpa memperlakukan satu contoh benar sebagai ukuran kinerja model secara keseluruhan.

### 4.2.2 Perhitungan *Binary Cross-Entropy*

Untuk melanjutkan contoh sebelumnya, label acuan ditetapkan $y=1$ dan probabilitas $p=0{,}622459$. Fungsi *binary cross-entropy* (BCE) menilai kesesuaian probabilitas kelas positif dengan label biner, bukan hanya apakah keputusan kelas benar atau salah. Pada satu sampel, label 1 mempertahankan suku logaritma probabilitas positif, sedangkan label 0 mempertahankan suku logaritma komplemennya. Perhitungan memakai logaritma natural. Karena penelitian menggunakan BCE tanpa pembobotan kelas, tidak ada faktor pengali kelas positif atau negatif pada contoh ini. Pengodean label dan bentuk keluaran tetap sama dengan rancangan pada 4.1.3.

$$
\ell(y,p)=-\left[y\ln(p)+(1-y)\ln(1-p)\right].
\tag{4.4}
$$

Substitusi label dan probabilitas memberikan:

$$
\ell(1,0{,}622459)=-\ln(0{,}622459)
\approx0{,}474077.
\tag{4.5}
$$

Untuk menunjukkan akibat label yang berbeda pada skor yang sama, apabila label acuannya $y=0$, kesalahan menjadi $-\ln(1-0{,}622459)\approx0{,}974077$. Nilai kedua lebih besar karena skor lebih mendukung kelas positif daripada label negatif. Perbandingan ini merupakan dua keadaan ilustratif, bukan perubahan label pada citra penelitian. Pada sejumlah sampel, fungsi objektif pelatihan menggunakan rerata BCE sesuai aturan reduksi yang dipilih. Kesalahan satu sampel tidak sama dengan rerata kesalahan satu kelompok data dan tidak dapat digunakan sebagai pengganti evaluasi melalui matriks kebingungan atau metrik klasifikasi.

Perhitungan berbasis *logit* yang ekuivalen secara matematis dapat ditulis sebagai:

$$
\ell(y,z)=\max(z,0)-yz+\ln\left(1+e^{-|z|}\right).
\tag{4.6}
$$

Untuk $z=0{,}5$ dan $y=1$, persamaan tersebut menghasilkan $0{,}5-0{,}5+\ln(1+e^{-0{,}5})\approx0{,}474077$. Kesamaan nilai menjelaskan hubungan BCE konseptual dengan implementasi berbasis *logit*. Pada model penelitian, *logit* langsung diberikan kepada BCE berbasis *logit*, sementara sigmoid terpisah dipakai ketika probabilitas diperlukan. Pendekatan tersebut menghindari perhitungan sigmoid berulang dan menangani skor ekstrem dengan lebih stabil ([PyTorch, tanpa tahun](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html)). Contoh yang disajikan tetap bersifat matematis; kesesuaian hasil fungsi pustaka dengan contoh akan diperiksa pada tahap implementasi.

### 4.2.3 Perhitungan Pembaruan Parameter dengan Adam

Ilustrasi pembaruan parameter menggunakan bobot pertama kepala klasifikasi, yaitu $w_1=0{,}2$, dan sampel berlabel positif pada contoh sebelumnya. Gradien BCE terhadap *logit* adalah $p-y$, sehingga gradien terhadap bobot pertama diperoleh melalui perkalian dengan komponen fitur $h_1=0{,}5$. Contoh hanya menggunakan satu sampel dan satu parameter; seluruh parameter lain tidak dimanualisasi. Pada pelatihan sebenarnya, gradien fungsi objektif kelompok sampel diteruskan melalui kepala dan ekstraktor fitur. Dengan demikian, contoh ini menjelaskan satu langkah lokal dalam mekanisme optimisasi, bukan simulasi lengkap pelatihan EfficientNet-B4 atau perubahan kinerja sesudah satu pembaruan.

$$
g_1=\frac{\partial\ell}{\partial w_1}
=(p-y)h_1
=(0{,}622459-1)\times0{,}5
\approx-0{,}188770.
\tag{4.7}
$$

Adam menggunakan estimasi momen pertama dan kedua gradien serta koreksi bias ([Kingma dan Ba, 2015](https://arxiv.org/abs/1412.6980)). Untuk ilustrasi tanpa *weight decay*, dipilih $\eta=10^{-4}$, $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\epsilon=10^{-8}$, dan keadaan awal $m_0=v_0=0$. Koefisien momen dan konstanta stabilitas sesuai nilai bawaan yang didokumentasikan PyTorch, sedangkan *learning rate* mengikuti contoh rancangan awal, bukan nilai bawaan pustaka ([PyTorch, tanpa tahun](https://docs.pytorch.org/docs/main/generated/torch.optim.Adam.html)). Persamaan pembaruan pada langkah ke-$t$ adalah:

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\\
\widehat m_t&=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},\\
w_t&=w_{t-1}-\eta\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\end{aligned}
\tag{4.8}
$$

Pada persamaan pembaruan, $w_t$ menyatakan nilai bobot pertama kepala pada iterasi ke-$t$, bukan indeks kanal. Pada langkah pertama, hasilnya adalah:

$$
\begin{aligned}
m_1&\approx-0{,}0188770334,\\
v_1&\approx0{,}0000356342,\\
\widehat m_1&\approx-0{,}1887703344,\\
\widehat v_1&\approx0{,}0356342391,\\
w_1^{\mathrm{baru}}
&=0{,}2-10^{-4}\frac{-0{,}1887703344}{\sqrt{0{,}0356342391}+10^{-8}}
\approx0{,}200100.
\end{aligned}
\tag{4.9}
$$

Gradien negatif membuat bobot pertama bertambah pada langkah ini. Jika komponen fitur lainnya dipertahankan, perubahan bobot tersebut meningkatkan *logit* untuk sampel ilustratif yang sama. Keadaan ini konsisten dengan label positif, tetapi tidak menjamin peningkatan metrik pada sampel lain. Momen Adam akan bergantung pada riwayat gradien pada langkah berikutnya, sehingga besar pembaruan tidak selalu sama dengan *learning rate*. Contoh juga tidak memakai penalti *weight decay*; kandidat yang menggunakannya memiliki perhitungan gradien efektif yang berbeda sesuai implementasi pengoptimal. Parameter optimisasi yang benar-benar digunakan tetap dicatat pada implementasi dan tidak disimpulkan dari angka ilustrasi ini.

### 4.2.4 Perhitungan Metrik Evaluasi

Evaluasi diilustrasikan menggunakan sepuluh sampel sintetis pada **Tabel 4.5**. Label 1 menunjukkan laki-laki dan label 0 menunjukkan perempuan, dengan keputusan kelas berdasarkan ambang 0,5. Skor pada tabel sengaja dipilih untuk memperlihatkan prediksi benar dan salah serta perbedaan metrik berbasis ambang dengan metrik pemeringkatan. Skor tersebut diberikan sebagai data ilustratif tersendiri, bukan seluruhnya dihitung dari vektor fitur pada 4.2.1. Tabel ini tidak mewakili bagian uji FKG UB atau IIUM. Pada eksperimen sebenarnya, setiap skenario, konfigurasi, dan *seed* menghasilkan tabel prediksinya sendiri sebelum metrik dihitung.

**Tabel 4.5 Label dan Probabilitas Sepuluh Sampel Sintetis**

| Sampel | Label acuan | Probabilitas laki-laki | Prediksi pada ambang 0,5 | Kategori |
| --- | --- | --- | --- | --- |
| S1 | 1 | 0,90 | 1 | TP |
| S2 | 1 | 0,80 | 1 | TP |
| S3 | 1 | 0,70 | 1 | TP |
| S4 | 1 | 0,30 | 0 | FN |
| S5 | 0 | 0,60 | 1 | FP |
| S6 | 0 | 0,55 | 1 | FP |
| S7 | 0 | 0,40 | 0 | TN |
| S8 | 0 | 0,20 | 0 | TN |
| S9 | 0 | 0,10 | 0 | TN |
| S10 | 0 | 0,05 | 0 | TN |

Dengan laki-laki sebagai kelas positif, **Tabel 4.5** menghasilkan TP = 3, FN = 1, FP = 2, dan TN = 4. Matriks kebingungan pada **Tabel 4.6** menggunakan baris label acuan dan kolom prediksi. Orientasi ini dinyatakan secara eksplisit agar posisi FN tidak tertukar dengan FP ketika metrik dihitung. Jumlah baris perempuan adalah enam sampel, sedangkan jumlah baris laki-laki adalah empat sampel. Dukungan kelas tersebut diperlukan untuk membaca sensitivitas dan spesifisitas serta memahami mengapa akurasi keseluruhan tidak identik dengan rerata kinerja kedua kelas.

**Tabel 4.6 Matriks Kebingungan Contoh Sintetis**

| Label acuan | Prediksi perempuan (0) | Prediksi laki-laki (1) | Jumlah |
| --- | --- | --- | --- |
| Perempuan (0) | TN = 4 | FP = 2 | 6 |
| Laki-laki (1) | FN = 1 | TP = 3 | 4 |
| Jumlah | 5 | 5 | 10 |

$$
\begin{aligned}
\mathrm{Accuracy}&=\frac{TP+TN}{TP+TN+FP+FN}
=\frac{7}{10}=0{,}700000,\\
\mathrm{Precision}&=\frac{TP}{TP+FP}=\frac{3}{5}=0{,}600000,\\
\mathrm{Recall}&=\frac{TP}{TP+FN}=\frac{3}{4}=0{,}750000,\\
\mathrm{Specificity}&=\frac{TN}{TN+FP}=\frac{4}{6}\approx0{,}666667,\\
F_1&=\frac{2TP}{2TP+FP+FN}=\frac{6}{9}\approx0{,}666667,\\
\mathrm{BA}&=\frac{1}{2}(\mathrm{Recall}+\mathrm{Specificity})
=\frac{1}{2}\left(\frac{3}{4}+\frac{4}{6}\right)
\approx0{,}708333.
\end{aligned}
\tag{4.10}
$$

Hasil ilustrasi menunjukkan *accuracy* 70,00% dan *balanced accuracy* 70,83%. Perbedaan ini terjadi karena *accuracy* menghitung proporsi benar dari seluruh sampel, sedangkan *balanced accuracy* memberi kontribusi sama pada sensitivitas laki-laki dan sensitivitas perempuan. *Precision* laki-laki sebesar 60,00% berarti tiga dari lima prediksi positif sesuai label acuan. *Recall* laki-laki sebesar 75,00% berarti tiga dari empat sampel positif terdeteksi. F1 sebesar 66,67% merangkum *precision* dan *recall* kelas positif, tetapi tidak memasukkan TN secara langsung. Karena itu, metrik utama dan pelengkap dibaca bersama, bukan dipertukarkan sebagai ukuran yang menjawab pertanyaan identik.

AUC-ROC dihitung dari skor kontinu. Untuk contoh kecil tanpa skor seri ini, perhitungannya dapat ditunjukkan melalui proporsi pasangan positif–negatif yang memiliki urutan skor benar, ekuivalen dengan luas kurva ROC empiris ([Fawcett, 2006](https://doi.org/10.1016/j.patrec.2005.10.010)). Terdapat $4\times6=24$ pasangan. S1, S2, dan S3 masing-masing memiliki skor lebih tinggi daripada seluruh enam sampel negatif; S4 hanya memiliki skor lebih tinggi daripada S8, S9, dan S10. Jumlah pasangan yang berurutan benar adalah $6+6+6+3=21$, sehingga:

$$
\mathrm{AUC}=\frac{21}{24}=0{,}875000.
\tag{4.11}
$$

Skor AUC 0,875 tidak berarti akurasi pada ambang 0,5 juga 87,5%. AUC menilai urutan skor pada pasangan kelas, sementara matriks kebingungan menggunakan satu ambang tertentu. Apabila pasangan mempunyai skor sama, kontribusinya pada perhitungan pasangan adalah setengah; apabila salah satu kelas tidak tersedia, AUC dan BA dinyatakan tidak terdefinisi. Untuk metrik lain, aturan NA mengikuti penyebut masing-masing. Ilustrasi tidak mengganti ambang penelitian atau menjadi dasar pemilihan model. Dalam pelaporan eksperimen, seluruh nilai per-*seed*, rerata, simpangan baku, dan selisih internal–lintas sumber tetap mengikuti rancangan pada 4.1.5.

### 4.2.5 Perhitungan Grad-CAM

Ilustrasi Grad-CAM menggunakan kembali tiga peta fitur pada **Tabel 4.4**, sehingga hubungan antara agregasi fitur dan visualisasi dapat ditelusuri. Target contoh ditetapkan kelas laki-laki dengan skor $s^1=z$, sesuai label positif pada contoh BCE. Kepala ilustratif memakai agregasi rata-rata dan pemetaan linear tanpa *dropout*, sehingga gradien terhadap tiap lokasi peta fitur dapat dihitung langsung. Ini merupakan keadaan sederhana untuk menjelaskan operasi Grad-CAM, bukan bentuk numerik seluruh jaringan penelitian. Pada model sebenarnya, gradien diperoleh melalui propagasi balik dari skor target terhadap lapisan konvolusional yang dipilih, sementara parameter model tidak diperbarui ketika visualisasi dibuat.

Grad-CAM membentuk bobot kanal dari rata-rata gradien skor target terhadap lokasi spasial, kemudian menggabungkan peta fitur dengan aktivasi ReLU ([Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)):

$$
\alpha_k^c=\frac{1}{HW}\sum_{r=1}^{H}\sum_{s=1}^{W}
\frac{\partial s^c}{\partial A^k_{rs}},\qquad
L^c=\operatorname{ReLU}\left(\sum_k\alpha_k^c A^k\right).
\tag{4.12}
$$

Karena $z=\sum_k w_k\left(\frac{1}{4}\sum_{r,s}A^k_{rs}\right)+b$, gradien pada setiap lokasi kanal adalah $w_k/4$. Gradien konstan pada empat lokasi dalam kanal yang sama; rata-ratanya tetap $w_k/4$, bukan $w_k$. Dengan bobot linear pada 4.2.1, bobot kanal Grad-CAM menjadi:

$$
\alpha_1^1=0{,}05,\qquad
\alpha_2^1=-0{,}10,\qquad
\alpha_3^1=0{,}15.
\tag{4.13}
$$

Penggabungan ketiga peta fitur menghasilkan:

$$
\begin{aligned}
L^1&=\operatorname{ReLU}\left(0{,}05A^1-0{,}10A^2+0{,}15A^3\right)\\
&=\operatorname{ReLU}\left(
\begin{bmatrix}
0{,}06&0{,}13\\
0{,}12&0{,}19
\end{bmatrix}\right)
=\begin{bmatrix}
0{,}06&0{,}13\\
0{,}12&0{,}19
\end{bmatrix}.
\end{aligned}
\tag{4.14}
$$

Seluruh elemen pada contoh ini positif, sehingga ReLU tidak mengubah nilainya. Untuk ilustrasi tampilan, peta dibagi nilai maksimum 0,19 dan menghasilkan $\left[\begin{smallmatrix}0{,}315789&0{,}684211\\0{,}631579&1{,}000000\end{smallmatrix}\right]$. Nilai paling tinggi berada di kanan bawah grid sintetis, tetapi lokasi itu tidak merujuk bagian anatomi OPG. Peta berukuran kecil kemudian dapat diinterpolasi ke ukuran citra untuk membuat *overlay*. Pembagian dengan maksimum merupakan aturan tampilan contoh; normalisasi, interpolasi, skala warna, dan transparansi visualisasi penelitian ditetapkan secara konsisten sebelum peta hasil dianalisis. Peta bernilai nol seluruhnya harus ditangani tanpa pembagian dengan nol.

Untuk kelas perempuan, skor target mengikuti rancangan $s^0=-z$, sehingga gradien dan bobot kanal berubah tanda sebelum ReLU. Pada contoh tertentu, perubahan ini dapat menghasilkan peta nol dan bukan otomatis kesalahan perhitungan. Target visualisasi harus tetap dicantumkan karena peta kelas acuan tidak selalu menjelaskan kelas yang diprediksi model. Perhitungan manual ini hanya memperlihatkan cara membentuk peta aktivasi. Interpretasi hasil penelitian tetap terbatas pada area yang tampak memiliki aktivasi dan tidak menyimpulkan lokasi biologis penentu jenis kelamin, diagnosis, ataupun pengaruh kausal perangkat radiografi.
