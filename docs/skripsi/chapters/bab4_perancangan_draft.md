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

Perhitungan manual disusun menggunakan contoh berdimensi kecil untuk menelusuri operasi utama EfficientNet-B4, mulai dari masukan hingga gradien kembali ke konvolusi awal. Seluruh nilai merupakan data dan parameter sintetis, bukan radiograf, bobot pralatih, atau hasil eksperimen penelitian. Contoh memuat konvolusi, normalisasi, SiLU, ekspansi kanal, konvolusi *depthwise*, *squeeze-and-excitation*, proyeksi, residual, *stochastic depth*, *pooling*, *dropout*, kepala linear, BCE, serta pembaruan Adam. Operasi berulang diwakili satu blok kecil; perubahan dimensi jaringan B4 sebenarnya dijelaskan terpisah. Penyederhanaan angka ini tidak menjadi perubahan arsitektur yang digunakan dalam penelitian. Angka antara dihitung dengan presisi lebih tinggi daripada pembulatan pada tabel.

### 4.2.1 Pemetaan EfficientNet-B4 dan Penetapan Contoh Kecil

Pemetaan pada **Tabel 4.4** menunjukkan jalur dimensi EfficientNet-B4 yang direncanakan menerima tiga kanal berukuran 380 × 380. Konfigurasi kanal dan pengulangan mengikuti implementasi Torchvision; penyeimbangan ukuran jaringan mengacu pada Tan dan Le (2019). Tabel menunjukkan bentuk keluaran setelah seluruh blok pada suatu tahap, sedangkan langkah spasial menunjukkan *stride* blok pertama. Blok berikutnya mempertahankan ukuran spasial. Kepala ImageNet diganti dengan satu keluaran biner sesuai rancangan penelitian. Dimensi tersebut merupakan spesifikasi rancangan yang perlu diperiksa pada implementasi, bukan hasil pelatihan ([Tan dan Le, 2019](https://proceedings.mlr.press/v97/tan19a.html); [Torchvision, tanpa tahun](https://docs.pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html)).

**Tabel 4.4 Pemetaan Tahap EfficientNet-B4 untuk Masukan 380 × 380**

| Tahap | Operasi utama | Rasio ekspansi | Kernel | *Stride* pertama | Pengulangan | Keluaran C × H × W |
| --- | --- | --- | --- | --- | --- | --- |
| Masukan | Tensor citra | — | — | — | — | 3 × 380 × 380 |
| Konvolusi awal | Konvolusi, BN, SiLU | — | 3 × 3 | 2 | 1 | 48 × 190 × 190 |
| Tahap 1 | MBConv | 1 | 3 × 3 | 1 | 2 | 24 × 190 × 190 |
| Tahap 2 | MBConv | 6 | 3 × 3 | 2 | 4 | 32 × 95 × 95 |
| Tahap 3 | MBConv | 6 | 5 × 5 | 2 | 4 | 56 × 48 × 48 |
| Tahap 4 | MBConv | 6 | 3 × 3 | 2 | 6 | 112 × 24 × 24 |
| Tahap 5 | MBConv | 6 | 5 × 5 | 1 | 6 | 160 × 24 × 24 |
| Tahap 6 | MBConv | 6 | 5 × 5 | 2 | 8 | 272 × 12 × 12 |
| Tahap 7 | MBConv | 6 | 3 × 3 | 1 | 2 | 448 × 12 × 12 |
| Konvolusi akhir | Konvolusi, BN, SiLU | — | 1 × 1 | 1 | 1 | 1.792 × 12 × 12 |
| Agregasi dan kepala | *Pooling*, *flatten*, *dropout*, linear | — | — | — | — | Vektor 1.792 → satu *logit* |

MBConv pada rasio ekspansi 1 tidak memerlukan konvolusi ekspansi tambahan. Jalur residual hanya digunakan ketika *stride* bernilai 1 dan jumlah kanal masuk sama dengan kanal keluar. Pada keadaan lain, keluaran blok diteruskan tanpa penjumlahan dengan masukan. Konvolusi *depthwise* memproses kanal secara terpisah, sedangkan konvolusi 1 × 1 menghubungkan kanal. Dengan demikian, satu blok perwakilan tidak memiliki bentuk tensor yang identik dengan seluruh tahap B4, tetapi dapat memperlihatkan jenis operasi dan aliran gradien yang sama. Contoh berikut memilih bentuk yang memungkinkan residual agar kedua jalur gradien dapat dihitung, tanpa mengklaim mewakili semua blok secara numerik.

Masukan sintetis terdiri atas satu sampel dengan tiga kanal yang mempunyai nilai sama, sehingga menyerupai replikasi intensitas menjadi tiga kanal. Angka langsung ditetapkan sebagai tensor ilustratif; proses normalisasi ImageNet tidak dilakukan ulang pada contoh. Tiap kanal berukuran 4 × 4:

$$
X^{(1)}=X^{(2)}=X^{(3)}=
\begin{bmatrix}
0{,}1&0{,}2&0{,}3&0{,}4\\
0{,}5&0{,}6&0{,}7&0{,}8\\
0{,}9&1{,}0&1{,}1&1{,}2\\
1{,}3&1{,}4&1{,}5&1{,}6
\end{bmatrix}.
\tag{4.1}
$$

**Tabel 4.5 Konfigurasi Lengkap Contoh Jaringan Kecil**

| Komponen | Parameter ilustratif dan aturan | Keluaran |
| --- | --- | --- |
| Konvolusi awal | Satu keluaran; tiga kernel 3 × 3 berisi 1/30; *stride* 2, *padding* nol selebar 1, tanpa bias | 1 × 2 × 2 |
| BN awal dan SiLU | $\epsilon=10^{-5}$; $\gamma=1$, $\beta=0$ | 1 × 2 × 2 |
| Ekspansi 1 × 1 | Bobot 0,8 dan 1,2; tanpa bias; BN dan SiLU | 2 × 2 × 2 |
| *Depthwise* | Dua kernel 3 × 3; *stride* 1, *padding* nol selebar 1; tanpa bias; BN dan SiLU | 2 × 2 × 2 |
| Reduksi SE | *Pooling* spasial; bobot $(0{,}4;\ -0{,}2)$, bias 0,1; SiLU | Satu nilai |
| Ekspansi SE | Bobot $(0{,}5;\ -0{,}3)$, bias $(0{,}05;\ -0{,}05)$; sigmoid | Dua pengali kanal |
| Proyeksi 1 × 1 | Bobot $(0{,}7;\ -0{,}4)$; tanpa bias; BN tanpa aktivasi | 1 × 2 × 2 |
| *Stochastic depth* dan residual | Peluang dipertahankan 0,8; *mask* cabang 1; keluaran cabang dibagi 0,8 lalu dijumlahkan dengan masukan blok | 1 × 2 × 2 |
| Konvolusi akhir 1 × 1 | Bobot $(0{,}9;\ -0{,}6)$; tanpa bias; BN dan SiLU | 2 × 2 × 2 |
| BN akhir | $\gamma=(1;1)$, $\beta=(0{,}1;-0{,}1)$ | 2 × 2 × 2 |
| BN ekspansi, *depthwise*, dan proyeksi | $\gamma=1$, $\beta=0$ per kanal; $\epsilon=10^{-5}$ | Bentuk tidak berubah |
| Kepala | *Pooling*; *dropout* dengan peluang dipertahankan 0,6 dan *mask* $(1;0)$; bobot $(0{,}8;-0{,}5)$, bias 0,1 | Satu *logit* |
| Label dan objektif | $y=1$; BCE tanpa pembobotan | Satu nilai *loss* |

Rasio ekspansi dua pada contoh dipilih agar penambahan kanal dapat dihitung dengan sedikit angka; rasio ini bukan konfigurasi MBConv pada **Tabel 4.4**. Semua *mask* ditetapkan terlebih dahulu untuk menelusuri satu realisasi pelatihan dan tetap sama ketika gradien diperiksa. Peluang *stochastic depth* pada contoh juga tidak menyatakan bahwa semua blok B4 memakai peluang yang sama. Seluruh BN dihitung pada mode pelatihan menggunakan empat lokasi spasial per kanal dalam satu sampel. Bias tidak ditambahkan pada konvolusi yang diikuti BN; bias pada dua pemetaan SE dan kepala tetap digunakan. Setiap pengecualian tersebut dinyatakan agar perhitungan tidak dibaca sebagai perubahan model penelitian.

### 4.2.2 Perhitungan Konvolusi Awal, Normalisasi, dan SiLU

Konvolusi pada contoh menggunakan konvensi korelasi silang seperti operasi konvolusi jaringan, yaitu kernel tidak dibalik ketika ditempatkan pada masukan. Untuk ukuran masukan $H$, kernel $k$, *padding* $p_0$, *stride* $s_0$, dan dilasi 1, dimensi keluaran adalah $\lfloor(H+2p_0-k)/s_0\rfloor+1$. Dengan masukan 4 × 4, kernel 3 × 3, *padding* 1, dan *stride* 2, diperoleh keluaran 2 × 2. Semua kanal berkontribusi melalui penjumlahan hasil perkalian. Nilai pada lokasi yang berada di luar citra dianggap nol, sehingga lokasi tepi tidak memakai jumlah nilai masukan yang sama dengan lokasi tengah.

$$
V_{rs}=\sum_c\sum_{i=0}^{2}\sum_{j=0}^{2}
K_{cij}X^{(c)}_{2r+i-1,\;2s+j-1}.
\tag{4.2}
$$

Untuk lokasi kiri atas, nilai masukan tidak nol adalah 0,1; 0,2; 0,5; dan 0,6 pada setiap kanal. Dengan tiga kanal identik, hasilnya $3(1/30)(0{,}1+0{,}2+0{,}5+0{,}6)=0{,}14$. Perhitungan seluruh lokasi memberikan:

$$
V=\begin{bmatrix}0{,}14&0{,}30\\0{,}57&0{,}99\end{bmatrix}.
\tag{4.3}
$$

Normalisasi pelatihan memakai rerata dan varians populasi atas lokasi dalam kanal. Untuk empat nilai pada $V$, rerata $\mu=0{,}5$ dan varians $v=0{,}10365$. Dengan parameter skala $\gamma$ dan geser $\beta$, keluaran BN dan fungsi SiLU dihitung melalui:

$$
\begin{aligned}
\mu&=\frac{1}{M}\sum_j v_j,&
v&=\frac{1}{M}\sum_j(v_j-\mu)^2,\\
\widehat v_j&=\frac{v_j-\mu}{\sqrt{v+\epsilon}},&
u_j&=\gamma\widehat v_j+\beta,\\
\phi(u)&=u\sigma(u).
\end{aligned}
\tag{4.4}
$$

Untuk $\gamma=1$, $\beta=0$, dan $\epsilon=10^{-5}$, hasil normalisasi dan aktivasi awal adalah:

$$
U=\begin{bmatrix}-1{,}118142&-0{,}621190\\0{,}217416&1{,}521915\end{bmatrix},\qquad
B=\begin{bmatrix}-0{,}275461&-0{,}217113\\0{,}120479&1{,}249219\end{bmatrix}.
\tag{4.5}
$$

Pada mode evaluasi, BN menggunakan statistik tersimpan, bukan menghitung ulang statistik dari sumber uji. Pembaruan statistik tersimpan merupakan perubahan keadaan BN, bukan pembaruan parameter oleh Adam. Sebagai ilustrasi, dengan momentum 0,1, rerata tersimpan awal 0 dan varians tersimpan awal 1, rerata baru adalah 0,05. Varians sampel tak bias adalah $(4/3)0{,}10365=0{,}1382$, sehingga varians tersimpan baru $0{,}9(1)+0{,}1(0{,}1382)=0{,}91382$. Varians tak bias untuk pembaruan tersebut berbeda dari varians yang digunakan pada *forward* pelatihan ([PyTorch, tanpa tahun](https://docs.pytorch.org/docs/main/generated/torch.nn.BatchNorm2d.html)). Nilai tersimpan dari satu langkah ini bukan estimasi akhir penelitian.

### 4.2.3 Perhitungan *Forward* pada Blok MBConv

Hubungan cabang blok diperlihatkan pada **Gambar 4.3**. Peta hasil *depthwise* mempunyai dua peran: menjadi masukan pembobotan fitur dan menjadi sumber statistik spasial bagi SE. Masukan blok juga melewati jalur identitas untuk residual. Hubungan ini menjelaskan mengapa *backward* harus menjumlahkan kontribusi dari beberapa jalur, bukan mengikuti satu rantai linear saja. Diagram dibatasi pada satu blok perwakilan; konvolusi awal, akhir, dan kepala tetap dijelaskan pada bagian yang bersesuaian. Bentuk blok dalam contoh dipilih agar kanal masuk dan keluar sama, sehingga jalur residual sah.

```mermaid
flowchart TD
    B[Masukan blok B] --> E[Ekspansi 1 x 1 lalu BN dan SiLU]
    E --> D[Depthwise lalu BN dan SiLU]
    D --> T[Perkalian fitur dengan pengali kanal]
    D --> S[Pooling lalu reduksi SE dan SiLU]
    S --> G[Ekspansi SE dan sigmoid]
    G --> T
    T --> P[Proyeksi 1 x 1 dan BN tanpa aktivasi]
    P --> SD[Stochastic depth dengan mask tetap]
    SD --> R[Penjumlahan residual R]
    B --> R
```

**Gambar 4.3 Alur Komputasi Blok MBConv Berdimensi Kecil**

Konvolusi ekspansi 1 × 1 menghasilkan dua kanal dengan bobot 0,8 dan 1,2, sehingga nilai sebelum normalisasi adalah $V_{\mathrm{exp}}^1=0{,}8B$ dan $V_{\mathrm{exp}}^2=1{,}2B$. Kedua kanal dinormalisasi dan diberi SiLU untuk menghasilkan $E^1$ dan $E^2$. Selanjutnya, setiap kanal melewati kernel *depthwise* sendiri, bukan dijumlahkan lintas kanal. Contoh memakai kernel berikut dengan *stride* 1 dan *padding* 1:

$$
K_{\mathrm{dw}}^1=
\begin{bmatrix}0&0{,}1&0\\0{,}1&0{,}6&0{,}1\\0&0{,}1&0\end{bmatrix},
\quad
K_{\mathrm{dw}}^2=
\begin{bmatrix}0&-0{,}1&0\\0{,}2&0{,}5&0{,}1\\0&0&0{,}1\end{bmatrix}.
\tag{4.6}
$$

Untuk kanal pertama pada kiri atas, operasi menghasilkan $0{,}6E^1_{11}+0{,}1E^1_{12}+0{,}1E^1_{21}\approx-0{,}180165$. Hasil *depthwise* kemudian melalui BN dan SiLU, menghasilkan $D^1$ dan $D^2$. Ringkasan keluaran setiap tahap pada **Tabel 4.6** dihitung dari parameter yang sama, sehingga tidak menggunakan matriks berbeda yang tidak saling terhubung. Angka BN yang digunakan untuk reproduksi disajikan pada **Tabel 4.7**. Nilai negatif masih dapat muncul setelah SiLU; nilai tersebut bukan kesalahan penyalinan atau penggunaan ReLU. Perhitungan lapisan selanjutnya menggunakan angka sebelum pembulatan.

**Tabel 4.6 Keluaran *Forward* Contoh Blok dan Konvolusi Akhir**

| Tahap | Peta fitur 2 × 2 menurut kanal |
| --- | --- |
| Ekspansi sebelum BN | kanal 1: $\begin{bmatrix}-0{,}220369&-0{,}173690\\0{,}096384&0{,}999375\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}330553&-0{,}260535\\0{,}144575&1{,}499063\end{bmatrix}$ |
| Ekspansi sesudah BN dan SiLU | kanal 1: $\begin{bmatrix}-0{,}248895&-0{,}234231\\-0{,}074047&1{,}414627\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}248897&-0{,}234233\\-0{,}074048&1{,}414647\end{bmatrix}$ |
| *Depthwise* sebelum BN | kanal 1: $\begin{bmatrix}-0{,}180165&-0{,}023966\\0{,}072145&0{,}817948\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}006407&-0{,}166896\\0{,}129331&0{,}715937\end{bmatrix}$ |
| *Depthwise* sesudah BN dan SiLU | kanal 1: $\begin{bmatrix}-0{,}261757&-0{,}191109\\-0{,}112728&1{,}420008\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}194698&-0{,}269283\\-0{,}054638&1{,}377827\end{bmatrix}$ |
| Peta sesudah pengali SE | kanal 1: $\begin{bmatrix}-0{,}136643&-0{,}099763\\-0{,}058846&0{,}741278\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}093803&-0{,}129737\\-0{,}026324&0{,}663817\end{bmatrix}$ |
| Proyeksi sebelum BN | kanal 1: $\begin{bmatrix}-0{,}058129&-0{,}017940\\-0{,}030663&0{,}253368\end{bmatrix}$ |
| Proyeksi sesudah BN | kanal 1: $\begin{bmatrix}-0{,}752306&-0{,}433334\\-0{,}534315&1{,}719955\end{bmatrix}$ |
| Penjumlahan residual | kanal 1: $\begin{bmatrix}-1{,}215844&-0{,}758780\\-0{,}547415&3{,}399163\end{bmatrix}$ |
| Konvolusi akhir sebelum BN | kanal 1: $\begin{bmatrix}-1{,}094259&-0{,}682902\\-0{,}492673&3{,}059246\end{bmatrix}$; kanal 2: $\begin{bmatrix}0{,}729506&0{,}455268\\0{,}328449&-2{,}039498\end{bmatrix}$ |
| Fitur akhir sesudah BN dan SiLU | kanal 1: $\begin{bmatrix}-0{,}227733&-0{,}168945\\-0{,}132566&1{,}563257\end{bmatrix}$; kanal 2: $\begin{bmatrix}0{,}447281&0{,}259240\\0{,}181475&-0{,}253987\end{bmatrix}$ |

**Tabel 4.7 Rerata dan Varians BN pada Contoh *Forward* Pelatihan**

| Lokasi BN | Rerata menurut kanal | Varians menurut kanal |
| --- | --- | --- |
| Awal | $0{,}500000$ | $0{,}103650$ |
| Ekspansi | $0{,}175425$; $0{,}263137$ | $0{,}240919$; $0{,}542068$ |
| *Depthwise* | $0{,}171491$; $0{,}167991$ | $0{,}147410$; $0{,}111076$ |
| Proyeksi | $0{,}036659$ | $0{,}015865$ |
| Akhir | $0{,}197353$; $-0{,}131569$ | $2{,}777420$; $1{,}234409$ |

*Squeeze-and-excitation* (SE) memakai rerata spasial setiap kanal *depthwise* yang sudah diaktivasi. Hasil *squeeze* adalah $\mathbf{s}=(0{,}213604;0{,}214802)$. Dua nilai itu dipetakan ke satu nilai reduksi, diaktivasi dengan SiLU, lalu dikembangkan kembali menjadi dua skor kanal. Pemetaan pada vektor hasil *pooling* ekuivalen dengan konvolusi 1 × 1 pada tensor spasial 1 × 1. Sigmoid mengubah skor menjadi pengali tiap kanal. Pengali diterapkan pada semua lokasi dalam kanal yang sama, bukan dijadikan probabilitas jenis kelamin. Operasi ini mengikuti peran SE pada MBConv; nilai bobot yang digunakan tetap sintetis.

$$
\begin{aligned}
a&=0{,}4s_1-0{,}2s_2+0{,}1=0{,}142481,\\
q&=\phi(a)=0{,}076307,\\
\mathbf{e}&=(0{,}5q+0{,}05;\;-0{,}3q-0{,}05),\\
\mathbf{g}&=\sigma(\mathbf{e})=(0{,}522024;0{,}481785).
\end{aligned}
\tag{4.7}
$$

Keluaran berpembobot adalah $T^k_{rs}=g_kD^k_{rs}$. Konvolusi proyeksi membentuk satu kanal $V_{\mathrm{proj}}=0{,}7T^1-0{,}4T^2$, kemudian BN menghasilkan $Q$. Proyeksi tidak diberi SiLU sebelum residual, sehingga informasi tidak dikenai aktivasi tambahan yang tidak ada dalam susunan blok. Pada realisasi *stochastic depth* yang dipilih, *mask* cabang bernilai satu dan peluang dipertahankan 0,8; keluaran cabang diskalakan dengan membaginya dengan 0,8. Karena masukan dan keluaran blok sama-sama memiliki satu kanal serta ukuran 2 × 2, penjumlahan residual dapat dilakukan:

$$
R=B+\frac{Q}{0{,}8}
=\begin{bmatrix}-1{,}215844&-0{,}758780\\-0{,}547415&3{,}399163\end{bmatrix}.
\tag{4.8}
$$

Jika *mask* *stochastic depth* bernilai nol pada realisasi lain, keluaran menjadi $R=B$ dan gradien melalui cabang MBConv terputus untuk sampel tersebut, tetapi jalur identitas tetap ada. Pada mode evaluasi, *stochastic depth* dinonaktifkan dan cabang tidak dibagi peluang dipertahankan. Kondisi ini berbeda dari contoh pelatihan yang sedang dihitung. Untuk blok yang menurunkan resolusi atau mengubah jumlah kanal, residual tidak diterapkan; bentuk keluaran mengikuti operasi proyeksi. Rangkaian pada **Tabel 4.4** tetap memuat kedua jenis blok tersebut, walaupun contoh numerik lengkap memakai satu blok yang memiliki residual.

### 4.2.4 Perhitungan Konvolusi Akhir dan Kepala Klasifikasi

Sesudah residual, konvolusi akhir 1 × 1 menghasilkan dua kanal menggunakan bobot 0,9 dan −0,6. Kedua kanal melalui BN dengan skala satu dan geser masing-masing 0,1 serta −0,1, kemudian SiLU. Hasil akhirnya adalah $A^1$ dan $A^2$ pada **Tabel 4.6**. Konvolusi akhir ini mempertahankan ukuran spasial dan menyiapkan representasi sebelum agregasi, bukan langsung menghasilkan probabilitas kelas. *Pooling* rata-rata menghitung satu nilai dari empat lokasi setiap kanal; *flatten* hanya menyusun dua nilai tersebut menjadi vektor dan tidak mempunyai bobot yang perlu dilatih.

$$
h_k=\frac{1}{4}\sum_{r,s}A^k_{rs},\qquad
\mathbf{h}=(0{,}258503;0{,}158502).
\tag{4.9}
$$

*Dropout* pada contoh memakai peluang dipertahankan 0,6 dan *mask* $(1;0)$. Dengan *inverted dropout*, kanal yang dipertahankan dibagi 0,6, sedangkan kanal yang dijatuhkan bernilai nol. *Mask* ini adalah satu keadaan yang telah ditetapkan, bukan hasil pemilihan berdasarkan label atau performa. Kepala linear menggunakan bobot $(0{,}8;-0{,}5)$ dan bias 0,1:

$$
\begin{aligned}
\widetilde{\mathbf h}&=\frac{(1;0)\odot\mathbf h}{0{,}6}
=(0{,}430839;0),\\
z=0{,}8\widetilde h_1-0{,}5\widetilde h_2+0{,}1
=0{,}444671.
\end{aligned}
\tag{4.10}
$$

$$
p=\sigma(z)=\frac{1}{1+e^{-z}}\approx0{,}609371.
\tag{4.11}
$$

Pada ambang 0,5, skor tersebut dipetakan ke label laki-laki. Probabilitas tidak dimasukkan terlebih dahulu ke kepala atau fungsi BCE berbasis *logit* pada implementasi. Pada inferensi, *dropout* bertindak sebagai identitas tanpa *mask* dan tanpa pembagian 0,6. Apabila hanya kepala inferensi diterapkan pada peta $A$ yang sama, diperoleh $z_{\mathrm{lokal}}=0{,}8h_1-0{,}5h_2+0{,}1\approx0{,}227551$. Nilai lokal ini bukan keluaran *forward* evaluasi seluruh jaringan, karena statistik BN dan *stochastic depth* juga berubah perilaku ketika seluruh model masuk mode evaluasi. Pembedaan tersebut digunakan kembali pada ilustrasi Grad-CAM.

### 4.2.5 Perhitungan Fungsi Objektif BCE

Label acuan contoh pelatihan ditetapkan $y=1$. BCE dihitung menggunakan logaritma natural tanpa pembobotan kelas. Nilai kesalahan mempertimbangkan probabilitas, bukan hanya keputusan kelas benar atau salah. Oleh karena itu, prediksi laki-laki yang benar pada ambang 0,5 masih memiliki kesalahan positif ketika probabilitas belum satu. Ilustrasi ini memakai satu sampel sehingga tidak ada pembagian gradien tambahan akibat rerata beberapa sampel. Pada pelatihan penelitian, fungsi objektif kelompok sampel menggunakan reduksi yang ditetapkan dan tidak menggunakan label atau skor sumber uji untuk pembaruan parameter.

$$
\ell=-[y\ln(p)+(1-y)\ln(1-p)]
=-\ln(0{,}609371)
\approx0{,}495327.
\tag{4.12}
$$

Bentuk stabil yang dihitung langsung dari *logit* adalah $\ell(y,z)=\max(z,0)-yz+\ln(1+e^{-|z|})$. Dengan *logit* sebelum pembulatan, bentuk ini memberikan nilai yang sama dengan BCE probabilitas. Gradien terhadap *logit* menyederhana menjadi $p-y$, sehingga tahap sigmoid tidak perlu dimasukkan dua kali dalam aliran pembaruan. Contoh berikut memakai kesalahan tersebut untuk menelusuri seluruh jalur kecil sampai masukan dan kernel awal. Bentuk BCE dan pengodean label tetap konsisten dengan rancangan satu *logit*; ilustrasi tidak mengubah fungsi objektif menjadi *cross-entropy* multikelas atau menambahkan pembobotan kelas.

### 4.2.6 Perhitungan *Backward* dari Kepala hingga Konvolusi Awal

*Backward* dimulai dari $\delta_z=\partial\ell/\partial z=p-y\approx-0{,}390629$. Semua gradien pada bagian ini mengacu pada kesalahan BCE pelatihan yang sama, dengan *mask* *dropout* dan *stochastic depth* dipertahankan tetap. Pada kepala linear, gradien bobot adalah perkalian gradien *logit* dengan fitur masukan kepala, sedangkan gradien bias sama dengan gradien *logit*. Gradien fitur sebelum *dropout* dikalikan kembali dengan *mask* serta faktor skala yang sama seperti *forward*. Hal ini penting karena kanal yang dijatuhkan tidak menerima gradien melalui jalur kepala tersebut, walaupun gradien terhadap keluaran *dropout* pada kanal itu belum tentu nol.

$$
\begin{aligned}
\frac{\partial\ell}{\partial w_k}&=\delta_z\widetilde h_k,&
\delta_{\widetilde h_k}&=\delta_z w_k,\\
\delta_{h_k}&=\frac{m_k}{0{,}6}\delta_{\widetilde h_k},&
\delta_{A^k_{rs}}&=\frac{\delta_{h_k}}{4}.
\end{aligned}
\tag{4.13}
$$

Hasilnya $\partial\ell/\partial w_1\approx-0{,}168298$, $\partial\ell/\partial w_2=0$, dan $\partial\ell/\partial b\approx-0{,}390629$. Gradien *pooling* adalah $\delta_{h_1}\approx-0{,}520838$ dan $\delta_{h_2}=0$. Setiap lokasi $A^1$ menerima gradien $-0{,}130210$, sedangkan $A^2$ menerima nol. Nilai-nilai tersebut diteruskan melalui SiLU dan BN konvolusi akhir, kemudian bobot konvolusi akhir. Gradien tidak dapat dihitung hanya dengan mengalikan bobot dan mengabaikan turunan SiLU atau ketergantungan statistik BN.

Turunan SiLU dan BN pelatihan yang digunakan berulang dalam jalur tersebut adalah:

$$
\phi'(u)=\sigma(u)+u\sigma(u)[1-\sigma(u)],
\qquad
\delta_v=\delta_{\phi(v)}\phi'(v).
\tag{4.14}
$$

$$
\begin{aligned}
\delta_{v_j}&=
\frac{\gamma}{M\sqrt{v+\epsilon}}
\left[
M d_j-\sum_i d_i-\widehat v_j\sum_i d_i\widehat v_i
\right],\\
\delta_\gamma&=\sum_jd_j\widehat v_j,\qquad
\delta_\beta=\sum_jd_j.
\end{aligned}
\tag{4.15}
$$

Di sini $d_j$ adalah gradien terhadap keluaran *affine* BN, sedangkan $\widehat v_j$ adalah nilai ternormalisasi sebelum skala dan geser. Rumus memperhitungkan perubahan rerata dan varians ketika masukan BN berubah. Pada evaluasi dengan statistik tersimpan yang tetap, turunannya terhadap masukan cukup $\gamma/\sqrt{v_{\mathrm{tersimpan}}+\epsilon}$; bentuk itu tidak dipakai untuk menghitung *backward* pelatihan ini. Empat lokasi dalam suatu kanal saling terkait melalui statistik BN. Akibatnya, gradien tidak harus mempunyai tanda yang sama pada seluruh lokasi, walaupun gradien awal dari *pooling* seragam.

**Tabel 4.8 Gradien Antara pada Jalur *Backward* Jaringan Kecil**

| Titik komputasi | Gradien terhadap nilai pada titik tersebut |
| --- | --- |
| Residual | kanal 1: $\begin{bmatrix}0{,}001124373&-0{,}000195052\\-0{,}001109141&0{,}000179820\end{bmatrix}$ |
| Proyeksi sesudah BN | kanal 1: $\begin{bmatrix}0{,}001405467&-0{,}000243816\\-0{,}001386426&0{,}000224775\end{bmatrix}$ |
| Peta berpembobot SE | kanal 1: $\begin{bmatrix}0{,}007991929&-0{,}001248813\\-0{,}007572160&0{,}000829043\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}004566817&0{,}000713607\\0{,}004326949&-0{,}000473739\end{bmatrix}$ |
| *Depthwise* sesudah SiLU | kanal 1: $\begin{bmatrix}0{,}004174067&-0{,}000649824\\-0{,}003950764&0{,}000434867\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}002201267&0{,}000342762\\0{,}002083616&-0{,}000229284\end{bmatrix}$ |
| *Depthwise* sebelum BN | kanal 1: $\begin{bmatrix}0{,}002086941&0{,}000349173\\-0{,}003187216&0{,}000751102\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}001859855&-0{,}000224831\\0{,}002628620&-0{,}000543933\end{bmatrix}$ |
| Ekspansi sesudah SiLU | kanal 1: $\begin{bmatrix}0{,}000968360&0{,}000493308\\-0{,}001628525&0{,}000166857\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}001237756&-0{,}000244008\\0{,}001205523&-0{,}000195090\end{bmatrix}$ |
| Ekspansi sebelum BN | kanal 1: $\begin{bmatrix}0{,}000515673&0{,}000407586\\-0{,}001226062&0{,}000302803\end{bmatrix}$; kanal 2: $\begin{bmatrix}-0{,}000331566&-0{,}000150478\\0{,}000643361&-0{,}000161317\end{bmatrix}$ |
| Keluaran aktivasi awal | kanal 1: $\begin{bmatrix}0{,}001139032&-0{,}000049558\\-0{,}001317958&0{,}000228483\end{bmatrix}$ |
| Konvolusi awal sebelum BN | kanal 1: $\begin{bmatrix}0{,}000674456&0{,}000448895\\-0{,}002102474&0{,}000979123\end{bmatrix}$ |

Pada penjumlahan residual, gradien dari $R$ dikirim ke jalur identitas dan cabang MBConv. Untuk *mask* satu, gradien $Q$ adalah $\delta_R/0{,}8$; pada *mask* nol, cabang itu menerima nol. Sesudah turunan BN proyeksi, konvolusi proyeksi meneruskan gradien dengan pengali 0,7 dan −0,4 ke dua kanal $T$. Gradien terhadap parameter proyeksi diperoleh dari penjumlahan perkalian gradien tiap lokasi dengan nilai $T$ yang bersesuaian. Jalur identitas bukan pengganti gradien cabang: keduanya dijumlahkan ketika kembali ke $B$. Ringkasan dalam **Tabel 4.8** memasukkan kedua kontribusi tersebut.

Pada SE, perkalian $T^k_j=g_kD^k_j$ memberikan jalur langsung ke $D$ dan jalur melalui pengali kanal. Dengan $j$ sebagai lokasi spasial, gradien adalah:

$$
\begin{aligned}
\delta_{g_k}&=\sum_j\delta_{T^k_j}D^k_j,\\
\delta_{e_k}&=\delta_{g_k}g_k(1-g_k),\\
\delta_q&=\sum_k u_k\delta_{e_k},\\
\delta_a&=\delta_q\phi'(a),\qquad
\delta_{s_k}=r_k\delta_a.
\end{aligned}
\tag{4.16}
$$

$$
\delta_{D^k_j}=g_k\delta_{T^k_j}+\frac{\delta_{s_k}}{4}.
\tag{4.17}
$$

Vektor $u=(0{,}5;-0{,}3)$ dan $r=(0{,}4;-0{,}2)$ adalah bobot ekspansi dan reduksi SE. Contoh memberikan $\delta_g\approx(0{,}000177556;-0{,}000192156)$, $\delta_e\approx(0{,}000044303;-0{,}000047975)$, $\delta_q\approx0{,}000036544$, dan $\delta_a\approx0{,}000020867$. Suku kedua pada gradien $D$ berasal dari *squeeze* dan harus ditambahkan pada seluruh lokasi. Menganggap pengali SE sebagai konstanta akan menghilangkan jalur ini dan menghasilkan gradien yang berbeda. Bias dan bobot kedua pemetaan SE juga menerima gradien melalui jalur yang sama, meskipun nilainya kecil pada ilustrasi.

Sesudah SE, turunan SiLU dan BN *depthwise* menghasilkan gradien terhadap keluaran konvolusi *depthwise*. Untuk konvolusi umum dengan masukan $x$, keluaran sebelum BN $v$, dan kernel $K$, aturan parameter serta masukan dapat ditulis:

$$
\begin{aligned}
\delta_{K_{ocij}}&=\sum_{r,s}\delta_{v^o_{rs}}\,
x^c_{s_0r+i-p_0,\;s_0s+j-p_0},\\
\delta_{x^c_{ab}}&=
\sum_{\substack{o,r,s,i,j:\\a=s_0r+i-p_0,\,b=s_0s+j-p_0}}
\delta_{v^o_{rs}}K_{ocij}.
\end{aligned}
\tag{4.18}
$$

Lokasi yang berada di luar citra berkontribusi nol. Pada *depthwise*, penjumlahan tidak menghubungkan kanal berbeda; pada konvolusi 1 × 1, gradien dijumlahkan menurut kanal keluaran. Aturan ini meneruskan gradien dari *depthwise* ke ekspansi, kemudian melalui BN dan SiLU ekspansi ke $B$. Karena $B$ juga menjadi masukan residual, gradien akhirnya adalah $\delta_B=\delta_R+0{,}8\delta_{V_{\mathrm{exp}}^1}+1{,}2\delta_{V_{\mathrm{exp}}^2}$. Sebagai contoh, lokasi kiri atas memberi $0{,}001124373+0{,}8(0{,}000515673)+1{,}2(-0{,}000331566)\approx0{,}001139032$. Nilai ini kemudian melewati SiLU dan BN awal.

Gradien terhadap kernel pusat konvolusi awal kanal pertama dihitung dari gradien $V$ dan masukan pada posisi yang bersesuaian dengan *stride* 2:

$$
\begin{aligned}
\delta_{K_{1,1,1}}={}&
0{,}000674455518(0{,}1)
+0{,}000448895144(0{,}3)\\
&-0{,}002102473659(0{,}9)
+0{,}000979122997(1{,}1)
\approx-0{,}000613076901.
\end{aligned}
\tag{4.19}
$$

**Tabel 4.9 Contoh Gradien Parameter di Sepanjang Jaringan Kecil**

| Parameter atau kelompok parameter | Gradien |
| --- | --- |
| Kernel pusat konvolusi awal, kanal pertama | $-0{,}000613076901$ |
| Bobot ekspansi kanal pertama | $0{,}000000012523$ |
| Kernel pusat *depthwise* kanal pertama | $0{,}000697315114$ |
| Bobot reduksi SE pertama | $0{,}000004457189$ |
| Bias reduksi SE | $0{,}000020866636$ |
| Bobot ekspansi SE pertama | $0{,}000003380628$ |
| Bias ekspansi SE pertama | $0{,}000044302879$ |
| Bobot proyeksi pertama | $0{,}000132412182$ |
| Bobot konvolusi akhir pertama | $-0{,}000000734722$ |
| Bobot kepala pertama | $-0{,}168297837975$ |
| Bobot kepala kedua | $0{,}000000000000$ |
| Bias kepala | $-0{,}390628570442$ |
| BN awal: gradien skala / geser menurut kanal | $\delta\gamma=(0{,}000146132)$; $\delta\beta=(-0{,}000528622)$ |
| BN ekspansi: gradien skala / geser menurut kanal | $\delta\gamma=(0{,}000241364; -0{,}000264123)$; $\delta\beta=(-0{,}000288729; 0{,}000087206)$ |
| BN *depthwise*: gradien skala / geser menurut kanal | $\delta\gamma=(0{,}000867471; -0{,}000243512)$; $\delta\beta=(-0{,}000760216; 0{,}000152259)$ |
| BN proyeksi: gradien skala / geser menurut kanal | $\delta\gamma=(0{,}000175705)$; $\delta\beta=(-0{,}000000000)$ |
| BN akhir: gradien skala / geser menurut kanal | $\delta\gamma=(-0{,}183657418; 0{,}000000000)$; $\delta\beta=(-0{,}247787723; 0{,}000000000)$ |

Sebagian gradien sangat kecil karena normalisasi mengurangi ketergantungan keluaran pada perubahan skala bobot. Nilai kecil tidak dibulatkan menjadi nol sebelum pemeriksaan atau pembaruan. Gradien kanal kedua konvolusi akhir nol pada *mask* kepala yang dipilih, tetapi gradien kanal kedua SE dan *depthwise* masih dapat tidak nol karena kedua kanal sebelumnya dicampur melalui proyeksi. Seluruh 77 parameter ilustratif dan 48 elemen masukan diperiksa melalui turunan balik dan beda hingga pusat dengan *mask* tetap. Kesesuaian tersebut memeriksa perhitungan sintetis, bukan memvalidasi implementasi B4, dataset, atau performa penelitian.

Gradien masukan juga dapat ditelusuri. Karena kernel awal dan nilai pada tiga kanal identik, gradien ketiga kanal sama pada contoh ini. Dalam satuan $10^{-5}$, gradien satu kanal adalah:

$$
\delta_{X^{(c)}}\approx10^{-5}
\begin{bmatrix}
2{,}248185&3{,}744502&1{,}496317&1{,}496317\\
-4{,}760060&0&4{,}760060&4{,}760060\\
-7{,}008246&-3{,}744502&3{,}263743&3{,}263743\\
-7{,}008246&-3{,}744502&3{,}263743&3{,}263743
\end{bmatrix}.
\tag{4.20}
$$

Gradien terhadap masukan hanya menunjukkan bahwa propagasi telah mencapai tensor awal. Masukan citra bukan parameter yang diperbarui oleh Adam pada penelitian ini. Ketika operasi dan blok yang sama diulang pada B4 sebenarnya, aturan rantai diterapkan kembali pada seluruh rangkaian, tanpa menghitung setiap angka tersebut dalam naskah. Bagian ini karena itu lebih luas daripada ilustrasi satu bobot kepala, tetapi tetap tidak menyatakan bahwa seluruh blok dan jutaan nilai jaringan B4 telah dimanualisasi. Perubahan keadaan statistik BN juga tetap dibedakan dari gradien parameter yang dapat dilatih.

### 4.2.7 Perhitungan Pembaruan Parameter dengan Adam

Adam diterapkan pada parameter yang dapat dilatih setelah gradien seluruh jaringan dihitung. Ilustrasi berikut memperbarui kernel pusat konvolusi awal untuk menunjukkan bahwa fungsi objektif dapat memengaruhi ekstraktor fitur, bukan hanya kepala. Parameter awal adalah $\theta_0=1/30$, gradien $g_1=-0{,}000613076901$, *learning rate* $\eta=10^{-4}$, $\beta_1=0{,}9$, $\beta_2=0{,}999$, dan $\epsilon_A=10^{-8}$, tanpa *weight decay*. Momen awal bernilai nol. Angka ini merupakan contoh satu langkah, bukan konfigurasi optimal atau hasil perubahan kinerja. Parameter lainnya mengikuti aturan yang sama dengan gradien masing-masing.

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\\
\widehat m_t&=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},\\
\theta_t&=\theta_{t-1}-\eta\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon_A}.
\end{aligned}
\tag{4.21}
$$

Pada langkah pertama, koreksi bias menghasilkan $\widehat m_1=g_1$ dan $\widehat v_1=g_1^2$. Oleh karena itu:

$$
\theta_1=
\frac{1}{30}
-10^{-4}\frac{-0{,}000613076901}
{\sqrt{(-0{,}000613076901)^2}+10^{-8}}
\approx0{,}033433332.
\tag{4.22}
$$

Bobot meningkat dari sekitar 0,033333333 menjadi 0,033433332 karena gradiennya negatif. Perhitungan setiap parameter dilakukan dari gradien pada keadaan *forward* yang sama, bukan memperbarui sebagian bobot kemudian menghitung gradien parameter lain memakai bobot baru. *Mask* dan statistik *forward* harus tetap berkaitan dengan keadaan yang menghasilkan kesalahan tersebut. Parameter BN skala dan geser ikut dioptimalkan; statistik tersimpan BN bukan parameter Adam. Dasar pembaruan mengikuti Kingma dan Ba (2015), sementara contoh tidak menyatakan bahwa satu langkah akan meningkatkan metrik internal atau lintas sumber ([Kingma dan Ba, 2015](https://arxiv.org/abs/1412.6980)).

### 4.2.8 Perhitungan Metrik Evaluasi

Evaluasi diilustrasikan menggunakan sepuluh sampel sintetis pada **Tabel 4.10**. Label 1 menunjukkan laki-laki dan label 0 menunjukkan perempuan, dengan keputusan kelas berdasarkan ambang 0,5. Skor pada tabel sengaja dipilih untuk memperlihatkan prediksi benar dan salah serta perbedaan metrik berbasis ambang dengan metrik pemeringkatan. Skor tersebut diberikan sebagai data ilustratif tersendiri, bukan seluruhnya dihitung dari vektor fitur pada 4.2.4. Tabel ini tidak mewakili bagian uji FKG UB atau IIUM. Pada eksperimen sebenarnya, setiap skenario, konfigurasi, dan *seed* menghasilkan tabel prediksinya sendiri sebelum metrik dihitung.

**Tabel 4.10 Label dan Probabilitas Sepuluh Sampel Sintetis**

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

Dengan laki-laki sebagai kelas positif, **Tabel 4.10** menghasilkan TP = 3, FN = 1, FP = 2, dan TN = 4. Matriks kebingungan pada **Tabel 4.11** menggunakan baris label acuan dan kolom prediksi. Orientasi ini dinyatakan secara eksplisit agar posisi FN tidak tertukar dengan FP ketika metrik dihitung. Jumlah baris perempuan adalah enam sampel, sedangkan jumlah baris laki-laki adalah empat sampel. Dukungan kelas tersebut diperlukan untuk membaca sensitivitas dan spesifisitas serta memahami mengapa akurasi keseluruhan tidak identik dengan rerata kinerja kedua kelas.

**Tabel 4.11 Matriks Kebingungan Contoh Sintetis**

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
\tag{4.23}
$$

Hasil ilustrasi menunjukkan *accuracy* 70,00% dan *balanced accuracy* 70,83%. Perbedaan ini terjadi karena *accuracy* menghitung proporsi benar dari seluruh sampel, sedangkan *balanced accuracy* memberi kontribusi sama pada sensitivitas laki-laki dan sensitivitas perempuan. *Precision* laki-laki sebesar 60,00% berarti tiga dari lima prediksi positif sesuai label acuan. *Recall* laki-laki sebesar 75,00% berarti tiga dari empat sampel positif terdeteksi. F1 sebesar 66,67% merangkum *precision* dan *recall* kelas positif, tetapi tidak memasukkan TN secara langsung. Karena itu, metrik utama dan pelengkap dibaca bersama, bukan dipertukarkan sebagai ukuran yang menjawab pertanyaan identik.

AUC-ROC dihitung dari skor kontinu. Untuk contoh kecil tanpa skor seri ini, perhitungannya dapat ditunjukkan melalui proporsi pasangan positif–negatif yang memiliki urutan skor benar, ekuivalen dengan luas kurva ROC empiris ([Fawcett, 2006](https://doi.org/10.1016/j.patrec.2005.10.010)). Terdapat $4\times6=24$ pasangan. S1, S2, dan S3 masing-masing memiliki skor lebih tinggi daripada seluruh enam sampel negatif; S4 hanya memiliki skor lebih tinggi daripada S8, S9, dan S10. Jumlah pasangan yang berurutan benar adalah $6+6+6+3=21$, sehingga:

$$
\mathrm{AUC}=\frac{21}{24}=0{,}875000.
\tag{4.24}
$$

Skor AUC 0,875 tidak berarti akurasi pada ambang 0,5 juga 87,5%. AUC menilai urutan skor pada pasangan kelas, sementara matriks kebingungan menggunakan satu ambang tertentu. Apabila pasangan mempunyai skor sama, kontribusinya pada perhitungan pasangan adalah setengah; apabila salah satu kelas tidak tersedia, AUC dan BA dinyatakan tidak terdefinisi. Untuk metrik lain, aturan NA mengikuti penyebut masing-masing. Ilustrasi tidak mengganti ambang penelitian atau menjadi dasar pemilihan model. Dalam pelaporan eksperimen, seluruh nilai per-*seed*, rerata, simpangan baku, dan selisih internal–lintas sumber tetap mengikuti rancangan pada 4.1.5.


### 4.2.9 Perhitungan Grad-CAM

Grad-CAM memakai skor kelas target, bukan gradien BCE yang dipakai untuk melatih jaringan. Ilustrasi menggunakan peta $A^1$ dan $A^2$ pada **Tabel 4.6**, lalu menerapkan kepala tanpa *dropout* agar operasi pembobotan spasial dapat ditelusuri. Peta ini diperlakukan sebagai masukan tetap bagi kepala inferensi lokal; ia berasal dari *forward* pelatihan contoh sebelumnya, sehingga bukan hasil menjalankan seluruh jaringan pada mode evaluasi. Pada eksperimen sebenarnya, model masuk mode evaluasi, tetapi pelacakan gradien tetap diaktifkan untuk visualisasi. Tidak ada pembaruan parameter Adam ketika peta dibuat.

Untuk target laki-laki, skor adalah $s^1=z_{\mathrm{lokal}}=0{,}8h_1-0{,}5h_2+0{,}1$. Karena setiap fitur hasil agregasi adalah rerata empat lokasi, gradien pada tiap lokasi adalah 0,8/4 pada kanal pertama dan −0,5/4 pada kanal kedua. Rerata gradien tersebut membentuk bobot kanal Grad-CAM ([Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)):

$$
\begin{aligned}
\alpha_k^1&=\frac{1}{4}\sum_{r,s}\frac{\partial s^1}{\partial A^k_{rs}},\\
\alpha_1^1&=0{,}2,\qquad\alpha_2^1=-0{,}125,\\
L^1&=\operatorname{ReLU}(0{,}2A^1-0{,}125A^2).
\end{aligned}
\tag{4.25}
$$

$$
L^1=\operatorname{ReLU}\left(\begin{bmatrix}-0{,}101457&-0{,}066194\\-0{,}049198&0{,}344400\end{bmatrix}\right)
=\begin{bmatrix}0{,}000000&0{,}000000\\0{,}000000&0{,}344400\end{bmatrix}.
\tag{4.26}
$$

ReLU meniadakan tiga nilai negatif dan mempertahankan nilai kanan bawah sekitar 0,344400. Jika peta dibagi maksimum positifnya, tampilan normalisasi adalah $\left[\begin{smallmatrix}0&0\\0&1\end{smallmatrix}\right]$. Lokasi tersebut hanya koordinat grid sintetis, bukan area anatomi atau bukti biologis. Pada target perempuan, skor $s^0=-z_{\mathrm{lokal}}$ mengubah tanda gradien sebelum ReLU. Karena itu, peta target perempuan berbeda dari peta target laki-laki dan target harus selalu dicantumkan. Hasil ini tidak dapat diperoleh dengan memakai gradien *loss* pelatihan pada **Tabel 4.8** sebagai bobot Grad-CAM.

Pada visualisasi penelitian, peta beresolusi rendah diinterpolasi dan ditumpangkan pada citra setelah praproses dengan aturan yang sama antarmodel. Skala, warna, transparansi, dan penanganan peta nol seluruhnya harus tetap, tanpa memilih pengaturan karena peta terlihat menarik. Delapan citra mengikuti aturan pemilihan pada 4.1.6. Interpretasi tetap kualitatif dan tidak membuktikan struktur penentu jenis kelamin atau pengaruh kausal perangkat. Perhitungan manual menunjukkan mekanisme pembentukan peta dan perbedaannya dari *backward* pelatihan, bukan hasil penilaian radiograf atau verifikasi pakar anatomi.
