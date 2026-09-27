# BAB 4 PERANCANGAN

Bab ini menjabarkan rancangan sistem klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa menggunakan EfficientNet-B4. Pembahasan pada Bab III menjadi dasar penentuan sumber data, ruang lingkup, dan skenario penelitian, sedangkan bab ini menjelaskan hubungan antarkomponen, aliran data, serta aturan operasional pelatihan dan pengujian. Rancangan diarahkan untuk membangun dua model dari sumber berbeda, kemudian mengevaluasi setiap model secara internal dan lintas sumber. Implementasi perangkat lunak dijelaskan pada Bab V, sementara nilai kinerja, visualisasi hasil, dan analisis eksperimen ditempatkan pada Bab VI.

## 4.1 Perancangan Alur Sistem

### 4.1.1 Gambaran Alur dan Peran Sumber Data

Masukan sistem berupa citra radiograf panoramik gigi atau *orthopantomogram* (OPG) yang memenuhi kriteria usia ≥18,0 tahun, termasuk tepat 18,0 tahun, serta memiliki label jenis kelamin pada metadata sumber. Setelah pembersihan dan seleksi, data penelitian terdiri atas 1.573 citra, yaitu 313 citra dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan 1.260 citra dari Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Komposisi kelas dan rentang usia mengacu pada **Tabel 3.1**. Jumlah tersebut merupakan jumlah citra, bukan jumlah pasien unik, sehingga hubungan antarcitra tetap perlu diperhatikan ketika pembagian data dilakukan.

Kedua sumber memiliki peran yang simetris dalam rancangan eksperimen. Model pertama dikembangkan menggunakan data latih dan validasi FKG UB, kemudian diuji pada data uji FKG UB serta IIUM. Model kedua dikembangkan dengan arah sebaliknya. Arsitektur, pengodean label, dan aturan transformasi dipertahankan agar perbandingan tidak dipengaruhi oleh perubahan kerangka model yang tidak direncanakan. Kedua institusi menggunakan model perangkat radiografi panoramik yang berbeda, sehingga pengujian lintas sumber digunakan untuk mendeskripsikan perubahan performa ketika sumber pengujian berubah. Perbedaan perangkat bukan satu-satunya faktor yang mungkin berperan; rancangan ini tidak mengisolasi pengaruh perangkat, protokol akuisisi, atau karakteristik subjek secara kausal.

Aliran utama ditunjukkan pada **Gambar 4.1**. Data yang telah dipilih diperiksa keterkaitannya sebelum dipisahkan menjadi bagian latih, validasi, dan uji. Dua jalur pengembangan model kemudian dijalankan secara terpisah, masing-masing mencakup konfigurasi *baseline* dan penyesuaian hiperparameter. Data uji tidak melewati tahap pembaruan parameter atau pemilihan konfigurasi. Sesudah konfigurasi dan aturan analisis kedua jalur ditetapkan, *checkpoint* terpilih digunakan untuk menghasilkan prediksi pada empat skenario. Keluaran sistem mencakup probabilitas kelas, label prediksi, metrik klasifikasi, serta visualisasi Grad-CAM. Tidak terdapat model ketiga yang dilatih dengan menggabungkan kedua sumber.

```mermaid
flowchart TD
    A[Data OPG dewasa yang telah dipilih] --> B[Pemeriksaan keterkaitan citra pada kedua sumber]
    B --> C[Pembagian berkelompok dengan target 70 / 15 / 15]
    C --> F[Latih dan validasi FKG UB]
    C --> I[Latih dan validasi IIUM]
    C --> TF[Data uji FKG UB yang disisihkan]
    C --> TI[Data uji IIUM yang disisihkan]
    F --> MF[Praproses dan pengembangan model FKG UB]
    I --> MI[Praproses dan pengembangan model IIUM]
    MF --> CF[Checkpoint berdasarkan validasi FKG UB]
    MI --> CI[Checkpoint berdasarkan validasi IIUM]
    CF --> G[Penetapan konfigurasi dan aturan analisis kedua jalur]
    CI --> G
    G --> E12[E1 dan E2 menggunakan checkpoint FKG UB]
    G --> E34[E3 dan E4 menggunakan checkpoint IIUM]
    TF --> E12
    TI --> E12
    TF --> E34
    TI --> E34
    E12 --> O[Metrik klasifikasi dan Grad-CAM]
    E34 --> O
```

**Gambar 4.1 Rancangan Alur Pengembangan dan Pengujian Dua Model Sumber**

### 4.1.2 Penyiapan Citra dan Pembagian Data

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

Augmentasi pada **Tabel 4.1** hanya diterapkan pada data latih. Rotasi, translasi, dan perubahan intensitas dibatasi agar tidak menghasilkan tampilan yang menyimpang secara berlebihan dari citra asal. Rentang dan peluang augmentasi akan ditetapkan melalui pemeriksaan contoh hasil transformasi data latih sebelum pelatihan final. Aturan tersebut dipakai bersama pada kedua sumber dan tidak menjadi perubahan tersembunyi antara *baseline* dan konfigurasi hasil penyesuaian. Data validasi dan uji menerima transformasi deterministik yang sama, tanpa augmentasi acak atau penyesuaian statistik normalisasi dari data uji. Seluruh transformasi dijalankan pada masukan model; berkas citra asal tetap dipertahankan sebagai sumber penelusuran.

### 4.1.3 Arsitektur dan Aliran Prediksi EfficientNet-B4

EfficientNet-B4 digunakan sebagai ekstraktor fitur dengan inisialisasi bobot pralatih ImageNet. Arsitektur ini menerapkan prinsip *compound scaling*, yaitu penyeimbangan kedalaman, lebar, dan resolusi jaringan, sebagaimana dibahas pada Bab II ([Tan dan Le, 2019](https://proceedings.mlr.press/v97/tan19a.html)). Kerangka ekstraksi fitur dipertahankan, sedangkan lapisan klasifikasi akhirnya disesuaikan untuk tugas biner. Model menerima tensor citra tiga kanal dan menghasilkan representasi fitur yang diteruskan ke kepala klasifikasi dengan satu keluaran *logit*. Parameter ekstraktor fitur direncanakan turut diperbarui melalui *fine-tuning*, sehingga pengembangan tidak terbatas pada pelatihan kepala klasifikasi. Tidak ditambahkan klasifikator domain, klaster domain semu, atau mekanisme adversarial yang menjamin invariansi antarsumber.

Hubungan keluaran model, fungsi objektif, dan inferensi ditunjukkan pada **Gambar 4.2**. Saat pelatihan, *logit* dan label digunakan untuk menghitung BCE tanpa pembobotan kelas. Gradien fungsi objektif menjadi dasar pembaruan parameter oleh Adam. Saat inferensi, pembaruan parameter tidak dilakukan; *logit* dipetakan menjadi probabilitas menggunakan sigmoid dan dibandingkan dengan ambang tetap 0,5. Pemisahan kedua jalur penting agar keluaran probabilitas tidak diperlakukan sebagai masukan fungsi objektif berbasis *logit* atau menyebabkan penerapan sigmoid dua kali. Pengodean label mengikuti Bab III, yaitu perempuan sebagai 0 dan laki-laki sebagai 1. Pengodean itu merupakan konvensi komputasi yang dipertahankan pada seluruh model.

```mermaid
flowchart LR
    X[Tensor OPG 3 x 380 x 380] --> F[Ekstraksi fitur EfficientNet-B4]
    F --> P[Agregasi fitur]
    P --> H[Kepala klasifikasi biner]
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

### 4.1.4 Pelatihan dan Pemilihan Model

Pelatihan direncanakan menggunakan GPU NVIDIA L40 yang tersedia pada server FILKOM. Sebelum eksperimen final, uji singkat pada data latih akan digunakan untuk mengukur kebutuhan memori, waktu pemrosesan, serta keterbacaan aliran masukan. Pengukuran ini bertujuan menetapkan konfigurasi komputasi yang dapat dijalankan secara konsisten, bukan memilih konfigurasi berdasarkan data uji. *Batch size* awal 16 akan dibandingkan dengan ukuran 8 dan 32 sepanjang kapasitas perangkat memungkinkan. Penggunaan *automatic mixed precision* juga akan diuji sebagai pilihan efisiensi implementasi ([PyTorch, tanpa tahun](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)). Ukuran yang dipakai pada pelatihan final akan ditetapkan setelah uji perangkat dan digunakan bersama pada kedua sumber serta konfigurasi yang dibandingkan.

Konfigurasi *baseline* berfungsi sebagai acuan yang ditentukan sebelum pencarian hiperparameter. Rancangan awal menggunakan Adam dengan *learning rate* $10^{-4}$, tanpa *weight decay*, batas 25 *epoch*, serta penghentian dini ketika skor validasi tidak membaik selama lima *epoch*. Nilai itu merupakan titik awal rancangan, bukan hasil penentuan konfigurasi terbaik pada data OPG penelitian. **Tabel 4.2** memisahkan komponen yang ditetapkan oleh proposal dari komponen numerik yang masih perlu dikonfirmasi. Batas *epoch* dan *patience* harus ditetapkan sebelum pencarian dimulai dan tidak diubah setelah melihat skor uji. Perhatian khusus diberikan kepada validasi FKG UB yang relatif kecil, sehingga perubahan beberapa prediksi dapat memengaruhi skor secara nyata.

**Tabel 4.2 Parameter Tetap dan Rancangan Awal Pelatihan**

| Komponen | Nilai atau aturan | Kedudukan dalam rancangan |
| --- | --- | --- |
| Arsitektur dan inisialisasi | EfficientNet-B4 pralatih ImageNet dengan satu *logit* | Tetap sesuai proposal |
| Ukuran masukan | Tiga kanal, 380 × 380 piksel | Tetap sesuai proposal |
| Optimisasi dan fungsi objektif | Adam dan BCE tanpa pembobotan kelas | Tetap sesuai proposal |
| Metrik pemilihan | *Balanced accuracy* validasi sumber pelatihan | Tetap sesuai proposal |
| Ambang prediksi | 0,5 | Tetap sesuai proposal |
| *Learning rate baseline* | $10^{-4}$ | Rancangan awal |
| *Weight decay baseline* | 0 | Rancangan awal |
| *Batch size* | 16; pembanding uji perangkat 8 dan 32 | Dikonfirmasi melalui uji perangkat |
| Batas pelatihan dan *patience* | 25 *epoch* dan 5 *epoch* | Rancangan awal; ditetapkan sebelum pencarian |
| Ruang pencarian awal | *Learning rate* $\{3\times10^{-5},10^{-4}\}$ dan *weight decay* $\{0,10^{-4}\}$ | Empat kandidat per sumber; belum hasil pencarian |
| Pengulangan final | Tiga *seed* pelatihan pada pembagian tetap | Tetap sesuai proposal; nilai *seed* ditetapkan sebelum pelatihan |

Penyesuaian hiperparameter dirancang menggunakan ruang pencarian terbatas pada **Tabel 4.2**. Setiap kandidat dimulai dari bobot pralatih yang sama dan dikembangkan hanya pada data latih sumber yang bersangkutan. Data validasi sumber digunakan untuk menilai kandidat, sedangkan data dari sumber tujuan tidak dijadikan sinyal pemilihan model. *Seed* pencarian, jumlah pengulangan pencarian, anggaran percobaan, serta aturan pemecah seri akan ditetapkan sebelum pencarian dijalankan. Ruang pencarian tidak diperluas berdasarkan hasil uji. Jika konfigurasi *baseline* tetap menjadi pilihan terbaik, hasil itu dilaporkan secara terbuka; istilah hasil penyesuaian hiperparameter tidak berarti peningkatan kinerja pasti terjadi.

Pada setiap pelatihan, *checkpoint* dipilih berdasarkan *balanced accuracy* validasi sumber tertinggi. Rancangan pemecah seri menggunakan BCE validasi yang lebih rendah, kemudian *epoch* lebih awal jika keduanya sama. Penghentian dini dipantau melalui perbaikan metrik utama, sementara BCE turut dicatat untuk memeriksa kestabilan pelatihan. Aturan tersebut, termasuk penanganan percobaan gagal, akan dikunci sebelum digunakan. Setelah pemilihan konfigurasi, *baseline* dan konfigurasi hasil penyesuaian direncanakan dilatih kembali dari inisialisasi pralatih pada tiga *seed* final. Perubahan *seed* memengaruhi komponen acak pelatihan, bukan pembagian data uji. Seluruh keputusan pengembangan pada kedua sumber harus selesai sebelum prediksi pada data uji diperiksa.

### 4.1.5 Pengujian dan Keluaran Evaluasi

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

Analisis utama mendeskripsikan selisih *balanced accuracy* E1–E2 dan E3–E4 pada konfigurasi serta *seed* yang sama. Nilai positif menunjukkan kinerja internal lebih tinggi pada pasangan itu, bukan besarnya efek kausal perpindahan perangkat atau institusi. Perbandingan *baseline* dan hasil penyesuaian menjadi analisis pendukung pada bagian uji yang sama. Hasil setiap *seed* akan diringkas melalui rerata dan simpangan baku. Ringkasan itu menggambarkan variasi pelatihan pada satu pembagian tetap, bukan ketidakpastian akibat seluruh kemungkinan pembagian atau sampel populasi. Penelitian tidak menyatakan signifikansi statistik tanpa rancangan inferensi tersendiri. Analisis kesalahan melalui matriks kebingungan melengkapi skor agregat, terutama ketika bagian uji FKG UB memiliki jumlah citra terbatas.

### 4.1.6 Rancangan Visualisasi Grad-CAM

Grad-CAM digunakan untuk menyajikan peta aktivasi yang berkaitan dengan skor kelas pada lapisan konvolusional model. Pendekatan ini memanfaatkan gradien skor target terhadap representasi spasial untuk membentuk visualisasi lokasi secara kasar, sebagaimana dijelaskan oleh [Selvaraju et al. (2017)](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html). Lapisan target dirancang dari bagian konvolusional terakhir yang masih mempertahankan peta spasial. Lapisan yang sama digunakan pada seluruh model agar perbandingan tidak berubah akibat pilihan lokasi ekstraksi. Nama lapisan, interpolasi, skala warna, dan transparansi visualisasi akan ditetapkan pada implementasi. Kesesuaian posisi peta terhadap citra hasil praproses diperiksa sebelum contoh ditampilkan.

Pemilihan contoh akan dilakukan sesudah bagian uji ditetapkan dan sebelum prediksi diperiksa. Dari setiap sumber akan dipilih dua citra perempuan dan dua citra laki-laki berdasarkan urutan SHA-256 yang dihitung dari identitas sumber dan citra, sehingga diperoleh delapan citra unik. Citra yang sama dipakai untuk membandingkan konfigurasi *baseline* dan hasil penyesuaian, serta model dari kedua sumber yang diterapkan pada citra tersebut. Visualisasi menggunakan *seed* pelatihan pertama yang ditetapkan sebelum pelatihan, bukan *seed* yang dipilih karena menghasilkan skor atau peta paling menarik. Kelas target mengikuti label acuan. Pada kepala satu *logit*, skor target dirancang sebagai $z$ untuk laki-laki dan $-z$ untuk perempuan, dengan kesesuaian implementasi diperiksa sebelum analisis.

Setiap contoh akan didokumentasikan bersama citra hasil praproses, peta aktivasi, *overlay*, label acuan, prediksi, probabilitas, sumber, konfigurasi, dan *seed*. Perbandingan utama mempertahankan kelas target yang sama walaupun prediksi antarmodel berbeda; peta kelas acuan pada kasus salah tidak boleh disebut penjelasan kelas yang diprediksi tanpa keterangan tambahan. Interpretasi diarahkan pada area yang tampak memiliki aktivasi, termasuk wilayah anatomi dan bagian nonanatomi. Delapan contoh bersifat ilustratif, bukan dasar untuk menyimpulkan mekanisme anatomis secara umum. Tanpa anotasi struktur atau penilaian pakar, Grad-CAM tidak membuktikan lokasi biologis penentu jenis kelamin, tidak menggantikan pemeriksaan kebocoran informasi, dan tidak membenarkan atribusi kausal perbedaan performa kepada perangkat radiografi.
