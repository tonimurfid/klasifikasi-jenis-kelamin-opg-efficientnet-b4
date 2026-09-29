# BAB 3 METODOLOGI PENELITIAN

## 3.1 Tipe Penelitian

Penelitian ini merupakan penelitian kuantitatif eksperimental dengan pendekatan komputasional. Eksperimen dilakukan untuk mengukur kemampuan EfficientNet-B4 dalam mengklasifikasikan jenis kelamin berdasarkan radiograf panoramik gigi dewasa. Fokus utama adalah perbandingan performa internal dan lintas sumber dalam dua arah: model yang dikembangkan dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) diuji pada FKG UB serta IIUM, dan model yang dikembangkan dari Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM) diuji pada IIUM serta FKG UB. Evaluasi lintas sumber dilatarbelakangi oleh penggunaan model perangkat radiografi panoramik yang berbeda pada kedua institusi, tanpa mengasumsikan perangkat sebagai satu-satunya penyebab perbedaan hasil. Pada masing-masing sumber pelatihan, konfigurasi baseline dibandingkan dengan konfigurasi hasil penyesuaian hiperparameter sebagai analisis pendukung. Tidak ada model ketiga yang dilatih pada gabungan kedua sumber.

Penelitian tidak bertujuan membangun arsitektur CNN baru. Arsitektur EfficientNet-B4 dipertahankan pada seluruh eksperimen agar perbandingan berfokus pada sumber pengembangan, perpindahan sumber pengujian, dan konfigurasi pelatihan. Hasil diukur menggunakan metrik klasifikasi, variasi antar-*seed*, selisih performa internal–lintas sumber, analisis kesalahan, dan Grad-CAM. Perbedaan performa lintas sumber tidak digunakan untuk membuat kesimpulan kausal mengenai etnis, populasi, perangkat, atau institusi.

## 3.2 Tahapan Penelitian

**Gambar 3.1 Alur Metodologi Penelitian**

```text
Studi Literatur → Perancangan Model → Implementasi → Pengujian dan Analisis → Kesimpulan dan Saran
```

Penelitian dilaksanakan melalui lima tahap utama yang ditunjukkan pada Gambar 3.1. Kelima tahap tersebut adalah studi literatur, perancangan model, implementasi, pengujian dan analisis hasil, serta pembentukan kesimpulan dan saran. Penelitian ini termasuk dalam komputasi cerdas dengan pendekatan eksperimental untuk mengevaluasi kinerja model klasifikasi citra.

### 3.2.1 Studi Literatur

Studi literatur membahas radiograf panoramik gigi, klasifikasi jenis kelamin, CNN, *transfer learning*, EfficientNet-B4, penyesuaian hiperparameter, ketidakseimbangan kelas, *binary cross-entropy*, evaluasi lintas sumber, dan Grad-CAM. Kajian mengenai pembobotan kelas digunakan sebagai konteks literatur; pelatihan dalam penelitian ini menggunakan *binary cross-entropy* tanpa pembobotan kelas. Literatur juga membantu menentukan batas interpretasi visual dan cara melaporkan hasil empat skenario pengujian.

### 3.2.2 Perancangan Model

Perancangan model mencakup EfficientNet-B4, kepala klasifikasi biner, fungsi *binary cross-entropy*, optimisasi, ukuran masukan, augmentasi, pembagian data, serta metrik evaluasi. Dua sumber pelatihan, FKG UB dan IIUM, ditangani secara terpisah. Pada masing-masing sumber, model baseline dan hasil penyesuaian hiperparameter menggunakan pembagian data yang sama dan dievaluasi secara internal serta lintas sumber. Data uji tidak digunakan untuk menentukan konfigurasi atau *checkpoint* model.

### 3.2.3 Implementasi

Implementasi dilakukan menggunakan Python dan PyTorch. Tahapannya meliputi pemeriksaan metadata dan citra, pembagian data per sumber, praproses serta augmentasi data latih, pemuatan bobot pralatih, penyusunan kepala klasifikasi, pelatihan, penyimpanan *checkpoint*, dan pencatatan hasil eksperimen. Komponen acak pelatihan dikendalikan menggunakan *seed* yang dicatat. Data uji hanya digunakan untuk evaluasi akhir, bukan untuk memperbarui parameter atau memilih konfigurasi.

### 3.2.4 Pengujian dan Analisis Hasil

Pengujian utama mencakup E1 FKG UB → FKG UB, E2 FKG UB → IIUM, E3 IIUM → IIUM, dan E4 IIUM → FKG UB. Pada tiap arah lintas sumber, *checkpoint* dipilih berdasarkan validasi sumber pelatihan dan digunakan tanpa adaptasi tambahan pada sumber tujuan. *Balanced accuracy* menjadi metrik utama; accuracy, precision, recall, specificity, F1-score, AUC-ROC, *confusion matrix*, dan contoh kesalahan melengkapinya. Setiap konfigurasi baseline dan hasil penyesuaian hiperparameter dievaluasi dengan tiga *seed* pelatihan pada pembagian data yang sama. Hasil per *seed* diringkas menggunakan rerata dan simpangan baku, termasuk selisih performa internal dan lintas sumber.

### 3.2.5 Pembentukan Kesimpulan dan Saran

Kesimpulan disusun dengan mengaitkan hasil eksperimen dengan rumusan masalah. Pembahasan mempertimbangkan metrik utama, rerata dan simpangan baku antar-*seed*, perubahan performa internal–lintas sumber, serta pola kesalahan. Klaim dibatasi pada citra dan skenario yang diuji; perbedaan antarinstitusi tidak ditafsirkan sebagai pengaruh kausal faktor populasi atau perangkat. Saran mengikuti keterbatasan penelitian, misalnya validasi pada institusi lain atau penilaian Grad-CAM oleh pakar. Hasil penelitian tidak digunakan untuk menyatakan model siap sebagai alat klinis atau identifikasi forensik operasional.

## 3.3 Subjek Penelitian

Data penelitian terdiri atas radiograf panoramik gigi dewasa dari FKG UB dan IIUM. Unit observasi model adalah citra OPG. Satu citra tidak dapat langsung disamakan dengan satu pasien unik karena pengenal pasien yang berlaku untuk seluruh data belum terverifikasi. Angka gabungan pada Tabel 3.1 adalah penjumlahan jumlah citra dari dua sumber untuk inventarisasi, bukan sumber pelatihan ketiga.

**Tabel 3.1 Komposisi Citra Radiograf Panoramik Gigi Dewasa**

| Sumber data | Perempuan | Laki-laki | Total citra | Rentang usia (tahun) |
| --- | ---: | ---: | ---: | --- |
| FKG UB | 195 | 118 | 313 | 18,1–72,1 |
| IIUM | 802 | 458 | 1.260 | 18,0–76,6 |
| Gabungan untuk inventarisasi | 997 | 576 | 1.573 | 18,0–76,6 |

Tabel 3.1 menunjukkan 1.573 citra dewasa setelah seleksi lanjutan: 313 citra FKG UB dan 1.260 citra IIUM. Jumlah tersebut merupakan jumlah citra, bukan jumlah pasien unik. Tahap pengumpulan, verifikasi, dan pembersihan dijelaskan pada §3.5.1. Rentang usia dimulai dari 18,0 tahun, sehingga citra dengan usia tepat 18,0 tahun termasuk dalam penelitian.

Kriteria inklusi yang digunakan adalah sebagai berikut:

1. Citra merupakan radiograf panoramik gigi.
2. Usia subjek lebih dari atau sama dengan 18,0 tahun; usia tepat 18,0 tahun termasuk.
3. Citra memiliki label jenis kelamin perempuan atau laki-laki yang valid pada metadata sumber.
4. Citra dapat dibaca oleh sistem dan memiliki kualitas yang memadai untuk diproses.
5. Data telah dianonimkan dan dapat digunakan sesuai izin institusi serta ketentuan etik yang berlaku.

Kriteria eksklusi yang digunakan adalah sebagai berikut:

1. Berkas rusak, tidak dapat dibaca, atau bukan citra OPG.
2. Usia kurang dari 18,0 tahun atau informasi usia tidak tersedia.
3. Label jenis kelamin hilang, tidak konsisten, atau berada di luar dua kelas penelitian.
4. Citra merupakan salinan berkas yang persis sama berdasarkan SHA-256; satu salinan dipertahankan. Citra yang hampir sama menurut *hash* perseptual tetap disimpan dan dihubungkan dalam satu kelompok untuk pembagian data.
5. Citra masih mengandung identitas langsung yang tidak dapat ditangani sesuai izin penggunaan data.

Kehilangan sebagian gigi, restorasi, implan, dan variasi klinis yang lazim tidak secara otomatis menjadi alasan eksklusi. Karakteristik tersebut merupakan bagian dari variasi OPG dewasa. Sampel dikeluarkan berdasarkan aturan yang ditetapkan sebelum pengujian, dan alasan setiap eksklusi dicatat agar tidak terjadi penghapusan selektif berdasarkan prediksi model.

## 3.4 Lokasi Penelitian dan Piranti Pendukung

Tempat utama pelaksanaan penelitian adalah Laboratorium Jaringan Berbasis Informasi, Fakultas Ilmu Komputer, Universitas Brawijaya, serta tempat lain dengan akses internet yang memungkinkan koneksi ke server FILKOM. Pelatihan direncanakan menggunakan GPU NVIDIA L40 yang tersedia pada server tersebut. Spesifikasi dan jumlah perangkat yang benar-benar digunakan dicatat pada tahap implementasi.

## 3.5 Prosedur Penelitian

### 3.5.1 Pengumpulan dan Praproses Data

Citra OPG berasal dari Fakultas Kedokteran Gigi Universitas Brawijaya dan Kulliyyah of Dentistry, International Islamic University Malaysia. Kedua sumber menggunakan model perangkat radiografi panoramik yang berbeda. Data kedua sumber dikelola secara terpisah untuk pengembangan dan pengujian model; angka gabungan hanya menunjukkan jumlah keseluruhan citra untuk inventarisasi. Penetapan asal citra diperiksa terhadap metadata sebelum sumber diseragamkan sebagai FKG UB atau IIUM.

Kesesuaian berkas, asal sumber, label jenis kelamin, usia, orientasi, dan keterbacaan citra diperiksa sebelum pelatihan. Kriteria usia adalah ≥18,0 tahun, termasuk usia tepat 18,0 tahun. Seluruh citra yang ditandai untuk peninjauan mutu, baik dari FKG UB maupun IIUM, ditelaah oleh pihak FKG UB; pemeriksaan metadata dan kriteria usia dilakukan sebagai langkah terpisah. Pada tahap awal terdapat 1.740 citra dewasa (319 FKG UB dan 1.421 IIUM). Pembersihan awal menghasilkan 1.613 citra (319 FKG UB dan 1.294 IIUM). Seleksi lanjutan mengeluarkan 40 citra (6 FKG UB dan 34 IIUM), sehingga jumlah yang dicantumkan pada Tabel 3.1 adalah 1.573 citra dewasa (313 FKG UB dan 1.260 IIUM). Alasan eksklusi dicatat tanpa memakai hasil prediksi model. Distribusi kelas dipertahankan tanpa *oversampling*, *undersampling*, SMOTE, atau pembobotan kelas pada fungsi *loss*.

Praproses meliputi pemeriksaan orientasi, penyesuaian area citra dengan aturan yang sama, *padding* simetris agar rasio aspek terjaga, perubahan ukuran menjadi 380 × 380 piksel, replikasi citra *grayscale* menjadi tiga kanal, dan normalisasi sesuai bobot pralatih. Augmentasi ringan berupa rotasi, translasi, serta penyesuaian kecerahan dan kontras diterapkan hanya pada data latih. Data validasi dan uji menerima transformasi deterministik yang sama untuk seluruh model.

Daftar citra dewasa ditetapkan setelah pemeriksaan data. Pembagian kemudian dibekukan secara terpisah untuk FKG UB dan IIUM dengan stratifikasi menurut label pada tingkat kelompok citra, bukan pengacakan tiap citra. Targetnya 70% latih, 15% validasi, dan 15% uji dengan *seed* pembagian 20260929. Salinan berkas identik telah disisihkan; citra terkait yang dipertahankan ditempatkan dalam kelompok yang sama agar tidak melintasi bagian data. Pada data ini, 1.505 kelompok dapat dibagi tanpa melanggar kelompok atau mencampur label/sumber dalam satu kelompok. Hasilnya, FKG UB mempunyai 219 citra latih (137 perempuan, 82 laki-laki), 47 validasi (29 perempuan, 18 laki-laki), dan 47 uji (29 perempuan, 18 laki-laki); IIUM mempunyai 882 latih (562 perempuan, 320 laki-laki), 189 validasi (120 perempuan, 69 laki-laki), dan 189 uji (120 perempuan, 69 laki-laki). Pengelompokan konservatif tidak membuktikan identitas pasien unik. Pembagian ini digunakan tetap pada *baseline*, pencarian hiperparameter, dan tiga *seed* pelatihan final; data uji tidak dipakai untuk memilih ulang pembagian.

### 3.5.2 Perancangan Model

Model EfficientNet-B4 dirancang dalam lima komponen: masukan dan praproses, ekstraksi fitur, kepala klasifikasi biner, keluaran probabilitas beserta fungsi *loss*, serta optimisasi. Seluruh konfigurasi menerapkan kerangka arsitektur yang sama pada masing-masing sumber pelatihan. Uraian tiap komponen adalah sebagai berikut:

1. **Masukan dan praproses citra:** citra OPG yang memenuhi kriteria diproses dengan aturan orientasi dan area yang sama, *padding*, perubahan ukuran menjadi 380 × 380 piksel, replikasi *grayscale* menjadi tiga kanal, dan normalisasi. Augmentasi ringan hanya diterapkan pada data latih.
2. **Ekstraktor fitur EfficientNet-B4:** bobot pralatih ImageNet digunakan sebagai inisialisasi *backbone* untuk membentuk representasi visual. *Compound scaling* menyeimbangkan kedalaman, lebar, dan resolusi jaringan (Tan & Le, 2019).
3. **Kepala klasifikasi biner:** lapisan klasifikasi bawaan EfficientNet-B4 diganti dengan satu keluaran *logit*. *Backbone* disesuaikan melalui *fine-tuning* pada data latih dari sumber pelatihan yang bersangkutan.
4. **Keluaran dan fungsi *loss*:** keluaran *logit* dipetakan menjadi probabilitas menggunakan sigmoid, lalu dibandingkan dengan label melalui *binary cross-entropy* (BCE) tanpa pembobotan kelas. Formulasi matematis BCE dijelaskan pada §2.8. Ambang tetap 0,5 digunakan untuk memperoleh label prediksi.
5. **Optimisasi dan pengendalian pelatihan:** pembaruan parameter menggunakan Adam. Baseline dan hasil penyesuaian hiperparameter menggunakan pembagian data dan aturan evaluasi yang sama. Nilai hiperparameter, ruang pencarian, dan pelaksanaan penyesuaian dijelaskan pada Bab IV dan Bab V.

Kelima komponen bekerja berurutan: praproses menyiapkan masukan, EfficientNet-B4 membentuk fitur, kepala klasifikasi menghasilkan *logit*, BCE memandu pembaruan parameter, dan Adam menjalankan optimisasi. Data FKG UB dan IIUM dilatih secara terpisah. Pada masing-masing sumber, penyesuaian hiperparameter hanya menggunakan data latih dan validasi sumber tersebut. Konfigurasi serta *checkpoint* dipilih menurut *balanced accuracy* pada data validasi sumber pelatihan. Prosedur ini memastikan data uji internal maupun lintas sumber tidak memengaruhi pemilihan model.

### 3.5.3 Skenario Pengujian Model

Pengujian meliputi empat skenario: E1 FKG UB → FKG UB, E2 FKG UB → IIUM, E3 IIUM → IIUM, dan E4 IIUM → FKG UB. Pada pasangan E1–E2, model dengan *checkpoint* dari pelatihan FKG UB dan ambang prediksi tetap 0,5 digunakan pada kedua sumber uji. Prinsip yang sama berlaku pada E3–E4 untuk model dari pelatihan IIUM. Konfigurasi baseline dan hasil penyesuaian hiperparameter dievaluasi pada masing-masing skenario dengan tiga *seed* pelatihan pada pembagian data yang sama. Dengan demikian, terdapat 4 skenario × 2 konfigurasi × 3 *seed* = 24 hasil pengujian final; penyesuaian hiperparameter tidak menambah skenario pengujian. Tidak ada model yang dilatih pada gabungan dua sumber.

Pada pengujian lintas sumber tidak dilakukan pelatihan ulang, *fine-tuning*, perubahan normalisasi berdasarkan data tujuan, atau penyesuaian ambang dari data uji. Perbandingan E1–E2 dan E3–E4 mendeskripsikan perbedaan kinerja ketika sumber uji berubah. Meskipun model perangkat radiografi panoramik kedua sumber berbeda, jumlah dan komposisi kedua data uji juga tidak sama. Karena itu, perubahan performa tidak dapat diatribusikan secara kausal kepada perangkat, protokol, etnisitas, institusi, atau mutu citra secara terpisah.

### 3.5.4 Evaluasi Hasil

*Balanced accuracy* digunakan sebagai metrik utama untuk empat skenario pengujian. Accuracy, precision, recall/sensitivity, specificity, F1-score, AUC-ROC, dan *confusion matrix* tetap dilaporkan sebagai metrik pelengkap. Laki-laki ditetapkan sebagai kelas positif (1) dan perempuan sebagai kelas negatif (0). Probabilitas sigmoid ≥0,5 diprediksi laki-laki, sedangkan probabilitas <0,5 diprediksi perempuan. Ambang yang sama diterapkan untuk seluruh konfigurasi dan skenario; AUC-ROC dihitung dari probabilitas. Jumlah citra uji per kelas turut dilaporkan, dan metrik yang tidak terdefinisi ditandai NA disertai alasannya.

Analisis utama membandingkan *balanced accuracy* E1–E2 dan E3–E4 pada konfigurasi dan *seed* yang sama. Selisih tersebut dilaporkan secara deskriptif sebagai perubahan performa internal–lintas sumber. Perbandingan baseline dengan hasil penyesuaian hiperparameter dilakukan sebagai analisis pendukung. Hasil tiap *seed*, rerata, dan simpangan baku antar-*seed* disajikan untuk metrik dan selisih yang dianalisis. Analisis bersifat deskriptif dan tidak menyatakan signifikansi statistik tanpa rancangan inferensi tersendiri.

Grad-CAM dibuat pada lapisan konvolusional yang sama untuk seluruh model (Selvaraju et al., 2017). Dari data uji setiap sumber dipilih dua citra berlabel perempuan dan dua citra berlabel laki-laki menurut urutan SHA-256 yang dihitung dari identitas sumber dan citra sebelum prediksi diperiksa; seluruhnya delapan citra unik. Citra yang sama digunakan untuk membandingkan baseline dan hasil penyesuaian hiperparameter serta kedua model yang diuji pada sumber tersebut. Visualisasi menggunakan *seed* pelatihan pertama yang telah ditetapkan untuk tiap model; gradien dihitung terhadap kelas berdasarkan label sebenarnya. Citra asli, *heatmap*, *overlay*, label, prediksi, probabilitas, status benar/salah, sumber, konfigurasi, dan *seed* didokumentasikan. Interpretasi peta bersifat kualitatif dan tidak menetapkan lokasi anatomis definitif tanpa anotasi atau penilaian pakar.

## 3.6 Instrumen Penelitian

Instrumen penelitian berupa tabel pengukuran kinerja untuk setiap skenario, konfigurasi baseline atau hasil penyesuaian hiperparameter, dan *seed*. Pembagian data, proses pelatihan, pemilihan *checkpoint*, serta hasil Grad-CAM dicatat sebagai bahan dokumentasi. Tabel 3.2 menampilkan format pencatatan kinerja; tanda `—` menunjukkan hasil yang belum tersedia, bukan nilai nol.

**Tabel 3.2 Format Pengukuran Kinerja Model**

Panel A — Skenario dan metrik utama

| ID | Data latih | Data uji | Konfigurasi | Seed | n uji (P/L) | BA |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | FKG UB | FKG UB | Baseline / hasil penyesuaian | 1103, 2207, 3301 | 29/18 | — |
| E2 | FKG UB | IIUM | Baseline / hasil penyesuaian | 1103, 2207, 3301 | 120/69 | — |
| E3 | IIUM | IIUM | Baseline / hasil penyesuaian | 1103, 2207, 3301 | 120/69 | — |
| E4 | IIUM | FKG UB | Baseline / hasil penyesuaian | 1103, 2207, 3301 | 29/18 | — |

Panel B — Metrik pelengkap berdasarkan ID skenario

| ID | Accuracy | Precision | Recall | Specificity | F1 | AUC-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | — | — | — | — | — | — |
| E2 | — | — | — | — | — | — |
| E3 | — | — | — | — | — | — |
| E4 | — | — | — | — | — | — |

Setiap ID skenario pada Tabel 3.2 dicatat untuk konfigurasi baseline dan hasil penyesuaian hiperparameter pada tiga *seed* pelatihan. Kolom n uji (P/L) menunjukkan jumlah citra perempuan dan laki-laki pada data uji; BA adalah *balanced accuracy*. Panel B memuat metrik pelengkap untuk ID, konfigurasi, dan *seed* yang sama. Hasil aktual, termasuk rerata dan simpangan baku antar-*seed*, dilaporkan pada Bab VI.
