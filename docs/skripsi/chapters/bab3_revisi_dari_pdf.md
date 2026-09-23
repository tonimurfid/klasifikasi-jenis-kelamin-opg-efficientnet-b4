# BAB 3 — ekstraksi dan revisi dari PDF proposal

> Sumber: `Skripsi_FatoniMurfidSyaafii_235150207111014_Proposal.pdf` (versi 20 September 2026), halaman tercetak 30–36. Ini draf kerja hasil ekstraksi PDF dan revisi metodologi. Angka dataset telah disesuaikan dengan rilis dewasa `v1.1.0-20260923`; rincian protokol pelatihan tertentu masih perlu dikunci. Gambar sumber tetap merujuk ke PDF karena ekstraksi teks tidak menyertakan citra.

<!-- PDF halaman tercetak 30 -->

## BAB 3 METODOLOGI PENELITIAN

### 3.1 Tipe Penelitian

Penelitian ini merupakan penelitian kuantitatif eksperimental dengan pendekatan komputasional. Eksperimen dilakukan untuk mengukur kemampuan EfficientNet-B4 dalam mengklasifikasikan jenis kelamin berdasarkan radiograf panoramik gigi dewasa. Fokus utama adalah perbandingan performa internal dan lintas sumber dalam dua arah: model yang dikembangkan dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) diuji pada FKG UB serta IIUM, dan model yang dikembangkan dari Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM) diuji pada IIUM serta FKG UB. Pada masing-masing sumber pelatihan, konfigurasi baseline dibandingkan dengan konfigurasi hasil *hyperparameter tuning* sebagai analisis pendukung. Tidak ada model ketiga yang dilatih pada gabungan kedua sumber.

Penelitian tidak bertujuan membangun arsitektur CNN baru. Arsitektur EfficientNet-B4 dipertahankan pada seluruh eksperimen agar perbandingan berfokus pada sumber pengembangan, perpindahan sumber pengujian, dan konfigurasi pelatihan. Hasil diukur menggunakan metrik klasifikasi, variasi antar-seed, selisih performa internal–lintas sumber, analisis kesalahan, dan Grad-CAM. Perbedaan performa lintas sumber tidak digunakan untuk membuat kesimpulan kausal mengenai etnis, populasi, perangkat, atau institusi.

### 3.2 Tahapan Penelitian

**Gambar 3.1 Metodologi Penelitian**

```text
Studi Literatur → Perancangan Model → Implementasi → Pengujian dan Analisis → Kesimpulan dan Saran
```

Penelitian akan dilaksanakan melalui lima tahap utama, yaitu studi literatur, perancangan model, implementasi, pengujian dan analisis, serta pembentukan kesimpulan dan saran. Alur tersebut ditunjukkan pada Gambar 3.1.

Penelitian ini termasuk dalam ranah komputasi cerdas dengan pendekatan analitik. **[PERLU DICEK]** Kategori administratif akhir mengikuti pedoman fakultas.

<!-- PDF halaman tercetak 31 -->

#### 3.2.1 Studi Literatur

Studi literatur dilakukan untuk membangun landasan mengenai radiograf panoramik gigi, klasifikasi jenis kelamin, CNN, *transfer learning*, EfficientNet-B4, *hyperparameter tuning*, ketidakseimbangan kelas, fungsi *binary cross-entropy*, evaluasi lintas sumber, dan Grad-CAM. *Weighted cross-entropy* dapat dibahas sebagai alternatif dalam literatur, tetapi tidak dinyatakan sebagai metode yang digunakan jika kebijakan tanpa pembobotan kelas tetap dipilih. Literatur juga membantu menetapkan keterbatasan interpretasi model pada citra medis dan prinsip pelaporan eksperimen yang transparan. Hasilnya digunakan untuk menentukan fungsi *loss*, metrik utama, ruang pencarian, dan empat skenario pengujian sebelum data uji dievaluasi.

#### 3.2.2 Perancangan Model

Tahap perancangan model mencakup arsitektur EfficientNet-B4, kepala klasifikasi biner, fungsi *loss*, optimizer, ukuran masukan, augmentasi, pembagian data, serta metrik evaluasi. Dua rezim data pelatihan ditetapkan secara terpisah, yaitu FKG UB dan IIUM. Setiap rezim mempunyai baseline serta konfigurasi hasil tuning, dan setiap konfigurasi dievaluasi pada data uji internal serta lintas sumber. Rancangan dilakukan sebelum pelatihan agar keputusan mengenai arsitektur, praproses, hyperparameter, seed, dan aturan evaluasi tidak dipengaruhi hasil pengujian. Aliran data dan konfigurasi eksperimen didokumentasikan agar dapat direproduksi.

#### 3.2.3 Implementasi

Tahap implementasi menerjemahkan rancangan ke dalam pipeline komputasional menggunakan Python dan PyTorch. Implementasi meliputi audit metadata dan citra, pembuatan pembagian data tetap, praproses serta augmentasi, pemuatan bobot pralatih, pembangunan kepala klasifikasi, pelatihan model, penyimpanan checkpoint, dan pencatatan log eksperimen. Pengendalian random seed diterapkan pada proses pembagian data, generator data, augmentasi, inisialisasi model, dan komponen komputasi lain sejauh didukung oleh lingkungan. Implementasi juga memastikan bahwa data uji tidak digunakan dalam pelatihan atau pemilihan model.

#### 3.2.4 Pengujian dan Analisis Hasil

Pengujian utama mencakup empat skenario: FKG UB → FKG UB, FKG UB → IIUM, IIUM → IIUM, dan IIUM → FKG UB. Pada masing-masing arah lintas sumber, model yang digunakan adalah *checkpoint* yang dipilih hanya dari validasi sumber; tidak ada adaptasi tambahan pada target. Hasil setiap konfigurasi dianalisis menggunakan *balanced accuracy* sebagai metrik utama. Accuracy, precision, recall, specificity, F1-score, AUC-ROC, *confusion matrix*, dan kasus kesalahan menjadi pelengkap. Tiga seed pelatihan final direncanakan pada split tetap; variasi antar-seed dan selisih performa internal–lintas sumber dilaporkan. Metode interval kepercayaan dan unitnya **[PERLU DIKUNCI]** sebelum pengujian; bila tidak layak dihitung, janji CI harus dihapus dari naskah final. Grad-CAM dibuat pada sampel yang dipilih dengan aturan tetap untuk membandingkan pola *saliency* baseline dan tuned.

<!-- PDF halaman tercetak 32 -->

#### 3.2.5 Pembentukan Kesimpulan dan Saran

Kesimpulan akan dibentuk dengan menghubungkan hasil eksperimen terhadap setiap rumusan masalah. Kesimpulan tidak hanya mempertimbangkan nilai metrik tertinggi, tetapi juga konsistensi antar-seed, perbedaan lintas sumber, interval ketidakpastian bila metode perhitungannya telah dikunci, dan pola kesalahan. Klaim dibatasi pada dataset serta skenario yang benar-benar diuji. Saran disusun berdasarkan keterbatasan yang ditemukan, misalnya kebutuhan data lebih seimbang, validasi pada institusi independen lain, metadata perangkat yang lebih lengkap, anotasi ROI, atau evaluasi Grad-CAM oleh ahli. Model tidak akan dinyatakan siap digunakan sebagai alat klinis atau identifikasi forensik operasional hanya berdasarkan eksperimen ini.

### 3.3 Subjek Penelitian

Subjek penelitian adalah pasien dewasa yang radiograf panoramik giginya tersedia pada data FKG UB dan IIUM. Unit observasi model adalah satu citra OPG; satu citra tidak otomatis mewakili satu pasien unik karena metadata belum menyediakan pengenal pasien otoritatif untuk seluruh data. Total gabungan pada Tabel 3.1 merupakan penjumlahan dua sumber, bukan kelompok pasien atau model pelatihan ketiga.

**Tabel 3.1 Komposisi dataset dewasa final setelah pembekuan QC dan audit duplikasi (`v1.1.0-20260923`)**

| Sumber | Perempuan | Laki-laki | Total citra | Rentang usia (tahun) |
| --- | ---: | ---: | ---: | --- |
| FKG UB | 195 | 118 | 313 | 18,1–72,1 |
| IIUM | 802 | 458 | 1.260 | 18,0–76,6 |
| Total administratif | 997 | 576 | 1.573 | 18,0–76,6 |

Tabel 3.1 menyajikan unit citra yang masuk dalam rilis dewasa final. PDF proposal sebelumnya mencatat 1.740 citra dewasa pada tahap awal (319 FKG UB dan 1.421 IIUM). Setelah pembersihan awal, tersedia 1.613 citra (319 FKG UB dan 1.294 IIUM). Pembekuan QC berikutnya mengeluarkan 40 citra dari himpunan tersebut, yaitu 6 dari FKG UB dan 34 dari IIUM; hasilnya 1.573 citra seperti pada tabel. Angka 1.740, 1.613, dan 1.573 merujuk pada tiga tahap seleksi yang berbeda, bukan tiga kelompok eksperimen. Komposisi kelas dan rentang usia pada tabel dihitung dari `combined/metadata.csv` rilis final.

Kriteria inklusi yang akan digunakan adalah:

1. Citra merupakan radiograf panoramik gigi.
2. Usia subjek lebih dari atau sama dengan 18,0 tahun; usia tepat 18,0 tahun termasuk.
3. Citra memiliki label jenis kelamin perempuan atau laki-laki yang valid pada metadata sumber.
4. Citra dapat dibaca oleh *pipeline* dan memiliki kualitas yang memadai untuk diproses.
5. Data telah dianonimkan dan dapat digunakan sesuai izin institusi serta ketentuan etik yang berlaku.

Kriteria eksklusi yang akan digunakan adalah:

1. Berkas rusak, tidak dapat dibaca, atau bukan citra OPG.
2. Usia kurang dari 18,0 tahun atau informasi usia tidak tersedia.
3. Label jenis kelamin hilang, tidak konsisten, atau berada di luar dua kelas penelitian.
4. Citra merupakan salinan berkas yang persis sama berdasarkan SHA-256; satu salinan dipertahankan. Citra yang hampir sama berdasarkan *hash* perseptual tetap disimpan dan dihubungkan dalam satu kelompok untuk pembagian data.
5. Citra masih mengandung identitas langsung yang tidak dapat ditangani sesuai izin penggunaan data.

Kehilangan sebagian gigi, restorasi, implan, dan variasi klinis biasa tidak otomatis menjadi alasan eksklusi. Pada pembekuan QC awal, peneliti menetapkan seluruh 59 citra yang ditandai mahasiswa pada audit lintas usia sebagai eksklusi, ditambah empat citra berstatus AI `LIKELY_EXCLUDE`; citra yang hanya berstatus AI `FLAG_REVIEW` dipertahankan. Saat audit duplikasi, satu citra non-OPG tambahan ditemukan pada arsip lintas usia dan dikecualikan, sehingga total eksklusi QC arsip tersebut menjadi 64. Dari keputusan QC awal, 40 citra terdapat pada himpunan dewasa hasil pembersihan awal: 37 berdasarkan QC mahasiswa dan tiga berdasarkan AI `LIKELY_EXCLUDE`; tambahan non-OPG tidak termasuk dalam himpunan dewasa. Pencocokan citra antardataset menggunakan SHA-256 karena `sample_id` versi dewasa dan versi lintas usia tidak selalu menunjuk citra yang sama. Alasan setiap eksklusi dewasa dicatat dalam `excluded_by_qc.csv`; berkas sumber tidak dihapus. Keputusan ini ditetapkan sebelum pelatihan dan tidak didasarkan pada prediksi model.

<!-- PDF halaman tercetak 33 -->

### 3.4 Lokasi Penelitian dan Piranti Pendukung

Tempat utama dilakukannya penelitian adalah Laboratorium Jaringan Berbasis Informasi, Fakultas Ilmu Komputer, Universitas Brawijaya, dan tempat lain dengan akses internet yang memungkinkan koneksi SSH ke server FILKOM. Piranti pendukung yang direncanakan adalah GPU FILKOM NVIDIA L40 (3 × 40 GB). Spesifikasi perangkat yang benar-benar digunakan akan diverifikasi pada tahap implementasi.

### 3.5 Prosedur Penelitian

#### 3.5.1 Pengumpulan dan Praproses Data

Data berasal dari dua institusi: Fakultas Kedokteran Gigi Universitas Brawijaya dan Kulliyyah of Dentistry, International Islamic University Malaysia. Dataset FKG UB dan IIUM dikelola terpisah untuk pengembangan serta pengujian model. Arsip “gabungan” hanya membantu inventarisasi dan penghitungan total; arsip itu tidak menjadi rezim pelatihan ketiga. Pada data asal, nama berawalan `IMG` digunakan sebagai petunjuk sumber FKG UB, sedangkan `anonfeb` atau `_anon` sebagai petunjuk IIUM; penetapan sumber final tetap diverifikasi terhadap metadata, bukan hanya nama berkas. Nilai sumber diseragamkan menjadi `fkg_ub` dan `iium`.

Metadata dan citra diperiksa untuk kesesuaian berkas, sumber, label, usia yang tercatat, dimensi, orientasi, dan keterbacaan citra. Kriteria usia ialah ≥18,0 tahun, termasuk tepat 18,0. Pembersihan awal menghasilkan 319 citra FKG UB dan 1.294 citra IIUM (1.613 citra). Setelah kebijakan QC pada §3.3 diterapkan, rilis dewasa final berisi 313 citra FKG UB dan 1.260 citra IIUM (1.573 citra). Audit ulang tidak menemukan salinan SHA-256 identik pada rilis dewasa ini, sehingga jumlahnya tetap 1.573 pada versi `v1.1.0-20260923`. `freeze_manifest.csv` mencatat ID, sumber, label, usia, jalur berkas, SHA-256, dan `split_group_id`; `excluded_by_qc.csv` mencatat 40 eksklusi QC. Pada arsip full usia ≥4 tahun, 83 salinan identik dan satu citra non-OPG tambahan dikeluarkan, sehingga tersedia 1.965 citra. Sebanyak 35 pasangan pengambilan berulang yang telah ditinjau tetap disimpan dan dihubungkan sebagai kelompok pembagian data; arsip full bukan rezim pelatihan dalam penelitian ini.

Praproses citra membentuk masukan yang konsisten tanpa mengubah anatomi secara tidak wajar. Tahap yang direncanakan mencakup pemeriksaan orientasi, penyesuaian area berdasarkan aturan tetap, *padding* simetris untuk mempertahankan rasio aspek, pengubahan ukuran menjadi 380 × 380 piksel, replikasi citra *grayscale* menjadi tiga kanal, dan normalisasi sesuai bobot pralatih. Augmentasi ringan pada data pelatihan dapat berupa rotasi, translasi, serta perubahan kecerahan dan kontras dalam batas yang **[PERLU DIKUNCI]**. Data validasi dan uji hanya menerima transformasi deterministik.

Manifest citra final sudah dibekukan; pembagian train, validasi, dan uji belum dibuat. Setelah pemeriksaan izin dan keterkaitan subjek lintas sumber selesai, masing-masing sumber direncanakan dibagi dengan target proporsi sekitar 70/15/15. Stratifikasi label diusahakan bersama pemisahan berbasis `split_group_id`, yang menggabungkan `subject_group_id` konservatif dengan keterkaitan duplikasi visual yang telah ditinjau; semua citra dalam satu kelompok wajib masuk subset yang sama. Karena ukuran grup berbeda, proporsinya dapat mendekati, bukan selalu tepat, 70/15/15. SHA-256, *hash* perseptual, dan pemeriksaan visual digunakan untuk mendeteksi pasangan identik atau sangat mirip yang berpotensi melintasi subset; kemiripan *hash* saja tidak menjadi dasar eksklusi. Pengelompokan ini tidak membuktikan identitas pasien secara pasti. Seed pembentukan split direncanakan `42`; split kemudian dibekukan dan dipakai sama untuk baseline, tuning, serta tiga seed pelatihan final. Manifest split dan aturan algoritmenya **[PERLU DIKUNCI]** sebelum pelatihan.

<!-- PDF halaman tercetak 34 -->

#### 3.5.2 Perancangan Model

Model menggunakan lima komponen inti yang bersama-sama memetakan citra OPG menjadi prediksi kelas perempuan atau laki-laki melalui praproses, ekstraksi fitur, klasifikasi biner, dan optimisasi.

1. **Input dan praproses citra:** menerima OPG yang lolos pemeriksaan kualitas, menjaga rasio aspek dengan *padding*, mengubah ukuran menjadi 380 × 380 piksel, mereplikasi *grayscale* ke tiga kanal, dan melakukan normalisasi. Augmentasi ringan hanya pada data pelatihan.
2. **Ekstraktor fitur EfficientNet-B4:** menggunakan bobot pralatih ImageNet sebagai inisialisasi dan membentuk representasi visual. Arsitektur menggunakan *compound scaling* yang menyeimbangkan kedalaman, lebar, dan resolusi (Tan & Le, 2019).
3. **Kepala klasifikasi biner:** mengganti lapisan klasifikasi bawaan dengan satu keluaran *logit*. Seluruh *backbone* direncanakan untuk di-*fine-tune* pada data penelitian; keputusan pembekuan lapisan, jika ada, harus didokumentasikan.
4. **Keluaran dan fungsi *loss*:** keluaran kepala klasifikasi dipetakan menjadi probabilitas menggunakan sigmoid dan dibandingkan dengan label melalui *binary cross-entropy* (BCE). Pemakaian implementasi yang menggabungkan logit dan BCE demi stabilitas numerik dapat ditetapkan saat konfigurasi pelatihan dikunci, tanpa mengubah formulasi konseptual pada §2.8. Ambang prediksi tidak dipilih dari data uji.
5. **Optimisasi dan pengendalian pelatihan:** Adam dengan *learning rate* awal `1 × 10⁻⁴` adalah acuan baseline pada PDF. *Batch size*, epoch maksimum, *patience*, *weight decay*, *scheduler*, batas pencarian, dan seed final **[PERLU DIKUNCI]** sebelum pelatihan. Konfigurasi baseline dan tuned memakai split dan aturan evaluasi yang sama.

Kelima komponen bekerja berurutan: praproses menyiapkan masukan, *backbone* membentuk fitur, kepala klasifikasi menghasilkan *logit*, fungsi *loss* memandu pembaruan parameter, dan aturan optimisasi menjaga keterulangan. Pada rilis dewasa final terdapat 997 citra perempuan dan 576 citra laki-laki. Distribusi kelas direncanakan dipertahankan tanpa *oversampling*, *undersampling*, SMOTE, atau pembobotan kelas; keputusan pelatihan ini masih **[PERLU DIKUNCI]** sebelum eksperimen. Rumus BCE tidak diulang; formulasi matematisnya terdapat pada §2.8.

Untuk tiap sumber, ruang dan anggaran tuning ditetapkan sebelum trial: parameter serta kandidat/rentangnya, metode pencarian, jumlah percobaan, seed pencarian, penanganan trial gagal, metrik validasi untuk memilih konfigurasi, pemecah seri, dan aturan pemilihan *checkpoint*. Tuning FKG UB hanya memakai train/validasi FKG UB; tuning IIUM hanya memakai train/validasi IIUM. *Checkpoint* dan ambang prediksi dipilih dari sumber pelatihan lalu dibekukan sebelum model diuji secara internal maupun lintas sumber. **[PERLU DIKUNCI]**

<!-- PDF halaman tercetak 35 -->

#### 3.5.3 Skenario Pengujian Model

Pengujian menggunakan empat skenario yang telah disetujui: E1 internal FKG UB (latih dan pilih pada FKG UB → uji FKG UB), E2 lintas sumber FKG UB → IIUM, E3 internal IIUM (latih dan pilih pada IIUM → uji IIUM), dan E4 lintas sumber IIUM → FKG UB. Pada pasangan E1–E2, model, *checkpoint*, dan ambang prediksi yang sama dipakai untuk dua data uji; prinsip yang sama berlaku pada pasangan E3–E4. Setiap skenario dijalankan untuk konfigurasi baseline dan tuned pada tiga seed pelatihan final yang telah ditetapkan. Dengan demikian, empat skenario tidak berubah karena tuning; yang bertambah adalah baris hasil per konfigurasi dan seed. Tidak ada model yang dilatih pada dataset gabungan.

Pada pengujian lintas sumber tidak dilakukan pelatihan ulang, *fine-tuning*, normalisasi ulang dari data target, atau pemilihan ambang berdasarkan data uji. Perbandingan E1–E2 serta E3–E4 mendeskripsikan perubahan performa ketika sumber uji berubah, tetapi dua set uji tersebut tidak identik komposisinya. Istilah *cross-population* pada PDF dipakai hanya sebagai konteks lintas sumber; hasilnya tidak mengisolasi pengaruh etnis, institusi, perangkat, protokol, atau kualitas citra secara kausal.

#### 3.5.4 Evaluasi Hasil

Metrik utama yang diusulkan dan konsisten dengan §3.2.4 adalah *balanced accuracy*, yaitu rata-rata *sensitivity* dan *specificity* pada klasifikasi biner: $\mathrm{BA}=(\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})+\mathrm{TN}/(\mathrm{TN}+\mathrm{FP}))/2$. Metrik pelengkap meliputi accuracy, precision, recall/sensitivity, specificity, F1-score, AUC-ROC, dan *confusion matrix*. Laki-laki direncanakan sebagai kelas positif (`1`), perempuan sebagai kelas negatif (`0`); label, dukungan tiap kelas, dan jumlah prediksi per kelas turut dilaporkan. Metrik yang tidak terdefinisi karena penyebut nol ditandai `NA` dengan penyebabnya, bukan diam-diam diberi nol. Ambang prediksi dan aturan pemilihannya **[PERLU DIKUNCI]** sebelum test; AUC-ROC dihitung dari probabilitas, bukan label diskret.

Perbandingan utama adalah selisih *balanced accuracy* internal dan lintas sumber untuk model FKG UB (E1–E2) serta model IIUM (E3–E4); selisih ini bersifat deskriptif, bukan estimasi efek kausal perpindahan institusi. Perbandingan baseline–tuned adalah analisis pendukung pada skenario dan seed yang sama. Tiga seed final dilaporkan sebagai rerata dan simpangan baku, disertai hasil tiap seed. Metode interval kepercayaan, unit resampling, dan apakah inferensi statistik formal akan dilakukan **[PERLU DIKUNCI]**; jangan menyatakan signifikansi tanpa rancangan yang sesuai.

Selain evaluasi kuantitatif, Grad-CAM diterapkan pada lapisan konvolusional yang dipilih sebelum pengujian untuk menghasilkan peta aktivasi berbasis gradien (Selvaraju et al., 2017). Untuk tiap contoh, dicatat citra asli, *heatmap*, *overlay*, label sebenarnya, prediksi, probabilitas, status benar/salah, sumber data, konfigurasi, dan seed. Contoh baseline–tuned dipilih secara berpasangan menurut aturan sampel yang **[PERLU DIKUNCI]**. Fokus visual dideskripsikan secara kualitatif, termasuk area dentoalveolar, mandibula, maksila, tepi citra, atau latar belakang. Tanpa anotasi ROI atau penilaian pakar, Grad-CAM tidak menetapkan region anatomis definitif maupun membuktikan hubungan kausal.

### 3.6 Instrumen Penelitian

Instrumen utama berupa tabel pengukuran kinerja untuk setiap skenario, konfigurasi, dan seed. Metadata, manifest split, log tuning/pelatihan, *checkpoint*, serta keluaran Grad-CAM disimpan terpisah sebagai bahan dokumentasi dan analisis. Format pengukuran kinerja ditunjukkan pada Tabel 3.2; tanda `—` berarti hasil belum tersedia, bukan skor nol.

**Tabel 3.2 Format Pengukuran Kinerja Model**

| ID | Data pelatihan | Data pengujian | Konfigurasi | Seed | n uji (P/L) | BA | Accuracy | Precision | Recall | Specificity | F1 | AUC-ROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | FKG UB | FKG UB | Baseline / tuned | 1–3 | — | — | — | — | — | — | — | — |
| E2 | FKG UB | IIUM | Baseline / tuned | 1–3 | — | — | — | — | — | — | — | — |
| E3 | IIUM | IIUM | Baseline / tuned | 1–3 | — | — | — | — | — | — | — | — |
| E4 | IIUM | FKG UB | Baseline / tuned | 1–3 | — | — | — | — | — | — | — | — | — |

Setiap baris rancangan akan diuraikan menjadi satu baris per konfigurasi dan seed pada tabel hasil: 4 skenario × 2 konfigurasi × 3 seed = 24 baris pengujian final, di luar trial tuning. `P/L` adalah jumlah citra perempuan/laki-laki pada data uji, bukan prediksi. BA adalah *balanced accuracy*. Keluaran Grad-CAM dicatat secara terpisah dalam bentuk citra asli, *heatmap*, *overlay*, dan keterangan interpretatif. Nilai hyperparameter serta anggaran pencariannya perlu tabel protokol tersendiri **[PERLU DIKUNCI]**; trial tuning tidak dihitung sebagai skenario kelima.
