# BAB 3
# METODOLOGI PENELITIAN

## 3.1 Tipe Penelitian

Penelitian ini merupakan penelitian kuantitatif eksperimental dengan pendekatan komputasional. Eksperimen dilakukan untuk mengukur kemampuan EfficientNet-B4 dalam mengklasifikasikan jenis kelamin biologis berdasarkan radiograf panoramik gigi dewasa. Variabel perlakuan utama berupa konfigurasi *hyperparameter*, yaitu konfigurasi *baseline* dan konfigurasi hasil *hyperparameter tuning*. Sumber data pelatihan, yaitu Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB), Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM), dan gabungan keduanya, digunakan sebagai faktor eksperimen tambahan untuk menilai performa internal, pooled, dan *cross-cohort*.

Penelitian tidak bertujuan membangun arsitektur CNN baru. Arsitektur EfficientNet-B4 dipertahankan pada seluruh eksperimen agar perbandingan berfokus pada pengaruh tuning dan sumber data. Hasil diukur menggunakan metrik klasifikasi, variasi antar-*random seed*, perubahan performa lintas sumber, analisis kesalahan, dan Grad-CAM. Evaluasi *cross-cohort* ditempatkan sebagai analisis tambahan dan tidak digunakan untuk membuat kesimpulan kausal mengenai etnis, populasi, perangkat, atau institusi.

## 3.2 Tahapan Penelitian

Penelitian akan dilaksanakan melalui lima tahap utama, yaitu studi literatur, perancangan model, implementasi, pengujian dan analisis, serta pembentukan kesimpulan dan saran. Alur penelitian ditunjukkan pada Gambar 3.1.

```mermaid
flowchart LR
    A[Studi Literatur] --> B[Perancangan Model]
    B --> C[Implementasi]
    C --> D[Pengujian dan Analisis Hasil]
    D --> E[Pembentukan Kesimpulan dan Saran]
```

**Gambar 3.1 Metodologi Penelitian**

### 3.2.1 Studi Literatur

Studi literatur akan dilakukan untuk membangun landasan penelitian mengenai radiograf panoramik gigi, klasifikasi jenis kelamin biologis, CNN, *transfer learning*, EfficientNet-B4, *hyperparameter tuning*, ketidakseimbangan kelas, *weighted cross-entropy*, evaluasi lintas sumber data, dan Grad-CAM. Literatur juga digunakan untuk menetapkan keterbatasan interpretasi model pada citra medis serta prinsip pelaporan eksperimen yang transparan.

Hasil studi literatur digunakan untuk menentukan pertanyaan penelitian, variabel eksperimen, fungsi *loss*, metrik utama, ruang pencarian *hyperparameter*, dan skenario pengujian sebelum data uji dievaluasi. Dengan demikian, keputusan metodologis tidak dibuat setelah melihat hasil akhir.

### 3.2.2 Perancangan Model

Tahap perancangan model mencakup penetapan arsitektur EfficientNet-B4, rancangan kepala klasifikasi biner, fungsi *loss*, optimizer, ukuran masukan, augmentasi, pembagian data, serta metrik evaluasi. Rancangan juga menetapkan tiga rezim data, yaitu FKG UB, IIUM, dan gabungan keduanya, serta skenario pengujian internal dan *cross-population*.

Perancangan dilakukan sebelum pelatihan agar keputusan mengenai arsitektur, praproses, *hyperparameter*, *random seed*, dan aturan evaluasi tidak dipengaruhi oleh hasil pengujian. Rancangan model, aliran data, dan konfigurasi eksperimen akan didokumentasikan agar dapat direproduksi.

### 3.2.3 Implementasi

Tahap implementasi menerjemahkan rancangan ke dalam pipeline komputasional menggunakan Python dan PyTorch. Implementasi meliputi audit metadata dan citra, pembuatan pembagian data tetap, praproses serta augmentasi, pemuatan bobot pralatih, pembangunan kepala klasifikasi, pelatihan model, penyimpanan *checkpoint*, dan pencatatan log eksperimen.

Pengendalian *random seed* diterapkan pada proses pembagian data, generator data, augmentasi, inisialisasi model, dan komponen komputasi lain sejauh didukung oleh lingkungan. Implementasi juga memastikan bahwa data uji tidak digunakan dalam pelatihan atau pemilihan model.

### 3.2.4 Pengujian dan Analisis Hasil

Pengujian utama akan dilakukan pada data uji internal FKG UB, internal IIUM, dan data uji gabungan. Model gabungan juga akan dievaluasi secara terpisah pada bagian FKG UB dan IIUM agar performa agregat tidak menutupi perbedaan per sumber. Sebagai analisis tambahan, model FKG UB akan diuji pada data uji IIUM dan model IIUM akan diuji pada data uji FKG UB tanpa pelatihan atau adaptasi tambahan pada target.

Hasil setiap konfigurasi akan dianalisis menggunakan *balanced accuracy* sebagai metrik utama. Metrik pendukung, variasi tiga *seed*, interval kepercayaan, *transfer gap*, *confusion matrix*, dan kasus kesalahan juga akan dianalisis. Grad-CAM akan dibuat pada sampel yang dipilih melalui aturan tetap untuk membandingkan pola saliency konfigurasi *baseline* dan hasil tuning.

### 3.2.5 Pembentukan Kesimpulan dan Saran

Kesimpulan akan dibentuk dengan menghubungkan hasil eksperimen terhadap setiap rumusan masalah. Kesimpulan tidak hanya mempertimbangkan nilai metrik tertinggi, tetapi juga konsistensi antar-*seed*, perbedaan per *cohort*, interval ketidakpastian, dan pola kesalahan. Klaim akan dibatasi pada dataset dan skenario yang benar-benar diuji.

Saran akan disusun berdasarkan keterbatasan yang ditemukan, misalnya kebutuhan data yang lebih seimbang, validasi pada institusi independen lain, metadata perangkat yang lebih lengkap, anotasi ROI, atau evaluasi Grad-CAM oleh ahli. Model tidak akan dinyatakan siap digunakan sebagai alat klinis atau identifikasi forensik operasional hanya berdasarkan eksperimen ini.

## 3.3 Subjek Penelitian

Subjek penelitian adalah pasien dewasa yang radiograf panoramik giginya tersedia pada data FKG UB dan IIUM. Unit observasi model adalah satu citra OPG, sedangkan satu citra tersebut mewakili satu pasien. Data gabungan merupakan penyatuan data FKG UB dan IIUM dan tidak diperlakukan sebagai kelompok pasien ketiga.

Berdasarkan metadata yang tersedia pada tahap proposal, komposisi data ditunjukkan pada Tabel 3.1.

**Tabel 3.1 Komposisi dataset penelitian**

| Sumber data | Perempuan | Laki-laki | Total | Rentang usia (tahun) |
|---|---:|---:|---:|---:|
| FKG UB | 198 | 121 | 319 | 18,1–72,1 |
| IIUM | 923 | 498 | 1.421 | 18,0–78,3 |
| Gabungan | 1.121 | 619 | 1.740 | 18,0–78,3 |

Kriteria inklusi yang akan digunakan adalah sebagai berikut.

1. Citra merupakan radiograf panoramik gigi.
2. Usia subjek lebih dari atau sama dengan 18,0 tahun; usia tepat 18,0 tahun termasuk.
3. Citra memiliki label jenis kelamin perempuan atau laki-laki yang valid pada metadata sumber.
4. Citra dapat dibaca oleh pipeline dan memiliki kualitas yang memadai untuk diproses.
5. Data telah dianonimkan dan dapat digunakan sesuai izin institusi serta ketentuan etik yang berlaku.

Kriteria eksklusi yang akan digunakan adalah sebagai berikut.

1. File rusak, tidak dapat dibaca, atau bukan citra OPG.
2. Usia kurang dari 18,0 tahun atau informasi usia tidak tersedia.
3. Label jenis kelamin hilang, tidak konsisten, atau berada di luar dua kelas penelitian.
4. Citra merupakan duplikasi file atau duplikasi visual dari observasi lain.
5. Citra masih mengandung identitas langsung yang tidak dapat ditangani sesuai izin penggunaan data.

Kehilangan gigi, restorasi, implan, lesi, dan artefak tidak secara otomatis menjadi alasan eksklusi. Karakteristik tersebut merupakan bagian dari variasi OPG dewasa. Sampel hanya akan dikeluarkan berdasarkan aturan yang ditetapkan sebelum pengujian dan seluruh alasan eksklusi akan dicatat untuk mencegah penghapusan selektif berdasarkan prediksi model.

## 3.4 Lokasi Penelitian dan Piranti Pendukung

Kegiatan perancangan, implementasi, dan analisis direncanakan dilakukan secara komputasional di lingkungan Fakultas Ilmu Komputer Universitas Brawijaya. Dataset kerja akan disimpan pada media yang aksesnya terbatas. Berkas yang digunakan untuk pelatihan tidak akan memuat nama, nomor rekam medis, tanggal lahir lengkap, atau identitas langsung lain. Publikasi atau pemindahan dataset hanya dapat dilakukan sesuai izin pemilik data, persetujuan etik, dan ketentuan penggunaan masing-masing institusi.

Piranti lunak yang direncanakan meliputi:

1. sistem operasi berbasis Linux;
2. Python sebagai bahasa pemrograman;
3. PyTorch dan torchvision untuk model serta pipeline data;
4. Optuna untuk *hyperparameter tuning*;
5. pandas dan NumPy untuk pengolahan metadata;
6. Pillow atau OpenCV untuk pembacaan dan pemeriksaan citra;
7. scikit-learn untuk pembagian data dan perhitungan metrik;
8. Matplotlib dan Seaborn untuk visualisasi hasil; dan
9. Git untuk pencatatan perubahan kode dan konfigurasi.

Pelatihan direncanakan menggunakan GPU yang mendukung CUDA. Jenis GPU, CPU, kapasitas RAM, kapasitas penyimpanan, versi driver, versi CUDA, dan versi setiap pustaka akan dicatat pada pelaksanaan penelitian dan dilaporkan pada skripsi akhir. Apabila eksperimen dijalankan pada lebih dari satu perangkat, pemetaan *run* terhadap perangkat juga akan dicatat.

## 3.5 Prosedur Penelitian

### 3.5.1 Pengumpulan dan Praproses Data

Data penelitian akan diperoleh dari dua sumber, yaitu FKG UB dan IIUM. Citra FKG UB dikenali pada data kerja melalui nama sumber `fkg_ub`, sedangkan citra IIUM melalui nama sumber `iium`. Penentuan *cohort* tidak diberikan sebagai masukan model. Kolom sumber hanya digunakan untuk pembagian data, audit, dan evaluasi per *cohort*.

Tahap pengumpulan dan audit data akan dilakukan melalui prosedur berikut.

1. Membaca metadata dan memeriksa kesesuaian antara baris metadata dengan file citra.
2. Memastikan usia bernilai lebih dari atau sama dengan 18,0 tahun dan label dapat dipetakan menjadi `female` atau `male`.
3. Memeriksa format, dimensi, orientasi, dan keterbacaan citra.
4. Memeriksa identitas langsung atau tulisan yang berpotensi mengungkap label.
5. Menghitung *cryptographic hash* untuk mendeteksi file identik dan *perceptual hash* untuk menandai kemungkinan duplikasi visual.
6. Mencatat citra yang dikeluarkan beserta satu alasan eksklusi utama.
7. Menyimpan daftar citra yang lolos audit beserta `source_id`, label, sumber, usia, dan jalur file.

Setelah audit, data akan dibagi secara terpisah pada masing-masing *cohort*. Pembagian menggunakan *fixed stratified split* dengan proporsi 70% data pelatihan, 15% data validasi, dan 15% data pengujian serta *seed* 42. Stratifikasi dilakukan berdasarkan label. Setiap pasien hanya memiliki satu citra sehingga pembagian tingkat citra sama dengan pembagian tingkat pasien. Daftar `source_id` untuk setiap subset akan disimpan agar pembagian yang sama digunakan oleh konfigurasi *baseline*, tuning, dan seluruh *seed* pelatihan.

Subset gabungan akan dibentuk dengan menyatukan subset FKG UB dan IIUM yang sejenis:

$$
Train_{pooled}=Train_{UB}\cup Train_{IIUM},
$$

$$
Validation_{pooled}=Validation_{UB}\cup Validation_{IIUM},
$$

$$
Test_{pooled}=Test_{UB}\cup Test_{IIUM}.
$$

Folder gabungan hanya merepresentasikan salinan fisik dari kedua *cohort*. Folder tersebut tidak akan dimuat bersamaan dengan folder FKG UB dan IIUM dalam satu rezim karena dapat menyebabkan observasi terhitung dua kali.

Praproses deterministik akan diterapkan dengan urutan berikut.

1. Membaca citra sebagai *grayscale*.
2. Memastikan orientasi citra konsisten berdasarkan hasil audit.
3. Menambahkan *padding* simetris untuk membentuk kanvas persegi tanpa memotong struktur OPG.
4. Mengubah ukuran citra menjadi 380×380 piksel.
5. Mereplikasi kanal *grayscale* menjadi tiga kanal.
6. Mengubah nilai piksel menjadi tensor.
7. Menormalisasi tensor menggunakan rerata dan simpangan baku ImageNet yang sesuai dengan bobot pralatih.

Data pelatihan akan menerima augmentasi rotasi acak −5° sampai +5°, translasi maksimal 5%, dan perubahan *brightness* serta *contrast* maksimal 10%. Data validasi dan pengujian tidak menerima augmentasi acak. *Horizontal flip*, transformasi elastis, dan perubahan geometri besar tidak digunakan.

### 3.5.2 Perancangan Model

Model akan dibangun menggunakan EfficientNet-B4 dengan bobot awal ImageNet dari torchvision (Tan & Le, 2019). Lapisan klasifikasi bawaan akan diganti dengan *dropout* dan lapisan linear yang menghasilkan dua logit, yaitu kelas perempuan dan laki-laki. Seluruh lapisan *backbone* akan di-*fine-tune*. Arsitektur, fungsi *loss*, optimizer, scheduler, praproses, augmentasi, pembagian data, dan kriteria *checkpoint* dibuat sama pada *baseline* dan konfigurasi hasil tuning, kecuali empat *hyperparameter* yang menjadi ruang pencarian.

Fungsi *loss* yang digunakan adalah *weighted cross-entropy*. Bobot kelas $c$ dihitung hanya dari subset pelatihan pada masing-masing rezim:

$$
w_c=\frac{N_{train}}{2N_{train,c}}.
$$

Model menghasilkan dua logit tanpa lapisan *softmax* sebelum `CrossEntropyLoss`. Pada inferensi, skor *softmax* dihitung dan kelas dengan skor terbesar dipilih menggunakan `argmax`. Kelas laki-laki ditetapkan sebagai kelas positif dalam pelaporan *sensitivity* dan *specificity*.

Konfigurasi yang digunakan bersama oleh *baseline* dan hasil tuning ditunjukkan pada Tabel 3.2.

**Tabel 3.2 Konfigurasi pelatihan bersama**

| Komponen | Rancangan |
|---|---|
| Arsitektur | EfficientNet-B4 |
| Bobot awal | ImageNet dari torchvision |
| Ukuran input | 380×380 piksel, tiga kanal |
| Fungsi *loss* | *Weighted cross-entropy* |
| Optimizer | AdamW |
| Scheduler | `ReduceLROnPlateau`, faktor 0,5, *patience* 3 epoch, memantau *validation loss* |
| Epoch maksimum | 50 |
| *Early stopping* | *Patience* 7 epoch, memantau *validation balanced accuracy* |
| *Checkpoint* | Nilai *validation balanced accuracy* terbaik |
| Metrik objektif | *Validation balanced accuracy* |

Konfigurasi *baseline* dan ruang pencarian tuning ditunjukkan pada Tabel 3.3.

**Tabel 3.3 Konfigurasi baseline dan ruang pencarian tuning**

| Hyperparameter | Baseline | Optuna TPE |
|---|---:|---:|
| *Learning rate* | `1e-4` | `1e-5`–`5e-4`, skala logaritmik |
| *Weight decay* | `1e-4` | `1e-6`–`1e-3`, skala logaritmik |
| *Dropout* | `0.4` | `0.2`–`0.5` |
| *Batch size* | `8` | `{4, 8, 16}` |

Optuna akan dijalankan sebanyak 15 *trial* secara terpisah untuk rezim FKG UB, IIUM, dan gabungan sehingga diperoleh satu konfigurasi tuned untuk masing-masing rezim (Akiba et al., 2019). Tuning menggunakan *sampler* TPE dengan *seed* 42. Setiap *trial* hanya menggunakan subset pelatihan dan validasi rezim yang bersangkutan. Jika terjadi kehabisan memori, *trial* akan dihentikan, ditandai gagal atau *pruned*, dan tidak diganti dengan perubahan konfigurasi yang tidak tercatat.

### 3.5.3 Implementasi

Rancangan yang telah ditetapkan akan diimplementasikan sebagai pipeline yang terdiri atas modul audit data, *Dataset* dan *DataLoader*, transformasi citra, model EfficientNet-B4, pelatihan, evaluasi, dan penyimpanan keluaran. Metadata `source_id`, label, usia, dan subset data akan dipertahankan pada setiap keluaran agar hasil eksperimen dapat ditelusuri kembali ke sumbernya.

Setiap pelatihan akan menyimpan konfigurasi model, *random seed*, nilai *loss*, metrik validasi, *checkpoint* terbaik, durasi, dan perangkat komputasi. Implementasi tidak akan mencampur folder data gabungan dengan folder FKG UB dan IIUM dalam satu rezim, karena folder gabungan merupakan penyatuan fisik dari kedua sumber.

Setelah konfigurasi terbaik ditetapkan, *baseline* dan konfigurasi tuned akan dilatih ulang menggunakan *seed* 42, 123, dan 2026. *Seed* diterapkan pada generator Python, NumPy, PyTorch, CUDA, urutan *DataLoader*, dan augmentasi acak sejauh didukung lingkungan komputasi. Opsi deterministik akan diaktifkan apabila tidak menyebabkan operasi utama gagal. Keterbatasan determinisme pada GPU tetap akan dicatat. Pengulangan tersebut digunakan untuk memperhitungkan variasi eksperimen pembelajaran mesin (Bouthillier et al., 2021). Dengan tiga rezim data, dua konfigurasi, dan tiga *seed*, terdapat 18 pelatihan akhir di luar 45 *trial* tuning.

### 3.5.4 Skenario Pengujian Model

Setiap model yang telah dilatih akan dievaluasi menggunakan matriks pada Tabel 3.4. Skenario S1, S3, dan S5 merupakan evaluasi utama. S6 dan S7 merupakan pemecahan hasil model gabungan per *cohort*. S2 dan S4 merupakan analisis tambahan *cross-cohort*.

**Tabel 3.4 Skenario pengujian model**

| ID | Data pelatihan dan validasi | Data pengujian | Jenis pengujian | Kedudukan |
|---|---|---|---|---|
| S1 | FKG UB | FKG UB | Internal FKG UB | Utama |
| S2 | FKG UB | IIUM | FKG UB→IIUM | Tambahan *cross-cohort* |
| S3 | IIUM | IIUM | Internal IIUM | Utama |
| S4 | IIUM | FKG UB | IIUM→FKG UB | Tambahan *cross-cohort* |
| S5 | Gabungan | Gabungan | Pooled keseluruhan | Utama |
| S6 | Gabungan | FKG UB | Pooled pada FKG UB | Utama, analisis per sumber |
| S7 | Gabungan | IIUM | Pooled pada IIUM | Utama, analisis per sumber |

Konfigurasi *baseline* dan tuned pada rezim yang sama akan menggunakan daftar data uji yang identik. Model tidak akan diperbarui menggunakan data uji. Pada S2 dan S4 tidak dilakukan *fine-tuning*, normalisasi ulang berdasarkan target, pemilihan *threshold*, atau adaptasi domain. Hal tersebut memastikan pengujian mengukur perpindahan langsung model ke sumber lain.

Kelas prediksi ditentukan melalui `argmax` terhadap dua logit. Data validasi digunakan untuk pemilihan *checkpoint*, tetapi tidak digunakan untuk mengubah ambang khusus setelah model selesai. Skor kontinu kelas laki-laki digunakan untuk membentuk kurva ROC dan *precision-recall*.

### 3.5.5 Evaluasi Hasil

Metrik utama penelitian adalah *balanced accuracy*. Metrik pendukung terdiri atas AUROC, AUPRC, *accuracy*, *precision*, *sensitivity*, *specificity*, F1-*score*, metrik per kelas, dan *confusion matrix*. Hasil setiap skenario akan dilaporkan untuk masing-masing *seed* serta diringkas sebagai rerata dan simpangan baku tiga *seed*.

Interval kepercayaan 95% akan dihitung menggunakan 2.000 replikasi *bootstrap*. Resampling dilakukan pada tingkat pasien dan dipertahankan sama ketika menghitung selisih *baseline* dan tuned sehingga perbandingannya berpasangan. Jika suatu replikasi hanya memuat satu kelas sehingga metrik tertentu tidak terdefinisi, replikasi tersebut akan dikeluarkan dari perhitungan metrik yang bersangkutan dan jumlah replikasi valid akan dilaporkan.

Pengaruh tuning akan dianalisis melalui selisih metrik pada data uji yang sama:

$$
\Delta BA=BA_{tuned}-BA_{baseline}.
$$

Nilai positif menunjukkan *balanced accuracy* tuned lebih tinggi, sedangkan nilai negatif menunjukkan *baseline* lebih tinggi. Kesimpulan tidak hanya ditentukan oleh tanda selisih, tetapi juga besar efek, interval kepercayaan, dan konsistensinya pada tiga *seed* serta tiga rezim data.

Perubahan performa lintas sumber akan dihitung sebagai:

$$
Gap_{IIUM}=BA_{IIUM\rightarrow IIUM}-BA_{UB\rightarrow IIUM},
$$

$$
Gap_{UB}=BA_{UB\rightarrow UB}-BA_{IIUM\rightarrow UB}.
$$

Gap membandingkan model internal dan model dari sumber lain pada data uji target yang sama. Nilai tersebut akan dianalisis secara deskriptif dan tidak digunakan untuk menentukan penyebab perbedaan antar-*cohort*.

Analisis kesalahan akan mengelompokkan prediksi menjadi TP, TN, FP, dan FN. Untuk setiap kasus yang dianalisis akan dicatat `source_id`, sumber data, usia, label sebenarnya, kelas prediksi, skor *softmax*, konfigurasi, dan *seed*. Citra dengan kualitas rendah, artefak, kehilangan gigi, restorasi, atau karakteristik lain hanya akan dibahas jika informasi tersebut dapat diamati secara wajar; sampel tidak akan dikeluarkan setelah hasil prediksi diketahui.

Grad-CAM akan diterapkan pada lapisan konvolusional terakhir dari model gabungan *baseline* dan tuned dengan *seed* 42 (Selvaraju et al., 2017). Tiga citra akan dipilih secara acak menggunakan *seed* 42 dari setiap kelompok TP, TN, FP, dan FN pada masing-masing *cohort*. Jika suatu kelompok memiliki kurang dari tiga citra, seluruh citra pada kelompok tersebut akan digunakan. Pemilihan kelompok didasarkan pada prediksi model tuned, kemudian citra yang sama diproses pada model *baseline* agar pola dapat dibandingkan secara berpasangan.

Keluaran Grad-CAM meliputi citra asli, *heatmap* ternormalisasi, citra *overlay*, label, prediksi, skor, status benar atau salah, dan sumber data. Fokus visual akan dideskripsikan menggunakan kategori luas seperti area dentoalveolar, mandibula, maksila, tepi citra, atau latar belakang. Karena tidak terdapat anotasi ROI dan penilaian ahli, penelitian tidak akan menghitung kesesuaian anatomi atau menganggap heatmap sebagai bukti kausal.

## 3.6 Instrumen Penelitian

Instrumen penelitian merupakan perangkat yang digunakan untuk mengumpulkan, mencatat, dan mengevaluasi data eksperimen. Instrumen yang direncanakan ditunjukkan pada Tabel 3.5.

**Tabel 3.5 Instrumen penelitian**

| Instrumen | Informasi yang dicatat | Fungsi |
|---|---|---|
| Lembar audit dataset | Jalur citra, `source_id`, sumber, usia, label, dimensi, status baca, duplikasi, dan alasan eksklusi | Memastikan data memenuhi kriteria dan aliran sampel dapat ditelusuri |
| Manifest pembagian data | `source_id`, *cohort*, label, dan subset train/validation/test | Menjamin pembagian tetap dan mencegah pertukaran sampel antar-eksperimen |
| Log tuning Optuna | Nomor *trial*, parameter, nilai objektif, durasi, status, dan pesan kegagalan | Merekam proses pemilihan konfigurasi tuned |
| Log pelatihan | ID *run*, konfigurasi, rezim data, *seed*, epoch, *loss*, metrik validasi, *checkpoint*, waktu, dan perangkat | Mendukung reproduksibilitas pelatihan |
| Lembar evaluasi | Skenario, metrik tiap *seed*, rerata, simpangan baku, interval kepercayaan, dan selisih konfigurasi | Menjawab rumusan masalah kuantitatif |
| Lembar analisis kesalahan | Label, prediksi, skor, TP/TN/FP/FN, sumber, usia, dan catatan visual | Mengidentifikasi pola kesalahan secara terstruktur |
| Lembar Grad-CAM | Citra asli, *heatmap*, *overlay*, konfigurasi, kelas target, skor, dan kategori fokus visual | Membandingkan pola saliency secara kualitatif |

Format ringkasan hasil utama direncanakan seperti Tabel 3.6. Tabel ini merupakan instrumen pelaporan dan belum berisi hasil penelitian.

**Tabel 3.6 Format ringkasan hasil eksperimen**

| Skenario | Konfigurasi | BA seed 42 | BA seed 123 | BA seed 2026 | Rerata ± SD | 95% CI | AUROC | AUPRC | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1–S7 | Baseline/tuned | — | — | — | — | — | — | — | — |

Instrumen tersebut akan disimpan bersama konfigurasi kode dan versi perangkat lunak. Pelaporan akhir akan mengikuti unsur transparansi yang relevan dari CLAIM 2024 dan TRIPOD+AI, khususnya deskripsi data, aliran sampel, pemisahan subset, praproses, spesifikasi model, prosedur tuning, pengukuran ketidakpastian, dan keterbatasan (Tejani et al., 2024; Collins et al., 2024).

## Daftar Referensi Bab 3

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). https://doi.org/10.1145/3292500.3330701

Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Sepah, N., Raff, E., Madan, K., Voleti, V., Kahou, S. E., Michalski, V., Arbel, T., Pal, C., Varoquaux, G., & Vincent, P. (2021). Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems, 3*, 747–769. https://proceedings.mlsys.org/paper/2021/hash/c74d97b01eae257e44aa9d5bade97baf-Abstract.html

Collins, G. S., et al. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ, 385*, e078378. https://doi.org/10.1136/bmj-2023-078378

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Tejani, A. S., Klontzas, M. E., Gatti, A. A., Mongan, J. T., Moy, L., Park, S. H., Kahn, C. E., & CLAIM 2024 Update Panel. (2024). Checklist for artificial intelligence in medical imaging (CLAIM): 2024 update. *Radiology: Artificial Intelligence, 6*(4), e240300. https://doi.org/10.1148/ryai.240300
