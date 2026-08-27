# BAB 3
# METODOLOGI PENELITIAN

## 3.1 Tipe Penelitian

Penelitian ini termasuk penelitian kuantitatif eksperimental dengan pendekatan komputasional. Penelitian dilakukan untuk mengukur kemampuan EfficientNet-B4 dalam mengklasifikasikan jenis kelamin biologis berdasarkan citra radiograf panoramik gigi dewasa. Analisis dilakukan dengan membandingkan performa model pada pengujian internal dan pengujian lintas sumber data antara Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM).

Penelitian ini tidak bertujuan membangun arsitektur CNN baru. EfficientNet-B4 digunakan sebagai arsitektur utama, sedangkan variasi sumber data digunakan untuk mengamati kemampuan generalisasi model. Selain pengukuran kinerja klasifikasi, penelitian juga menggunakan Grad-CAM untuk memberikan gambaran visual mengenai area citra yang berkontribusi terhadap prediksi model.

## 3.2 Tahapan Penelitian

Penelitian akan dilaksanakan melalui lima tahap utama, yaitu studi literatur, perancangan model, implementasi, pengujian dan analisis hasil, serta pembentukan kesimpulan dan saran. Alur penelitian ditunjukkan pada Gambar 3.1.

```mermaid
flowchart LR
    A[Studi Literatur] --> B[Perancangan Model]
    B --> C[Implementasi]
    C --> D[Pengujian dan Analisis Hasil]
    D --> E[Pembentukan Kesimpulan dan Saran]
```

**Gambar 3.1 Metodologi Penelitian**

### 3.2.1 Studi Literatur

Tahap studi literatur dilakukan dengan mengumpulkan dan mempelajari buku, artikel jurnal, serta penelitian terdahulu yang berkaitan dengan radiograf panoramik gigi, determinasi jenis kelamin, CNN, transfer learning, EfficientNet-B4, fungsi binary cross-entropy, evaluasi klasifikasi, cross-population, dan Grad-CAM. Hasil studi literatur digunakan sebagai dasar dalam menentukan rancangan model, prosedur pengolahan data, skenario pengujian, dan cara interpretasi hasil penelitian.

### 3.2.2 Perancangan Model

Tahap perancangan model mencakup penentuan arsitektur EfficientNet-B4, ukuran masukan, bentuk kepala klasifikasi biner, fungsi loss, optimizer, praproses, augmentasi, pembagian data, dan metrik evaluasi. Perancangan juga mencakup penyusunan skenario pengujian internal pada masing-masing sumber data, pengujian pada data gabungan, serta pengujian cross-population antara FKG UB dan IIUM. Seluruh keputusan metodologis ditetapkan sebelum pengujian data agar hasil evaluasi tidak memengaruhi rancangan eksperimen.

### 3.2.3 Implementasi

Tahap implementasi merupakan proses menerjemahkan rancangan ke dalam pipeline komputasional menggunakan Python dan PyTorch. Implementasi meliputi pembacaan metadata, pemeriksaan citra, pembentukan subset data, penerapan transformasi citra, pemuatan bobot pralatih, pelatihan EfficientNet-B4, penyimpanan model, dan pencatatan hasil pelatihan. Random seed ditetapkan dan dicatat pada proses pembagian data serta komponen acak lain yang digunakan selama pelatihan untuk mendukung keterulangan eksperimen.

### 3.2.4 Pengujian dan Analisis Hasil

Tahap pengujian dilakukan dengan menggunakan data uji yang telah dipisahkan dari proses pelatihan dan validasi. Pengujian mencakup evaluasi internal FKG UB, evaluasi internal IIUM, evaluasi data gabungan, serta pengujian cross-population dengan arah FKG UB ke IIUM dan IIUM ke FKG UB. Hasil pengujian dianalisis menggunakan metrik klasifikasi dan perbandingan antara sumber pelatihan dan sumber pengujian.

Analisis Grad-CAM dilakukan pada model yang telah dilatih untuk mengamati pola aktivasi pada citra OPG. Hasil visualisasi digunakan untuk mendeskripsikan area anatomis yang tampak dominan pada prediksi benar maupun salah. Analisis tersebut bersifat interpretatif dan tidak digunakan sebagai bukti tunggal mengenai hubungan biologis antara area anatomi dan jenis kelamin.

### 3.2.5 Pembentukan Kesimpulan dan Saran

Tahap terakhir dilakukan dengan menghubungkan hasil pengujian dan analisis dengan rumusan masalah serta tujuan penelitian. Kesimpulan disusun berdasarkan performa EfficientNet-B4, perubahan performa pada pengujian cross-population, dan pola visualisasi Grad-CAM. Saran disusun berdasarkan keterbatasan dataset, metode, dan hasil penelitian untuk mendukung penelitian selanjutnya.

## 3.3 Subjek Penelitian

Subjek penelitian berupa radiograf panoramik gigi dewasa yang diperoleh dari dua sumber, yaitu FKG UB dan IIUM. Subjek dibatasi pada individu dengan usia lebih dari atau sama dengan 18,0 tahun sehingga data dengan usia tepat 18,0 tahun tetap termasuk dalam penelitian. Label yang digunakan terdiri atas dua kelas, yaitu perempuan dan laki-laki, sesuai dengan metadata sumber.

Dataset cleaned final terdiri atas 319 citra dari FKG UB, 1.294 citra dari IIUM, dan 1.613 citra pada dataset gabungan. Komposisi dataset penelitian ditunjukkan pada Tabel 3.1.

**Tabel 3.1 Komposisi dataset penelitian**

| Sumber data | Perempuan | Laki-laki | Total | Rentang usia (tahun) |
|---|---:|---:|---:|---:|
| FKG UB | 198 | 121 | 319 | 18,1–72,1 |
| IIUM | 832 | 462 | 1.294 | 18,0–78,3 |
| Gabungan | 1.030 | 583 | 1.613 | 18,0–78,3 |

Citra yang digunakan harus merupakan radiograf panoramik yang dapat dibaca, memiliki label jenis kelamin yang valid, dan memiliki informasi usia yang memenuhi kriteria penelitian. Citra yang rusak, bukan OPG, tidak memiliki label valid, atau merupakan duplikasi akan dikeluarkan. Citra dengan kehilangan gigi, restorasi, implan, lesi, atau artefak tidak otomatis dikeluarkan selama citra masih layak diproses dan sesuai dengan kriteria inklusi.

## 3.4 Lokasi Penelitian dan Piranti Pendukung

Perancangan, implementasi, dan analisis penelitian dilakukan secara komputasional di lingkungan Fakultas Ilmu Komputer Universitas Brawijaya. Dataset kerja disimpan pada media dengan akses terbatas dan digunakan sesuai izin pemilik data, persetujuan etik, serta ketentuan penggunaan masing-masing institusi.

Piranti lunak yang digunakan dalam penelitian meliputi Python, PyTorch, torchvision, pandas, NumPy, Pillow atau OpenCV, scikit-learn, Matplotlib, Seaborn, dan Git. Pelatihan model direncanakan menggunakan GPU yang mendukung CUDA. Jenis perangkat keras, versi sistem operasi, versi CUDA, dan versi pustaka yang digunakan akan dicatat pada pelaksanaan penelitian.

## 3.5 Prosedur Penelitian

### 3.5.1 Pengumpulan dan Praproses Data

Proses pengumpulan data dilakukan dengan menggabungkan dua sumber utama, yaitu radiograf panoramik dari Fakultas Kedokteran Gigi Universitas Brawijaya dan Kulliyyah of Dentistry, International Islamic University Malaysia. Kedua sumber tersebut digunakan untuk membentuk dataset FKG UB, dataset IIUM, dan dataset gabungan. Pada data asal, citra FKG UB dikenali melalui nama file yang diawali dengan `IMG`, sedangkan citra IIUM dikenali melalui nama file yang memuat `anonfeb` atau `_anon`. Setelah proses pembersihan, sumber data diseragamkan pada metadata menjadi `fkg_ub` dan `iium`.

Sebelum proses pelatihan, dilakukan audit terhadap metadata dan citra untuk memastikan kesesuaian file, label, usia, dimensi, orientasi, dan keterbacaan citra. Kriteria usia yang digunakan adalah lebih dari atau sama dengan 18,0 tahun. Pembersihan data dilakukan dengan mengeluarkan citra kosong, rusak, bukan radiograf panoramik, duplikasi identik, duplikasi visual, dan pengambilan berulang pada kunjungan yang sama. Proses tersebut menghasilkan 319 citra FKG UB, 1.294 citra IIUM, dan 1.613 citra gabungan. Distribusi label dipertahankan sesuai kondisi dataset dan penelitian ini tidak menerapkan oversampling, undersampling, SMOTE, atau pembobotan kelas pada fungsi loss.

Praproses citra dilakukan untuk membentuk masukan yang konsisten bagi model. Tahapan praproses meliputi pemeriksaan orientasi, penyesuaian area citra berdasarkan aturan yang ditetapkan, padding simetris untuk mempertahankan rasio aspek, perubahan ukuran menjadi 380 × 380 piksel, replikasi citra grayscale menjadi tiga kanal, dan normalisasi menggunakan statistik yang sesuai dengan bobot pralatih. Pada data pelatihan dapat diterapkan augmentasi ringan berupa rotasi, translasi, serta perubahan brightness dan contrast. Data validasi dan pengujian tidak diberi augmentasi acak.

Setelah praproses, data dibagi secara terstratifikasi berdasarkan label menjadi 70% data pelatihan, 15% data validasi, dan 15% data pengujian. Pembagian dilakukan secara terpisah pada sumber FKG UB dan IIUM, kemudian subset gabungan dibentuk dari subset yang bersesuaian. Pemeriksaan `subject_group_id`, hash, dan kemiripan visual digunakan untuk mengurangi kemungkinan citra dari subjek atau kunjungan yang sama tersebar pada subset berbeda. Random seed 42 digunakan untuk membentuk pembagian data tetap.

### 3.5.2 Perancangan Model

Model yang akan dirancang menggunakan lima komponen inti yang membentuk kerangka klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa. Setiap komponen dirancang untuk saling melengkapi dalam mengubah citra OPG menjadi prediksi kelas perempuan atau laki-laki melalui proses praproses, ekstraksi fitur, klasifikasi biner, dan optimisasi model. Uraian singkat tiap komponen dapat dilihat di bawah ini, yaitu:

1. **Input dan praproses citra:** komponen ini menerima citra OPG yang telah melalui pemeriksaan kualitas, penyesuaian area, padding, perubahan ukuran menjadi 380 × 380 piksel, replikasi grayscale menjadi tiga kanal, dan normalisasi. Augmentasi ringan hanya diterapkan pada data pelatihan.
2. ***Feature extractor* atau *backbone* EfficientNet-B4:** komponen ini menggunakan bobot pralatih ImageNet untuk mengekstraksi representasi fitur dari citra OPG. EfficientNet-B4 dipilih karena menggunakan pendekatan *compound scaling* yang menyeimbangkan kedalaman, lebar, dan resolusi jaringan (Tan & Le, 2019).
3. ***Classification head*:** lapisan klasifikasi bawaan EfficientNet-B4 diganti dengan lapisan keluaran biner yang memetakan fitur hasil ekstraksi ke dalam dua kelas, yaitu perempuan dan laki-laki. Seluruh *backbone* direncanakan untuk disesuaikan melalui proses *fine-tuning* pada data penelitian.
4. **Keluaran probabilitas dan fungsi *loss*:** keluaran lapisan klasifikasi diubah menjadi probabilitas menggunakan fungsi sigmoid. Nilai prediksi tersebut digunakan untuk menghitung *binary cross-entropy* sebagai fungsi *loss* selama pelatihan.
5. **Optimisasi dan pengendalian pelatihan:** pembaruan parameter dilakukan menggunakan optimizer Adam dengan *learning rate* awal 1 × 10⁻⁴. *Random seed* ditetapkan dan dicatat untuk pembagian data serta komponen acak lain agar proses pelatihan dapat diulang dan dibandingkan.

Untuk keluaran probabilitas jenis kelamin, model menghasilkan nilai prediksi \(\hat{y}_i\) melalui fungsi sigmoid. Nilai *loss* dihitung menggunakan *binary cross-entropy* sebagai berikut:

$$
\mathcal{L}_{BCE}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)\right].
$$

Kelima komponen tersebut bekerja secara berurutan. Input dan praproses menyiapkan citra yang konsisten, *backbone* mengekstraksi fitur visual, *classification head* memetakan fitur ke kelas keluaran, fungsi sigmoid dan *binary cross-entropy* mengatur pembelajaran klasifikasi, sedangkan Adam dan *random seed* membantu menjaga proses optimisasi serta keterulangan eksperimen. Distribusi kelas dipertahankan sesuai kondisi dataset tanpa menerapkan *oversampling*, *undersampling*, SMOTE, atau pembobotan kelas pada fungsi *loss*.

### 3.5.3 Skenario Pengujian Model

Strategi pengujian model dilakukan melalui evaluasi internal, evaluasi dataset gabungan, dan evaluasi cross-population. Pada evaluasi internal FKG UB, model dilatih dan divalidasi menggunakan subset FKG UB, kemudian diuji pada data uji FKG UB. Prosedur yang sama diterapkan pada evaluasi internal IIUM. Pada evaluasi dataset gabungan, subset FKG UB dan IIUM yang bersesuaian digabungkan pada tahap pelatihan, validasi, dan pengujian.

Evaluasi cross-population dilakukan dalam dua arah. Pertama, model dilatih dan dipilih menggunakan data FKG UB, kemudian diuji pada data IIUM yang tidak digunakan pada pelatihan atau validasi. Kedua, model dilatih dan dipilih menggunakan data IIUM, kemudian diuji pada data FKG UB. Pada pengujian lintas sumber tidak dilakukan pelatihan ulang, fine-tuning, normalisasi ulang berdasarkan data target, atau pemilihan ambang berdasarkan data uji.

Perbandingan FKG UB dan IIUM digunakan untuk mengukur perubahan performa ketika model berpindah sumber data. Istilah cross-population digunakan sebagai konteks evaluasi lintas sumber dan tidak digunakan untuk menyimpulkan pengaruh etnis atau populasi secara kausal, karena perbedaan institusi, perangkat, protokol, kualitas citra, dan komposisi data dapat menjadi faktor lain yang memengaruhi hasil.

### 3.5.4 Evaluasi Hasil

Evaluasi kinerja model dilakukan menggunakan accuracy, precision, recall, F1-score, dan AUC-ROC. Confusion matrix digunakan untuk melihat distribusi prediksi benar dan salah pada kelas perempuan serta laki-laki. Setiap metrik dihitung pada data uji internal, data uji gabungan, dan data uji cross-population sesuai dengan skenario pengujian. Hasil evaluasi disajikan dalam bentuk tabel dan grafik untuk memudahkan perbandingan antar-sumber data.

Selain evaluasi kuantitatif, Grad-CAM diterapkan pada lapisan konvolusional terakhir model untuk menghasilkan peta aktivasi berbasis gradien (Selvaraju et al., 2017). Informasi yang diambil dari Grad-CAM meliputi citra OPG asli, heatmap, citra overlay, label sebenarnya, prediksi model, skor probabilitas, status prediksi benar atau salah, dan sumber data. Area fokus visual dideskripsikan secara kualitatif, misalnya area dentoalveolar, mandibula, maksila, tepi citra, atau latar belakang. Karena penelitian tidak menggunakan anotasi ROI atau penilaian ahli, hasil Grad-CAM tidak digunakan untuk menetapkan region anatomis secara definitif atau membuktikan hubungan kausal.

## 3.6 Instrumen Penelitian

Instrumen penelitian berupa tabel pengukuran kinerja model yang digunakan untuk mencatat hasil pada setiap skenario pengujian. Selain tabel tersebut, metadata, log pelatihan, dan keluaran Grad-CAM disimpan sebagai bahan dokumentasi dan analisis. Format pengukuran kinerja model ditunjukkan pada Tabel 3.2.

**Tabel 3.2 Pengukuran kinerja model**

| Skenario | Data pelatihan | Data pengujian | Accuracy | Precision | Recall | F1-score | AUC-ROC |
|---|---|---|---:|---:|---:|---:|---:|
| Internal FKG UB | FKG UB | FKG UB | — | — | — | — | — |
| Cross-population FKG UB → IIUM | FKG UB | IIUM | — | — | — | — | — |
| Internal IIUM | IIUM | IIUM | — | — | — | — | — |
| Cross-population IIUM → FKG UB | IIUM | FKG UB | — | — | — | — | — |
| Gabungan | FKG UB + IIUM | FKG UB + IIUM | — | — | — | — | — |

Tabel tersebut diisi berdasarkan hasil pengujian pada data uji yang telah ditetapkan. Keluaran Grad-CAM dicatat secara terpisah dalam bentuk citra asli, heatmap, overlay, dan keterangan interpretatif agar hasil kuantitatif dan visual dapat dianalisis secara bersama-sama.

## Daftar Referensi Bab 3

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html
