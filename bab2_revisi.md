# BAB 2
# LANDASAN KEPUSTAKAAN

Bab ini menyajikan landasan kepustakaan yang mendukung klasifikasi jenis kelamin biologis berdasarkan radiograf panoramik gigi dewasa. Pembahasan diawali dengan penelitian terdahulu untuk menunjukkan posisi penelitian, kemudian bergerak dari teori radiograf panoramik, klasifikasi jenis kelamin, pembelajaran mendalam, dan EfficientNet-B4 hingga teori praproses, evaluasi *cross-population*, serta Grad-CAM. Susunan ini membentuk dasar konseptual bagi metodologi pada Bab 3.

## 2.1 Penelitian Terdahulu

Penelitian mengenai estimasi jenis kelamin dari radiograf panoramik telah dilakukan dengan berbagai arsitektur *deep learning*, rentang usia, sumber data, dan protokol evaluasi. Ringkasan studi yang relevan ditunjukkan pada Tabel 2.1.

**Tabel 2.1 Ringkasan penelitian terdahulu**

| Penelitian | Data atau populasi | Metode | Temuan utama | Relevansi dan batas bagi penelitian ini |
|---|---|---|---|---|
| Franco et al. (2022) | 4.003 radiograf panoramik usia 6–22,9 tahun | CNN dari awal dan *transfer learning* | *Transfer learning* menunjukkan kinerja yang lebih baik pada konfigurasi yang diuji; usia memengaruhi performa. | Mendukung penggunaan bobot pralatih, tetapi sampel tidak khusus dewasa. |
| Ciconelle et al. (2023) | 207.946 radiograf panoramik dari 15 pusat klinis dan beberapa perangkat | CNN dan ResNet | Performa dipengaruhi model, usia, jenis kelamin, dentisi, resolusi, dan perangkat. | Menunjukkan pentingnya audit data dan pengujian pada sumber yang berbeda. |
| Hougaz et al. (2023) | Radiograf panoramik dental pada dataset publik | Perbandingan EfficientNetV2-Large dan EfficientNet-B0 | Varian EfficientNet dapat digunakan untuk estimasi jenis kelamin. | EfficientNet bukan kebaruan arsitektur; EfficientNet-B4 perlu diuji pada konteks data penelitian ini. |
| Park et al. (2024) | 13.200 OPG populasi Korea | Jaringan multitugas dengan *backbone* EfficientNet-B3 | Model mengestimasi jenis kelamin dan usia dari OPG. | Berbeda pada tugas, arsitektur, sumber data, dan populasi penelitian. |
| Hirunchavarod et al. (2024) | Radiograf panoramik untuk estimasi usia dan jenis kelamin | Model multitugas dan analisis interpretabilitas | Menunjukkan kelayakan analisis usia-jenis kelamin serta visualisasi interpretatif pada OPG. | Mendukung penggunaan Grad-CAM secara eksploratif, bukan sebagai bukti kausal. |
| Kim et al. (2025) | 2.067 OPG usia 3–89 tahun | Jaringan multitugas berbasis VGG dan perbandingan dengan prediksi manusia | Estimasi jenis kelamin dapat dilakukan dari OPG pada rentang usia luas. | Menjadi konteks terkini, tetapi data tidak khusus dewasa dan tidak menggunakan EfficientNet-B4. |
| Yu et al. (2022) | *Systematic review* algoritme *deep learning* radiologi | Tinjauan validasi eksternal | Performa model dapat berubah ketika diuji pada data dari sumber lain. | Menjadi dasar evaluasi internal dan *cross-population* tanpa klaim generalisasi berlebihan. |

Studi-studi tersebut menunjukkan bahwa citra radiograf panoramik mengandung pola yang dapat dipelajari untuk klasifikasi jenis kelamin. Namun, hasilnya dipengaruhi oleh perbedaan rentang usia, komposisi kelas, perangkat akuisisi, kualitas citra, ukuran data, dan rancangan evaluasi. Oleh karena itu, penelitian ini tidak memosisikan EfficientNet-B4 sebagai arsitektur baru atau arsitektur terbaik secara umum.

Posisi penelitian ini terletak pada penerapan EfficientNet-B4 untuk klasifikasi jenis kelamin biologis pada OPG dewasa berusia lebih dari atau sama dengan 18,0 tahun, menggunakan data dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Performa dievaluasi pada pengujian internal, data gabungan, dan *cross-population* dua arah. Grad-CAM digunakan untuk membantu interpretasi visual prediksi, dengan batas bahwa *heatmap* tidak digunakan untuk menetapkan hubungan biologis atau kausal secara definitif.

## 2.2 Radiograf Panoramik Gigi

Radiograf panoramik gigi atau *orthopantomogram* (OPG) merupakan citra radiografi ekstraoral yang memperlihatkan gigi, mandibula, maksila, sendi temporomandibular, sinus maksilaris, dan sebagian struktur kraniofasial dalam satu bidang pandang. Dibandingkan radiograf intraoral, OPG memiliki cakupan anatomi yang lebih luas sehingga dapat memberikan informasi global mengenai area dentomaksilofasial. Karakteristik tersebut mendukung penggunaan OPG sebagai masukan model klasifikasi citra.

Pembentukan OPG melibatkan pergerakan sumber sinar-X dan reseptor mengelilingi kepala pasien. Proses tersebut dapat menghasilkan pembesaran, distorsi, *ghost image*, *blur*, dan ketidaktajaman apabila posisi atau pergerakan pasien tidak sesuai. Variasi perangkat, protokol akuisisi, resolusi, kontras, dan pemrosesan pascaakuisisi dapat membentuk karakteristik visual yang berbeda. Dalam pembelajaran mesin, karakteristik tersebut berpotensi dipelajari sebagai jalan pintas (*shortcut*) apabila berkorelasi dengan label atau sumber data. Oleh sebab itu, audit citra dan pengujian pada sumber data yang berbeda menjadi bagian penting dalam rancangan penelitian.

OPG pada penelitian ini digunakan sebagai citra utuh. Pendekatan tersebut memungkinkan model mempelajari informasi dari gigi dan struktur di sekitarnya tanpa penentuan *region of interest* (ROI) secara manual. Konsekuensinya, model juga menerima area nonanatomi, tepi citra, penanda, dan artefak yang harus diperhatikan pada proses audit maupun interpretasi hasil.

## 2.3 Klasifikasi Jenis Kelamin Biologis dalam Kedokteran Gigi Forensik

Jenis kelamin biologis merupakan salah satu komponen profil biologis dalam proses identifikasi forensik. Dalam kedokteran gigi, estimasi dapat menggunakan dimensi, morfologi, dan hubungan spasial gigi maupun rahang. Heng et al. (2022) menjelaskan bahwa struktur dental dapat menjadi sumber informasi pendukung pada estimasi jenis kelamin, tetapi hasilnya tetap perlu dibaca bersama sumber bukti forensik lain. Khamis et al. (2014) juga menunjukkan adanya variasi odontometri antara perempuan dan laki-laki pada sampel dewasa muda Malaysia.

Klasifikasi berbasis OPG tidak mengukur satu karakteristik anatomi secara eksplisit. Model menerima keseluruhan pola piksel dan mempelajari kombinasi fitur yang membantu membedakan label. Dengan demikian, keluaran model harus dipahami sebagai prediksi statistik terhadap label pada metadata, bukan bukti langsung mengenai mekanisme biologis atau identitas individu.

Penelitian ini menggunakan dua kelas, yaitu perempuan dan laki-laki, sesuai metadata yang tersedia. Istilah jenis kelamin biologis dibedakan dari gender sebagai identitas sosial. Subjek dewasa pada penelitian ini didefinisikan berusia lebih dari atau sama dengan 18,0 tahun sehingga subjek yang tepat berusia 18,0 tahun tetap termasuk.

## 2.4 Deep Learning dan Convolutional Neural Network

*Deep learning* menggunakan jaringan saraf dengan banyak lapisan untuk mempelajari representasi data. Pada data citra, *convolutional neural network* (CNN) memanfaatkan operasi konvolusi untuk menghasilkan *feature map*. Lapisan awal umumnya merespons pola sederhana seperti tepi, orientasi, dan tekstur, sedangkan lapisan yang lebih dalam menggabungkan pola tersebut menjadi representasi yang lebih abstrak.

Komponen CNN dapat meliputi lapisan konvolusi, fungsi aktivasi, normalisasi, *pooling*, dan lapisan klasifikasi. Pada klasifikasi biner, representasi fitur hasil ekstraksi dipetakan menjadi satu keluaran yang selanjutnya diubah menjadi probabilitas melalui fungsi sigmoid. Nilai probabilitas tersebut digunakan untuk memprediksi salah satu dari dua kelas penelitian.

Kemampuan CNN mempelajari fitur secara otomatis tidak menghilangkan kebutuhan akan desain eksperimen yang hati-hati. Model dapat mempelajari artefak, penanda perangkat, pola kompresi, atau karakteristik sumber data yang tidak berkaitan dengan struktur biologis. Oleh karena itu, kualitas label, pembagian data, praproses, pemilihan metrik, dan analisis kesalahan menentukan apakah performa yang dilaporkan dapat ditafsirkan secara wajar.

## 2.5 Transfer Learning dan Fine-Tuning

*Transfer learning* menggunakan pengetahuan yang diperoleh dari suatu dataset untuk membantu pembelajaran pada dataset target. Model klasifikasi citra sering diinisialisasi menggunakan bobot hasil pelatihan ImageNet. Meskipun citra alami pada ImageNet berbeda dari radiograf, filter awal yang mempelajari tepi, tekstur, dan bentuk dasar dapat menjadi titik awal yang lebih baik daripada inisialisasi acak, terutama ketika dataset target terbatas (Goodfellow et al., 2016).

Penggunaan bobot pralatih dapat dilakukan melalui ekstraksi fitur atau *fine-tuning*. Pada ekstraksi fitur, sebagian besar *backbone* dibekukan dan hanya lapisan klasifikasi yang dilatih. Pada *fine-tuning*, sebagian atau seluruh *backbone* diperbarui menggunakan data target. Penelitian ini merencanakan *fine-tuning* EfficientNet-B4 agar representasinya dapat menyesuaikan diri dengan karakteristik OPG dewasa.

Bobot ImageNet hanya berfungsi sebagai inisialisasi dan bukan jaminan bahwa fitur yang dipelajari relevan secara anatomis. Evaluasi pada data yang dipisahkan secara benar tetap diperlukan untuk mengukur performa model pada data penelitian.

## 2.6 EfficientNet-B4

EfficientNet dikembangkan dengan gagasan *compound scaling*, yaitu meningkatkan kedalaman jaringan, lebar jaringan, dan resolusi input secara bersama-sama (Tan & Le, 2019). Secara konseptual, skala ketiga dimensi dapat ditulis sebagai:

$$
d=\alpha^\phi, \qquad w=\beta^\phi, \qquad r=\gamma^\phi,
$$

Dengan $d$ sebagai kedalaman, $w$ sebagai lebar, $r$ sebagai resolusi, dan $\phi$ sebagai koefisien skala. Koefisien $\alpha$, $\beta$, dan $\gamma$ dipilih untuk menyeimbangkan peningkatan kapasitas model dengan kebutuhan komputasi.

Blok utama EfficientNet menggunakan *mobile inverted bottleneck convolution* (MBConv) dan mekanisme *squeeze-and-excitation*. MBConv mengatur perluasan kanal, *depthwise convolution*, dan proyeksi kanal untuk memperoleh representasi dengan komputasi yang efisien. Mekanisme *squeeze-and-excitation* memberi bobot adaptif terhadap kanal fitur sehingga jaringan dapat menekankan kanal yang dianggap relevan.

EfficientNet-B4 pada konfigurasi ImageNet umumnya menggunakan masukan 380 × 380 piksel. Pada penelitian ini, bobot pralatih digunakan sebagai inisialisasi, sedangkan *classification head* bawaan diganti dengan keluaran biner untuk membedakan kelas perempuan dan laki-laki. Arsitektur ini digunakan sebagai model utama pada seluruh skenario pengujian yang telah ditetapkan.

## 2.7 Praproses dan Augmentasi Citra OPG

Praproses bertujuan membentuk masukan yang konsisten tanpa mengubah informasi penting secara berlebihan. Tahap awal mencakup pemeriksaan keterbacaan file, format citra, orientasi, label, sumber data, serta keberadaan informasi yang tidak sesuai dengan izin penggunaan data. Citra rusak, bukan OPG, tidak memiliki label valid, atau tidak memenuhi kriteria usia dikeluarkan sebelum pembagian data.

OPG umumnya memiliki bidang pandang yang lebih lebar daripada tinggi. Penyesuaian area citra dilakukan dengan aturan yang konsisten, kemudian *padding* simetris digunakan untuk mempertahankan rasio aspek sebelum citra diubah ukurannya menjadi 380 × 380 piksel. Citra *grayscale* direplikasi menjadi tiga kanal agar sesuai dengan masukan bobot ImageNet, lalu dinormalisasi menggunakan statistik yang menyertai bobot pralatih.

Augmentasi hanya diterapkan pada data pelatihan untuk menambah variasi yang masih realistis terhadap citra OPG. Transformasi yang digunakan dapat berupa rotasi ringan, translasi terbatas, serta perubahan *brightness* dan *contrast*. Data validasi dan pengujian hanya menerima praproses deterministik agar evaluasi dilakukan pada kondisi yang konsisten. *Horizontal flip* dan perubahan geometri besar tidak digunakan karena dapat mengubah orientasi maupun struktur anatomis secara tidak realistis.

## 2.8 Data Leakage dan Pembagian Data

*Data leakage* terjadi ketika informasi dari data validasi atau pengujian memengaruhi proses pelatihan dan pemilihan model. Pada penelitian citra medis, salah satu bentuknya adalah citra dari subjek yang sama tersebar pada subset berbeda. Bentuk lain meliputi duplikasi file, pengambilan berulang, normalisasi berdasarkan seluruh dataset, dan keputusan model yang dibuat setelah melihat data uji.

Pemeriksaan *hash*, kemiripan visual, dan `subject_group_id` digunakan untuk mengurangi kemungkinan citra yang diduga berasal dari subjek atau kunjungan yang sama tersebar pada subset berbeda. Pembagian dilakukan secara terstratifikasi berdasarkan label dengan proporsi 70% data pelatihan, 15% data validasi, dan 15% data pengujian. *Random seed* 42 digunakan untuk membentuk pembagian tetap yang dapat direproduksi.

Pembagian dilakukan pada masing-masing sumber data FKG UB dan IIUM. Dataset gabungan dibentuk dari subset FKG UB dan IIUM yang bersesuaian. Folder gabungan tidak dimuat bersamaan dengan kedua folder sumber pada satu skenario pelatihan karena tindakan tersebut akan menghitung observasi yang sama lebih dari satu kali.

## 2.9 Binary Cross-Entropy

Pada klasifikasi biner, model menghasilkan nilai prediksi $\hat{y}_i$ melalui fungsi sigmoid dengan rentang 0 hingga 1. Nilai tersebut menyatakan kecenderungan model terhadap kelas yang telah didefinisikan sebagai keluaran positif. Ketidaksesuaian antara label sebenarnya $y_i$ dan nilai prediksi dihitung menggunakan *binary cross-entropy*:

$$
\mathcal{L}_{BCE}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)\right].
$$

Fungsi *loss* ini digunakan bersama optimizer Adam dengan *learning rate* awal 1 × 10⁻⁴ sebagaimana rancangan pada Bab 3. Distribusi kelas dipertahankan sesuai kondisi dataset. Penelitian ini tidak menerapkan *oversampling*, *undersampling*, SMOTE, atau pembobotan kelas pada fungsi *loss*. Konsekuensinya, distribusi label dan metrik untuk kedua kelas perlu dilaporkan secara transparan.

## 2.10 Metrik Evaluasi

Evaluasi klasifikasi menggunakan *confusion matrix* yang merangkum prediksi benar dan salah pada kedua kelas. Dari matriks tersebut dapat dihitung *accuracy*, *precision*, *recall*, dan F1-*score*. *Accuracy* menunjukkan proporsi seluruh prediksi yang benar:

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}.
$$

*Precision* mengukur proporsi prediksi positif yang benar, sedangkan *recall* mengukur proporsi sampel positif yang dikenali dengan benar:

$$
Precision=\frac{TP}{TP+FP}, \qquad Recall=\frac{TP}{TP+FN}.
$$

F1-*score* menggabungkan *precision* dan *recall* melalui rerata harmonik:

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}.
$$

AUC-ROC mengukur kemampuan model membedakan kelas pada berbagai nilai ambang. Metrik tersebut dibaca bersama *confusion matrix*, *accuracy*, *precision*, *recall*, dan F1-*score* agar performa pada kelas perempuan maupun laki-laki dapat ditafsirkan secara lebih lengkap.

## 2.11 Evaluasi Internal, Gabungan, dan Cross-Population

Evaluasi internal mengukur performa model pada data uji dari sumber yang sama dengan data pelatihan. Evaluasi tersebut menggambarkan kemampuan model pada distribusi yang relatif serupa, tetapi tidak menjamin performa yang sama pada sumber data lain. Yu et al. (2022) menunjukkan bahwa validasi eksternal tetap penting karena perubahan sumber data dapat memengaruhi performa algoritme *deep learning* radiologi.

Skenario evaluasi penelitian ditunjukkan pada Tabel 2.2.

**Tabel 2.2 Matriks pelatihan dan pengujian**

| Data pelatihan dan validasi | Data pengujian | Jenis analisis |
|---|---|---|
| FKG UB | FKG UB | Internal FKG UB |
| IIUM | IIUM | Internal IIUM |
| Gabungan | Gabungan | Evaluasi gabungan |
| FKG UB | IIUM | *Cross-population* FKG UB → IIUM |
| IIUM | FKG UB | *Cross-population* IIUM → FKG UB |

Pada skenario *cross-population*, model dilatih dan dipilih menggunakan sumber pelatihan saja, lalu diuji pada sumber target tanpa pelatihan ulang, *fine-tuning*, normalisasi ulang berdasarkan target, atau pemilihan ambang berdasarkan data uji. Perubahan performa lintas sumber dianalisis secara deskriptif. Perbedaan hasil tidak digunakan untuk menyimpulkan pengaruh etnis, populasi, perangkat, atau institusi secara kausal.

## 2.12 Grad-CAM dan Batas Interpretasi

*Gradient-weighted Class Activation Mapping* (Grad-CAM) menghasilkan peta lokasi berdasarkan gradien skor kelas terhadap *feature map* pada lapisan konvolusional (Selvaraju et al., 2017). Untuk kelas $c$ dan *feature map* $A^k$, bobot kanal dapat dihitung melalui *global average pooling* terhadap gradien:

$$
\alpha_k^c=\frac{1}{Z}\sum_i\sum_j\frac{\partial y^c}{\partial A_{ij}^k}.
$$

Peta Grad-CAM kemudian dirumuskan sebagai:

$$
L_{Grad-CAM}^{c}=ReLU\left(\sum_k\alpha_k^c A^k\right).
$$

Peta beresolusi rendah tersebut diubah ukurannya ke dimensi citra dan ditumpangkan pada OPG untuk membentuk *heatmap*. Informasi yang dicatat meliputi citra asli, *heatmap*, citra *overlay*, label sebenarnya, prediksi model, skor probabilitas, status prediksi benar atau salah, serta sumber data. Fokus visual dapat dideskripsikan secara umum, misalnya area dentoalveolar, mandibula, maksila, tepi citra, atau latar belakang.

Grad-CAM memiliki keterbatasan karena hasilnya bergantung pada lapisan yang dipilih dan tidak selalu mencerminkan hubungan kausal. Tanpa anotasi ROI dan penilaian ahli, visualisasi tersebut tidak digunakan untuk menetapkan region anatomis secara definitif atau untuk membuktikan dasar biologis suatu prediksi.

## 2.13 Kerangka Pemikiran

Kerangka pemikiran penelitian ditunjukkan pada Gambar 2.1.

```mermaid
flowchart TD
    A[OPG dewasa usia ≥ 18,0 tahun] --> B[Data FKG UB dan IIUM]
    B --> C[Audit, pembersihan, dan pemeriksaan duplikasi]
    C --> D[Praproses dan pembagian data 70:15:15]
    D --> E[EfficientNet-B4 dengan transfer learning]
    E --> F1[Evaluasi internal dan gabungan]
    E --> F2[Evaluasi cross-population FKG UB → IIUM dan IIUM → FKG UB]
    F1 --> G[Metrik klasifikasi dan Grad-CAM]
    F2 --> G
    G --> H[Kesimpulan sesuai data dan keterbatasan]
```

**Gambar 2.1 Kerangka pemikiran penelitian**

Kerangka tersebut dimulai dari data OPG dewasa dari FKG UB dan IIUM yang telah melalui audit dan pembersihan. Citra dipraproses serta dibagi menjadi data pelatihan, validasi, dan pengujian. EfficientNet-B4 digunakan untuk mempelajari pola yang berkaitan dengan label jenis kelamin biologis. Hasilnya dievaluasi melalui pengujian internal, gabungan, dan *cross-population*, kemudian diinterpretasikan menggunakan metrik klasifikasi serta Grad-CAM dengan batasan yang telah ditetapkan.

## Daftar Referensi Bab 2

Ciconelle, A. C. M., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376

Franco, A., et al. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, 17230. https://doi.org/10.1038/s41598-022-21294-1

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/

Heng, D., Manica, S., & Franco, A. (2022). Forensic dentistry as an analysis tool for sex estimation: A review of current techniques. *Research and Reports in Forensic Medical Science, 12*, 25–39. https://doi.org/10.2147/RRFMS.S334796

Hirunchavarod, N., et al. (2024). DeepToothDuo: Multi-task age-sex estimation and understanding via panoramic radiograph. *2024 IEEE International Symposium on Biomedical Imaging* (ISBI), 1–5.

Hougaz, A. B., Lima, D., Peters, B., Cury, P., & Oliveira, L. (2023). Sex estimation on panoramic dental radiographs: A methodological approach. *Anais do XXIII Simpósio Brasileiro de Computação Aplicada à Saúde*, 115–125. https://doi.org/10.5753/sbcas.2023.229563

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Kim, I., Yang, S., Choi, Y., Kwon, H., Lee, C., & Park, W. (2025). Automated sex and age estimation from orthopantomograms using deep learning: A comparison with human predictions. *Forensic Science International, 374*, 112531. https://doi.org/10.1016/j.forsciint.2025.112531

Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Yu, A. C., Mohajer, B., & Eng, J. (2022). External validation of deep learning algorithms for radiologic diagnosis: A systematic review. *Radiology: Artificial Intelligence, 4*(3), e210064. https://doi.org/10.1148/ryai.210064
