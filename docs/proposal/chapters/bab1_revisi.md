# BAB 1
# PENDAHULUAN

## 1.1 Latar Belakang

Identifikasi forensik menempatkan determinasi jenis kelamin sebagai salah satu tahap penting, terutama pada peristiwa bencana massal ketika kondisi jenazah tidak memungkinkan pemeriksaan visual secara utuh. Gigi dapat menjadi indikator biologis yang penting karena relatif tahan terhadap dekomposisi, panas, dan benturan fisik dibandingkan jaringan tubuh lainnya (Heng et al., 2022). Informasi dari gigi dan struktur dentomaksilofasial dapat digunakan sebagai informasi pendukung dalam penyusunan profil biologis seseorang. Meskipun demikian, estimasi jenis kelamin bersifat probabilistik dan tidak dapat digunakan sebagai satu-satunya dasar identifikasi individu.

Radiograf panoramik gigi atau *orthopantomogram* (OPG) merupakan citra radiografi ekstraoral yang menampilkan gigi, rahang, dan struktur dentomaksilofasial dalam satu bidang pandang. Cakupan anatomi tersebut membuat OPG berpotensi digunakan untuk menganalisis karakteristik yang berkaitan dengan jenis kelamin secara lebih efisien. Metode konvensional umumnya menggunakan pengukuran morfometrik manual, seperti dimensi mahkota gigi atau ukuran rahang. Proses tersebut membutuhkan keahlian khusus, waktu, dan kalibrasi pemeriksa, serta dapat menghasilkan variasi antar-pengamat (Heng et al., 2022). Oleh karena itu, diperlukan pendekatan otomatis yang dapat membantu mengestimasi jenis kelamin dari citra OPG secara cepat dan konsisten.

Perkembangan *deep learning*, khususnya *convolutional neural network* (CNN), memungkinkan model mempelajari representasi visual secara langsung dari citra. Arsitektur CNN dapat mempelajari pola bertingkat, mulai dari pola tepi dan tekstur hingga representasi bentuk yang lebih kompleks. Dalam penelitian ini digunakan EfficientNet-B4 sebagai arsitektur klasifikasi. EfficientNet menggunakan pendekatan *compound scaling* untuk menyeimbangkan kedalaman, lebar, dan resolusi jaringan (Tan & Le, 2019). Dengan ukuran masukan 380 × 380 piksel dan dukungan *transfer learning*, EfficientNet-B4 diharapkan mampu mempelajari pola morfologi dental yang berkaitan dengan klasifikasi jenis kelamin dengan kebutuhan komputasi yang masih dapat dikelola.

Penelitian terdahulu telah menunjukkan penggunaan *deep learning* untuk analisis jenis kelamin dan usia berdasarkan radiograf panoramik. Ciconelle et al. (2023) menerapkan model *deep learning* pada radiograf panoramik dalam jumlah besar, sedangkan Hirunchavarod et al. (2024) mengembangkan pendekatan multitugas untuk estimasi usia dan jenis kelamin. Park et al. (2024) juga mengembangkan model multitugas pada populasi Korea. Hasil penelitian tersebut menunjukkan potensi radiograf panoramik sebagai sumber informasi untuk klasifikasi biologis, tetapi performa model dapat dipengaruhi oleh karakteristik populasi, perangkat, kualitas citra, dan komposisi data pelatihan.

Variasi karakteristik antar-populasi perlu diperhatikan karena dimorfisme seksual pada gigi dapat berbeda pada kelompok populasi tertentu. Khamis et al. (2014) menunjukkan adanya variasi ukuran gigi yang dapat digunakan untuk prediksi jenis kelamin pada populasi Malaysia. Perbedaan karakteristik tersebut menimbulkan kebutuhan untuk menguji kemampuan generalisasi model pada sumber data yang berbeda. Penelitian ini menggunakan radiograf panoramik dari Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Pengujian antara kedua sumber tersebut digunakan sebagai evaluasi *cross-population* untuk melihat perubahan performa ketika model dilatih dan diuji pada sumber populasi yang berbeda. Evaluasi ini digunakan untuk menggambarkan generalisasi model, bukan untuk menyimpulkan pengaruh etnis atau populasi secara kausal.

Kebaruan penelitian ini berfokus pada dua hal. Pertama, penelitian menguji generalisasi EfficientNet-B4 secara *cross-population* menggunakan data OPG dewasa dari FKG UB dan IIUM. Kedua, penelitian menggunakan *Gradient-weighted Class Activation Mapping* (Grad-CAM) sebagai pendekatan *explainable artificial intelligence* (XAI). Grad-CAM menghasilkan peta aktivasi berbasis gradien yang dapat digunakan untuk melihat area citra yang paling berkontribusi terhadap prediksi kelas (Selvaraju et al., 2017). Melalui visualisasi tersebut, penelitian menganalisis region anatomis yang dominan dalam proses klasifikasi jenis kelamin. Analisis Grad-CAM bersifat interpretatif dan tidak digunakan sebagai bukti tunggal mengenai hubungan biologis antara suatu struktur anatomi dan jenis kelamin.

Data penelitian dibatasi pada subjek dewasa dengan usia lebih dari atau sama dengan 18,0 tahun. Versi data cleaned yang digunakan terdiri atas 319 citra FKG UB, 1.294 citra IIUM, dan 1.613 citra gabungan. Pembersihan dilakukan dengan mengeluarkan citra non-panoramik, citra kosong atau rusak, salinan identik, serta pengambilan berulang pada kunjungan yang sama. Satu baris data merepresentasikan satu citra; pemeriksaan kelompok subjek tetap digunakan agar citra yang diduga berasal dari subjek yang sama tidak tersebar secara tidak terkendali antarbagian data.

Berdasarkan uraian tersebut, penelitian ini mengusulkan klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa menggunakan EfficientNet-B4. Fokus penelitian adalah penerapan arsitektur, pengukuran performa klasifikasi, pengujian generalisasi *cross-population* antara FKG UB dan IIUM, serta analisis region anatomis menggunakan Grad-CAM.

## 1.2 Rumusan Masalah

Berdasarkan latar belakang tersebut, rumusan masalah penelitian ini adalah sebagai berikut.

1. Bagaimana arsitektur *deep learning* EfficientNet-B4 dapat diterapkan untuk mengklasifikasikan jenis kelamin berdasarkan citra radiograf panoramik (OPG) gigi dewasa?
2. Bagaimana performa model EfficientNet-B4 dalam mengklasifikasikan jenis kelamin berdasarkan citra radiograf panoramik gigi dewasa?
3. Region anatomis apa yang paling berkontribusi dalam determinasi jenis kelamin berdasarkan visualisasi Grad-CAM?

## 1.3 Tujuan

Tujuan penelitian ini disusun berdasarkan rumusan masalah pra-proposal sebagai berikut.

1. Menerapkan arsitektur *deep learning* EfficientNet-B4 untuk mengklasifikasikan jenis kelamin berdasarkan citra radiograf panoramik gigi dewasa.
2. Mengukur performa model EfficientNet-B4 dalam mengklasifikasikan jenis kelamin berdasarkan citra radiograf panoramik gigi dewasa, termasuk performa pada pengujian internal dan *cross-population* FKG UB–IIUM.
3. Menganalisis region anatomis yang paling berkontribusi dalam determinasi jenis kelamin berdasarkan visualisasi Grad-CAM.

## 1.4 Manfaat

Secara akademik, penelitian ini diharapkan dapat menambah kajian mengenai penerapan *deep learning*, khususnya EfficientNet-B4, untuk klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa. Penelitian ini juga dapat memberikan gambaran mengenai pengaruh perbedaan sumber populasi terhadap kemampuan generalisasi model.

Secara metodologis, penelitian ini diharapkan dapat memberikan rancangan evaluasi yang melibatkan data dari dua sumber, pengujian *cross-population*, dan penggunaan Grad-CAM untuk membantu interpretasi prediksi model. Informasi tersebut dapat menjadi dasar bagi penelitian selanjutnya yang menggunakan jumlah data lebih besar, validasi eksternal, dan anotasi region of interest (ROI) oleh ahli.

Secara praktis, hasil penelitian diharapkan dapat menjadi bukti awal mengenai potensi EfficientNet-B4 dalam membantu klasifikasi jenis kelamin dari radiograf panoramik gigi dewasa. Hasil penelitian tidak dimaksudkan sebagai alat identifikasi forensik tunggal, melainkan sebagai informasi pendukung untuk penelitian lanjutan dalam bidang kedokteran gigi forensik dan analisis citra medis.

## 1.5 Batasan Masalah

Batasan masalah penelitian ini adalah sebagai berikut.

1. Data yang digunakan berupa citra radiograf panoramik gigi atau OPG dari subjek berusia lebih dari atau sama dengan 18,0 tahun. Subjek dengan usia tepat 18,0 tahun termasuk dalam penelitian.
2. Sumber data terdiri atas FKG UB dan IIUM. Versi cleaned yang digunakan terdiri atas 319 citra FKG UB, 1.294 citra IIUM, dan 1.613 citra gabungan.
3. Label keluaran dibatasi pada dua kelas sesuai metadata sumber, yaitu perempuan dan laki-laki. Label tersebut diperlakukan sebagai label jenis kelamin biologis pada data dan tidak digunakan untuk menyimpulkan identitas gender.
4. Arsitektur yang digunakan adalah EfficientNet-B4 dengan pendekatan *transfer learning* dan *binary classifier head*. Ukuran masukan model direncanakan sebesar 380 × 380 piksel.
5. Tahap praproses meliputi *cropping*, *resize*, normalisasi, dan augmentasi citra. Pembagian data dilakukan secara terstratifikasi dengan proporsi 70% data pelatihan, 15% data validasi, dan 15% data pengujian.
6. Pembagian data memperhatikan hasil pemeriksaan duplikasi dan kelompok subjek. Tidak ada citra dari kelompok subjek yang sama yang sengaja ditempatkan pada bagian data yang berbeda. Karena metadata sumber tidak menyediakan pengenal pasien otoritatif, pengelompokan subjek diperlakukan sebagai pengelompokan konservatif dan memiliki keterbatasan.
7. Optimisasi model direncanakan menggunakan Adam dengan *learning rate* awal 1 × 10⁻⁴. Fungsi *loss* yang digunakan adalah *binary cross-entropy*.
8. Evaluasi performa menggunakan *accuracy*, *precision*, *recall*, F1-*score*, dan AUC-ROC. *Confusion matrix* digunakan sebagai analisis pendukung untuk melihat kesalahan klasifikasi pada masing-masing kelas.
9. Evaluasi *cross-population* dilakukan dengan menguji perpindahan performa antara sumber FKG UB dan IIUM. Hasil evaluasi tidak digunakan untuk menyimpulkan pengaruh etnis, populasi, perangkat, atau institusi secara kausal.
10. Grad-CAM digunakan sebagai analisis kualitatif untuk melihat region anatomis yang berkontribusi terhadap prediksi. Penelitian tidak menggunakan anotasi ROI atau penilaian ahli untuk mengukur kesesuaian heatmap dengan struktur anatomi tertentu.
11. Kesimpulan penelitian dibatasi pada data, label, arsitektur, dan protokol eksperimen yang digunakan. Model tidak ditujukan sebagai alat diagnosis klinis atau metode identifikasi forensik yang berdiri sendiri.

## 1.6 Sistematika Pembahasan

Sistematika pembahasan proposal penelitian ini adalah sebagai berikut.

1. **Bab 1 Pendahuluan** membahas latar belakang, rumusan masalah, tujuan, manfaat, batasan masalah, dan sistematika pembahasan penelitian.
2. **Bab 2 Landasan Kepustakaan** membahas teori radiograf panoramik gigi, klasifikasi jenis kelamin, CNN, *transfer learning*, EfficientNet-B4, fungsi *binary cross-entropy*, evaluasi performa, penelitian terdahulu dalam bentuk tabel, generalisasi *cross-population*, dan Grad-CAM.
3. **Bab 3 Metodologi Penelitian** menjelaskan tahapan penelitian, sumber dan karakteristik data, pembersihan serta praproses citra, perancangan EfficientNet-B4, pembagian data, skenario pelatihan dan pengujian, evaluasi *cross-population*, analisis Grad-CAM, serta pengendalian variasi pelatihan melalui *random seed*.

## Daftar Referensi Bab 1

Ciconelle, A. C. M., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064.

Heng, D., Manica, S., & Franco, A. (2022). Forensic dentistry as an analysis tool for sex estimation: A review of current techniques. *Research and Reports in Forensic Medical Science, 12*, 25–39. https://doi.org/10.2147/RRFMS.S334796

Hirunchavarod, N., et al. (2024). DeepToothDuo: Multi-task age-sex estimation and understanding via panoramic radiograph. *2024 IEEE International Symposium on Biomedical Imaging* (ISBI), 1–5.

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Lukacs, J. R., & Kuswandari, S. (2022). Crown dimensions of Malay deciduous teeth: Sex dimorphism and tooth size in Asia. *Archives of Oral Biology, 141*, 105481.

Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). https://proceedings.mlr.press/v97/tan19a.html
