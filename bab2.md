# BAB 2
# LANDASAN KEPUSTAKAAN

## 2.1 Radiograf Panoramik Gigi

Radiograf panoramik gigi atau orthopantomogram (OPG) adalah citra radiografi ekstraoral yang merekam area dentomaksilofasial dalam satu bidang pandang. OPG dapat memperlihatkan gigi anterior dan posterior, rahang atas, rahang bawah, serta sebagian struktur pendukung. Karakteristik ini membuat OPG efisien untuk pemeriksaan dan menarik sebagai sumber data computer vision.

Namun, OPG bukan representasi geometrik yang sempurna. Proses akuisisi dapat menghasilkan pembesaran, distorsi, blur, ghost image, perubahan kontras, dan artefak akibat posisi atau gerakan pasien. Variasi tersebut menjadi bagian dari distribusi citra dan dapat memengaruhi pembelajaran model. Oleh sebab itu, quality control, konsistensi cropping, dan dokumentasi perangkat merupakan bagian dari metodologi, bukan sekadar tahap teknis.

## 2.2 Estimasi Jenis Kelamin Biologis pada Kedokteran Gigi Forensik

Estimasi jenis kelamin biologis adalah proses memperkirakan karakteristik biologis dari bukti yang tersedia. Pada kedokteran gigi forensik, informasi dapat berasal dari ukuran, bentuk, morfologi, dan hubungan spasial gigi serta rahang. Khamis et al. (2014) menunjukkan bahwa ukuran gigi pada sampel dewasa muda Malaysia memiliki variasi yang dapat dimanfaatkan untuk prediksi jenis kelamin. Akan tetapi, temuan odontometri tersebut tidak boleh diperlakukan sebagai aturan universal karena pola dimorfisme dapat dipengaruhi oleh populasi, usia, metode pengukuran, dan sampel.

Penelitian ini menggunakan istilah jenis kelamin biologis karena label penelitian merujuk pada variabel biologis yang tercatat dalam metadata. Istilah tersebut dibedakan dari gender sebagai identitas sosial. Label biner yang tersedia juga tidak boleh dipakai untuk menyimpulkan bahwa seluruh variasi biologis manusia dapat direduksi menjadi dua kelas.

## 2.3 Deep Learning dan Convolutional Neural Network

Deep learning menggunakan jaringan saraf berlapis untuk mempelajari representasi dari data. CNN memanfaatkan kernel konvolusi yang bergerak pada grid citra dan menghasilkan feature map. Operasi ini memungkinkan model mempelajari pola lokal dengan bobot yang dibagi pada lokasi berbeda. Lapisan awal biasanya merespons pola sederhana, sedangkan lapisan lebih dalam menggabungkan pola menjadi representasi yang lebih kompleks.

Untuk klasifikasi biner, feature extractor diikuti classifier head yang mengubah representasi menjadi probabilitas kelas. Model dilatih dengan fungsi loss, umumnya binary cross-entropy atau bentuk logit yang ekuivalen. Parameter diperbarui menggunakan optimisasi berbasis gradien. Nilai probabilitas tidak otomatis berarti probabilitas yang terkalibrasi; karena itu, evaluasi diskriminasi dan pemeriksaan calibration perlu dibedakan.

## 2.4 Transfer Learning

Transfer learning memulai pelatihan target dari bobot yang dipelajari pada dataset sumber, sering kali ImageNet. Strategi ini dapat mengurangi kebutuhan data dan membantu konvergensi ketika dataset target lebih kecil. Dua pola umum adalah membekukan backbone sambil melatih classifier head, lalu melakukan fine-tuning bertahap pada sebagian atau seluruh backbone.

Transfer learning juga memiliki risiko. Distribusi citra ImageNet berbeda dari OPG, baik dari segi kanal, tekstur, skala, maupun anatomi. Bobot pretrained harus diperlakukan sebagai inisialisasi, bukan bukti bahwa representasi tersebut optimal untuk radiograf. Penelitian perlu melaporkan sumber bobot, cara menangani grayscale, lapisan yang dibekukan, learning rate, dan kondisi fine-tuning.

## 2.5 EfficientNet

Tan dan Le (2019) memperkenalkan EfficientNet dengan gagasan compound scaling. Alih-alih hanya memperdalam atau memperlebar jaringan, compound scaling mengatur depth, width, dan resolution bersama-sama berdasarkan koefisien skala. Tujuannya adalah meningkatkan kapasitas model secara lebih seimbang pada anggaran komputasi tertentu.

EfficientNet-B4 adalah salah satu varian keluarga EfficientNet. Implementasi ImageNet yang umum menggunakan input 380 × 380 piksel untuk B4, tetapi penelitian OPG harus menetapkan ukuran final berdasarkan trade-off resolusi, memori, dan pelestarian struktur citra. Mengubah ukuran citra ke 380 × 380 tidak boleh disebut sebagai keharusan teoretis apabila pipeline final memilih strategi lain.

Pada penelitian ini, EfficientNet-B4 menjadi model utama. Classifier head diubah untuk menghasilkan keluaran klasifikasi biner. Keunggulan model tidak diasumsikan sebelumnya, karena studi terkait menunjukkan bahwa model yang lebih besar tidak selalu menghasilkan keuntungan yang sebanding pada setiap dataset. Hougaz et al. (2023), misalnya, membandingkan EfficientNetV2-Large dan EfficientNet-B0 pada task sex estimation dari radiograf dental dan melaporkan performa yang berdekatan untuk konfigurasi yang diuji. Hasil tersebut mendukung alasan untuk menguji B4 secara hati-hati, bukan mengklaim novelty hanya dari nama arsitektur.

## 2.6 ResNet-50 sebagai Baseline

ResNet memperkenalkan residual connection yang memungkinkan blok jaringan mempelajari residual terhadap inputnya (He et al., 2016). Mekanisme ini membantu optimisasi jaringan yang lebih dalam. ResNet-50 merupakan baseline CNN yang mapan dan relevan untuk membandingkan apakah pola performa yang diamati hanya muncul pada EfficientNet-B4 atau juga tampak pada arsitektur CNN lain.

Baseline harus dijalankan dengan kondisi yang dapat dibandingkan: unit split, preprocessing, aturan pemilihan checkpoint, threshold, dan metrik dibuat sebanding. Perbandingan tidak boleh ditafsirkan sebagai ranking universal karena hasil dipengaruhi dataset, hardware, hyperparameter, dan implementasi.

## 2.7 Preprocessing OPG

Preprocessing adalah serangkaian transformasi untuk membuat input konsisten. Tahapan yang relevan meliputi pemeriksaan format, penghapusan atau penanganan identitas tertanam, cropping atau padding, resize, penanganan grayscale, dan normalisasi. Citra harus diproses dengan pipeline yang sama pada train, validation, dan test, kecuali augmentasi yang hanya digunakan pada train.

Aspect ratio perlu dipertimbangkan karena OPG memiliki bidang pandang lebar. Resize langsung ke persegi dapat memperkenalkan distorsi. Alternatifnya adalah padding sebelum resize atau cropping terkontrol. Pilihan tersebut harus ditulis dan dipertahankan konsisten.

## 2.8 Augmentasi

Augmentasi memperluas variasi data pelatihan dengan transformasi yang dianggap masih realistis. Kandidat yang dapat diuji meliputi rotasi kecil, translasi ringan, perubahan kontras, perubahan intensitas terbatas, dan noise kecil. Besar transformasi harus cukup konservatif agar tidak mengubah makna anatomi.

Horizontal flip tidak boleh diterapkan otomatis. Walaupun label jenis kelamin tidak berubah hanya karena orientasi kiri-kanan, flip dapat mengubah hubungan dengan marker, artefak, atau metadata visual tertentu. Penggunaan flip perlu dijustifikasi dan didokumentasikan.

## 2.9 Data Leakage dan Patient-Level Split

Data leakage terjadi ketika informasi yang seharusnya hanya tersedia setelah proses pembelajaran masuk ke tahap pelatihan atau pemilihan model. Dalam OPG, risiko utama adalah beberapa citra pasien yang sama tersebar pada train dan test. Duplikasi file, pemeriksaan lanjutan, atau citra dengan metadata yang hampir sama juga dapat membuat evaluasi terlalu optimistis.

Karena itu, patient identifier menjadi unit grouping. Seluruh citra dari satu pasien harus masuk ke subset yang sama. Jika identitas pasien tidak tersedia, peneliti harus melakukan deduplikasi dan menyatakan dengan jelas batas klaim validitas. Threshold, hyperparameter, dan checkpoint dipilih dari training/validation; test hanya dipakai untuk evaluasi akhir.

## 2.10 Metrik Evaluasi

Confusion matrix memuat true positive (TP), true negative (TN), false positive (FP), dan false negative (FN). Accuracy didefinisikan sebagai:

$$Accuracy = \frac{TP+TN}{TP+TN+FP+FN}.$$

Sensitivity atau recall kelas positif adalah:

$$Sensitivity = \frac{TP}{TP+FN},$$

sedangkan specificity adalah:

$$Specificity = \frac{TN}{TN+FP}.$$

Precision dan F1-score masing-masing dirumuskan sebagai:

$$Precision = \frac{TP}{TP+FP},$$

$$F1 = 2 \times \frac{Precision \times Sensitivity}{Precision+Sensitivity}.$$

Balanced accuracy adalah rata-rata sensitivity dan specificity:

$$Balanced\ Accuracy = \frac{Sensitivity+Specificity}{2}.$$

AUROC merangkum kemampuan diskriminasi pada berbagai threshold. AUROC berguna untuk melihat ranking skor, tetapi tidak menjelaskan apakah threshold tertentu sesuai untuk penggunaan. AUPRC dapat dilaporkan bila distribusi kelas tidak seimbang, tetapi interpretasinya dipengaruhi prevalensi kelas. Karena itu, penelitian sebaiknya melaporkan metrik per kelas, confusion matrix, threshold, dan confidence interval, bukan accuracy saja. CLAIM 2024 juga menekankan pentingnya pelaporan performa yang lengkap, preprocessing, dan skema validasi (Mongan et al., 2024).

Confidence interval 95% dapat dihitung dengan bootstrap pada tingkat pasien. Resampling citra individual ketika pasien memiliki banyak citra dapat menghasilkan interval yang terlalu sempit karena mengabaikan ketergantungan intra-pasien. Jika sampel terlalu kecil, keterbatasan confidence interval harus dinyatakan, dan angka tidak boleh disajikan dengan presisi yang menyesatkan.

## 2.11 Evaluasi Internal dan Generalisasi

Evaluasi internal menggunakan data dari sumber yang sama untuk training, validation, dan test, dengan pemisahan yang benar. Evaluasi ini berguna untuk mengukur performa pada distribusi yang mirip dengan data pembelajaran. Namun, performa internal tidak otomatis menunjukkan generalisasi ke perangkat, institusi, atau populasi lain. Yu et al. (2022) menunjukkan dalam systematic review bahwa external validation pada algoritme deep learning radiologi masih menjadi persoalan penting.

Dalam versi penelitian ini, lintas-cohort tidak dijadikan fokus utama sebagaimana judul praproposal. Konsep generalisasi dan external validation tetap dibahas sebagai konteks metodologis agar pembaca memahami batas interpretasi performa internal. Bila data eksternal tersedia pada tahap lanjutan, pengujian tersebut dapat menjadi pengembangan, tetapi bukan syarat untuk mengubah pertanyaan utama penelitian.

## 2.12 Grad-CAM dan Interpretabilitas

Grad-CAM menghitung bobot pentingnya feature map konvolusional berdasarkan gradien keluaran kelas terhadap feature map tersebut, lalu membentuk heatmap yang di-upsample ke ukuran citra (Selvaraju et al., 2017). Secara konseptual, heatmap membantu menjawab pertanyaan eksploratif: area mana yang tampak berkaitan dengan keluaran model pada contoh tertentu?

Dalam penelitian ini, Grad-CAM diterapkan pada layer konvolusional terakhir EfficientNet-B4 dan baseline yang sesuai. Sampel prediksi benar dan salah dipilih dengan aturan yang ditentukan sebelum inspeksi, lalu heatmap dibandingkan secara deskriptif. Kategori area seperti gigi, mandibula, maksila, atau background hanya digunakan jika dapat diidentifikasi secara wajar.

Interpretasi heatmap memiliki keterbatasan. Heatmap adalah proyeksi resolusi rendah, dapat berubah menurut layer dan preprocessing, dan belum tentu faithful terhadap kontribusi fitur. Visualisasi yang tampak anatomis tidak cukup untuk membuktikan kausalitas atau validitas klinis. Karena itu, jika tidak tersedia anotasi ahli, Grad-CAM hanya menjadi analisis kualitatif failure cases.

## 2.13 Penelitian Terdahulu

Franco et al. (2022) meneliti dimorfisme seksual dental dengan CNN pada 4.003 radiograf dan rentang usia 6–22,9 tahun. Sumbangan utamanya adalah bukti bahwa transfer learning layak dipertimbangkan, sementara keterbatasannya adalah rentang usia dan task yang belum identik dengan OPG dewasa pada penelitian ini.

Ciconelle et al. (2023) menggunakan lebih dari 200.000 radiograf dari banyak pusat dan perangkat. Skala besar tersebut memperlihatkan bahwa resolusi, usia, jenis kelamin, dan dentisi dapat memengaruhi performa. Studi ini memperkuat kebutuhan audit metadata, walaupun tidak menjadi template langsung untuk konfigurasi EfficientNet-B4.

Hougaz et al. (2023) membandingkan varian EfficientNet pada sex estimation dari radiograf dental. Studi ini relevan karena menunjukkan bahwa keluarga EfficientNet telah digunakan pada task terkait; dengan demikian, penelitian ini tidak boleh mengklaim bahwa B4 sendiri merupakan kebaruan global.

Park et al. (2024) mengembangkan ForensicNet multitask dengan backbone EfficientNet-B3 untuk estimasi jenis kelamin dan usia dari OPG populasi Korea. Studi tersebut menunjukkan arah riset modern yang menggabungkan task dan saliency, tetapi perbedaan populasi, usia, arsitektur, dan desain berarti hasilnya tidak dapat dipindahkan secara langsung.

Kim et al. (2025) membandingkan prediksi model multitask dengan manusia menggunakan 2.067 OPG pada rentang usia 3–89 tahun. Studi ini merupakan bukti terbaru bahwa task masih aktif diteliti, tetapi karena sampelnya tidak khusus dewasa dan backbone-nya VGG, paper ini digunakan sebagai konteks state of the art, bukan pembenaran langsung untuk EfficientNet-B4.

## 2.14 Posisi dan Gap Penelitian

Ringkasan posisi penelitian dapat dijelaskan secara naratif. Literatur menunjukkan tiga hal. Pertama, informasi OPG dapat dipelajari oleh CNN untuk estimasi jenis kelamin. Kedua, performa dipengaruhi oleh usia, dentisi, resolusi, perangkat, dan komposisi data. Ketiga, penggunaan EfficientNet atau Grad-CAM bukan novelty yang cukup jika berdiri sendiri.

Gap yang dipakai penelitian ini adalah kebutuhan akan evaluasi eksperimen yang terkontrol dan dapat dipahami pada OPG dewasa dengan EfficientNet-B4 sebagai model utama. Kontribusi yang diharapkan bukan klaim arsitektur baru, melainkan dokumentasi pipeline, kontrol patient-level leakage, evaluasi metrik yang tepat, analisis error, dan interpretasi Grad-CAM yang tidak berlebihan. Baseline ResNet-50 dipakai untuk membantu membaca hasil, tetapi fokus judul dan pertanyaan tetap EfficientNet-B4.

## 2.15 Kerangka Pemikiran

Kerangka pemikiran penelitian dimulai dari masalah bahwa estimasi manual jenis kelamin dari OPG membutuhkan pemilihan fitur dan dapat dipengaruhi variasi pemeriksa. CNN menawarkan mekanisme pembelajaran representasi citra, sementara EfficientNet-B4 menyediakan arsitektur yang telah ditetapkan dalam praproposal. Data OPG dewasa diaudit, dikelompokkan berdasarkan pasien, dipreproses secara konsisten, dan digunakan untuk melatih model. Performa diuji dengan metrik diskriminasi dan klasifikasi, ketidakpastian dihitung bila layak, lalu error dan saliency dianalisis. Kesimpulan dibatasi pada data dan desain penelitian.

## 2.16 Dugaan Analitik

1. EfficientNet-B4 dapat menghasilkan performa klasifikasi yang terukur pada OPG dewasa apabila label, ukuran sampel, dan kualitas data memadai.
2. Performa EfficientNet-B4 dapat berbeda antar konfigurasi preprocessing dan split; perbedaan tersebut harus dilaporkan sebagai hasil eksperimen, bukan diasumsikan sebelum pengujian.
3. Baseline CNN dapat menghasilkan pola performa yang sama atau berbeda; hasil tersebut membantu menilai ketergantungan temuan pada arsitektur.
4. Grad-CAM dapat memperlihatkan pola saliency yang berbeda pada prediksi benar dan salah, tetapi pola tersebut bersifat eksploratif.

## Daftar Referensi Bab 2

Ciconelle, A. C. M., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376

Franco, A., et al. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, 17230. https://doi.org/10.1038/s41598-022-21294-1

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

Hougaz, A. B., Lima, D., Peters, B., Cury, P., & Oliveira, L. (2023). Sex estimation on panoramic dental radiographs: A methodological approach. *Anais do XXIII Simpósio Brasileiro de Computação Aplicada à Saúde*, 115–125. https://doi.org/10.5753/sbcas.2023.229563

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Kim, I., Yang, S., Choi, Y., Kwon, H., Lee, C., & Park, W. (2025). Automated sex and age estimation from orthopantomograms using deep learning: A comparison with human predictions. *Forensic Science International, 374*, 112531. https://doi.org/10.1016/j.forsciint.2025.112531

Tejani, A. S., Klontzas, M. E., Gatti, A. A., Mongan, J. T., Moy, L., Park, S. H., & CLAIM 2024 Update Panel. (2024). Checklist for artificial intelligence in medical imaging (CLAIM): 2024 update. *Radiology: Artificial Intelligence, 6*(4), e240300. https://doi.org/10.1148/ryai.240300

Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Yu, A. C., Mohajer, B., & Eng, J. (2022). External validation of deep learning algorithms for radiologic diagnosis: A systematic review. *Radiology: Artificial Intelligence, 4*(3), e210064. https://doi.org/10.1148/ryai.210064
