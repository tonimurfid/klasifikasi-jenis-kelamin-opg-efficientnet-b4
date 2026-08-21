# BAB 1
# PENDAHULUAN

## 1.1 Latar Belakang

Identifikasi manusia merupakan bagian penting dalam praktik forensik, terutama ketika identitas seseorang tidak dapat ditentukan hanya melalui pemeriksaan visual. Salah satu komponen yang digunakan dalam penyusunan profil biologis adalah jenis kelamin biologis. Dalam kedokteran gigi forensik, gigi dan struktur dentomaksilofasial dapat memberikan informasi pendukung karena memiliki karakteristik morfologis yang dapat diamati dan relatif tahan terhadap proses dekomposisi. Meskipun demikian, klasifikasi jenis kelamin dari karakteristik dental merupakan proses estimasi probabilistik dan tidak dapat digunakan sebagai penentu tunggal identitas individu. Hasil estimasi dapat dipengaruhi oleh usia, karakteristik sampel, metode pemeriksaan, kualitas citra, serta variasi antarindividu dan antarpopulasi (Heng et al., 2022; Khamis et al., 2014).

Radiograf panoramik gigi atau *orthopantomogram* (OPG) merupakan citra radiografi ekstraoral yang menampilkan gigi, mandibula, maksila, dan struktur dentomaksilofasial lain dalam satu bidang pandang. Cakupan anatomi yang luas membuat OPG berpotensi digunakan untuk mempelajari pola visual yang berkaitan dengan jenis kelamin biologis. Dibandingkan pengukuran odontometri manual yang mengharuskan penentuan titik atau struktur tertentu, pemanfaatan citra OPG secara utuh memungkinkan analisis informasi yang tersebar pada berbagai bagian citra. Namun, OPG juga dapat memiliki variasi akibat posisi pasien, gerakan ketika akuisisi, jenis perangkat, resolusi, kontras, *cropping*, restorasi, kehilangan gigi, dan artefak. Variasi tersebut dapat memengaruhi pola yang dipelajari oleh model.

Metode konvensional pada kedokteran gigi forensik umumnya memanfaatkan ukuran atau morfologi gigi dan rahang. Khamis et al. (2014), misalnya, menunjukkan bahwa ukuran gigi pada sampel dewasa muda Malaysia memiliki variasi yang dapat digunakan dalam prediksi jenis kelamin. Meskipun memberikan dasar biologis yang relevan, pendekatan manual memerlukan pemilihan fitur, pengukuran yang konsisten, serta pemeriksa yang terlatih. Model yang dibangun dari pengukuran pada suatu sampel juga belum tentu dapat diterapkan langsung pada sampel lain karena perbedaan karakteristik subjek dan prosedur pengukuran.

Perkembangan *deep learning*, khususnya *convolutional neural network* (CNN), menyediakan pendekatan untuk mempelajari representasi visual langsung dari citra. CNN membentuk representasi berjenjang, mulai dari pola lokal seperti tepi dan tekstur hingga pola yang lebih kompleks. Dalam konteks OPG, kemampuan tersebut dapat digunakan untuk menguji apakah informasi pada citra dapat membedakan kelas perempuan dan laki-laki. Franco et al. (2022) menunjukkan bahwa CNN berbasis *transfer learning* dapat digunakan untuk menganalisis dimorfisme seksual pada radiograf panoramik. Ciconelle et al. (2023) juga menunjukkan penerapan *deep learning* pada lebih dari 200.000 radiograf panoramik dari beberapa pusat klinis. Kedua penelitian tersebut mendukung kelayakan penggunaan CNN, tetapi sekaligus menunjukkan bahwa performa dipengaruhi oleh komposisi data, usia, perangkat, resolusi, dan rancangan evaluasi.

Penelitian lain mengembangkan model yang secara bersamaan memperkirakan jenis kelamin dan usia. Park et al. (2024) menggunakan jaringan multitugas dengan *backbone* EfficientNet-B3 pada OPG dari populasi Korea, sedangkan Kim et al. (2025) menggunakan *backbone* VGG pada 2.067 OPG berusia 3–89 tahun. Perbedaan rentang usia, sumber data, arsitektur, dan sasaran prediksi membuat hasil penelitian tersebut tidak dapat dipindahkan secara langsung ke penelitian ini. Penelitian ini secara khusus membatasi data pada subjek dewasa dengan usia lebih dari atau sama dengan 18,0 tahun agar karakteristik sampelnya selaras dengan ruang lingkup penelitian.

Arsitektur yang digunakan dalam penelitian ini adalah EfficientNet-B4. Keluarga EfficientNet menggunakan *compound scaling* untuk menyeimbangkan kedalaman, lebar, dan resolusi jaringan (Tan & Le, 2019). EfficientNet-B4 dipilih karena menyediakan kapasitas representasi yang lebih besar daripada varian awal EfficientNet dengan kebutuhan komputasi yang masih dapat dikelola melalui *transfer learning*. Penelitian ini tidak mengembangkan arsitektur baru dan tidak membandingkan EfficientNet-B4 dengan arsitektur CNN lain. Perbandingan dilakukan antara dua konfigurasi dari arsitektur yang sama, yaitu EfficientNet-B4 dengan *hyperparameter* awal yang ditetapkan sebagai *baseline* dan EfficientNet-B4 dengan konfigurasi hasil *hyperparameter tuning*.

Pemilihan *hyperparameter* berpengaruh terhadap proses optimisasi dan kemampuan generalisasi model. Nilai *learning rate*, *weight decay*, *dropout*, dan *batch size* yang tidak sesuai dapat menyebabkan model gagal mencapai solusi yang baik atau mengalami *overfitting*. Oleh karena itu, konfigurasi hasil tuning tidak boleh dipilih menggunakan data uji. Pada penelitian ini, pencarian *hyperparameter* direncanakan menggunakan Optuna dengan algoritme *Tree-structured Parzen Estimator* (TPE), sedangkan konfigurasi terbaik dipilih berdasarkan *balanced accuracy* pada data validasi (Akiba et al., 2019). Perbandingan dengan *baseline* dilakukan pada pembagian data, tahap praproses, fungsi *loss*, dan metrik yang sama sehingga perubahan performa dapat dikaitkan secara lebih terarah dengan proses tuning.

Data yang direncanakan berasal dari dua institusi, yaitu Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan International Islamic University Malaysia (IIUM). Berdasarkan metadata yang tersedia, data FKG UB terdiri atas 319 citra, yaitu 198 citra berlabel perempuan dan 121 citra berlabel laki-laki. Data IIUM terdiri atas 1.421 citra, yaitu 923 citra berlabel perempuan dan 498 citra berlabel laki-laki. Gabungan keduanya berjumlah 1.740 citra, terdiri atas 1.121 citra perempuan dan 619 citra laki-laki. Setiap citra mewakili satu pasien, dan seluruh citra memenuhi kriteria usia lebih dari atau sama dengan 18,0 tahun. Data gabungan diperlakukan sebagai penyatuan dua *cohort*, bukan sebagai sumber populasi ketiga yang independen.

Keberadaan dua sumber data memungkinkan tiga rancangan pelatihan, yaitu data FKG UB, data IIUM, dan gabungan keduanya. Evaluasi utama dilakukan secara internal pada data uji yang berasal dari sumber pelatihan yang bersesuaian. Model gabungan juga dinilai secara keseluruhan dan secara terpisah pada data uji FKG UB dan IIUM. Sebagai analisis tambahan, model yang dilatih menggunakan FKG UB akan diuji pada data uji IIUM dan sebaliknya. Analisis lintas sumber ini disebut evaluasi *cross-cohort* atau *cross-dataset*. Hasilnya digunakan untuk menggambarkan perubahan performa ketika sumber data pelatihan dan pengujian berbeda, bukan untuk menyimpulkan efek etnis, populasi, atau institusi secara kausal.

Ketidakseimbangan kelas juga perlu diperhatikan karena jumlah citra perempuan lebih besar daripada laki-laki pada kedua sumber data. Penggunaan *accuracy* saja dapat menyamarkan performa yang rendah pada salah satu kelas. Penelitian ini menggunakan *balanced accuracy* sebagai metrik utama dan melengkapinya dengan AUROC, AUPRC, *precision*, *sensitivity*, *specificity*, F1-*score*, *accuracy*, dan *confusion matrix*. Pelatihan direncanakan menggunakan *weighted cross-entropy* dengan bobot kelas yang dihitung hanya dari data pelatihan. Dengan demikian, informasi distribusi kelas pada data validasi dan data uji tidak digunakan untuk mengatur fungsi *loss*.

Aspek lain yang perlu dikendalikan adalah *data leakage* dan variasi proses pelatihan. Pembagian data dilakukan satu kali secara terstratifikasi pada tingkat pasien dengan proporsi 70% data pelatihan, 15% data validasi, dan 15% data uji. Karena satu pasien hanya memiliki satu citra, pembagian tingkat citra pada data ini berkorespondensi dengan pembagian tingkat pasien. Pemeriksaan duplikasi tetap dilakukan sebelum pembagian data. Data uji tidak digunakan untuk menentukan *hyperparameter*, memilih *checkpoint*, atau menghentikan pelatihan. Setelah konfigurasi ditetapkan, pelatihan akhir diulang menggunakan tiga *random seed* agar variasi akibat inisialisasi dan urutan *mini-batch* dapat dilaporkan, bukan disembunyikan dalam satu hasil percobaan (Bouthillier et al., 2021).

Untuk membantu memahami perilaku model, penelitian ini menggunakan *Gradient-weighted Class Activation Mapping* (Grad-CAM). Grad-CAM menghasilkan peta aktivasi berbasis gradien yang menunjukkan area citra yang berkaitan dengan skor kelas model (Selvaraju et al., 2017). Informasi yang dianalisis meliputi *heatmap*, citra *overlay*, kelas prediksi, tingkat keyakinan, sumber data, serta status prediksi benar atau salah. Sampel dipilih dari kelompok *true positive*, *true negative*, *false positive*, dan *false negative*. Karena penelitian ini tidak menggunakan anotasi *region of interest* (ROI) dan tidak melibatkan penilaian ahli, Grad-CAM hanya digunakan untuk analisis kualitatif. Area yang disorot tidak dianggap sebagai bukti bahwa struktur tersebut menjadi penyebab biologis prediksi.

Berdasarkan uraian tersebut, celah penelitian yang diangkat bukan terletak pada penciptaan arsitektur baru, melainkan pada kebutuhan akan evaluasi EfficientNet-B4 yang terkontrol pada OPG dewasa dari dua sumber data. Penelitian dirancang untuk membandingkan konfigurasi *baseline* dan hasil tuning, mengukur performa internal dan gabungan, mendeskripsikan generalisasi lintas *cohort* sebagai analisis tambahan, serta memeriksa kesalahan dan pola saliency secara terbatas. Pelaporan eksperimen akan memperhatikan transparansi data, pembagian data, konfigurasi model, pengulangan pelatihan, metrik, dan keterbatasan sebagaimana ditekankan dalam panduan pelaporan penelitian kecerdasan buatan pada citra medis (Tejani et al., 2024; Collins et al., 2024).

## 1.2 Rumusan Masalah

Berdasarkan latar belakang tersebut, rumusan masalah penelitian ini adalah sebagai berikut.

1. Bagaimana performa EfficientNet-B4 konfigurasi *baseline* dalam mengklasifikasikan jenis kelamin berdasarkan radiograf panoramik gigi dewasa pada data FKG UB, IIUM, dan gabungan keduanya?
2. Bagaimana pengaruh *hyperparameter tuning* terhadap performa EfficientNet-B4 dibandingkan konfigurasi *baseline* pada pembagian data dan prosedur evaluasi yang sama?
3. Bagaimana performa model ketika diuji secara internal, pada data gabungan, dan secara *cross-cohort* antara FKG UB dan IIUM?
4. Bagaimana karakteristik kesalahan prediksi dan pola area salient yang ditunjukkan Grad-CAM pada konfigurasi *baseline* dan hasil tuning?

## 1.3 Tujuan

Tujuan penelitian ini adalah sebagai berikut.

1. Mengukur performa EfficientNet-B4 konfigurasi *baseline* dalam mengklasifikasikan jenis kelamin berdasarkan OPG dewasa pada data FKG UB, IIUM, dan gabungan keduanya.
2. Menganalisis pengaruh *hyperparameter tuning* terhadap performa EfficientNet-B4 dengan membandingkannya terhadap konfigurasi *baseline* pada kondisi eksperimen yang sama.
3. Menganalisis performa internal, performa model gabungan, dan perubahan performa pada evaluasi *cross-cohort* FKG UB–IIUM sebagai analisis tambahan.
4. Menganalisis kesalahan prediksi dan pola area salient pada sampel prediksi benar dan salah menggunakan Grad-CAM secara kualitatif.

## 1.4 Manfaat

Secara akademik, penelitian ini diharapkan menambah kajian mengenai penerapan *deep learning* untuk klasifikasi jenis kelamin biologis berdasarkan OPG dewasa. Penelitian ini juga memberikan contoh bagaimana satu arsitektur dapat dievaluasi melalui konfigurasi *baseline* dan konfigurasi hasil tuning tanpa menganggap nama arsitektur sebagai sumber kebaruan utama.

Secara metodologis, penelitian ini diharapkan menyediakan rancangan eksperimen yang dapat direproduksi melalui pembagian data yang tetap, pemisahan data pelatihan-validasi-pengujian, pencarian *hyperparameter* tanpa mengakses data uji, pengulangan pelatihan dengan beberapa *random seed*, dan pelaporan metrik yang mempertimbangkan ketidakseimbangan kelas. Evaluasi per sumber dan *cross-cohort* juga dapat menunjukkan batas generalisasi model secara lebih transparan.

Secara praktis, hasil penelitian dapat menjadi bukti awal mengenai potensi dan keterbatasan EfficientNet-B4 untuk menganalisis OPG dewasa. Hasil tersebut tidak dimaksudkan sebagai alat identifikasi operasional, tetapi dapat menjadi dasar bagi penelitian lanjutan yang menggunakan data lebih besar, validasi eksternal independen, anotasi ROI, atau penilaian ahli kedokteran gigi forensik.

## 1.5 Batasan Masalah

Batasan masalah penelitian ini adalah sebagai berikut.

1. Objek penelitian berupa citra radiograf panoramik gigi dari subjek berusia lebih dari atau sama dengan 18,0 tahun. Subjek dengan usia tepat 18,0 tahun termasuk dalam penelitian.
2. Data terdiri atas 319 citra FKG UB dan 1.421 citra IIUM. Data gabungan berjumlah 1.740 citra dan merupakan penyatuan kedua sumber tersebut, bukan *cohort* independen ketiga.
3. Setiap citra mewakili satu pasien. Pemeriksaan duplikasi file dan kemiripan visual tetap dilakukan sebelum pembagian data.
4. Label keluaran dibatasi pada dua kelas sesuai metadata, yaitu perempuan dan laki-laki. Penelitian tidak membahas identitas gender atau variasi biologis di luar label yang tersedia.
5. Arsitektur yang digunakan hanya EfficientNet-B4. Perbandingan dilakukan antara konfigurasi *baseline* dan konfigurasi EfficientNet-B4 hasil *hyperparameter tuning*, tanpa membandingkan arsitektur CNN lain.
6. Pembagian data dilakukan secara terstratifikasi dengan proporsi tetap 70% pelatihan, 15% validasi, dan 15% pengujian pada masing-masing sumber data.
7. Evaluasi *cross-cohort* FKG UB–IIUM merupakan analisis tambahan untuk menggambarkan perpindahan performa antar-sumber data. Analisis ini tidak digunakan untuk menyimpulkan pengaruh etnis, populasi, perangkat, atau institusi secara kausal.
8. Grad-CAM digunakan sebagai analisis kualitatif. Penelitian tidak menggunakan anotasi ROI atau penilaian ahli sehingga tidak dilakukan pengukuran kesesuaian heatmap dengan struktur anatomi tertentu.
9. Kesimpulan dibatasi pada data, label, dan protokol eksperimen yang digunakan. Model tidak ditujukan sebagai alat diagnosis klinis atau metode identifikasi forensik yang berdiri sendiri.

## 1.6 Sistematika Pembahasan

Sistematika pembahasan skripsi direncanakan sebagai berikut.

1. **Bab 1 Pendahuluan** membahas latar belakang, rumusan masalah, tujuan, manfaat, batasan masalah, dan sistematika pembahasan.
2. **Bab 2 Landasan Kepustakaan** membahas teori OPG, klasifikasi jenis kelamin biologis, CNN, *transfer learning*, EfficientNet-B4, *hyperparameter tuning*, *weighted cross-entropy*, evaluasi model, generalisasi *cross-cohort*, dan Grad-CAM.
3. **Bab 3 Metodologi Penelitian** menjelaskan tipe dan tahapan penelitian, subjek penelitian, piranti pendukung, pengolahan data, perancangan model, skenario pengujian, evaluasi, dan instrumen penelitian.
4. **Bab 4 Perancangan** akan menjabarkan rancangan teknis dataset, alur praproses, arsitektur EfficientNet-B4, konfigurasi *baseline*, ruang pencarian *hyperparameter*, dan format keluaran eksperimen.
5. **Bab 5 Implementasi** akan menjelaskan implementasi pipeline data, model, proses tuning, pelatihan, evaluasi, dan pembentukan Grad-CAM.
6. **Bab 6 Hasil dan Pembahasan** akan memaparkan hasil eksperimen, perbandingan *baseline* dan hasil tuning, evaluasi internal dan *cross-cohort*, analisis kesalahan, serta interpretasi terbatas Grad-CAM.
7. **Bab 7 Penutup** akan memuat kesimpulan yang menjawab rumusan masalah dan saran untuk penelitian lanjutan.

## Daftar Referensi Bab 1

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). https://doi.org/10.1145/3292500.3330701

Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Sepah, N., Raff, E., Madan, K., Voleti, V., Kahou, S. E., Michalski, V., Arbel, T., Pal, C., Varoquaux, G., & Vincent, P. (2021). Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems, 3*, 747–769. https://proceedings.mlsys.org/paper/2021/hash/c74d97b01eae257e44aa9d5bade97baf-Abstract.html

Ciconelle, A. C. M., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376

Collins, G. S., et al. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ, 385*, e078378. https://doi.org/10.1136/bmj-2023-078378

Franco, A., et al. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, 17230. https://doi.org/10.1038/s41598-022-21294-1

Heng, D., Manica, S., & Franco, A. (2022). Forensic dentistry as an analysis tool for sex estimation: A review of current techniques. *Research and Reports in Forensic Medical Science, 12*, 25–39. https://doi.org/10.2147/RRFMS.S334796

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Kim, I., Yang, S., Choi, Y., Kwon, H., Lee, C., & Park, W. (2025). Automated sex and age estimation from orthopantomograms using deep learning: A comparison with human predictions. *Forensic Science International, 374*, 112531. https://doi.org/10.1016/j.forsciint.2025.112531

Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

Tejani, A. S., Klontzas, M. E., Gatti, A. A., Mongan, J. T., Moy, L., Park, S. H., Kahn, C. E., & CLAIM 2024 Update Panel. (2024). Checklist for artificial intelligence in medical imaging (CLAIM): 2024 update. *Radiology: Artificial Intelligence, 6*(4), e240300. https://doi.org/10.1148/ryai.240300
