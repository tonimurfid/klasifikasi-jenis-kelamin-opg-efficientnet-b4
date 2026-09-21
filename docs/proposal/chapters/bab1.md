# BAB 1
# PENDAHULUAN

## 1.1 Latar Belakang

Jenis kelamin biologis merupakan salah satu informasi yang dapat digunakan dalam penyusunan profil biologis pada proses identifikasi manusia. Dalam konteks kedokteran gigi forensik, gigi dan struktur dentomaksilofasial memiliki nilai analitik karena dapat terdokumentasi melalui radiograf dan sebagian strukturnya relatif tahan terhadap perubahan setelah kematian. Meskipun demikian, estimasi jenis kelamin dari bukti dental harus dipahami sebagai estimasi probabilistik, bukan penentuan identitas secara definitif. Akurasi dapat dipengaruhi oleh metode pengukuran, usia, karakteristik sampel, variasi populasi, kualitas citra, dan definisi label yang digunakan (Heng et al., 2022; Khamis et al., 2014).

Radiograf panoramik gigi atau orthopantomogram (OPG) menampilkan gigi, rahang atas, rahang bawah, dan struktur dentomaksilofasial lain dalam satu citra. Bidang pandang yang luas membuat OPG menarik untuk analisis berbasis computer vision karena informasi yang digunakan tidak terbatas pada satu gigi. Namun, OPG juga memiliki variasi yang berasal dari posisi pasien, gerakan, perangkat, resolusi, kontras, cropping, dan kondisi klinis. Dengan demikian, model yang menghasilkan performa tinggi pada satu kumpulan citra belum tentu memiliki performa yang sama ketika diterapkan pada data lain.

Metode konvensional untuk estimasi jenis kelamin dapat memanfaatkan ukuran, bentuk, dan dimensi gigi atau rahang. Studi odontometri pada populasi dewasa muda Malaysia menunjukkan bahwa variasi ukuran gigi dapat mengandung informasi yang berhubungan dengan jenis kelamin, tetapi model odontometri tetap terikat pada populasi dan variabel yang diukur (Khamis et al., 2014). Keterbatasan lain dari pendekatan manual adalah kebutuhan akan pemilihan fitur dan pemeriksa yang terlatih. Hasilnya dapat dipengaruhi oleh kualitas citra, batas anatomi, dan variasi antar-pemeriksa.

Deep learning, khususnya convolutional neural network (CNN), memungkinkan model mempelajari representasi visual langsung dari citra. Pada CNN, lapisan awal cenderung mempelajari pola lokal seperti tepi dan tekstur, sedangkan lapisan yang lebih dalam membentuk representasi yang lebih abstrak. Dalam radiografi gigi, pendekatan ini dapat membantu menguji apakah pola visual yang tersebar pada citra OPG berkaitan dengan label jenis kelamin biologis. Akan tetapi, angka performa model harus dibaca bersama desain data, pembagian pasien, preprocessing, dan ketidakpastian statistik.

Bukti empiris menunjukkan bahwa task ini dapat dikerjakan dengan deep learning, tetapi hasilnya tidak seragam. Franco et al. (2022) mengevaluasi 4.003 radiograf panoramik dari subjek berusia 6 sampai 22,9 tahun dan melaporkan bahwa konfigurasi transfer learning memberikan hasil yang lebih baik daripada pelatihan dari awal pada konteks penelitian mereka. Studi tersebut penting sebagai bukti kelayakan, tetapi rentang usia datanya tidak identik dengan populasi dewasa yang menjadi fokus penelitian ini. Ciconelle et al. (2023) menganalisis 207.946 radiograf dari 15 pusat klinis dan empat perangkat di São Paulo. Studi tersebut menunjukkan bahwa performa dapat berkaitan dengan resolusi, usia, jenis kelamin, dan dentisi. Temuan ini mengingatkan bahwa performa tidak hanya merupakan sifat arsitektur jaringan.

Penelitian yang lebih baru juga memperluas penggunaan deep learning pada OPG. Park et al. (2024) mengembangkan jaringan multitask untuk estimasi jenis kelamin dan usia pada populasi Korea dengan backbone EfficientNet-B3. Kim et al. (2025) melaporkan model multitask berbasis VGG pada 2.067 OPG dengan rentang usia 3–89 tahun dan akurasi estimasi jenis kelamin 90,2% dalam dataset mereka, tetapi dataset tersebut tidak khusus dewasa dan hasilnya tidak dapat dipindahkan begitu saja ke penelitian ini. Bukti terbaru tersebut menunjukkan bahwa penggunaan deep learning pada OPG masih aktif berkembang, sekaligus menegaskan pentingnya membatasi klaim pada data dan protokol yang benar-benar digunakan.

Penelitian ini menetapkan EfficientNet-B4 sebagai arsitektur utama. EfficientNet diperkenalkan melalui pendekatan compound scaling yang menyeimbangkan kedalaman, lebar, dan resolusi jaringan secara sistematis (Tan & Le, 2019). Varian B4 menggunakan resolusi input standar 380 × 380 piksel pada implementasi ImageNet yang umum, tetapi ukuran tersebut bukan aturan mutlak untuk semua pipeline OPG. Ukuran input final, cara menangani citra grayscale, dan strategi mempertahankan aspect ratio harus diputuskan setelah audit data dan uji pilot yang hanya menggunakan data pelatihan serta validasi.

EfficientNet-B4 dalam penelitian ini diposisikan sebagai model yang ditetapkan untuk diuji, bukan sebagai arsitektur yang diasumsikan paling unggul secara universal. ResNet-50 dapat digunakan sebagai baseline di bagian isi dan rancangan eksperimen untuk memberi pembanding terhadap CNN yang mapan (He et al., 2016). Pembandingan tersebut tidak mengubah judul penelitian dan tidak menjadikan kemenangan atas ResNet-50 sebagai syarat keberhasilan. Fokus utama tetap pada analisis kinerja EfficientNet-B4 pada task estimasi jenis kelamin dari OPG dewasa.

Masalah metodologis penting dalam penelitian citra medis adalah potensi data leakage. Jika beberapa citra berasal dari pasien yang sama lalu sebagian masuk ke pelatihan dan sebagian lain masuk ke pengujian, model dapat memanfaatkan ciri spesifik pasien atau kondisi akuisisi, sehingga performa menjadi terlalu optimistis. Karena itu, unit pembagian data harus berupa pasien, bukan sekadar citra. Selain itu, data uji tidak boleh digunakan untuk memilih threshold, checkpoint, atau hyperparameter. Prinsip pelaporan AI medis modern juga menekankan perlunya deskripsi data, preprocessing, pembagian data, metrik, ketidakpastian, dan keterbatasan secara lengkap (Mongan et al., 2024; Collins et al., 2024).

Untuk memahami pola prediksi, Grad-CAM dapat digunakan sebagai analisis tambahan. Grad-CAM menghasilkan heatmap berbasis gradien yang menunjukkan area yang berkaitan dengan keluaran kelas pada jaringan konvolusional (Selvaraju et al., 2017). Heatmap berguna untuk mengeksplorasi failure cases, tetapi tidak membuktikan hubungan kausal dan tidak otomatis menunjukkan bahwa model menggunakan struktur anatomi yang benar. Karena itu, heatmap perlu diperlakukan sebagai visualisasi pendukung yang dibaca bersama performa dan keterbatasan model.

Berdasarkan uraian tersebut, penelitian ini diarahkan untuk menguji dan menganalisis EfficientNet-B4 pada klasifikasi jenis kelamin biologis berdasarkan OPG dewasa. Research gap yang digunakan bersifat lokal dan defensible: diperlukan evaluasi eksperimen yang terdokumentasi mengenai kemampuan model utama pada data OPG dewasa, dengan patient-level split, kontrol leakage, metrik yang sesuai, pembanding baseline di bagian isi, dan analisis saliency yang dibatasi secara ilmiah. Penelitian ini tidak mengklaim bahwa EfficientNet-B4 merupakan arsitektur terbaik secara universal, tidak mengklaim efek etnis atau biologis yang kausal, dan tidak dimaksudkan sebagai validasi klinis atau alat identifikasi operasional.

## 1.2 Rumusan Masalah

1. Bagaimana performa EfficientNet-B4 berbasis transfer learning dalam mengklasifikasikan jenis kelamin biologis dari radiograf panoramik gigi dewasa pada evaluasi internal berbasis patient-level split?
2. Bagaimana performa EfficientNet-B4 dibandingkan dengan baseline CNN yang ditetapkan dalam kondisi preprocessing, pembagian data, dan evaluasi yang sebanding?
3. Karakteristik data dan pola kesalahan apa yang tampak pada prediksi EfficientNet-B4, sejauh metadata dan ukuran sampel memungkinkan analisis?
4. Pola region salient apa yang tampak pada Grad-CAM untuk prediksi benar dan salah, dan bagaimana pola tersebut dapat digunakan untuk mengeksplorasi failure cases tanpa dianggap sebagai bukti kausal?

## 1.3 Tujuan

1. Mengukur performa EfficientNet-B4 dalam klasifikasi jenis kelamin biologis dari OPG dewasa menggunakan pemisahan data pada tingkat pasien.
2. Membandingkan performa EfficientNet-B4 dengan baseline CNN pada kondisi eksperimen yang setara, bila baseline dijalankan.
3. Menganalisis pola kesalahan, confidence prediksi, dan subgroup yang tersedia secara deskriptif.
4. Mengeksplorasi region salient pada prediksi benar dan salah menggunakan Grad-CAM dengan interpretasi yang terbatas.

## 1.4 Manfaat

Secara akademik, penelitian ini memberikan kajian tentang penggunaan deep learning untuk analisis jenis kelamin biologis dari OPG dewasa. Secara metodologis, penelitian ini menekankan patient-level split, pemisahan data pelatihan-validasi-pengujian, pelaporan metrik yang tidak bergantung pada accuracy saja, serta dokumentasi konfigurasi eksperimen. Secara praktis, hasilnya dapat menjadi bukti awal mengenai potensi dan batasan model computer vision pada kedokteran gigi forensik. Bagi penelitian lanjutan, pipeline dan catatan keterbatasan dapat digunakan sebagai dasar untuk dataset yang lebih besar, validasi eksternal, anotasi region of interest, atau penilaian ahli.

## 1.5 Batasan Masalah

1. Objek penelitian adalah OPG dari subjek dewasa sesuai definisi dan metadata sumber data. Jumlah pasien, jumlah citra, rentang usia, distribusi label, dan perangkat ditetapkan setelah audit dataset.
2. Label yang digunakan adalah label jenis kelamin biologis biner sebagaimana tersedia pada metadata sumber. Definisi dan konsistensi label harus diverifikasi sebelum pelatihan.
3. EfficientNet-B4 adalah model utama. ResNet-50 hanya berfungsi sebagai baseline pembanding pada isi penelitian jika data dan waktu memungkinkan.
4. Pembagian data dilakukan pada tingkat pasien. Jika patient identifier atau informasi pengulangan citra tidak tersedia, klaim bebas leakage harus dibatasi.
5. Hasil penelitian tidak digunakan untuk menyimpulkan identitas individual, efek etnis, hubungan kausal antara anatomi dan label, atau kesiapan penggunaan klinis/forensik operasional.
6. Grad-CAM digunakan sebagai analisis eksploratif, bukan bukti kausal, validasi anatomi, atau pengganti evaluasi ahli.
7. Ukuran input, bobot pretrained, framework, hyperparameter, dan proporsi split ditetapkan setelah audit data dan pilot yang tidak melihat data uji.

## 1.6 Sistematika Pembahasan

Bab 1 menjelaskan latar belakang, rumusan masalah, tujuan, manfaat, batasan, dan sistematika pembahasan. Bab 2 membahas landasan teori, penelitian terdahulu, metodologi yang relevan, dan posisi penelitian. Bab 3 menjelaskan desain penelitian, sumber data, preprocessing, pelatihan EfficientNet-B4, baseline, evaluasi, Grad-CAM, reproducibility, dan jadwal. Hasil dan pembahasan akan ditulis setelah eksperimen dilakukan sehingga tidak ada angka hasil yang diperlakukan sebagai fakta pada proposal.

## Daftar Referensi Bab 1

Ciconelle, A. C. M., et al. (2023). Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs. *Journal of Forensic Sciences, 68*(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376

Collins, G. S., et al. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ, 385*, e078378. https://doi.org/10.1136/bmj-2023-078378

Franco, A., et al. (2022). Diagnostic performance of convolutional neural networks for dental sexual dimorphism. *Scientific Reports, 12*, 17230. https://doi.org/10.1038/s41598-022-21294-1

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

Heng, D., Manica, S., & Franco, A. (2022). Forensic dentistry as an analysis tool for sex estimation: A review of current techniques. *Research and Reports in Forensic Medical Science, 12*, 25–39. https://doi.org/10.2147/RRFMS.S334796

Khamis, M. F., Taylor, J. A., Malik, S. N., & Townsend, G. C. (2014). Odontometric sex variation in Malaysians with application to sex prediction. *Forensic Science International, 234*, 183.e1–183.e7. https://doi.org/10.1016/j.forsciint.2013.09.019

Kim, I., Yang, S., Choi, Y., Kwon, H., Lee, C., & Park, W. (2025). Automated sex and age estimation from orthopantomograms using deep learning: A comparison with human predictions. *Forensic Science International, 374*, 112531. https://doi.org/10.1016/j.forsciint.2025.112531

Tejani, A. S., Klontzas, M. E., Gatti, A. A., Mongan, J. T., Moy, L., Park, S. H., & CLAIM 2024 Update Panel. (2024). Checklist for artificial intelligence in medical imaging (CLAIM): 2024 update. *Radiology: Artificial Intelligence, 6*(4), e240300. https://doi.org/10.1148/ryai.240300

Park, S.-J., et al. (2024). Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network: A study on a South Korean population. *International Journal of Legal Medicine, 138*, 1741–1757. https://doi.org/10.1007/s00414-024-03204-4

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html
