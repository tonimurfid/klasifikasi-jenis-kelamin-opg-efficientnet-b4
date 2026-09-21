# BAB 3
# METODOLOGI PENELITIAN

## 3.1 Jenis dan Pendekatan Penelitian

Penelitian ini merupakan penelitian nonimplementatif dengan pendekatan analitik dan strategi eksperimen. Objek analisisnya adalah performa EfficientNet-B4 dalam mengklasifikasikan jenis kelamin biologis dari radiograf panoramik gigi dewasa. Model deep learning digunakan sebagai instrumen eksperimen; kontribusi penelitian terletak pada perancangan, pengukuran, analisis error, dan interpretasi hasil yang dibatasi oleh data.

Penelitian tidak mengembangkan arsitektur CNN baru dan tidak mengklaim kesiapan penggunaan klinis atau forensik operasional. ResNet-50 digunakan sebagai baseline pembanding pada bagian isi apabila data, waktu, dan sumber daya memungkinkan. Baseline tidak mengubah fokus utama penelitian.

## 3.2 Tahapan Penelitian

Tahapan penelitian meliputi studi literatur, finalisasi definisi task, persiapan etik dan izin data, audit dataset, quality control, pemeriksaan duplikasi dan unit pasien, pembagian data, preprocessing, pelatihan EfficientNet-B4, pelatihan baseline, evaluasi, analisis error, analisis kinerja komputasi, Grad-CAM, dan penyusunan laporan.

Alur penelitian adalah sebagai berikut:

1. Menetapkan pertanyaan penelitian, label, kriteria inklusi-eksklusi, dan metrik sebelum melihat hasil uji.
2. Memperoleh data OPG sesuai izin institusi dan memastikan anonimisasi.
3. Mengaudit jumlah pasien, jumlah citra, distribusi kelas, usia, kualitas, perangkat, dan metadata.
4. Menghapus atau menandai citra yang rusak, duplikat, tidak terbaca, atau tidak memenuhi definisi OPG.
5. Membuat pembagian train-validation-test pada tingkat pasien.
6. Menerapkan preprocessing dan augmentasi hanya pada subset yang sesuai.
7. Melatih EfficientNet-B4 dengan bobot pretrained dan classifier head biner.
8. Menjalankan baseline ResNet-50 dengan kondisi eksperimen sebanding jika feasible.
9. Menilai performa pada test set yang tidak dipakai untuk tuning.
10. Menghitung metrik, confidence interval, confusion matrix, dan analisis subgroup bila ukuran sampel memadai.
11. Memeriksa failure cases dan membuat Grad-CAM pada sampel yang dipilih dengan aturan eksplisit.
12. Menyusun kesimpulan sesuai bukti dan keterbatasan.

## 3.3 Objek dan Sumber Data

Objek penelitian adalah citra OPG subjek dewasa dengan label jenis kelamin biologis biner. Sumber dataset mengikuti praproposal dan izin yang tersedia pada saat penelitian. Jika data berasal dari lebih dari satu institusi, sumber tersebut dicatat sebagai metadata; penelitian ini tidak menjadikan perbedaan cohort atau etnis sebagai pertanyaan utama.

Audit dataset minimal mencatat:

- jumlah pasien unik;
- jumlah citra dan jumlah citra per pasien;
- distribusi label;
- rentang dan distribusi usia;
- perangkat dan manufacturer bila tersedia;
- resolusi, format, dan bit depth;
- waktu akuisisi bila tersedia;
- status citra berulang atau follow-up;
- artefak, kondisi klinis, dan kualitas citra;
- status anonimisasi dan izin penggunaan.

Angka aktual ditulis setelah audit dan tidak boleh digantikan dengan perkiraan. Bagian yang belum tersedia diberi tanda `[PERLU DIKONFIRMASI]`.

## 3.4 Kriteria Inklusi dan Eksklusi

Kriteria inklusi sementara adalah citra OPG yang berasal dari subjek dewasa menurut definisi usia penelitian, memiliki label yang dapat diverifikasi, dapat dibaca, sesuai format radiograf panoramik, dan boleh digunakan berdasarkan izin data.

Kriteria eksklusi sementara adalah citra yang rusak atau tidak terbaca, bukan OPG, duplikasi, tanpa label valid, tanpa informasi grouping pasien ketika grouping diperlukan, atau mengandung identitas langsung yang tidak dapat dianonimkan sesuai izin. Citra dengan gigi hilang, restorasi, implan, lesi, atau artefak tidak otomatis dikeluarkan; keputusan tersebut harus ditentukan sebelum pengujian dan dicatat agar tidak terjadi selective exclusion berdasarkan hasil prediksi.

## 3.5 Etik, Anonimisasi, dan Keamanan

Data kerja tidak boleh memuat nama, nomor rekam medis, tanggal lahir lengkap, atau identitas langsung lain. Patient identifier dapat diganti dengan kode acak yang hanya digunakan untuk grouping dan tidak diberikan ke model. Jika terdapat tabel pemetaan identitas, tabel tersebut dikelola oleh pihak berwenang dan tidak disimpan bersama data pelatihan.

Sebelum eksperimen, peneliti mencatat status persetujuan etik, izin penggunaan data, perjanjian berbagi data, lokasi penyimpanan, kontrol akses, dan prosedur penghapusan atau pengarsipan. Bagian ini tetap `[PERLU DIKONFIRMASI]` sampai dokumen institusional tersedia.

## 3.6 Unit Analisis dan Pencegahan Data Leakage

Unit analisis utama adalah pasien, sedangkan unit observasi model adalah citra. Jika satu pasien memiliki beberapa OPG, seluruh citra pasien harus berada dalam satu subset. Pembagian berdasarkan citra dilarang karena dapat menyebabkan citra pasien yang sama masuk ke train dan test.

Sebelum split, dilakukan pemeriksaan:

1. patient identifier yang kosong atau berulang;
2. duplikasi file dan duplikasi visual;
3. nama file atau metadata yang dapat mengungkap label;
4. citra follow-up dari pasien yang sama;
5. preprocessing yang secara tidak sengaja memakai statistik test.

Normalisasi, pemilihan threshold, pemilihan checkpoint, dan tuning hyperparameter harus ditentukan dari training/validation. Test set hanya dibuka untuk evaluasi akhir. Bila patient identifier tidak tersedia, penelitian harus menyatakan bahwa kontrol leakage terbatas pada deduplikasi dan metadata yang dapat diperiksa.

## 3.7 Rancangan Pembagian Data

Rancangan utama menggunakan split patient-level yang terstratifikasi menurut label bila jumlah pasien memungkinkan. Proporsi awal dapat berupa 70% train, 15% validation, dan 15% test, tetapi proporsi final ditetapkan setelah audit jumlah pasien dan keseimbangan kelas. Angka 70:15:15 tidak boleh dianggap wajib apabila menghasilkan subset terlalu kecil atau distribusi kelas yang tidak layak.

Jika jumlah pasien kecil, repeated stratified patient-level split atau nested cross-validation dapat dipertimbangkan. Namun, prosedur tersebut harus dipilih sebelum melihat performa test dan harus mempertimbangkan biaya komputasi. Model final dipilih berdasarkan validation, bukan test.

## 3.8 Preprocessing

Preprocessing dilakukan dengan pipeline yang sama pada train, validation, dan test, kecuali augmentasi train. Tahap yang direncanakan adalah:

1. membaca file dan memeriksa format;
2. memastikan orientasi citra konsisten;
3. menghapus identitas tertanam bila diperlukan;
4. memeriksa kualitas dan artefak;
5. melakukan cropping, padding, atau resize secara konsisten;
6. menangani citra grayscale;
7. melakukan normalisasi sesuai sumber bobot pretrained;
8. menyimpan konfigurasi dan seed.

EfficientNet-B4 umumnya menggunakan input 380 × 380 piksel pada konfigurasi ImageNet, tetapi ukuran final penelitian diberi tanda `[PERLU DIKONFIRMASI]` sampai mempertimbangkan aspect ratio OPG, memori GPU, dan hasil pilot. Jika channel grayscale direplikasi menjadi tiga channel, keputusan tersebut dituliskan. Jika digunakan transformasi lain, alasan teknis dan dampaknya dicatat.

## 3.9 Augmentasi

Augmentasi hanya dilakukan pada training set. Kandidat augmentasi adalah rotasi kecil, translasi ringan, perubahan brightness/contrast terbatas, dan noise kecil yang masih realistis. Besar transformasi ditentukan sebelum evaluasi test.

Horizontal flip tidak digunakan secara default. Bila dipakai, peneliti harus menjelaskan bahwa flip tidak mengubah label tetapi dapat memengaruhi orientasi, marker, atau artefak. Augmentasi yang menghasilkan struktur anatomi tidak realistis harus dihindari.

## 3.10 Arsitektur dan Pelatihan EfficientNet-B4

EfficientNet-B4 digunakan sebagai model utama. Bobot awal menggunakan bobot pretrained `[PERLU DIKONFIRMASI: ImageNet atau sumber lain]`. Classifier head diganti dengan keluaran biner. Implementasi dapat menggunakan satu logit dengan binary cross-entropy with logits atau dua logit dengan cross-entropy; pilihan final harus dicatat.

Rancangan pelatihan terdiri atas fase berikut:

1. inisialisasi backbone dan classifier head;
2. optional warm-up dengan sebagian backbone dibekukan;
3. fine-tuning bertahap dengan learning rate lebih kecil pada backbone;
4. pemantauan validation loss dan metrik utama;
5. early stopping atau pemilihan checkpoint berdasarkan validation;
6. evaluasi satu kali pada test setelah konfigurasi dikunci.

Hyperparameter yang dicatat meliputi optimizer, learning rate, weight decay, dropout, batch size, epoch maksimum, scheduler, loss, seed, dan kriteria checkpoint. Jika class weighting atau oversampling digunakan, penerapannya hanya pada train dan dilaporkan secara eksplisit.

## 3.11 Baseline ResNet-50

ResNet-50 digunakan sebagai baseline jika feasible. Classifier head, input, preprocessing, patient-level split, aturan checkpoint, threshold, dan metrik dibuat sebanding dengan EfficientNet-B4. Baseline tidak perlu dijalankan jika keterbatasan komputasi atau ukuran data membuat perbandingan tidak reliabel; keputusan tersebut ditulis sebagai keterbatasan, bukan disembunyikan.

## 3.12 Metrik dan Analisis Statistik

Metrik utama ditetapkan sebelum test. Rancangan awal menggunakan balanced accuracy dan AUROC, dengan sensitivity, specificity, precision, F1-score, accuracy, confusion matrix, dan AUPRC sebagai metrik pendukung bila informatif.

Untuk probabilitas prediksi \(p_i\), threshold harus dipilih dari validation set atau ditetapkan secara prespecified. Threshold tidak boleh dioptimalkan menggunakan test. Kurva ROC dan precision-recall dibuat dari skor kontinu sebelum thresholding.

Confidence interval 95% dihitung dengan bootstrap pada tingkat pasien bila jumlah pasien memadai. Pada setiap replikasi bootstrap, semua citra dari pasien yang terpilih dipertahankan sebagai satu kelompok. Jika satu pasien hanya memiliki satu citra, bootstrap pasien ekuivalen dengan bootstrap observasi; jika beberapa citra per pasien, grouping tetap dipertahankan.

Analisis subgroup hanya dilakukan bila ukuran sampel cukup. Kandidat subgroup meliputi kelompok usia, label, kualitas citra, perangkat, atau kondisi klinis yang valid. Hasil subgroup tidak dijadikan klaim utama bila jumlah observasi kecil atau interval sangat lebar.

## 3.13 Analisis Kesalahan

Kesalahan dikategorikan menjadi false positive dan false negative. Untuk setiap contoh, dicatat label, skor, prediksi, confidence, dan metadata yang boleh digunakan. Analisis mencari pola deskriptif seperti citra dengan blur, artefak, kualitas rendah, gigi hilang, atau distribusi usia tertentu.

Analisis ini tidak boleh mengubah label atau mengeluarkan sampel setelah melihat prediksi tanpa aturan yang telah ditetapkan. Jika ditemukan kemungkinan label noise, sampel ditandai dan dianalisis sebagai sensitivity analysis atau dibahas sebagai keterbatasan.

## 3.14 Grad-CAM

Grad-CAM diterapkan pada layer konvolusional terakhir yang sesuai. Sampel dipilih dari kelompok prediksi benar dan salah berdasarkan aturan sebelum inspeksi, misalnya sejumlah contoh dengan confidence tertinggi, confidence terendah, atau random seed tertentu. Aturan final dan jumlah sampel dicatat.

Heatmap dioverlay pada citra asli. Jika area yang disorot tampak berada pada gigi, mandibula, maksila, atau background, hal tersebut ditulis sebagai deskripsi visual. Tanpa ROI beranotasi atau penilaian ahli, penelitian tidak menghitungnya sebagai bukti bahwa area tersebut paling berkontribusi. Grad-CAM digunakan untuk eksplorasi failure cases, bukan untuk menyimpulkan mekanisme biologis.

Jika sumber daya memungkinkan, analisis dapat diperkuat dengan occlusion test, randomization sanity check, atau penilaian ahli. Tambahan ini bersifat opsional dan tidak boleh diklaim telah dilakukan sebelum benar-benar dikerjakan.

## 3.15 Reproducibility dan Pelaporan

Penelitian mengikuti prinsip pelaporan AI medis yang relevan dari CLAIM 2024 dan TRIPOD+AI. Artefak yang dicatat meliputi kode, versi Python dan library, seed, konfigurasi preprocessing, sumber bobot, spesifikasi GPU/CPU, versi driver, waktu training, checkpoint, dan hasil setiap run.

Laporan akhir menjelaskan aliran jumlah data dari dataset awal hingga test, alasan eksklusi, unit split, preprocessing, augmentasi, hyperparameter, metrik, interval ketidakpastian, dan keterbatasan. Tidak ada angka yang diisi dari paper lain sebagai hasil penelitian ini.

## 3.16 Perangkat Pendukung

Bahasa pemrograman yang direncanakan adalah Python. Framework deep learning `[PyTorch atau TensorFlow: PERLU DIKONFIRMASI]`. Library lain dapat mencakup pengolahan citra, evaluasi klasifikasi, visualisasi, dan Grad-CAM. Spesifikasi GPU, CPU, RAM, storage, sistem operasi, serta versi library ditulis setelah pipeline final tersedia.

## 3.17 Jadwal Penelitian

Jadwal berikut merupakan rancangan satu semester dan perlu disesuaikan dengan kalender akademik.

| Kegiatan | Bulan 1 | Bulan 2 | Bulan 3 | Bulan 4 | Bulan 5 | Bulan 6 |
|---|---:|---:|---:|---:|---:|---:|
| Finalisasi proposal dan studi literatur | ✓ | ✓ |  |  |  |  |
| Izin, etik, dan audit dataset | ✓ | ✓ |  |  |  |  |
| Quality control dan preprocessing |  | ✓ | ✓ |  |  |  |
| Implementasi pipeline dan pilot |  |  | ✓ |  |  |  |
| Pelatihan EfficientNet-B4 |  |  | ✓ | ✓ |  |  |
| Pelatihan baseline dan evaluasi |  |  |  | ✓ |  |  |
| Analisis error dan Grad-CAM |  |  |  | ✓ | ✓ |  |
| Penulisan hasil, revisi, dan penyelesaian |  |  |  |  | ✓ | ✓ |

## Daftar Referensi Bab 3

Collins, G. S., et al. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ, 385*, e078378. https://doi.org/10.1136/bmj-2023-078378

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

Tejani, A. S., Klontzas, M. E., Gatti, A. A., Mongan, J. T., Moy, L., Park, S. H., & CLAIM 2024 Update Panel. (2024). Checklist for artificial intelligence in medical imaging (CLAIM): 2024 update. *Radiology: Artificial Intelligence, 6*(4), e240300. https://doi.org/10.1148/ryai.240300

Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html
