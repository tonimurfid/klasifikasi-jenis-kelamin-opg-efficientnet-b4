# Ringkasan Literature Review Skripsi

Topik: estimasi jenis kelamin dari orthopantomogram (OPG) menggunakan deep learning.

> Catatan: ringkasan ini disusun dari catatan riset dan metadata yang sudah tersimpan. Angka atau detail yang belum tercatat dari full text ditandai sebagai perlu verifikasi sebelum dipakai sebagai klaim final.

## Tabel Kajian Pustaka

| No. | Judul Penelitian | Metode | Hasil Penelitian | Posisi Penelitian |
|---:|---|---|---|---|
| 1 | *Diagnostic performance of convolutional neural networks for dental sexual dimorphism* — Franco et al. (2022) | CNN pada 4.003 radiograf; membandingkan transfer learning dan training from scratch. | Transfer learning mengungguli training from scratch; performa berubah menurut usia. | Menjadi dasar kelayakan CNN dan penggunaan pretrained model. Penelitian Toni berfokus pada OPG dewasa dan cohort UB–IIUM. |
| 2 | *Deep learning for sex determination: Analyzing over 200,000 panoramic radiographs* — Ciconelle et al. (2023) | CNN/ResNet pada 207.946 radiograf dari 15 pusat dan 4 perangkat di São Paulo. | Performa dipengaruhi model, usia, jenis kelamin, dentisi, resolusi, dan perangkat; akurasi yang dilaporkan sekitar 95% untuk CNN dan di atas 96% untuk ResNet pada subjek >16 tahun. | Menguatkan pentingnya audit metadata dan evaluasi lintas cohort. Belum merepresentasikan populasi UB–IIUM. |
| 3 | *Sex estimation on panoramic dental radiographs: A methodological approach* — Hougaz et al. (2023) | Membandingkan EfficientNetV2-Large dan EfficientNet-B0 pada dataset publik radiograf dental. | EfficientNet-B0 menghasilkan F1 yang hampir setara dengan model lebih besar pada konfigurasi yang diuji. | Menunjukkan EfficientNet bukan novelty arsitektur; EfficientNet-B4 perlu diuji dan dibandingkan secara empiris. |
| 4 | *Automatic and robust estimation of sex and chronological age from panoramic radiographs using a multi-task deep learning network* — Park et al. (2024) | ForensicNet multitask dengan backbone EfficientNet-B3, attention branch, dan CBAM pada 13.200 OPG populasi Korea. | Model mengestimasi jenis kelamin dan usia; komposisi cohort yang seimbang menjadi aspek penting. | Menjadi pembanding modern. Penelitian Toni membatasi fokus pada estimasi jenis kelamin OPG dewasa dan evaluasi cohort UB–IIUM. |
| 5 | *Deeptoothduo: Multi-task age-sex estimation and understanding via panoramic radiograph* — Hirunchavarod et al. (2024) | Multitask age-sex estimation dan interpretability pada radiograf panoramik. | Mendukung penggunaan multitask dan analisis interpretabilitas pada OPG. | Mendukung penggunaan Grad-CAM sebagai analisis eksploratif, dengan klaim interpretasi yang dibatasi. |
| 6 | *Automated sex and age estimation from orthopantomograms using deep learning: A comparison with human predictions* — Kim et al. (2025) | Model multitask berbasis VGG pada 2.067 OPG, usia 3–89 tahun; dibandingkan dengan prediksi manusia. | Akurasi estimasi jenis kelamin dilaporkan 90,2% pada dataset penelitian. | Menjadi konteks penelitian terbaru, tetapi cohort tidak khusus dewasa sehingga tidak dapat dipindahkan langsung. |
| 7 | *External validation of deep learning algorithms for radiologic diagnosis: A systematic review* — Yu et al. (2022) | Systematic review mengenai validasi eksternal algoritme deep learning untuk diagnosis radiologi. | Validasi eksternal masih jarang; performa dapat berubah pada dataset atau domain berbeda. | Menjadi dasar metodologis untuk patient-level split, pengujian lintas cohort, dan pembatasan klaim generalisasi. |

## Paper konteks biologis dan forensik

| Paper | Fokus, dataset, dan metode | Hasil/kontribusi | Relevansi dan batas penggunaan |
|---|---|---|---|
| Heng, Manica, & Franco (2022) | Review teknik estimasi jenis kelamin dalam forensic dentistry. | Membahas peran estimasi jenis kelamin, metode konvensional, dan keterbatasannya. | Mendukung latar belakang dan framing bahwa hasil adalah estimasi probabilistik, bukan identifikasi definitif. |
| Khamis et al. (2014) | Variasi odontometrik dan prediksi jenis kelamin pada 400 dewasa muda Malaysia. | Menunjukkan adanya variasi dimorfisme seksual pada pengukuran odontometrik populasi Malaysia. | Bukan studi CNN atau OPG. Dipakai hanya untuk konteks biological/population variation, bukan bukti generalisasi model. |
| Lukacs & Kuswandari (2022) | Dimensi mahkota gigi sulung pada populasi Melayu; analisis dimorfisme ukuran gigi. | Menunjukkan perbedaan ukuran gigi berdasarkan jenis kelamin pada konteks yang diteliti. | Gigi sulung dan bukan OPG dewasa; relevansinya tidak langsung dan harus dijelaskan secara terbatas. |

## Paper metode

| Paper | Metode | Kontribusi untuk skripsi |
|---|---|---|
| Tan & Le (2019) | EfficientNet dan compound scaling yang menyeimbangkan depth, width, dan resolution. | Dasar teori pemilihan EfficientNet-B4; tidak membuktikan B4 paling unggul untuk dataset penelitian. |
| He et al. (2016) | Residual learning dan ResNet untuk image recognition. | Dasar baseline ResNet-50 sebagai pembanding CNN yang mapan. |
| Selvaraju et al. (2017) | Grad-CAM untuk menghasilkan visual explanation berbasis gradien. | Dasar analisis saliency/failure cases; heatmap tidak membuktikan kausalitas atau validitas klinis. |
| Tejani et al. (2024) | CLAIM 2024, checklist pelaporan AI dalam medical imaging. | Panduan pelaporan data, preprocessing, split, metrik, ketidakpastian, dan keterbatasan. |
| Collins et al. (2024) | TRIPOD+AI untuk pelaporan model prediksi klinis berbasis machine learning. | Mendukung transparansi pelaporan desain, evaluasi, dan keterbatasan model. |

## Sintesis untuk Bab 2

Literatur menunjukkan bahwa CNN dapat mempelajari sinyal terkait jenis kelamin dari radiograf panoramik, tetapi performa sangat bergantung pada usia, dentisi, resolusi, perangkat, populasi, dan rancangan pembagian data. Karena itu, EfficientNet-B4 bukan diposisikan sebagai novelty arsitektur, melainkan sebagai model yang diuji dalam pipeline terkontrol. Fokus kontribusi penelitian adalah evaluasi pada OPG dewasa, patient-level split untuk mencegah leakage, perbandingan dengan baseline, analisis error, serta interpretasi Grad-CAM yang dibatasi secara hati-hati.

## Hal yang masih perlu diverifikasi

1. Detail lengkap dataset, preprocessing, split, dan seluruh metrik untuk setiap paper dari full text.
2. Angka hasil dan definisi subkelompok pada Ciconelle et al. (2023), Hougaz et al. (2023), dan Kim et al. (2025).
3. Detail eksperimen dan hasil numerik Hirunchavarod et al. (2024).
4. Metadata final, penulis lengkap, dan format sitasi sesuai pedoman kampus.
