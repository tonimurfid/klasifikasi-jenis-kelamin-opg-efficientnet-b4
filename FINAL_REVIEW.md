# Final Research Framing

Penelitian ini bukan terutama penelitian untuk membuktikan bahwa EfficientNet-B4 adalah arsitektur terbaik, melainkan analisis eksperimen mengenai seberapa konsisten model klasifikasi jenis kelamin biologis dari radiograf panoramik gigi dewasa bekerja ketika diuji pada cohort/dataset yang berbeda dari sumber pelatihannya. EfficientNet-B4 menjadi model utama yang telah ditetapkan, ResNet-50 menjadi baseline CNN, dan Grad-CAM digunakan sebagai analisis saliency eksploratif untuk memahami pola prediksi benar serta failure cases. Dua sumber UB dan IIUM diperlakukan sebagai cohort/dataset berbeda; penelitian tidak mengklaim bahwa perbedaan kinerja disebabkan oleh etnis atau faktor biologis tertentu.

# Research Gap

Studi terdahulu menunjukkan bahwa sex classification dari radiograf panoramik dapat menghasilkan performa yang terukur, tetapi performa berkaitan dengan usia, jenis dentisi, resolusi, perangkat, dan karakteristik cohort. Franco et al. (2022) menggunakan cohort usia 6–22,9 tahun; Ciconelle et al. (2023) menunjukkan variasi performa pada lebih dari 200 ribu radiograf dari banyak pusat dan perangkat; Hougaz et al. (2023) serta Park et al. (2024) menunjukkan bahwa penggunaan keluarga EfficientNet sendiri bukan novelty yang memadai. Literatur external validation juga menekankan bahwa performa internal tidak cukup untuk menyimpulkan transportability (Yu et al., 2022).

Gap final dirumuskan secara lokal dan defensible: masih diperlukan bukti empiris mengenai perubahan performa model sex classification OPG antara evaluasi internal dan pengujian lintas dua cohort institusional UB–IIUM, dengan pemisahan pada tingkat pasien, aturan yang mencegah tuning pada data uji eksternal, dan interpretasi yang membedakan domain/site shift dari klaim efek etnis. Proposal tidak mengklaim sebagai studi pertama secara global atau sebagai uji kausal population effect.

# Final Research Questions

1. Bagaimana performa EfficientNet-B4 dan ResNet-50 pada evaluasi internal berbasis patient-level split untuk cohort UB dan IIUM?
2. Bagaimana perubahan performa kedua model ketika dilatih pada satu cohort dan diuji pada cohort lainnya tanpa retraining atau tuning pada data uji eksternal?
3. Karakteristik data dan pola kesalahan apa yang secara deskriptif berasosiasi dengan perbedaan performa internal dan lintas cohort, sejauh metadata tersedia?
4. Pola region salient apa yang tampak pada Grad-CAM untuk prediksi benar dan salah, dan bagaimana pola itu membantu mengeksplorasi failure cases?

# Experimental Design

| Skenario | Pelatihan/validasi | Pengujian | Fungsi |
|---|---|---|---|
| Internal UB | UB, patient-level | Held-out UB | Estimasi performa dalam cohort UB |
| Internal IIUM | IIUM, patient-level | Held-out IIUM | Estimasi performa dalam cohort IIUM |
| Cross-dataset UB→IIUM | UB saja | IIUM yang tidak dipakai untuk tuning | Uji transfer ke cohort lain |
| Cross-dataset IIUM→UB | IIUM saja | UB yang tidak dipakai untuk tuning | Uji transfer arah sebaliknya |

Kedua model digunakan pada split, preprocessing, dan aturan pemilihan checkpoint yang sebanding. Metrik utama yang direncanakan adalah balanced accuracy dan AUROC, dengan sensitivity, specificity, F1-score, accuracy, confusion matrix, serta confidence interval bila ukuran pasien memungkinkan. Perbedaan internal–cross-dataset diringkas sebagai *observed transfer gap*, bukan efek kausal.

# Contribution

Penelitian ini dapat memberikan:

- bukti empiris tentang performa internal dan transfer dua arah antara dua cohort OPG;
- evaluasi yang lebih transparan terhadap risiko domain shift dan keterbatasan generalisasi;
- pembandingan EfficientNet-B4 dengan ResNet-50 dalam kondisi eksperimen yang sama;
- analisis eksploratif error, metadata, dan saliency Grad-CAM.

Penelitian ini tidak dapat mengklaim superioritas universal EfficientNet-B4, efek etnis/biologis yang terisolasi, representasi seluruh populasi Indonesia atau Malaysia, validasi klinis/forensik operasional, identifikasi individu tunggal, atau bukti kausal dari Grad-CAM.

# Major Limitations

- UB dan IIUM berbeda pada institusi dan kemungkinan perangkat, protokol, preprocessing, seleksi pasien, serta distribusi usia/jenis kelamin. Site shift dan population context tidak dapat dipisahkan tanpa metadata dan desain yang lebih terkontrol.
- Validitas leakage-control bergantung pada ketersediaan patient identifier dan pemeriksaan citra berulang/duplikat.
- Ukuran dan ketidakseimbangan cohort belum tersedia, sehingga kelayakan seluruh matriks, bootstrap, dan subgroup analysis belum dapat dipastikan.
- Label jenis kelamin biologis, status dewasa, dan metadata populasi harus diverifikasi; institusi atau negara tidak boleh digunakan sebagai pengganti identitas etnis individual.
- Grad-CAM hanya memberikan visualisasi saliency yang bersifat indikatif dan tidak menggantikan anotasi ROI, occlusion test, atau evaluasi ahli.
- Hasil model tidak sama dengan validitas forensik; penerapan operasional membutuhkan validasi eksternal yang lebih luas dan pengawasan ahli.

# Supervisor Feedback Resolution

Komentar pembimbing mengenai fokus rumusan masalah dijawab dengan memindahkan pusat penelitian dari pertanyaan implementasi (“bagaimana menerapkan EfficientNet-B4”) ke pertanyaan analitik tentang perubahan performa antara evaluasi internal dan pengujian lintas cohort. Judul kerja juga menempatkan “Evaluasi Lintas Cohort” di depan, sementara EfficientNet-B4 tetap disebut karena merupakan model utama yang telah ditetapkan. Rumusan masalah, tujuan, matriks eksperimen, metrik, dan interpretasi kini membentuk satu rangkaian; keberhasilan penelitian tidak bergantung pada EfficientNet-B4 mengalahkan ResNet-50.

# Potential Examiner Questions

1. **Apa sebenarnya yang baru?** — Fokusnya adalah bukti transfer performa pada pasangan cohort UB–IIUM dengan leakage-control dan interpretasi confounder yang eksplisit, bukan kebaruan arsitektur.
2. **Mengapa memakai EfficientNet-B4?** — B4 adalah model utama yang ditetapkan dalam praproposal dan menjadi arsitektur yang diuji; alasan ilmiah utama penelitian tetap berada pada generalisasi.
3. **Mengapa ResNet-50 diperlukan?** — Sebagai baseline CNN mapan untuk menilai apakah pola transfer hanya muncul pada satu arsitektur.
4. **Apakah UB versus IIUM membuktikan perbedaan etnis?** — Tidak. Perbandingan disebut cross-cohort/cross-dataset karena site, device, protokol, dan komposisi data merupakan confounder.
5. **Mengapa split harus patient-level?** — Beberapa citra dari pasien yang sama dapat membuat model mengenali pasien atau kondisi pencitraannya, sehingga image-level split berisiko membesar-besarkan performa.
6. **Apakah external test sama dengan external validation klinis?** — Tidak. Ini pengujian lintas dataset untuk transportability pada dua sumber data, bukan validasi klinis atau kesiapan penggunaan.
7. **Jika ResNet-50 lebih baik, apakah penelitian gagal?** — Tidak. Hasil itu tetap menjawab perbandingan transfer dan menunjukkan bahwa EfficientNet-B4 bukan pemenang universal.
8. **Apakah Grad-CAM membuktikan model memakai anatomi gigi?** — Tidak. Grad-CAM hanya digunakan untuk inspeksi saliency dan failure cases; bukti anatomi/kausal memerlukan validasi tambahan.
9. **Apakah MAE atau age estimation diperlukan?** — Tidak. Task penelitian tetap binary sex classification; age estimation hanya boleh menjadi konteks related work bila relevan.
10. **Apakah data cukup untuk semua eksperimen?** — Belum dapat dipastikan. Jumlah pasien, distribusi label, identifier, dan metadata harus diaudit sebelum matriks final dikunci.

# Remaining Decisions Required From Researcher

- [PERLU DIKONFIRMASI] Jumlah pasien unik dan jumlah citra pada UB serta IIUM.
- [PERLU DIKONFIRMASI] Apakah patient identifier tersedia dan apakah satu pasien dapat memiliki lebih dari satu OPG.
- [PERLU DIKONFIRMASI] Definisi label, status dewasa (misalnya ambang usia), distribusi kelas, dan rentang usia.
- [PERLU DIKONFIRMASI] Kriteria inklusi/eksklusi, penanganan citra dengan artefak, kehilangan gigi, implan, lesi, atau restorasi.
- [PERLU DIKONFIRMASI] Device/manufacturer, protokol akuisisi, resolusi, format, kompresi, dan preprocessing asal pada tiap site.
- [PERLU DIKONFIRMASI] Apakah metadata populasi/etnis individual tersedia; jika tidak, jangan memakai klaim efek etnis.
- [PERLU DIKONFIRMASI] Status etik, izin penggunaan, anonimisasi, dan penyimpanan data.
- [PERLU DIKONFIRMASI] Proporsi split, jumlah repeated runs, seed, sumber pretrained weights, framework, optimizer, learning rate, batch size, epoch, scheduler, dan early stopping.
- [PERLU DIKONFIRMASI] Metrik utama final setelah distribusi kelas dan ukuran cohort diketahui.
- [PERLU DIKONFIRMASI] Persetujuan pembimbing atas judul kerja dan penggunaan ResNet-50 sebagai baseline.

# Readiness Score

**78/100.** Framing ilmiah, research gap, rumusan masalah, matriks eksperimen, kontrol leakage, dan batas klaim sudah cukup kuat untuk dibawa ke diskusi pembimbing. Skor belum lebih tinggi karena fakta inti dataset, patient-level structure, etik, konfigurasi pelatihan, dan feasibility ukuran cohort belum terverifikasi. Proposal tidak seharusnya dianggap siap eksekusi sebelum keputusan `[PERLU DIKONFIRMASI]` tersebut diselesaikan.

# Key References Supporting the Framing

- Ciconelle et al. (2023). *Journal of Forensic Sciences*, 68(6), 2057–2064. https://doi.org/10.1111/1556-4029.15376
- Franco et al. (2022). *Scientific Reports*, 12, 17230. https://doi.org/10.1038/s41598-022-21294-1
- Hougaz et al. (2023). *Anais do XXIII SBCAS*, 115–125. https://doi.org/10.5753/sbcas.2023.229563
- Park et al. (2024). *International Journal of Legal Medicine*, 138(4), 1741–1757. https://doi.org/10.1007/s00414-024-03204-4
- Selvaraju et al. (2017). *Proceedings of ICCV*, 618–626. https://doi.org/10.1109/ICCV.2017.74
- Yu et al. (2022). *Radiology: Artificial Intelligence*, 4(3), e210064. https://doi.org/10.1148/ryai.210064
