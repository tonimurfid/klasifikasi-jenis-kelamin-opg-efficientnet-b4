# BAB 4 PERANCANGAN

> **Status draf kerja, 20 September 2026.** Bab ini disusun sebelum keputusan dosen pembimbing atas dataset. Kegiatan QC, eksklusi, pembagian data, dan pembekuan dataset **ditunda**; tidak ada angka dataset final atau hasil eksperimen yang dinyatakan dalam bab ini. **[MENUNGGU DOSPEM]** menandai keputusan data/etik dan perubahan desain yang memerlukan persetujuan pembimbing; **[PERLU DIKUNCI]** menandai rincian protokol yang belum disahkan sebelum eksperimen. Empat skenario tanpa model gabungan adalah **desain kerja untuk draf ini, belum perubahan proposal yang disetujui pembimbing**: model FKG UB dan IIUM direncanakan dilatih terpisah, dengan baseline, *hyperparameter tuning*, dan beberapa *random seed*, lalu diuji pada dua skenario internal dan dua lintas sumber.

> **Gerbang otorisasi desain dan data—belum terpenuhi.** Proposal Fatoni pada Bab I–III masih mencampur angka data mentah dan *cleaned*, menyatakan satu citra mewakili satu pasien, serta memuat model/pengujian gabungan pada sebagian uraian, walaupun tabel pengukurannya berisi empat skenario. **Tidak boleh ada pelatihan, tuning, atau pengujian E1–E4 sampai pembimbing menyetujui perubahan desain proposal menjadi empat skenario tanpa model gabungan DAN gerbang QC, de-identifikasi, izin penelitian, serta manifest final pada Bagian 4.1 terpenuhi.** Keduanya merupakan syarat terpisah; terpenuhinya salah satu tidak menggantikan yang lain. Bab IV ini **belum dapat dinyatakan konsisten dengan naskah skripsi secara keseluruhan**. Sebelum naskah final, Bab I–III, tabel, gambar, rumusan masalah, unit observasi, dan rujukan angka harus direkonsiliasi dengan persetujuan pembimbing dan satu manifest final berversi; angka proposal tidak boleh disalin sebagai hasil QC final. **[MENUNGGU DOSPEM]**

Bab ini menguraikan rancangan sistem klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa menggunakan EfficientNet-B4. Uraian metodologi pada Bab 3 menjelaskan apa yang akan dilakukan dan mengapa, sedangkan Bab 4 merumuskan alur data, masukan dan keluaran komponen, rancangan model, aturan pemilihan konfigurasi, serta matriks pengujian. Rancangan ini **belum merupakan protokol siap dijalankan** selama keputusan yang ditandai masih terbuka. Implementasi perangkat lunak dan hasil eksperimen ditempatkan pada Bab 5 dan Bab 6.

Rancangan difokuskan pada dua sumber institusional, yaitu Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Keduanya diperlakukan sebagai sumber data yang dapat memiliki karakteristik akuisisi, komposisi subjek, dan kualitas citra berbeda. Perbedaan performa antara pengujian internal dan lintas sumber akan dideskripsikan sebagai perubahan performa teramati; rancangan ini tidak dapat mengisolasi pengaruh etnis, populasi biologis, perangkat, atau institusi sebagai sebab tunggal. Grad-CAM ditambahkan untuk meninjau lokasi aktivasi model secara kualitatif, bukan untuk membuktikan secara definitif dasar biologis suatu prediksi.

## 4.1 Perancangan Data Penelitian

### 4.1.1 Sumber, unit observasi, dan label

Data penelitian berupa citra radiograf panoramik gigi atau *orthopantomogram* (OPG) dari subjek dengan usia **lebih dari atau sama dengan 18,0 tahun**, sehingga subjek tepat berusia 18,0 tahun tetap termasuk. Setiap baris metadata merepresentasikan satu citra dan memerlukan pengenal anonim, asal sumber, label jenis kelamin yang tercatat pada data asal, informasi usia untuk pemeriksaan inklusi, serta pengenal kelompok subjek yang dapat dipertanggungjawabkan. Label digunakan sebagai target klasifikasi biner perempuan dan laki-laki sesuai metadata sumber; model tidak menaksir identitas individu atau identitas gender. Asal, definisi, cara pencatatan, dan pemetaan label di FKG UB dan IIUM harus dibandingkan sebelum kedua sumber diperlakukan sebagai tugas klasifikasi yang setara; ketidakcocokan atau label ambigu tidak dipetakan secara paksa. **[MENUNGGU DOSPEM: verifikasi provenance dan keterbandingan label]** Satu citra tidak otomatis berarti satu pasien unik, sebab lebih dari satu citra dapat tergolong dalam satu kelompok subjek yang sama.

FKG UB dan IIUM menjadi dua sumber yang masing-masing dipakai untuk membentuk model sumber tunggal. Salinan administratif yang menyatukan kedua sumber dapat dipakai untuk inventaris atau pemeriksaan konsistensi metadata, tetapi **tidak** digunakan untuk membentuk model ketiga maupun skenario pengujian gabungan. Pembedaan ini penting karena model yang dilatih pada kedua sumber sekaligus telah memperoleh paparan terhadap keduanya, sehingga tidak dapat diperlakukan sama dengan uji lintas sumber yang targetnya tidak dilihat saat pelatihan. Jumlah citra, kelompok subjek, dan komposisi label yang akan dilaporkan pada naskah final harus berasal dari manifest yang telah disetujui setelah keputusan QC manusia.

**Tabel 4.1 Karakteristik data yang akan diisi setelah penetapan dataset**

| Sumber | Citra final | Kelompok subjek | Perempuan | Laki-laki | Rentang usia (tahun) | Status |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| FKG UB | [MENUNGGU DOSPEM] | [MENUNGGU DOSPEM] | [MENUNGGU DOSPEM] | [MENUNGGU DOSPEM] | [MENUNGGU DOSPEM] | QC belum diputuskan |
| IIUM | [MENUNGGU DOSPEM] | [MENUNGGU DOSPEM] | [MENUNGGU DOSPEM] | [MENUNGGU DOSPEM] | [MENUNGGU DOSPEM] | QC belum diputuskan |

Tabel 4.1 sengaja belum memuat angka dari dataset kerja saat ini agar angka tersebut tidak terbaca sebagai ukuran sampel final. Saat keputusan pembimbing tersedia, tabel harus diisi dari satu manifest yang berversi dan dapat ditelusuri. Jumlah perempuan dan laki-laki harus menjumlah ke citra final pada tiap sumber; jumlah kelompok subjek dilaporkan tersendiri karena unit pengelompokan dan unit citra berbeda. Usia hanya ditampilkan secara agregat dalam naskah; tanggal lahir dan tanggal pengambilan individual tidak dimasukkan ke dokumen publik.

### 4.1.2 Aturan kelayakan dan pembekuan data

Kelayakan citra ditetapkan sebelum pelatihan berdasarkan usia, provenance label, format OPG, keterbacaan berkas, duplikasi, izin penelitian, dan keputusan akhir atas kasus QC. Usia dihitung dari tanggal yang sah bila tersedia dan diizinkan, dengan aturan presisi serta satuan yang dicatat; angka usia yang dibulatkan atau tidak cukup presisi di sekitar batas 18,0 tahun **tidak** dinaikkan menjadi memenuhi syarat melalui asumsi. Bila usia tepat 18,0 tahun dapat dipastikan, citra memenuhi kriteria usia; bila tidak dapat dipastikan, kasus ditahan untuk penilaian manusia. Variasi dental dewasa yang umum, seperti gigi hilang sebagian, tambalan, mahkota, atau implan biasa, tidak otomatis menjadi alasan eksklusi. Citra yang ditandai pemeriksaan AI atau anotasi mahasiswa hanya **kandidat peninjauan**, bukan putusan otomatis. Aturan inklusi tidak boleh berubah akibat prediksi model, dan citra sumber tidak dihapus untuk menyesuaikan hasil eksperimen.

Pembimbing harus menetapkan penelaah manusia yang berwenang dan kompetensinya, serta siapa adjudikator akhir, sebelum QC dimulai. Jumlah penelaah dan formulir penilaian masih **[MENUNGGU DOSPEM]**. Bila penelaah tidak sepakat atau bukti usia, label, identitas, maupun kualitas citra tidak memadai, kasus berstatus *ditahan*; adjudikator yang ditunjuk pembimbing mencatat keputusan serta alasannya. Bila bukti usia/label atau otorisasi tetap tidak dapat ditegakkan, kasus tidak masuk manifest yang boleh dipakai. Peneliti tidak menyamakan label AI dengan putusan klinis. Tidak ada citra yang masuk pelatihan sebelum de-identifikasi diperiksa, izin penggunaan untuk penelitian kedua sumber dikonfirmasi, dan batas izin publikasi contoh citra dipisahkan dari izin pelatihan. **[MENUNGGU DOSPEM]**

Sesudah keputusan manusia tersedia, manifest berversi dirancang mencatat ID citra anonim, sumber dan hash berkas, provenance serta pemetaan label, dasar dan presisi verifikasi usia tanpa mengekspos tanggal individual, `subject_group_id` atau komponen keterkaitan, status inklusi/karantina/eksklusi, alasan dan penelaah/adjudikator keputusan, versi aturan QC, serta riwayat perubahan dan persetujuan. Setiap revisi menghasilkan versi baru; versi lama tidak ditimpa. Daftar final baru dibekukan setelah kasus tertahan selesai dan otorisasi penelitian terverifikasi. `subject_group_id` dari metadata merupakan pengelompokan konservatif, bukan nomor pasien otoritatif; keterkaitan yang luput tetap dilaporkan sebagai keterbatasan. Seluruh kegiatan QC dan pembekuan ini masih **[MENUNGGU DOSPEM]** dan tidak dilakukan saat penyusunan draf.

## 4.2 Perancangan Alur Sistem

Gambar 4.1 memperlihatkan alur **bersyarat** setelah gerbang QC dan otorisasi terpenuhi. Audit keterkaitan dilakukan pada kedua sumber bersama-sama sebelum pembagian data; sesudah itu pelatihan dan validasi tetap terpisah per sumber. Setiap *checkpoint* sumber yang terpilih diterapkan pada data uji internal dan lintas sumber tanpa pelatihan ulang, hanya setelah seluruh protokol kedua sumber dibekukan secara global. Perbedaan performa antar-skenario bersifat deskriptif, bukan atribusi kausal pada satu faktor sumber.

```mermaid
flowchart TD
    A[QC manusia, izin, manifest final] --> B[Audit keterkaitan dua sumber]
    B --> C[Split komponen bersama; subset per sumber]
    C --> C1[FKG UB: train / validasi / test]
    C --> C2[IIUM: train / validasi / test]
    C1 --> D1[Praproses; augmentasi hanya train FKG UB]
    C2 --> D2[Praproses; augmentasi hanya train IIUM]
    D1 --> E1[EfficientNet-B4 FKG UB: baseline dan tuned]
    D2 --> E2[EfficientNet-B4 IIUM: baseline dan tuned]
    E1 --> F1[Checkpoint terpilih dari validasi FKG UB]
    E2 --> F2[Checkpoint terpilih dari validasi IIUM]
    F1 --> G[Pembekuan global kedua pipeline dan rencana analisis]
    F2 --> G
    G --> G1[Uji FKG UB dan uji IIUM]
    G --> G2[Uji IIUM dan uji FKG UB]
    G1 --> H[Metrik, pola kesalahan, dan Grad-CAM]
    G2 --> H
```

**Gambar 4.1 Alur perancangan pelatihan dan pengujian dua sumber**

Pada alur tersebut, satu masukan model adalah tensor citra tiga kanal berukuran 380 × 380 piksel dan satu keluaran model adalah *logit* untuk kelas positif. Data validasi dipakai untuk memilih konfigurasi serta *checkpoint*, sedangkan data uji dipakai hanya setelah semua keputusan pemilihan dikunci. Logit diubah menjadi probabilitas melalui sigmoid pada tahap inferensi; keputusan kelas dihasilkan dengan ambang yang ditetapkan sebelum pengujian. Keluaran lengkap sebuah sampel uji mencakup pengenal anonim, sumber, label acuan, skor probabilitas, prediksi kelas, dan status prediksi benar/salah. Informasi tersebut menjadi dasar evaluasi kuantitatif dan pemilihan kasus untuk Grad-CAM.

## 4.3 Perancangan Praproses dan Pembagian Data

### 4.3.1 Transformasi citra

Radiograf panoramik dari dua institusi dapat berbeda dalam rasio aspek, dimensi piksel, tingkat kecerahan, dan representasi kanal. Rancangan praproses dimulai dengan pemeriksaan orientasi serta area citra yang sah, kemudian menggunakan *padding* simetris bila diperlukan agar perubahan ukuran tidak merusak perbandingan bentuk rahang secara berlebihan. Citra diubah menjadi 380 × 380 piksel sesuai rancangan masukan EfficientNet-B4 pada proposal. Jika citra asal bersifat *grayscale*, kanal intensitas direplikasi menjadi tiga kanal untuk memenuhi bentuk masukan bobot pralatih; normalisasi mengikuti statistik bobot yang dipilih. Sebelum pengujian, contoh hasil transformasi dari **kedua** sumber harus diperiksa langsung untuk memastikan arkus gigi, maksila, dan mandibula tetap tampak serta tidak terpotong atau terdistorsi oleh penyesuaian persegi. Urutan, interpolasi, warna *padding*, dan aturan pemotongan tepi harus sama untuk seluruh sumber pada validasi dan pengujian; rinciannya **[PERLU DIKUNCI]** dan kelak dicatat pada Bab 5.

**Tabel 4.2 Rancangan transformasi menurut subset**

| Langkah | Data pelatihan | Data validasi dan uji | Keterangan |
| --- | --- | --- | --- |
| Pemeriksaan orientasi dan kelayakan file | Ya | Ya | Mengikuti manifest final |
| Penyesuaian area/padding dan resize 380 × 380 | Ya | Ya | Aturan deterministik yang sama |
| Replikasi kanal dan normalisasi | Ya | Ya | Sesuai bobot pralatih yang dikunci |
| Rotasi/translasi serta kecerahan/kontras ringan | Direncanakan | Tidak | Rentang dan peluang [PERLU DIKUNCI] |

Augmentasi ringan dibatasi pada data pelatihan karena tujuannya menambah variasi yang mungkin muncul saat akuisisi tanpa mengubah struktur anatomi secara tidak wajar. Rotasi dan translasi yang terlalu besar, *flip* tanpa mempertimbangkan penanda kiri–kanan, atau perubahan kontras ekstrem dapat menciptakan citra yang tidak mewakili OPG klinis. Oleh karena itu, jenis, rentang, dan peluang augmentasi harus ditentukan sebelum melihat hasil data uji serta digunakan secara konsisten pada baseline dan model hasil tuning, kecuali bila augmentasi secara eksplisit dimasukkan ke ruang tuning. Bagian transformasi ini masih merupakan rancangan; tidak ada citra sumber yang diproses atau ditulis ulang untuk penyusunan draf bab ini.

Sebagai pemeriksaan *shortcut* **langsung sebelum pelatihan/pengujian**, penelaah memeriksa ada tidaknya teks label kelas, identitas pasien, penanda institusi/perangkat, bingkai, atau tepi khas sumber yang dapat menjadi petunjuk nonanatomi. Pemeriksaan dilakukan menurut daftar periksa yang sama pada kedua sumber tanpa menggunakan prediksi atau skor uji. Aturan penutupan area (*masking*) yang konsisten atau eksklusi hanya boleh dipilih setelah penelaahan manusia, izin, dan pemeriksaan bahwa anatomi yang diperlukan tetap utuh; area, alasan, cakupan, dan versi aturan harus dicatat sebelum split dan diterapkan identik pada subset yang relevan. Jika petunjuk tidak dapat dihilangkan tanpa merusak anatomi atau anonimisasi gagal, citra/komponen terkait ditahan, bukan diam-diam dipakai. Ambang dan contoh aturan rinci masih **[MENUNGGU DOSPEM; PERLU DIKUNCI]**. Grad-CAM kelak hanya pelengkap, bukan pengganti audit langsung ini.

### 4.3.2 Pembagian berkelompok

Data tiap sumber direncanakan dibagi dengan target sekitar 70% pelatihan, 15% validasi, dan 15% pengujian, sesuai Bab 3 proposal. **Sebelum split kedua sumber**, semua kandidat citra yang diizinkan diaudit bersama melalui ID/metadata yang sah, hash identik, dan kriteria kemiripan visual yang ditetapkan sebelumnya. Hubungan yang terkonfirmasi membentuk komponen keterkaitan transitif lintas sumber: setiap citra dalam satu komponen wajib menerima penugasan subset global yang sama, walaupun sumbernya berbeda. Kecocokan yang meragukan, identitas atau label yang bertentangan, dan komponen yang tidak dapat ditempatkan tanpa melanggar pemisahan train/validasi/test masuk **karantina seluruh komponen** sampai adjudikasi manusia; jika tidak terselesaikan, komponen tidak dipakai, dengan alasan tercatat. Tidak ada pemecahan komponen atau pengecualian diam-diam demi memenuhi proporsi split. Aturan kecocokan, ambang kemiripan, dan kewenangan adjudikasi masih **[MENUNGGU DOSPEM; PERLU DIKUNCI]**.

Sesudah audit tersebut, pembagian berkelompok dilakukan dengan upaya mempertahankan distribusi label per sumber. Pemisahan komponen didahulukan daripada persentase tepat, sehingga komposisi akhir dapat bergeser dari 70/15/15. Bila jumlah kasus/grup yang tersisa tidak memungkinkan validasi dan pengujian yang bermakna di kedua sumber, penelitian tidak memaksakan split; rancangan dikembalikan kepada pembimbing sebelum pelatihan.

Satu *split seed* tetap—nilai 42 tercantum pada proposal—direncanakan untuk manifest split, sedangkan seed pelatihan mengubah komponen acak pelatihan, **bukan** data uji. Sebelum manifest dipakai, pemeriksaan otomatis harus membuktikan bahwa tidak ada komponen terkait, ID, atau hash yang melintasi subset secara global, termasuk pasangan FKG UB–IIUM; kegagalan pemeriksaan menghentikan pipeline dan mengarantina komponen terkait untuk adjudikasi. Audit ini tidak menjamin semua hubungan subjek terdeteksi. Jumlah citra dan grup per sumber×subset×label serta hash/versi manifest baru dilaporkan setelah keputusan QC manusia. **[MENUNGGU DOSPEM]**

### 4.3.3 Isolasi sumber target

Untuk model FKG UB, hanya FKG UB train dan validasi yang digunakan saat pembaruan parameter, pencarian *hyperparameter*, pemilihan *checkpoint*, dan penentuan ambang apabila ambang dikalibrasi. IIUM test baru dipakai pada evaluasi lintas sumber model tersebut. Aturan simetris berlaku untuk model IIUM, yang dikembangkan pada IIUM train/validasi dan diuji pada FKG UB test. Penggunaan subset uji lintas sumber yang sama dengan subset uji internal model lain tidak membuat model sumber tunggal melihat data targetnya, tetapi seluruh keputusan proyek harus dibuat sebelum meninjau skor uji agar hasil pengujian tidak memengaruhi desain eksperimen berikutnya.

## 4.4 Perancangan Arsitektur EfficientNet-B4

### 4.4.1 Backbone dan kepala klasifikasi

EfficientNet-B4 digunakan sebagai *backbone* ekstraksi fitur, dengan bobot pralatih pada ImageNet sebagai titik awal *transfer learning*. Keluarga EfficientNet menggunakan *compound scaling* untuk menyeimbangkan kedalaman, lebar, dan resolusi jaringan (Tan dan Le, 2019). Pada penelitian ini, lapisan klasifikasi bawaan untuk kelas ImageNet diganti dengan kepala klasifikasi biner yang menghasilkan satu *logit*. Seluruh *backbone* direncanakan untuk dapat di-*fine-tune*, sedangkan konfigurasi pembekuan sementara lapisan—jika akhirnya dipakai—harus dicatat sebagai keputusan eksperimen, bukan diasumsikan dari istilah *transfer learning* saja.

```mermaid
flowchart LR
    I[OPG 3 × 380 × 380] --> B[Backbone EfficientNet-B4 pralatih]
    B --> P[Representasi fitur / pooling akhir]
    P --> C[Kepala klasifikasi biner]
    C --> Z[Satu logit z]
    Z --> L[BCE dengan logits saat pelatihan]
    Z --> S[Sigmoid dan ambang saat inferensi]
```

**Gambar 4.2 Rancangan arsitektur klasifikasi biner**

Gambar 4.2 menunjukkan komponen yang relevan untuk tugas penelitian tanpa menyalin seluruh lapisan internal EfficientNet-B4. Bentuk dan nama modul akhir, pustaka beserta versinya, identitas serta versi bobot pralatih, dan transformasi yang benar-benar digunakan **belum dipastikan**; semuanya harus dipin setelah implementasi dan dicatat pada Bab 5 serta log eksperimen. Statistik normalisasi harus sesuai bobot yang akhirnya dipilih. Penyesuaian *padding* OPG merupakan pilihan penelitian tersendiri, bukan otomatis sama dengan transformasi klasifikasi ImageNet bawaan.

### 4.4.2 Keluaran biner dan fungsi loss

Untuk konsistensi dengan Bab 2, label laki-laki dirancang sebagai kelas positif $y=1$ dan perempuan sebagai $y=0$. Pemilihan tersebut hanya konvensi pengodean dan tidak menyatakan tingkat kepentingan klinis suatu kelas. Jika $f_{\theta}(x_i)$ adalah keluaran model untuk citra $x_i$, maka *logit* dan probabilitas prediksi kelas positif dinyatakan sebagai $z_i=f_{\theta}(x_i)$ dan $p_i=\sigma(z_i)=1/(1+e^{-z_i})$. Prediksi kelas diperoleh dengan membandingkan $p_i$ dengan ambang $\tau$ yang diputuskan dari protokol pengembangan, bukan dari data uji.

Fungsi objektif biner secara matematis adalah *binary cross-entropy* (BCE), yaitu

$$
\mathcal{L}_{\mathrm{BCE}}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(p_i)+(1-y_i)\log(1-p_i)\right].
$$

Dalam implementasi PyTorch, rancangan yang disarankan adalah menghitung `BCEWithLogitsLoss` langsung dari $z_i$ dan label $y_i$, lalu menerapkan sigmoid hanya saat diperlukan untuk interpretasi probabilitas dan metrik. Modul tersebut menggabungkan sigmoid dan BCE dalam perhitungan yang lebih stabil secara numerik dibandingkan menerapkannya sebagai dua operasi terpisah (PyTorch, dokumentasi `BCEWithLogitsLoss`). Rancangan ini tetap sejalan dengan penjelasan konseptual BCE pada Bab 2 dan proposal, tetapi Bab 3 perlu disunting agar bentuk keluaran, nama fungsi yang diimplementasikan, serta tahap sigmoid dinyatakan konsisten. Tidak ada pembobotan kelas atau resampling pada rancangan dasar, sesuai batasan proposal yang perlu dirumuskan dengan lebih presisi.

## 4.5 Perancangan Pelatihan, Tuning, dan Pemilihan Model

### 4.5.1 Konfigurasi dasar

Dua keluarga model direncanakan: model yang dikembangkan dari FKG UB dan model yang dikembangkan dari IIUM. Di setiap sumber terdapat konfigurasi **baseline** dan konfigurasi hasil *hyperparameter tuning*. Definisi label, arsitektur inti, transformasi deterministik, manifest split, dan data uji harus dipertahankan sama untuk perbandingan baseline–tuned; hanya komponen yang didaftarkan dalam ruang pencarian boleh berbeda. Proposal menyebut optimizer Adam dengan *learning rate* awal $1\times10^{-4}$; ini adalah titik acuan baseline yang masih harus dituangkan bersama parameter lain dalam protokol final. *Batch size*, jumlah epoch maksimum, *weight decay*, *dropout* kepala, aturan *early stopping*, dan *scheduler* bukan fakta pelaksanaan. Seluruhnya **[PERLU DIKUNCI]** sebelum pencarian dimulai.

**Tabel 4.3 Parameter yang harus dikunci sebelum eksperimen**

| Komponen | Baseline rancangan | Ruang tuning/rincian yang belum dikunci |
| --- | --- | --- |
| Backbone dan bobot | EfficientNet-B4, bobot ImageNet | Versi bobot/pustaka [PERLU DIKUNCI] |
| Kepala klasifikasi | Satu logit biner | Struktur/dropout [PERLU DIKUNCI] |
| Loss | BCE tanpa pembobotan | Tetap sama pada baseline dan tuned |
| Optimizer | Adam | Parameter optimizer yang ikut dicari [PERLU DIKUNCI] |
| Learning rate | $1\times10^{-4}$ sebagaimana proposal | Kandidat/rentang [PERLU DIKUNCI] |
| Batch size, epoch, patience, scheduler | [PERLU DIKUNCI] | Kandidat, batas komputasi, dan kebijakan terminasi [PERLU DIKUNCI] |
| Split | Komponen keterkaitan lintas sumber terpisah; target 70/15/15; seed 42 dari proposal | Manifest final [MENUNGGU DOSPEM] |
| Seed pencarian dan pelatihan final | Beberapa seed; tiga run final per konfigurasi sesuai proposal | Nilai, urutan, dan kemungkinan pemakaian ulang seed [PERLU DIKUNCI] |
| Seleksi dan inferensi | Metrik validasi, *checkpoint*, ambang | Aturan pemecah seri/kalibrasi [PERLU DIKUNCI] |

### 4.5.2 Pencarian hyperparameter tanpa menggunakan data uji

Pencarian *hyperparameter* dilakukan terpisah pada FKG UB dan IIUM, masing-masing hanya dengan train/validasi sumbernya. Urutan protokol yang harus dibekukan ialah: (1) menyetujui manifest, aturan praproses, dan baseline lengkap; (2) menetapkan kandidat beserta urutan/algoritme pencarian, anggaran percobaan dan komputasi yang sebanding per sumber, daftar seed pencarian, metrik serta ambang validasi untuk seleksi, aturan pemecah seri, dan kebijakan kegagalan; (3) menjalankan kandidat pada train dan menilai *checkpoint* pada validasi sumber dengan aturan identik; (4) memilih konfigurasi dari ringkasan validasi yang telah ditetapkan, bukan satu seed yang kebetulan terbaik; lalu (5) membekukan konfigurasi sebelum run final dan sebelum pengujian. Kandidat yang mungkin mencakup *learning rate*, *weight decay*, atau kapasitas kepala, tetapi nilai/rentang, apakah augmentasi ikut dicari, dan jumlah trial semuanya **[PERLU DIKUNCI]**. Baseline juga mengikuti anggaran epoch dan kriteria *checkpoint* yang dinyatakan jelas, sehingga perbandingan tidak diam-diam menguntungkan satu konfigurasi.

Setiap kandidat menggunakan daftar seed pencarian yang sama dan urutan yang dicatat; apakah daftar itu berbeda dari tiga seed run final ditetapkan di muka. Hasil setiap kandidat diringkas menurut aturan agregasi validasi yang sama **[PERLU DIKUNCI]**. Bila *balanced accuracy* dipilih untuk seleksi, definisi metrik, penanganan nilai tak terdefinisi, dan ambang harus tetap selama pencarian. Gagal teknis dibedakan dari hasil validasi yang rendah: sebab dan sumber daya yang dipakai dicatat; percobaan yang gagal hanya dapat diulang dengan konfigurasi/seed yang sama menurut batas ulang pra-tetap, sedangkan kegagalan permanen mengikuti aturan kandidat berikutnya atau penghentian yang sudah didaftarkan, **bukan** diganti selektif setelah melihat skor. Anggaran, batas ulang, dan aturan kandidat tidak valid masih **[PERLU DIKUNCI]**. Data uji tidak digunakan untuk menyeleksi kandidat, epoch, augmentasi, ambang, atau keputusan mengulang run.

Penggunaan satu set validasi untuk tuning, pemilihan epoch/*checkpoint*, dan kemungkinan kalibrasi ambang dapat membuat estimasi validasi optimistis. Sebelum pencarian harus diputuskan apakah tersedia pemisahan pengembangan untuk kalibrasi atau prosedur lain yang layak; jika tidak, keterbatasan seleksi berulang pada validasi dinyatakan eksplisit dan data uji tetap hanya dibuka sekali setelah pembekuan global. Tidak ada klaim bahwa tuning menjamin peningkatan pada sumber lain.

### 4.5.3 Replikasi seed dan checkpoint

Proposal merencanakan tiga *random seed* untuk menilai variasi pelatihan. Satu manifest split tetap dipakai untuk semua run final; tiga nilai seed pelatihan yang sama dipasangkan antara baseline dan tuned pada kedua sumber. Nilai spesifik, urutan, dan kebijakan seed pencarian masih **[PERLU DIKUNCI]**. Penyelarasan seed memudahkan perbandingan berpasangan tetapi tidak menjamin hasil identik lintas GPU; versi perangkat lunak, identitas bobot, pengaturan determinisme, dan perangkat keras harus direkam setelah implementasi.

Setiap run menyimpan *checkpoint* yang dipilih menurut metrik validasi, minimum epoch, *patience*, dan pemecah seri yang dibekukan; jika ambang dikalibrasi, aturan dan subset validasinya juga dibekukan sebelum tes. Satu *checkpoint* dan satu ambang per run digunakan untuk kedua skenario uji yang bersesuaian. Pada Bab 6, semua seed, rerata, dan simpangan baku dilaporkan; hanya menampilkan seed terbaik akan mengaburkan variasi. Dengan dua sumber, dua konfigurasi final, dan tiga seed, rancangan menghasilkan **12 run pelatihan final** di luar pencarian *hyperparameter*. Ini hitungan rancangan, bukan run yang telah dilakukan.

## 4.6 Perancangan Skenario Pengujian

Empat skenario pada Tabel 4.4 membandingkan performa model pada sumber pengembangan sendiri dan pada sumber lain. E1 dan E3 merupakan pengujian internal, sedangkan E2 dan E4 lintas sumber tanpa pelatihan ulang, penyesuaian normalisasi menggunakan data target, atau pemilihan ambang berdasarkan label target. **Sebelum satu pun E1–E4 dibuka**, selain persetujuan desain dan gerbang data pada pembuka bab, harus ada satu pembekuan global yang mencakup kedua manifest/split, keputusan QC dan *shortcut*, pemetaan label, seluruh praproses, konfigurasi baseline dan tuned, daftar seed, seluruh *checkpoint* dan ambang, matriks skenario, **perbandingan atau inferensi primer (atau keputusan bahwa semua perbandingan deskriptif)**, metrik, aturan nilai tak terdefinisi, interval ketidakpastian, serta pemilihan Grad-CAM. Identitas versi dan waktu pembekuan dicatat. Pengujian E1 tidak boleh dipakai untuk mengubah pipeline IIUM sebelum E2–E4, atau sebaliknya. **[MENUNGGU DOSPEM; PERLU DIKUNCI]**

**Tabel 4.4 Matriks pengujian model**

| ID | Sumber pelatihan dan validasi | Data uji | Jenis evaluasi |
| --- | --- | --- | --- |
| E1 | FKG UB | FKG UB test | Internal FKG UB |
| E2 | FKG UB | IIUM test | Lintas sumber FKG UB → IIUM |
| E3 | IIUM | IIUM test | Internal IIUM |
| E4 | IIUM | FKG UB test | Lintas sumber IIUM → FKG UB |

Tabel 4.4 tidak mencantumkan data gabungan karena desain kerja ini membatasi eksperimen pada model sumber tunggal, **menunggu persetujuan pembimbing**. Untuk setiap baris, naskah hasil melaporkan jumlah citra, kelompok subjek, dan dukungan setiap kelas uji. Satu *checkpoint* sumber dipakai pada pasangan internal–lintas sumber yang bersesuaian; jika E1 dan E2 berasal dari *checkpoint* berbeda, selisihnya bukan perbandingan sumber uji pada model yang sama. Matriks ini menghasilkan 24 baris hasil tingkat seed untuk dua konfigurasi dan tiga seed, sebelum diringkas di Bab 6. Setiap perubahan protokol setelah salah satu tes dibuka diberi versi baru dan hasil selanjutnya diberi label **eksploratori**; klaim konfirmatori memerlukan himpunan uji baru yang benar-benar belum disentuh. Bila himpunan baru tidak tersedia, keterbatasan itu dilaporkan, bukan mengulang tes lama seolah-olah masih independen.

## 4.7 Perancangan Evaluasi Kuantitatif

### 4.7.1 Metrik dan kelas positif

Kelas laki-laki digunakan sebagai kelas positif dalam perhitungan biner, mengikuti pengodean label pada Bab 2 versi kerja; performa kelas perempuan tetap dilaporkan melalui nilai per kelas dan *confusion matrix*. Metrik utama yang **diusulkan** adalah *balanced accuracy* karena distribusi dua label berbeda dan Bab 3 telah menyebut metrik ini pada tahap pengujian. Jika keputusan pembimbing mengubah metrik utama, definisi dan tabel pada Bab II–IV harus diperbarui bersamaan sebelum tes. Dengan $TP$, $TN$, $FP$, dan $FN$ sebagaimana didefinisikan pada Bab 2, *balanced accuracy* dihitung sebagai rerata *sensitivity* dan *specificity*:

$$
BA=\frac{1}{2}\left(\frac{TP}{TP+FN}+\frac{TN}{TN+FP}\right).
$$

**Perbandingan primer belum diputuskan**, terpisah dari pilihan metrik. Pilihan yang harus dipertimbangkan meliputi selisih BA internal baseline–tuned, *transfer gap*, selisih BA lintas sumber tuned–baseline, atau penetapan bahwa seluruh perbandingan hanya deskriptif. Sebelum **pengujian E1–E4 apa pun**, protokol harus memilih dan mendefinisikan perbandingan/inferensi primer (atau menyatakan tidak ada inferensi primer), arah selisih, sumber dan seed yang diagregasi, serta penanganan beberapa perbandingan bila lebih dari satu dijadikan primer. Hasil uji tidak boleh menentukan pilihan ini. **[PERLU DIKUNCI]**

Selain metrik utama, setiap skenario dirancang melaporkan *accuracy*, *precision*, *recall/sensitivity*, *specificity*, F1-*score*, AUC-ROC, dan matriks kebingungan, disertai jumlah citra/grup, dukungan (*support*) tiap kelas sebenarnya, serta jumlah prediksi per kelas. AUC-ROC dihitung dari skor kontinu, sedangkan metrik berbasis prediksi kelas memakai ambang $\tau$ yang ditetapkan sebelum pengujian. Ambang tetap 0,5 merupakan salah satu rancangan dasar; bila dikalibrasi, aturan dan data kalibrasi hanya berasal dari validasi sumber. Pilihan final **[PERLU DIKUNCI]**.

Nilai dengan penyebut nol dilaporkan **tidak terdefinisi (NA)** beserta penyebabnya, bukan diberi nol secara diam-diam: *precision* kelas positif bila $TP+FP=0$, *sensitivity* bila $TP+FN=0$, dan *specificity* bila $TN+FP=0$. F1 dihitung langsung sebagai $2TP/(2TP+FP+FN)$ dan NA hanya bila penyebutnya nol; dengan demikian F1 dapat bernilai nol meskipun *precision* NA, asalkan penyebut F1 positif. *Balanced accuracy* tidak terdefinisi bila salah satu dari *sensitivity* atau *specificity* tidak terdefinisi; AUC-ROC tidak terdefinisi bila data uji hanya memuat satu kelas; *accuracy* tidak terdefinisi bila subset kosong. Aturan simetris berlaku untuk metrik kelas perempuan ketika kelas itu dijadikan positif dalam pelaporan per kelas. Perbandingan yang melibatkan metrik NA tidak dipaksakan menjadi selisih numerik. Sebelum tes, perlu dikunci apakah akan ada metrik agregat tambahan dan bagaimana NA tampil dalam tabel. **[PERLU DIKUNCI]**

### 4.7.2 Selisih performa dan ketidakpastian

Perubahan performa lintas sumber diringkas sebagai *transfer gap* deskriptif. Untuk model FKG UB, gap dihitung per konfigurasi dan seed sebagai $BA_{E1}-BA_{E2}$; untuk model IIUM sebagai $BA_{E3}-BA_{E4}$. Nilai positif berarti skor internal lebih tinggi pada pasangan evaluasi tersebut, bila kedua BA terdefinisi. Setiap gap memakai **checkpoint, ambang, dan seed yang sama** untuk pasangan internal–lintas sumber. Kedua skor gap berasal dari dua himpunan uji berbeda, sehingga citranya **bukan** pasangan satu-ke-satu; selisih ini tidak boleh ditafsirkan sebagai efek kausal populasi karena usia, label, perangkat, kualitas citra, dan seleksi kasus juga dapat berbeda.

Perbandingan baseline–tuned pada satu skenario menggunakan **ID citra uji yang sama** dan seed yang dipasangkan. Jika interval perbedaan dihitung melalui *bootstrap*, satu tarikan ulang kelompok subjek/komponen yang sama diterapkan pada prediksi baseline dan tuned, bukan dua tarikan yang terpisah. Untuk interval *transfer gap*, kelompok pada masing-masing sumber uji ditarik menurut rancangan yang ditetapkan; bila ada komponen keterkaitan lintas sumber, seluruh anggota komponen harus bergerak bersama. Pada setiap tarikan, selisih tetap dibentuk dari seed dan konfigurasi yang sama. Metode, jumlah tarikan, tingkat interval, perlakuan terhadap tarikan tanpa dua kelas, dan penggabungan lintas seed masih **[PERLU DIKUNCI]** setelah jumlah grup final diketahui. **[MENUNGGU DOSPEM]**

Rerata dan simpangan baku tiga seed pada split tetap menggambarkan variasi pelatihan kondisional pada data tersebut. Interval *bootstrap* kelompok, bila layak, terutama menggambarkan ketidakpastian karena komposisi himpunan uji **kondisional pada checkpoint yang sudah dilatih**; keduanya tidak boleh digabung atau disebut ketidakpastian populasi umum tanpa model statistik yang ditetapkan. Ukuran grup yang kecil, ketidakseimbangan label, dan penggunaan validasi berulang dapat membatasi makna interval. Bab 4 menetapkan target dan aturan hitung, sedangkan angka aktual tetap berada di Bab 6.

### 4.7.3 Analisis kesalahan

Matriks kebingungan untuk setiap skenario digunakan untuk mengidentifikasi arah kesalahan klasifikasi, bukan sekadar jumlah prediksi yang benar. Kasus *false positive* dan *false negative* dapat diperiksa secara deskriptif menurut sumber, kondisi citra yang diizinkan dalam dataset, dan kelompok usia yang cukup besar jika metadata serta persetujuan penggunaan memungkinkan. Analisis ini harus memperhatikan ukuran sel agar contoh kecil tidak ditafsirkan sebagai pola umum. Gambar individual yang ditampilkan dalam naskah memerlukan pemeriksaan anonimisasi dan izin, sementara catatan kasus internal cukup menggunakan ID penelitian yang tidak mengungkap tanggal lahir, tanggal pengambilan, atau identitas pasien.

## 4.8 Perancangan Analisis Grad-CAM

Grad-CAM menggunakan gradien terhadap representasi lapisan konvolusional untuk menghasilkan peta lokasi yang berhubungan dengan skor kelas (Selvaraju et al., 2017). Lapisan target direncanakan dari blok konvolusional terakhir EfficientNet-B4 yang masih memiliki peta spasial. Nama modul tepat, metode interpolasi, resolusi peta, normalisasi/skala warna, dan nilai transparansi *overlay* harus dibekukan dan dilaporkan setelah versi implementasi diketahui; warna yang tampak sama tidak boleh otomatis dianggap besaran atribusi yang setara antarmodel. Citra sebelum normalisasi, *heatmap*, dan *overlay* dipasangkan dengan ID anonim dan *checkpoint* pembuatnya. **[PERLU DIKUNCI]**

Dengan satu *logit* $z$ untuk kelas laki-laki, skor target Grad-CAM dirancang sebagai $z$ untuk kelas laki-laki dan $-z$ untuk kelas perempuan; kesesuaiannya dengan pustaka yang dipakai diverifikasi pada Bab 5. **Perbandingan utama baseline–tuned** menggunakan ID citra, sumber/skenario, seed berpasangan, dan **kelas target yang sama, yaitu label acuan yang telah diverifikasi**, sehingga dua peta tidak berubah target hanya karena prediksinya berbeda. Analisis tambahan untuk kasus salah boleh menjelaskan **kelas prediksi** model; peta itu diberi label terpisah dan tidak disejajarkan sebagai perbandingan utama dengan peta target label acuan.

Pemilihan pasangan citra untuk analisis utama ditentukan dengan aturan ID yang pra-tetap pada kedua sumber dan kedua label, tanpa memilih contoh karena *heatmap*-nya tampak menarik. Aturan sampling analisis kesalahan yang bergantung pada status benar/salah didefinisikan sebelum tes; jika suatu kelompok tidak memiliki kasus, sel ditandai tidak tersedia, bukan diisi secara subjektif. Jumlah contoh, seed/checkpoint visualisasi, dan aturan pemilihan ID masih **[PERLU DIKUNCI]**. Setiap pasangan didokumentasikan dengan ID anonim, label, prediksi kedua model, probabilitas, status benar/salah, sumber, skenario, konfigurasi, seed, dan *checkpoint*. Fokus pada wilayah dentoalveolar, mandibula, maksila, tepi, penanda, serta latar belakang dijelaskan deskriptif, bukan diagnosis mekanisme model.

Sebagai pemeriksaan kewajaran, Bab 5 harus menguji keselarasan *overlay* dengan citra setelah resize/padding dan *sanity check* Grad-CAM, misalnya apakah peta berubah ketika parameter model diacak menurut prosedur yang didokumentasikan. Jika peta tetap serupa pada kontrol tersebut, interpretasi perlu ditahan. Grad-CAM beresolusi terbatas, tidak memiliki anotasi struktur dari ahli, dan **bukan** satu-satunya alat untuk mendeteksi kebocoran teks, identitas, atau *shortcut* sumber; audit langsung Bagian 4.3.1 mendahuluinya. Pernyataan hasil dibatasi pada lokasi yang **tampak** memiliki aktivasi, tanpa klaim bahwa area itu pasti dasar biologis klasifikasi.

## 4.9 Ilustrasi Manual Sintetis dan Pemeriksaan Rancangan

Malik (2025) menempatkan arsitektur, alur pelatihan, prediksi, dan manualisasi pada Bab IV skripsinya. Penelitian ini mengambil **fungsi perancangan** tersebut, bukan algoritme atau nilai parameternya. Untuk EfficientNet-B4 pralatih, manualisasi seluruh blok konvolusional dan propagasi baliknya tidak diperlukan di sini; ilustrasi yang relevan ialah satu *logit* menuju probabilitas, BCE, keputusan kelas, dan matriks kebingungan. Contoh berikut **sepenuhnya sintetis**, bukan radiograf pasien, bukan uji implementasi, dan bukan hasil penelitian.

Misalkan empat sampel ilustratif mempunyai label $y=[1,1,0,0]$ dan probabilitas keluaran $p=[0{,}8,0{,}2,0{,}2,0{,}8]$. Jika ambang sementara $\tau=0{,}5$, prediksi kelas menjadi $[1,0,0,1]$. Menurut definisi kelas positif laki-laki, diperoleh $TP=1$, $FN=1$, $TN=1$, dan $FP=1$. Karena *sensitivity* dan *specificity* masing-masing $0{,}5$, *balanced accuracy* contoh ini juga $0{,}5$; *accuracy*, *precision*, *recall*, dan F1-*score* masing-masing $0{,}5$. Nilai BCE rerata untuk keempat probabilitas tersebut adalah $-[\ln(0{,}8)+\ln(0{,}2)+\ln(0{,}8)+\ln(0{,}2)]/4\approx0{,}9163$. Perhitungan ini hanya memperlihatkan konsistensi antara pengodean label, fungsi loss, ambang, dan metrik.

Sebelum pelatihan nyata, Bab 5 harus memuat uji implementasi atas bentuk/dtype tensor dan label, satu *logit* tanpa sigmoid ganda saat `BCEWithLogitsLoss`, perhitungan metrik termasuk penyebut nol, pemeriksaan non-irisan komponen lintas sumber/subset, serta identitas hash manifest. Pemeriksaan citra hasil padding/resize dan masking memastikan anatomi tetap ada dan teks identitas tidak lolos. Uji inferensi memastikan *checkpoint* serta ambang sama pada pasangan internal–lintas sumber; uji Grad-CAM memastikan target kelas, lapisan, dan posisi *overlay* sesuai. Hasil uji teknis, versi pustaka/bobot dan konfigurasi nyata ditempatkan di Bab 5. Selama pemeriksaan ini dan keputusan pembimbing belum selesai, Bab IV tetap rancangan provisional, bukan bukti sistem telah tervalidasi.

## Catatan yang harus diselesaikan sebelum naskah final

1. **[MENUNGGU DOSPEM]** Penelaah/adjudikator QC, verifikasi usia termasuk presisi batas 18,0 tahun, provenance label, de-identifikasi, izin penelitian/publikasi, karantina keterkaitan lintas sumber, dan manifest final berversi; belum ada kegiatan QC atau perubahan dataset untuk draf ini.
2. **[PERLU DIKUNCI]** Baseline lengkap, ruang/urutan/anggaran tuning, seed pencarian dan tiga seed final, kebijakan trial gagal, aturan *checkpoint*, kalibrasi ambang, serta versi perangkat lunak/bobot saat implementasi.
3. **[PERLU DIKUNCI]** Metrik utama **dan perbandingan/inferensi primer atau status seluruh perbandingan deskriptif**, aturan NA, target ketidakpastian dan interval, audit *shortcut*, prosedur Grad-CAM berpasangan, serta dokumen pembekuan global sebelum E1–E4.
4. **[MENUNGGU DOSPEM] Gerbang desain dan lintas bab belum terpenuhi:** perubahan proposal menjadi empat skenario tanpa model gabungan harus disetujui sebelum pelatihan/pengujian; Bab I–III dan naskah kerja lain kemudian harus menyamakan angka mentah versus *cleaned*, unit citra versus pasien, fungsi loss, serta penghapusan model/skenario gabungan dari rencana final. Bab IV ini tidak menyatakan seluruh naskah sudah konsisten.

## Referensi teknis yang digunakan dalam rancangan

- Malik, D. R. (2025). *Penerapan domain generalization dengan mixture of multiple latent domains untuk mengatasi domain shifting dalam network intrusion detection system* [Skripsi sarjana, Universitas Brawijaya]. Bab IV digunakan sebagai contoh struktur perancangan, bukan sumber pengaturan eksperimen penelitian ini.
- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking model scaling for convolutional neural networks*. Proceedings of the 36th International Conference on Machine Learning, 6105–6114. https://proceedings.mlr.press/v97/tan19a.html
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization*. Proceedings of the IEEE International Conference on Computer Vision, 618–626. https://doi.org/10.1109/ICCV.2017.74
- PyTorch. *BCEWithLogitsLoss documentation*. https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html
- Torchvision. *EfficientNet-B4 weights and inference transforms*. https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b4.html
