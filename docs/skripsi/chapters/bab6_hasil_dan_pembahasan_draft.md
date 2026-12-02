# BAB VI HASIL DAN PEMBAHASAN

Bab ini menyajikan hasil pengujian klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa menggunakan EfficientNet-B4, kemudian membahas perubahan kinerja ketika model menghadapi data dari sumber yang berbeda. Analisis dilakukan terhadap dua model sumber, yaitu model yang dilatih menggunakan data Fakultas Kedokteran Gigi Universitas Brawijaya (FKG UB) dan model yang dilatih menggunakan data Kulliyyah of Dentistry, International Islamic University Malaysia (IIUM). Fokus penelitian bukan pengembangan arsitektur baru, melainkan penerapan arsitektur yang tersedia dan analisis kinerjanya pada pengujian internal serta lintas sumber. Oleh karena itu, pembahasan diarahkan pada hasil pemilihan hiperparameter, pola kesalahan klasifikasi, perubahan kinerja antar-skenario, dan keterbatasan interpretasi model.

Penyajian hasil dibedakan dari pembahasannya agar angka pengujian dapat dibaca terlebih dahulu sebelum digunakan untuk menjelaskan perilaku model. Hasil pencarian hiperparameter dan kinerja uji disajikan pada Subbab 6.1, sedangkan perbandingan internal–lintas sumber, konfigurasi, serta pola kesalahan dibahas pada Subbab 6.2. Analisis Grad-CAM pada Subbab 6.3 memisahkan visualisasi awal yang telah ditetapkan dalam rancangan penelitian dari telaah tambahan oleh satu penilai dari FKG. Pemisahan tersebut diperlukan karena kedua analisis mempunyai aturan pemilihan citra dan target kelas yang berbeda. Bab ini ditutup dengan keterbatasan dan ringkasan temuan, tanpa menganggap nilai kinerja atau visualisasi sebagai bukti kesiapan penggunaan klinis.

## 6.1 Hasil Pengujian

Pengujian menggunakan empat skenario yang mempertahankan pemisahan data pelatihan, validasi, dan pengujian pada masing-masing sumber. E1 dan E3 merupakan pengujian internal karena sumber pelatihan dan pengujiannya sama, tetapi citra pada bagian uji tidak digunakan untuk pelatihan. E2 dan E4 merupakan pengujian lintas sumber dengan dua arah yang berbeda. Pada E2, model FKG UB diterapkan pada data uji IIUM, sedangkan pada E4, model IIUM diterapkan pada data uji FKG UB. Tidak ada model yang dilatih menggunakan gabungan kedua sumber dan tidak dilakukan penyesuaian model menggunakan label pada sumber target.

Keseluruhan inventaris penelitian terdiri atas 1.573 citra dewasa, yaitu 313 citra FKG UB dan 1.260 citra IIUM. Jumlah tersebut tidak sama dengan jumlah citra uji karena setiap sumber telah dibagi menjadi bagian pelatihan, validasi, dan pengujian. Data latih FKG UB berjumlah 219 citra dan data validasinya 47 citra; data latih IIUM berjumlah 882 citra dan data validasinya 189 citra. Set uji yang sama pada setiap sumber dipertahankan untuk seluruh konfigurasi dan pengulangan, sebagaimana ditunjukkan pada **Tabel 6.1**. Dengan demikian, hasil E1 dan E4 dapat dibandingkan pada citra uji FKG UB yang sama, sedangkan hasil E2 dan E3 dapat dibandingkan pada citra uji IIUM yang sama.

**Tabel 6.1 Skenario pengujian dan komposisi kelas pada data uji**

| ID | Sumber latih | Sumber uji | Jenis pengujian | n uji | Perempuan | Laki-laki |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | FKG UB | FKG UB | Internal | 47 | 29 | 18 |
| E2 | FKG UB | IIUM | Lintas sumber | 189 | 120 | 69 |
| E3 | IIUM | IIUM | Internal | 189 | 120 | 69 |
| E4 | IIUM | FKG UB | Lintas sumber | 47 | 29 | 18 |

Kelas laki-laki dikodekan sebagai kelas positif dan kelas perempuan sebagai kelas negatif. Ambang klasifikasi ditetapkan sebesar 0,5 serta tidak diubah setelah hasil uji diperiksa. Metrik utama adalah *balanced accuracy* (BA), sedangkan akurasi, presisi, sensitivitas, spesifisitas, F1, dan AUC-ROC digunakan sebagai metrik pelengkap. BA memberi bobot yang sama pada sensitivitas kelas laki-laki dan spesifisitas kelas perempuan, sehingga perubahan kemampuan mengenali kedua kelas tidak tertutup oleh perbedaan jumlah citra. Penggunaan BA tidak menghilangkan pelaporan akurasi atau F1; metrik tersebut tetap dipakai untuk membaca aspek kinerja yang berbeda.

Setiap konfigurasi final dijalankan dengan tiga *seed*, yaitu 1103, 2207, dan 3301. Hasil diringkas sebagai rerata ± simpangan baku sampel antar-*seed* dengan pembagi n−1. Pengulangan tersebut menggambarkan variasi proses pelatihan pada pembagian data yang tetap, bukan pengambilan tiga sampel pasien yang independen. F1 yang disajikan merupakan F1 kelas positif, bukan *macro-F1*. Seluruh metrik pada hasil uji final mempunyai nilai yang terdefinisi; karena itu, tidak ada nilai NA yang perlu diisi sebagai nol dalam tabel hasil final. Apabila nilai tidak terdefinisi muncul pada tahap lain, perlakuannya tetap mengikuti aturan NA yang dijelaskan dalam metodologi.

### 6.1.1 Hasil Penyesuaian Hiperparameter

Pencarian hiperparameter dilaksanakan secara terpisah untuk setiap sumber dengan empat kombinasi laju pembelajaran dan *weight decay*. Seluruh kandidat menggunakan *seed* pencarian 8128 agar konfigurasi dibandingkan dalam rancangan pencarian yang sama. BA validasi menjadi dasar pemilihan, disertai BCE validasi dan urutan kandidat untuk menyelesaikan kondisi seri sesuai aturan yang telah ditetapkan. Data uji tidak digunakan untuk memilih kandidat. Oleh karena itu, konfigurasi terpilih harus dibaca sebagai konfigurasi yang unggul menurut prosedur validasi sumber, bukan sebagai konfigurasi yang sudah diketahui paling baik pada pengujian internal atau lintas sumber.

**Tabel 6.2** memperlihatkan bahwa respons terhadap kandidat tidak sama pada kedua sumber. Kandidat C03 menghasilkan BA validasi tertinggi untuk FKG UB, sedangkan C01 menghasilkan BA validasi tertinggi untuk IIUM. Kedua kandidat tersebut kemudian menjadi konfigurasi terpilih untuk pelatihan final pada sumber masing-masing. Angka BCE dalam tabel merupakan BCE pada *checkpoint* kandidat yang dipilih menurut aturan pelatihan, bukan jaminan nilai BCE minimum sepanjang seluruh riwayat pelatihan. Perbedaan ini penting agar kriteria pemilihan tidak diubah hanya berdasarkan satu ukuran hasil yang tampak lebih menguntungkan.

**Tabel 6.2 Hasil pencarian hiperparameter berdasarkan validasi sumber**

| Sumber | Kandidat | Laju pembelajaran | Weight decay | BA validasi (%) | BCE validasi | Terpilih |
| --- | --- | --- | --- | --- | --- | --- |
| FKG UB | C01 | 0,00010 | 0,00000 | 86,49 | 0,45283 | Tidak |
| FKG UB | C02 | 0,00003 | 0,00000 | 51,05 | 0,68606 | Tidak |
| FKG UB | C03 | 0,00010 | 0,00010 | 91,67 | 0,48139 | Ya |
| FKG UB | C04 | 0,00003 | 0,00010 | 50,00 | 0,63404 | Tidak |
| IIUM | C01 | 0,00010 | 0,00000 | 96,05 | 0,26435 | Ya |
| IIUM | C02 | 0,00003 | 0,00000 | 90,98 | 0,25977 | Tidak |
| IIUM | C03 | 0,00010 | 0,00010 | 94,82 | 0,26254 | Tidak |
| IIUM | C04 | 0,00003 | 0,00010 | 91,29 | 0,22935 | Tidak |

Pada FKG UB, kandidat C03 mencapai BA validasi 91,67%, lebih tinggi daripada C01 sebesar 86,49%, meskipun BCE C03 lebih besar. Hasil ini konsisten dengan aturan bahwa BA menjadi kriteria utama dan BCE tidak mengalahkan BA ketika nilainya berbeda. Kandidat C02 dan C04 menghasilkan BA mendekati 50% pada *checkpoint* yang dipilih. Temuan tersebut menunjukkan bahwa dalam pencarian yang terbatas ini, kombinasi dengan laju pembelajaran 0,00003 belum menghasilkan keseimbangan pengenalan kedua kelas seperti kandidat dengan laju pembelajaran 0,00010. Temuan ini tidak menetapkan bahwa laju pembelajaran tersebut selalu buruk pada setiap pembagian atau pengulangan lain.

Pada IIUM, kandidat C01 menghasilkan BA validasi 96,05%. Kandidat C04 mempunyai BCE lebih rendah, yaitu 0,22935, tetapi BA-nya 91,29%, sehingga tidak menggantikan C01 sebagai pemenang. Konfigurasi C01 identik dengan konfigurasi *baseline*, yaitu laju pembelajaran 0,00010 tanpa *weight decay*. Oleh sebab itu, hasil pelatihan final IIUM untuk konfigurasi terpilih menggunakan rujukan yang sama atau *alias* terhadap hasil baseline pada masing-masing *seed*. Nilai yang identik pada tabel pengujian berikutnya bukan bukti bahwa dua model independen kebetulan memberikan hasil yang sama.

Jumlah percobaan perlu dibedakan dari jumlah slot pelaporan. Tahap pencarian menghasilkan delapan pelatihan unik, sedangkan tahap final menghasilkan sembilan pelatihan unik: enam untuk FKG UB dan tiga untuk IIUM. Dua belas slot konfigurasi–*seed* final mencakup tiga slot alias IIUM. Ketika setiap model diuji pada dua sumber, tersedia 24 slot pelaporan, tetapi hanya 18 pasangan *checkpoint*–set uji yang unik. Pembedaan ini mencegah pembacaan bahwa alias memberi tambahan replikasi, tambahan data, atau bukti stabilitas yang independen.

### 6.1.2 Hasil Pengujian Internal dan Lintas Sumber

Ringkasan BA pada **Tabel 6.3** menunjukkan bahwa pengujian internal IIUM menghasilkan nilai tertinggi, baik pada baseline maupun konfigurasi terpilih yang merupakan alias. Model FKG UB mencapai BA internal yang lebih rendah daripada model IIUM, dan kedua model mengalami penurunan rerata BA ketika diterapkan pada sumber lain. Penurunan tersebut tidak simetris: perbedaan E3 dengan E4 lebih besar daripada perbedaan E1 dengan E2. Perbedaan arah ini menjadi pokok analisis selanjutnya, tetapi tidak digunakan untuk memilih ulang konfigurasi setelah skor uji diketahui.

**Tabel 6.3 Balanced accuracy pada empat skenario pengujian, rerata ± SD antar-seed**

| Skenario | Konfigurasi | BA (%) |
| --- | --- | --- |
| E1 | Baseline | 83,24 ± 3,14 |
| E1 | Terpilih | 79,53 ± 7,51 |
| E2 | Baseline | 76,81 ± 2,65 |
| E2 | Terpilih | 75,11 ± 2,01 |
| E3 | Baseline | 94,15 ± 0,47 |
| E3 | Terpilih (alias) | 94,15 ± 0,47 |
| E4 | Baseline | 60,50 ± 4,49 |
| E4 | Terpilih (alias) | 60,50 ± 4,49 |

Metrik pelengkap pada **Tabel 6.4** memperlihatkan aspek yang tidak sepenuhnya terlihat melalui satu skor. Pada E1 baseline, akurasi 85,82% disertai sensitivitas 72,22% dan spesifisitas 94,25%, sehingga kemampuan mengenali kelas laki-laki dan perempuan belum setara. Pada E2 baseline, sensitivitas meningkat menjadi 98,07%, tetapi spesifisitas turun menjadi 55,56%. Model lebih banyak memberikan prediksi laki-laki pada data IIUM dibandingkan pola internalnya. Dengan demikian, sensitivitas yang tinggi tidak dengan sendirinya berarti kemampuan klasifikasi keseluruhan membaik.

**Tabel 6.4 Metrik pelengkap pada data uji, rerata ± SD antar-seed**

| Skenario | Konfigurasi | Akurasi (%) | Presisi (%) | Sensitivitas (%) | Spesifisitas (%) | F1 (%) | AUC-ROC (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | Baseline | 85,82 ± 3,25 | 89,36 ± 9,37 | 72,22 ± 5,56 | 94,25 ± 5,27 | 79,62 ± 4,45 | 91,00 ± 3,55 |
| E1 | Terpilih | 82,98 ± 7,37 | 88,10 ± 14,87 | 64,81 ± 8,49 | 94,25 ± 7,18 | 74,58 ± 10,48 | 89,91 ± 5,42 |
| E2 | Baseline | 71,08 ± 3,83 | 56,10 ± 3,34 | 98,07 ± 2,21 | 55,56 ± 7,09 | 71,30 ± 2,29 | 86,18 ± 1,74 |
| E2 | Terpilih | 69,31 ± 2,42 | 54,54 ± 2,03 | 96,62 ± 1,67 | 53,61 ± 3,76 | 69,71 ± 1,76 | 86,53 ± 1,30 |
| E3 | Baseline | 94,00 ± 0,81 | 89,56 ± 2,44 | 94,69 ± 0,84 | 93,61 ± 1,73 | 92,03 ± 0,92 | 97,84 ± 0,51 |
| E3 | Terpilih (alias) | 94,00 ± 0,81 | 89,56 ± 2,44 | 94,69 ± 0,84 | 93,61 ± 1,73 | 92,03 ± 0,92 | 97,84 ± 0,51 |
| E4 | Baseline | 56,03 ± 6,14 | 46,07 ± 3,81 | 79,63 ± 6,42 | 41,38 ± 12,43 | 58,19 ± 2,86 | 68,45 ± 6,48 |
| E4 | Terpilih (alias) | 56,03 ± 6,14 | 46,07 ± 3,81 | 79,63 ± 6,42 | 41,38 ± 12,43 | 58,19 ± 2,86 | 68,45 ± 6,48 |

Nilai AUC-ROC disajikan pada skala persen untuk menyamakan tampilan tabel; misalnya 97,84% bersesuaian dengan AUC sekitar 0,9784, bukan akurasi 97,84%. Pada E4, rerata AUC-ROC 68,45% lebih rendah daripada 97,84% pada E3, sehingga perbedaan kinerja tidak hanya tampak pada keputusan dengan ambang 0,5. Sementara itu, AUC-ROC E2 untuk konfigurasi terpilih sedikit lebih tinggi daripada baseline, walaupun BA dan F1-nya lebih rendah. Perbedaan arah antar-metrik tersebut mengingatkan bahwa pengurutan skor dan keputusan kelas pada satu ambang bukan ukuran yang dapat dipertukarkan.

Distribusi BA menurut skenario dan konfigurasi disajikan pada **Gambar 6.1**. Titik kecil memperlihatkan hasil setiap *seed*, sedangkan titik besar dan garis menunjukkan rerata serta SD. Grafik mempertahankan hasil IIUM pada kedua konfigurasi untuk keterbacaan perbandingan, tetapi keduanya tetap merupakan alias. Dengan membaca titik setiap pengulangan, pembaca dapat melihat bahwa rerata saja belum menggambarkan seluruh variasi, terutama pada E1 konfigurasi terpilih. Garis SD pada gambar tidak menunjukkan batas kinerja pada pasien baru atau interval kepercayaan populasi.

![Distribusi BA per skenario dan konfigurasi](../../project/assets/bab6/ba_skenario.png)

**Gambar 6.1 Balanced accuracy pada setiap skenario: hasil tiga seed, rerata, dan SD antar-seed**

## 6.2 Analisis Hasil Pengujian

Hasil pengujian memperlihatkan bahwa kinerja pada sumber yang sudah dikenal tidak cukup untuk menggambarkan kemampuan model saat sumber data berubah. Model IIUM mempunyai kinerja internal tertinggi, tetapi mengalami penurunan lebih besar ketika diterapkan pada FKG UB. Sebaliknya, model FKG UB mempunyai kinerja internal yang lebih rendah, dengan perubahan internal–lintas sumber yang lebih kecil. Pola tersebut menunjukkan perlunya membahas tingkat kinerja absolut dan besar perubahannya secara bersamaan. Model dengan selisih kecil belum tentu lebih baik jika skor internal dan lintas sumbernya sama-sama lebih rendah.

Analisis berikut mempertahankan perbedaan antara dua bentuk perbandingan. Perbandingan utama menggunakan model sumber yang sama pada dua set uji berbeda, yaitu E1 dengan E2 serta E3 dengan E4. Perbandingan pendukung menggunakan dua model pada set uji yang sama, yaitu E1 dengan E4 serta E2 dengan E3. Bentuk pertama mengukur perubahan skor ketika sumber uji berganti dalam rancangan penelitian ini. Bentuk kedua membantu melihat model mana yang lebih baik pada suatu set uji tertentu, tetapi tidak mengisolasi pengaruh ukuran data pelatihan atau karakteristik sumber yang membentuk model.

### 6.2.1 Perubahan Kinerja Internal–Lintas Sumber

Selisih BA dihitung sebagai BA internal dikurangi BA lintas sumber pada konfigurasi dan *seed* yang sama. Nilai positif berarti skor internal lebih tinggi, sedangkan nilai negatif pada suatu pengulangan berarti skor lintas sumber lebih tinggi. Setelah selisih tiap *seed* terbentuk, ketiganya diringkas sebagai rerata dan SD sampel. Prosedur ini menjaga keterkaitan model antar-skenario dan tidak menghitung SD selisih melalui pengurangan dua SD. Hasilnya ditunjukkan pada **Tabel 6.5** dengan satuan poin persentase, bukan perubahan relatif dalam persen.

**Tabel 6.5 Selisih balanced accuracy internal dikurangi lintas sumber**

| Model sumber | Konfigurasi | Pasangan | Selisih BA (poin persentase) |
| --- | --- | --- | --- |
| FKG UB | Baseline | E1−E2 | 6,43 ± 4,44 |
| FKG UB | Terpilih | E1−E2 | 4,42 ± 8,55 |
| IIUM | Baseline | E3−E4 | 33,64 ± 4,66 |
| IIUM | Terpilih (alias) | E3−E4 | 33,64 ± 4,66 |

Pada baseline FKG UB, BA berubah dari 83,24% pada E1 menjadi 76,81% pada E2, dengan selisih berpasangan rata-rata 6,43 poin. Pada model IIUM, BA berubah dari 94,15% pada E3 menjadi 60,50% pada E4, dengan selisih rata-rata 33,64 poin. Oleh karena itu, generalisasi dua arah tidak dapat dipandang simetris hanya karena kedua sumber mengandung jenis citra dan tugas klasifikasi yang sama. Nilai internal IIUM yang tinggi menunjukkan hasil pada pembagian data IIUM yang digunakan, bukan jaminan bahwa ciri yang dipelajari akan memberikan skor serupa pada FKG UB.

Konfigurasi terpilih FKG UB mempunyai selisih rata-rata lebih kecil, yaitu 4,42 poin, tetapi BA internalnya turun menjadi 79,53% dan BA lintas sumbernya turun menjadi 75,11%. Penurunan kedua skor tersebut membuat penyempitan selisih tidak dapat ditafsirkan sebagai perbaikan kinerja lintas sumber. Selain itu, SD selisih sebesar 8,55 poin lebih besar daripada reratanya. Pada *seed* 2207, BA E1 konfigurasi terpilih sebesar 70,88% berada di bawah BA E2 sebesar 75,94%. Arah yang berlawanan pada satu pengulangan ini tetap dipertahankan sebagai bagian hasil, bukan disingkirkan untuk membuat pola penurunan terlihat seragam.

![Selisih BA berpasangan menurut model sumber dan konfigurasi](../../project/assets/bab6/gap_ba.png)

**Gambar 6.2 Selisih BA internal–lintas sumber pada setiap seed beserta rerata dan SD**

**Gambar 6.2** membantu membedakan besar selisih dari konsistensinya antar-pengulangan. Titik untuk model IIUM menunjukkan selisih positif yang lebih besar, sedangkan model FKG UB terpilih menunjukkan variasi lebih lebar dan satu selisih negatif. Akan tetapi, titik-titik tersebut bukan pasangan pengamatan pasien. Sumber FKG UB memiliki 47 citra uji dan IIUM memiliki 189 citra uji, dengan distribusi kelas serta karakteristik citra yang tidak sama. Pemasangan *seed* mempertahankan identitas proses pelatihan, tetapi tidak menjadikan selisih tersebut pengukuran kausal atau hasil uji statistik terhadap populasi pasien.

Perbedaan model perangkat radiografi panoramik pada kedua sumber merupakan salah satu faktor yang relevan untuk dibahas, bersama prosedur akuisisi, pemrosesan citra, ukuran data, dan komposisi subjek. Namun, penelitian tidak membandingkan perangkat sambil mengendalikan faktor-faktor lain tersebut. Oleh karena itu, hasil lebih tepat dibaca sebagai perubahan kinerja lintas sumber yang konsisten dengan adanya perbedaan distribusi data, bukan pembuktian bahwa suatu perangkat tertentu menyebabkan penurunan. Istilah lintas sumber juga tidak memberikan dasar untuk mengatribusikan perubahan pada etnis atau karakteristik demografis individual yang tidak diisolasi dalam eksperimen.

### 6.2.2 Perbandingan Baseline dan Konfigurasi Terpilih

Perbandingan baseline dengan konfigurasi terpilih merupakan analisis pendukung, bukan alasan untuk mengulangi pemilihan hiperparameter menggunakan data uji. Pada model FKG UB, kedua konfigurasi menggunakan laju pembelajaran yang sama dan berbeda pada *weight decay*. **Tabel 6.6** menampilkan BA konfigurasi terpilih dikurangi BA baseline untuk setiap *seed*. Ringkasan juga dihitung dari selisih berpasangan tersebut. Dengan demikian, tanda positif menunjukkan peningkatan pada konfigurasi terpilih, sedangkan tanda negatif menunjukkan skor yang lebih rendah dibandingkan baseline pada skenario dan pengulangan yang sama.

**Tabel 6.6 Perubahan BA konfigurasi terpilih terhadap baseline dalam poin persentase**

| Skenario | Seed 1103 | Seed 2207 | Seed 3301 | Rerata ± SD (poin persentase) |
| --- | --- | --- | --- | --- |
| E1 | 0,67 | -9,00 | -2,78 | -3,70 ± 4,90 |
| E2 | -0,92 | -2,50 | -1,67 | -1,70 ± 0,79 |
| E3 | 0,00 | 0,00 | 0,00 | 0,00 ± 0,00 |
| E4 | 0,00 | 0,00 | 0,00 | 0,00 ± 0,00 |

Pada E1, konfigurasi terpilih meningkatkan BA sebesar 0,67 poin untuk *seed* 1103, tetapi menghasilkan skor lebih rendah untuk dua *seed* lainnya. Penurunan terbesar terjadi pada *seed* 2207, yaitu 9,00 poin. Rerata perubahan sebesar −3,70 ± 4,90 poin menggambarkan bahwa manfaat yang terlihat pada satu pengulangan tidak bertahan sebagai peningkatan rerata tiga pengulangan. Pada E2, perubahan seluruh *seed* bernilai negatif dengan rerata −1,70 ± 0,79 poin. Dalam ruang pencarian dan pembagian data yang digunakan, konfigurasi terpilih FKG UB belum memberi keuntungan uji yang konsisten dibandingkan baseline.

Hasil tersebut tidak berarti proses pemilihan konfigurasi salah hanya karena skor uji akhirnya lebih rendah. Pemilihan dilakukan pada validasi FKG UB yang hanya terdiri atas 47 citra, bukan pada set uji. Konfigurasi yang paling baik menurut validasi sumber dapat memberikan urutan berbeda pada citra uji yang tidak digunakan untuk pemilihan. Selain itu, pencarian hanya memuat empat kandidat dan satu *seed* pencarian. Penelitian ini tidak menyediakan dasar untuk menyatakan bahwa kombinasi tersebut merupakan optimum global atau bahwa penurunan uji pasti disebabkan satu mekanisme seperti *overfitting*. Riwayat pelatihan dapat membantu menelaah dinamika proses, tetapi tidak menghapus batas rancangan pencarian tersebut.

Pada IIUM, perubahan nol pada E3 dan E4 mempunyai makna yang berbeda dari hasil FKG UB. Konfigurasi pencarian yang terpilih sama dengan baseline, sehingga hasil final merujuk *checkpoint* yang sama pada setiap *seed*. Nilai nol dan SD nol menunjukkan kesamaan rujukan eksperimen, bukan ketahanan terhadap pengulangan baru. Dengan demikian, hasil IIUM tidak dapat digunakan untuk menyatakan bahwa dua konfigurasi yang benar-benar berbeda menghasilkan kinerja setara. Penjelasan alias perlu dipertahankan agar pembaca tidak menghitung bukti yang sama sebagai dua percobaan independen.

### 6.2.3 Pola Kesalahan Klasifikasi

Untuk memperlihatkan asal perubahan metrik, **Tabel 6.7** menyajikan hitungan matriks kebingungan pada *seed* 1103 untuk seluruh skenario dan konfigurasi. Penggunaan satu *seed* yang sama menjaga keterbandingan ilustrasi, sedangkan penilaian kinerja utama tetap menggunakan ringkasan tiga *seed*. TP adalah citra laki-laki yang diprediksi laki-laki, FP adalah citra perempuan yang diprediksi laki-laki, FN adalah citra laki-laki yang diprediksi perempuan, dan TN adalah citra perempuan yang diprediksi perempuan. Tabel ini memuat hitungan aktual, bukan rerata pecahan dari beberapa matriks.

**Tabel 6.7 Hitungan matriks kebingungan pada seed 1103**

| Skenario | Konfigurasi | TP | FP | FN | TN | n uji |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | Baseline | 14 | 3 | 4 | 26 | 47 |
| E1 | Terpilih | 13 | 1 | 5 | 28 | 47 |
| E2 | Baseline | 69 | 63 | 0 | 57 | 189 |
| E2 | Terpilih | 66 | 60 | 3 | 60 | 189 |
| E3 | Baseline | 66 | 10 | 3 | 110 | 189 |
| E3 | Terpilih (alias) | 66 | 10 | 3 | 110 | 189 |
| E4 | Baseline | 15 | 16 | 3 | 13 | 47 |
| E4 | Terpilih (alias) | 15 | 16 | 3 | 13 | 47 |

Pada E2 baseline dengan *seed* 1103, seluruh 69 citra laki-laki dikenali sebagai laki-laki, tetapi 63 dari 120 citra perempuan juga diprediksi laki-laki. Oleh karena itu, sensitivitas pada pengulangan tersebut mencapai 100%, sedangkan spesifisitasnya hanya 47,50%. Pola ini membantu menjelaskan mengapa sensitivitas E2 yang tinggi pada **Tabel 6.4** tidak disertai BA dan presisi yang setinggi pengujian internal. Pada E4 baseline dengan *seed* yang sama, 16 dari 29 citra perempuan diprediksi laki-laki, sementara tiga dari 18 citra laki-laki diprediksi perempuan. Kesalahan pada kelas perempuan kembali menjadi unsur penting penurunan kinerja lintas sumber.

Jika diringkas pada tiga *seed*, spesifisitas E2 baseline sebesar 55,56% lebih rendah daripada 94,25% pada E1 baseline. Pada arah lain, spesifisitas E4 sebesar 41,38% lebih rendah daripada 93,61% pada E3. Sebaliknya, sensitivitas E2 meningkat dibandingkan E1, sedangkan sensitivitas E4 turun dibandingkan E3. Dengan demikian, perpindahan sumber tidak sekadar menurunkan kedua kelas secara seragam. Ada perubahan keseimbangan keputusan kelas pada ambang yang sama. Karena penelitian tidak melakukan kalibrasi ulang pada sumber target, pola tersebut dilaporkan apa adanya tanpa mengubah ambang setelah hasil diperiksa.

Perbandingan pada set uji yang sama memperjelas konteks asal model. Pada citra uji FKG UB, E1 baseline menghasilkan BA 83,24%, sedangkan E4 menghasilkan 60,50%. Pada citra uji IIUM, E3 menghasilkan 94,15%, sedangkan E2 baseline menghasilkan 76,81%. Hasil tersebut memperlihatkan bahwa model dari sumber yang sama dengan set uji mempunyai skor lebih tinggi pada kedua sumber dalam rancangan ini. Akan tetapi, perbedaan ukuran data pelatihan, komposisi subjek, dan karakteristik akuisisi tetap melekat pada perbandingan tersebut. Hasil tidak menetapkan bahwa kesamaan perangkat atau institusi secara tersendiri merupakan penyebab keunggulannya.

## 6.3 Analisis Visualisasi Grad-CAM

Analisis Grad-CAM digunakan untuk mendeskripsikan bagian citra yang tampak mendapat sorotan pada skor kelas model. Analisis ini tidak menggantikan evaluasi kinerja dan tidak menyediakan pengukuran anatomi langsung. Dua kelompok visualisasi digunakan dengan tujuan berbeda: delapan citra awal untuk membandingkan model dan konfigurasi pada citra yang sama, serta 16 kasus tambahan untuk telaah kewajaran anatomis oleh satu penilai dari FKG. Keduanya dibahas terpisah karena berbeda dalam aturan seleksi dan kelas yang dijelaskan. Pemisahan tersebut juga mencegah hasil telaah tambahan dianggap sebagai bagian pemilihan sampel yang dilakukan sebelum seluruh hasil uji diketahui.

Seluruh visualisasi menggunakan lapisan akhir `features.8`, yang pada masukan 380 × 380 menghasilkan peta fitur dengan ukuran spasial 12 × 12. Peta Grad-CAM kemudian diperbesar melalui interpolasi dan dinormalisasi terhadap nilai maksimum per citra. Oleh sebab itu, bercak berwarna merupakan lokalisasi kasar, bukan batas segmentasi struktur. Palet warna *jet* dan kontribusi peta 40% pada *overlay* dipakai secara konsisten, tetapi warna merah antarcitra tidak menunjukkan besaran pengaruh absolut yang setara. Citra tanpa heatmap perlu dibaca bersama overlay agar lokasi sorotan tidak dinilai hanya dari warna.

Bidang persegi tetap mencakup padding yang digunakan pada praproses model. Padding dipertahankan karena merupakan bagian dari input prediksi, bukan struktur anatomi yang perlu disembunyikan ketika visualisasi ditampilkan. Sorotan pada padding dicatat sebagai aktivasi nonanatomi. Meskipun demikian, lokasi aktivasi tersebut saja belum membuktikan bahwa prediksi akan berubah jika padding diubah. Pembuktian ketergantungan semacam itu memerlukan rancangan pemeriksaan tambahan yang tidak dilaksanakan sebagai bagian hasil utama penelitian ini.

### 6.3.1 Visualisasi Berpasangan pada Delapan Citra Uji

Delapan citra awal dipilih sebelum prediksi diperiksa, dengan dua citra perempuan dan dua citra laki-laki dari setiap sumber berdasarkan urutan seleksi deterministik. Setiap citra divisualisasikan pada model FKG UB dan IIUM, masing-masing untuk baseline dan konfigurasi terpilih, menggunakan *seed* final pertama, yaitu 1103. Target kelas pada analisis awal mengikuti label acuan. Dengan kepala klasifikasi satu logit, skor yang dijelaskan adalah z untuk kelas laki-laki dan −z untuk kelas perempuan. Oleh karena itu, pada citra salah klasifikasi, peta ini menunjukkan sorotan untuk kelas acuan, bukan otomatis kelas yang keliru diprediksi model.

Untuk penyajian utama, digunakan citra pertama dari setiap kombinasi sumber dan label dalam urutan seleksi awal. C01 dan C03 merupakan contoh perempuan dari FKG UB dan IIUM, sedangkan C02 dan C04 merupakan contoh laki-laki dari sumber masing-masing. Contoh tidak dipilih ulang berdasarkan penampilan heatmap. **Gambar 6.3** dan **Gambar 6.4** mempertahankan urutan kolom yang sama: radiograf masukan, FKG UB baseline, FKG UB terpilih, IIUM baseline, serta IIUM terpilih. Dua kolom terakhir merupakan pasangan alias sehingga kemiripannya tidak dibaca sebagai konfirmasi dari dua model berbeda.

![Perbandingan Grad-CAM awal pada C01 dan C02](../../project/assets/bab6/gradcam_awal_1.png)

**Gambar 6.3 Perbandingan Grad-CAM bertarget label acuan pada contoh FKG UB C01 dan C02**

Pada C01, sorotan model FKG UB tampak pada bagian atas–tengah radiograf, sedangkan model IIUM memperlihatkan pola yang lebih terkonsentrasi pada sisi kiri tampilan. Pada C02, area padding di sudut kanan atas memperoleh sorotan, disertai perbedaan pola pada bagian radiograf di antara kedua model sumber. Deskripsi ini dibatasi pada posisi visual yang dapat dilihat; kiri dan kanan merujuk sisi tampilan, bukan penetapan sisi anatomis pasien. Sorotan yang berbeda pada citra yang sama menunjukkan bahwa model sumber tidak selalu membentuk peta identik, tetapi tidak cukup untuk mengidentifikasi mekanisme biologis atau keunggulan klinis salah satu model.

![Perbandingan Grad-CAM awal pada C03 dan C04](../../project/assets/bab6/gradcam_awal_2.png)

**Gambar 6.4 Perbandingan Grad-CAM bertarget label acuan pada contoh IIUM C03 dan C04**

Pada C03, model FKG UB memperlihatkan sorotan pada bagian tengah–atas dan sebagian tepi citra, sedangkan model IIUM mempunyai area hangat yang lebih menonjol pada bagian kanan–atas radiograf. Pada C04, hotspot padding kanan atas menonjol pada model FKG UB, sementara model IIUM memperlihatkan peta yang lebih luas pada bagian bawah radiograf. Temuan ini memperkuat perlunya memisahkan area radiograf dari area nonanatomi ketika mendeskripsikan peta. Akan tetapi, empat contoh utama dan delapan citra awal secara keseluruhan tidak menyediakan estimasi frekuensi aktivasi tersebut pada seluruh set uji.

Pemeriksaan keluaran visualisasi awal juga menemukan selisih antara probabilitas pemanggilan satu citra untuk Grad-CAM dan probabilitas evaluator. Selisih absolut maksimum sekitar 0,00742, atau sekitar 0,742 poin persentase, sedangkan keputusan kelas pada ambang 0,5 tetap sama pada seluruh 32 slot. Penyebab selisih tersebut belum dapat dipastikan tanpa pemeriksaan ulang menggunakan bobot yang sama. Oleh karena itu, angka kinerja dalam bab ini tetap berasal dari evaluasi resmi, bukan dari probabilitas pemanggilan visualisasi. Pemeriksaan keterbacaan dan komposisi overlay memeriksa konsistensi gambar yang disimpan, bukan menghitung ulang atau membuktikan ketepatan gradien Grad-CAM.

### 6.3.2 Telaah Eksploratif oleh Penilai dari FKG

Telaah tambahan dilakukan oleh satu penilai dari FKG yang sedang menjalani tahap pendidikan profesi kedokteran gigi (*koas*). Identitas penilai disajikan dengan kode P01. Penilai diminta mengamati radiograf tanpa heatmap dan overlay dari kasus yang sama, menyebutkan area yang paling menonjol melalui jawaban bebas, memilih kategori relevansi, serta memberikan alasan. Kategori yang tersedia adalah relevan, sebagian relevan, tidak relevan, dan tidak dapat dinilai. Dengan demikian, instrumen menilai kewajaran anatomis area sorotan berdasarkan pandangan penilai, bukan meminta penilai menebak jenis kelamin atau memberi anotasi batas struktur sebagai standar acuan.

Paket telaah berisi B01–B16 dan memakai model konfigurasi terpilih sesuai sumber, *seed* 1103, serta target **kelas prediksi**. Model FKG UB menjelaskan kasus E1/E2, sedangkan model IIUM menjelaskan kasus E3/E4. Ambang klasifikasi tetap 0,5. Berbeda dari delapan contoh awal, paket ini dibentuk setelah hasil uji diketahui, dengan mempertimbangkan contoh prediksi benar dan salah. Delapan contoh benar dipilih dengan mempertimbangkan sorotan pada area rahang bawah, sedangkan delapan contoh salah dipertahankan dari daftar kasus sebelumnya tanpa syarat lokasi aktivasi. Oleh sebab itu, paket merupakan sampel purposif untuk telaah eksploratif, bukan sampel acak yang mewakili distribusi peta seluruh data uji.

Komposisi aktual paket ditunjukkan pada **Tabel 6.8**. Setiap skenario mempunyai empat kasus dan keseluruhan paket seimbang dalam jenis kelamin maupun status benar/salah. Akan tetapi, pada E1 dan E2, kedua kasus benar adalah perempuan, sedangkan pada E3 dan E4, keduanya adalah laki-laki. Dengan demikian, keseimbangan total tidak sama dengan terpenuhinya satu kasus pada setiap kombinasi jenis kelamin–ketepatan prediksi di tiap skenario. Perbedaan ini dipertahankan dalam pelaporan agar penyajian tidak mengklaim rancangan strata yang tidak sesuai dengan paket yang benar-benar dinilai.

**Tabel 6.8 Komposisi aktual 16 kasus untuk telaah penilai FKG**

| Skenario | Laki-laki benar | Perempuan benar | Laki-laki salah | Perempuan salah |
| --- | --- | --- | --- | --- |
| E1 | 0 | 2 | 1 | 1 |
| E2 | 0 | 2 | 1 | 1 |
| E3 | 2 | 0 | 1 | 1 |
| E4 | 2 | 0 | 1 | 1 |
| Total | 4 | 4 | 4 | 4 |

P01 memberikan respons pada seluruh tiga pertanyaan untuk setiap kasus, sehingga tersedia 16 penilaian kasus tanpa jawaban kasus yang kosong. Label aktual, prediksi, status benar/salah, serta kode skenario tidak dicantumkan sebagai informasi kasus pada formulir yang diperiksa. Namun, sebagian penanda alat atau karakteristik tepi radiograf masih terlihat, sehingga penyamaran terhadap sumber tidak dinyatakan sempurna. Tidak terdapat anotasi area rujukan independen dan tidak ada penilai kedua. Karena itu, hasil di bawah tidak diposisikan sebagai validasi oleh dokter gigi, standar acuan lokalisasi, atau ukuran kesepakatan antarpenilai.

**Tabel 6.9** menunjukkan dua kasus dinilai relevan, sepuluh sebagian relevan, dan empat tidak relevan. Tidak ada kasus dengan jawaban tidak dapat dinilai. Persentase dihitung terhadap 16 kasus yang dinilai oleh satu orang, bukan terhadap 16 penilai atau seluruh citra uji. Kategori sebagian relevan dipertahankan terpisah dari relevan karena menunjukkan penilaian yang bersyarat. Penjumlahan kedua kategori tidak digunakan untuk menyatakan bahwa 75% visualisasi telah tervalidasi, melainkan hanya menggambarkan distribusi jawaban pada contoh yang dipilih.

**Tabel 6.9 Distribusi kategori relevansi menurut satu penilai dari FKG**

| Penilaian | Jumlah kasus | Persentase (%) | Kasus |
| --- | --- | --- | --- |
| Relevan | 2 | 12,5 | B02, B05 |
| Sebagian relevan | 10 | 62,5 | B01, B04, B09, B10, B11, B12, B13, B14, B15, B16 |
| Tidak relevan | 4 | 25,0 | B03, B06, B07, B08 |
| Tidak dapat dinilai | 0 | 0,0 | — |

Ringkasan jawaban bebas disajikan pada **Tabel 6.10**. Nama area dan alasan dalam tabel merupakan deskripsi P01 yang diringkas, bukan penetapan anatomi baru oleh sistem atau hasil pengukuran morfometri. Tidak dilakukan penghitungan frekuensi kategori area melalui pemisahan otomatis kata-kata karena jawaban area berbentuk teks bebas dan dapat menyebut lebih dari satu struktur. Respons yang memerlukan klarifikasi tetap dicatat sebagai ketidakjelasan, tanpa mengubah sisi atau nama struktur agar terlihat konsisten.

**Tabel 6.10 Ringkasan penilaian per kasus berdasarkan respons P01**

| Kasus | Area yang disebut P01 | Relevansi | Ringkasan alasan atau batas interpretasi |
| --- | --- | --- | --- |
| B01 | Dentoalveolar posterior mandibula kanan | Sebagian relevan | Menurut P01, area berpotensi relevan, tetapi sorotan tidak menunjukkan indikator yang paling spesifik. |
| B02 | Ramus kanan, korpus, dan dentoalveolar posterior mandibula bilateral | Relevan | P01 mengaitkan sorotan ramus/korpus dengan potensi dimorfisme, sambil mencatat keterlibatan area lain. |
| B03 | Area nonanatomi | Tidak relevan | P01 tidak menghubungkan sorotan dengan struktur rahang, gigi, atau struktur kraniofasial yang disebut dalam alasannya. |
| B04 | Korpus mandibula bilateral | Sebagian relevan | P01 menilai potensi relevansi mandibula belum membuat seluruh sorotan bersifat spesifik. |
| B05 | Prosesus alveolaris dan tulang mandibula sekitar akar gigi posterior | Relevan | P01 menyebut potensi relevansi korpus/ramus, tetapi juga mencatat sorotan dentoalveolar yang tidak khusus pada parameter morfometri utama. |
| B06 | Area nonanatomi | Tidak relevan | P01 menyebut aktivasi kuat pada latar di luar radiograf, yang mungkin berupa artefak atau padding. |
| B07 | Regio nasal kanan | Tidak relevan | P01 menyebut keterbatasan visualisasi, superimposisi, dan distorsi dalam menilai karakteristik morfometri area tersebut. |
| B08 | Regio nasal bagian tengah | Tidak relevan | P01 menilai batas struktur nasal tidak cukup jelas untuk identifikasi dan pengukuran yang akurat. |
| B09 | Dentoalveolar posterior mandibula kanan | Sebagian relevan | P01 menyebut sorotan tidak secara spesifik menunjukkan parameter morfometri utama. |
| B10 | Dentoalveolar posterior mandibula kiri; sisi kiri ditulis dua kali | Sebagian relevan | P01 menilai sorotan terbatas dan dominan dentoalveolar. Pengulangan sisi pada jawaban tidak ditafsirkan sebagai bilateral. |
| B11 | Dentoalveolar posterior mandibula kanan, bagian mahkota | Sebagian relevan | P01 menilai sorotan tidak mencakup korpus bilateral atau parameter morfometri utama secara jelas. |
| B12 | Dentoalveolar maksila bilateral | Sebagian relevan | Alasan P01 membahas mandibula; perbedaan struktur antara area dan alasan belum diklarifikasi. |
| B13 | Regio nasal | Sebagian relevan | P01 menyebut potensi variasi morfologi, disertai keterbatasan proyeksi panoramik. |
| B14 | Ramus mandibula kanan pasien | Sebagian relevan | P01 mengaitkan ramus/angulus dengan potensi relevansi, tetapi mencatat sorotan terbatas pada sebagian area. |
| B15 | Regio nasal bagian tengah | Sebagian relevan | P01 menyebut potensi relevansi dibatasi kemampuan visualisasi dan pengukuran pada radiograf panoramik. |
| B16 | Sinus maksilaris bilateral | Sebagian relevan | P01 menilai area berpotensi menjadi informasi tambahan, tetapi batas dan dimensinya sulit dinilai akurat dari proyeksi yang tersedia. |

Contoh B02 dan B03 pada **Gambar 6.5** memperlihatkan perbedaan yang membantu membaca kategori penilaian. B02 dinilai relevan dengan area yang disebut meliputi ramus, korpus, dan dentoalveolar mandibula, sedangkan B03 dinilai tidak relevan dengan jawaban area nonanatomi. Pada B03, catatan peta numerik juga menempatkan puncak pada padding. Kesesuaian deskripsi ini tetap merupakan pengamatan pada satu kasus, bukan pembuktian hubungan umum antara aktivasi padding dan kesalahan klasifikasi. B02 yang dinilai relevan juga tidak otomatis menjadi bukti bahwa model mengukur parameter anatomi yang sama dengan yang dipertimbangkan penilai.

![Contoh B02 dan B03 untuk telaah FKG](../../project/assets/bab6/gradcam_fkg_1.png)

**Gambar 6.5 Radiograf, heatmap, dan overlay kasus B02 dan B03 sebagai ilustrasi variasi penilaian**

Sorotan pada struktur anatomi juga tidak menghasilkan kategori yang selalu sama. P01 menilai B07 dan B08, yang disebut melibatkan regio nasal, sebagai tidak relevan, sedangkan B13 dan B15 yang juga disebut melibatkan regio nasal dinilai sebagian relevan. Perbedaan jawaban ini tidak diseragamkan secara sepihak karena konteks sorotan dan alasan setiap kasus dapat berbeda. Meskipun demikian, dengan hanya satu penilai dan tanpa klarifikasi tambahan, tingkat konsistensi penerapan kriteria tersebut belum dapat ditetapkan. Alasan tentang potensi dimorfisme pada struktur tertentu dibaca sebagai penjelasan P01, bukan konfirmasi bahwa struktur itu telah diukur atau terbukti digunakan model secara kausal.

Contoh B07 dan B12 pada **Gambar 6.6** menonjolkan perlunya membedakan lokasi sorotan, kategori penilaian, dan konsistensi teks alasan. B07 dinilai tidak relevan walaupun area yang disebut merupakan struktur anatomi, sehingga kategori tidak relevan tidak hanya berlaku pada padding. Sebaliknya, pada B12, P01 menyebut dentoalveolar maksila bilateral dan memilih sebagian relevan, tetapi alasannya merujuk mandibula. Catatan peta untuk B12 menempatkan puncak pada padding. Ketiga informasi tersebut dipertahankan sebagai pengamatan yang berbeda, bukan dipaksa menjadi satu penetapan lokasi anatomi yang pasti.

![Contoh B07 dan B12 untuk telaah FKG](../../project/assets/bab6/gradcam_fkg_2.png)

**Gambar 6.6 Radiograf, heatmap, dan overlay B07 dan B12 untuk memperlihatkan batas interpretasi jawaban**

Empat kasus, yaitu B03, B06, B08, dan B12, mempunyai puncak pada padding menurut catatan peta numerik. Dua kasus pertama disebut P01 sebagai area nonanatomi; B08 disebut regio nasal dan dinilai tidak relevan; B12 disebut maksila dan dinilai sebagian relevan. Lokasi puncak global tidak sama dengan seluruh area yang mungkin tampak menonjol bagi penilai. Oleh karena itu, pemeriksaan puncak dan jawaban bebas tidak diperlakukan sebagai dua pengukuran identik yang salah satunya harus menggantikan yang lain. Hasil tersebut lebih tepat menunjukkan perlunya instrumen area rujukan yang lebih terstruktur apabila penelitian selanjutnya ingin mengukur ketepatan lokalisasi.

Jika dikelompokkan menurut status prediksi, delapan kasus benar terdiri atas dua relevan dan enam sebagian relevan, sedangkan delapan kasus salah terdiri atas empat sebagian relevan dan empat tidak relevan. Angka ini hanya menerangkan komposisi jawaban pada paket yang tersedia. Perbedaan aturan pemilihan contoh benar dan salah, serta ketidakseimbangan strata di setiap skenario, menghalangi penggunaan angka tersebut untuk menyimpulkan bahwa ketepatan prediksi menyebabkan sorotan yang lebih anatomis. Penilaian P01 juga tidak digunakan untuk mengubah label aktual, mengeluarkan citra, mengubah ambang, atau memilih ulang model setelah pengujian.

Secara keseluruhan, kategori sebagian relevan yang mendominasi memperlihatkan bahwa sorotan pada contoh terpilih belum dapat dipahami sebagai dukungan anatomis yang tegas dan seragam. P01 kerap mencatat struktur yang berpotensi relevan sambil membatasi penafsirannya karena sorotan tidak spesifik atau karakteristik proyeksi. Di sisi lain, adanya kasus dengan sorotan nonanatomi memperlihatkan bahwa ketepatan klasifikasi dan kewajaran lokasi sorotan perlu dievaluasi sebagai dua aspek yang berbeda. Telaah ini melengkapi analisis kuantitatif dengan perspektif penilai dari FKG, tetapi tidak mengubahnya menjadi validasi klinis atau standar acuan lokalisasi.

## 6.4 Keterbatasan dan Ringkasan Temuan

Interpretasi hasil dibatasi oleh cakupan dua sumber dan satu pembagian data yang tetap. Tiga *seed* memberi gambaran variasi pelatihan pada set uji yang sama, bukan ketidakpastian akibat pengambilan sampel populasi baru. Ukuran data pelatihan FKG UB lebih kecil daripada IIUM, dan jumlah citra uji kedua sumber juga tidak sama. Oleh karena itu, perbandingan model sumber tidak dapat memisahkan pengaruh ukuran data, komposisi subjek, perangkat panoramik, maupun prosedur akuisisi. Hasil pengujian lintas sumber menggambarkan rancangan yang diamati dan tidak digeneralisasikan sebagai efek etnis, perangkat tertentu, atau semua populasi dewasa.

Unit analisis penelitian adalah citra, bukan pasien unik yang seluruh keterkaitannya telah diverifikasi. Pengelompokan citra yang berkaitan membantu menjaga pembagian data, tetapi tidak menggantikan identitas pasien yang otoritatif. Pencarian hiperparameter juga dibatasi empat kandidat dengan satu *seed*, sehingga hasil terpilih tidak mewakili pencarian menyeluruh. Tidak ada pengujian inferensial yang dirancang untuk menyatakan signifikansi statistik antar-skenario atau konfigurasi. Dengan demikian, pembahasan tentang nilai yang lebih tinggi, lebih rendah, atau lebih bervariasi merupakan deskripsi hasil eksperimen, bukan klaim kepastian perbedaan pada populasi.

Grad-CAM memiliki batas yang berbeda dari metrik klasifikasi. Peta berasal dari representasi spasial kasar yang diinterpolasi dan dinormalisasi per citra, sehingga warna dan luas sorotan tidak menyediakan ukuran biologis langsung. Aktivasi pada padding perlu diperhatikan, tetapi belum membuktikan ketergantungan prediksi secara kausal. Delapan contoh awal dan 16 kasus tambahan juga bukan satu sampel tunggal yang dipilih dengan prosedur sama; satu radiograf muncul pada kedua kelompok sehingga gabungannya tidak boleh dihitung sebagai 24 radiograf unik. Target label acuan pada analisis awal dan target prediksi pada telaah tambahan menjawab pertanyaan yang berbeda, khususnya pada kesalahan klasifikasi.

Telaah tambahan hanya melibatkan satu penilai dari FKG pada tahap pendidikan profesi, sehingga hasil dapat dipengaruhi subjektivitas individual dan tidak memungkinkan pengukuran kesepakatan antarpenilai. Pemilihan contoh benar dengan mempertimbangkan aktivasi mandibula membatasi keterwakilan temuan. Sebagian jawaban bebas juga memerlukan klarifikasi agar lokasi dan alasannya tidak ditafsirkan secara berlebihan. Selain itu, penanda alat yang masih terlihat membatasi klaim penyamaran sumber. Tanpa anotasi area rujukan independen dan rancangan lokalisasi yang sesuai, hasil tidak dinyatakan sebagai standar acuan, validasi oleh pakar, atau dasar kesiapan klinis.

Temuan utama penelitian adalah bahwa penerapan EfficientNet-B4 menghasilkan kinerja internal dan lintas sumber yang berbeda, dengan penurunan dua arah yang tidak simetris. Model IIUM mencapai BA internal tertinggi, tetapi menunjukkan selisih internal–lintas sumber terbesar. Penyesuaian hiperparameter berdasarkan validasi tidak meningkatkan rerata skor uji FKG UB dalam ruang pencarian yang digunakan. Analisis Grad-CAM memperlihatkan variasi sorotan anatomis dan nonanatomis; telaah satu penilai dari FKG didominasi kategori sebagian relevan. Ketiga temuan tersebut mendukung pembacaan model melalui kinerja uji dan keterbatasan interpretasi secara bersamaan, bukan penilaian berdasarkan satu angka akurasi atau penampilan heatmap saja.
