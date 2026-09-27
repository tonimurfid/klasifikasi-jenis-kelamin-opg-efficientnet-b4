# Telaah A — Bab 4.1 Dzaki dan konteks visual rancangan Bab 4.2–4.8

Tanggal: 27 September 2026. Objek: `/home/ubuntu/skripsi/docs/references/Skripsi_DzakiRafifMalik_215150207111004.pdf`. Mode: READ ONLY naskah. Tidak memeriksa atau mengedit draft Fatoni; pemeriksaan tersebut menjadi lingkup agen lain.

## 1. Kesimpulan untuk evaluator

Bab 4.1 Dzaki yang aktual adalah **Pengumpulan Dataset**, bukan ringkasan seluruh pipeline. Bagian ini berada pada PDF 62–64, halaman tercetak 44–46, dan terdiri dari paragraf serta empat anak subbab; **tidak terdapat tabel atau diagram di dalam 4.1**. Gambar 4.1 yang terlihat pada PDF 64/tercetak 46 sudah berada di bawah judul **4.2 Perancangan Arsitektur Algoritma**. Empat paragraf pembuka Bab 4 pada PDF 62/tercetak 44 juga bukan isi subbab 4.1.

Rancangan pipeline Dzaki tersebar: pengenalan data di 4.1; gambaran arsitektur di 4.2; rincian modul di 4.3; mekanisme khusus pelabelan domain di 4.4; propagasi maju/mundur di 4.5–4.6; orkestrasi pelatihan di 4.7; inferensi di 4.8. Karena draft Fatoni 4.1 dimaksudkan merangkum pipeline, pembanding fungsional yang tepat adalah pembuka Bab 4 dan rangkaian 4.1–4.8 Dzaki, khususnya Gambar 4.1, 4.2, 4.13, dan 4.14; bukan 4.1 versus 4.1 berdasarkan nomor saja.

Pelajaran utama untuk skripsi klasifikasi sex pada OPG dengan EfficientNet-B4 adalah cara mengurutkan **data → rancangan model → pelatihan → prediksi**, membedakan gambaran umum dan rincian, serta memasangkan diagram dengan penjelasan masukan, proses, keluaran, dan kondisi. Bukan mengadopsi algoritma NIDS, arsitektur adversarial, klasterisasi, atau label domain semu Dzaki.

## 2. Metode, penomoran, dan bukti visual

PDF memiliki 195 halaman. Nomor PDF dalam laporan ini memakai hitungan satu-based pada pembaca PDF; indeks PyMuPDF memakai zero-based. Dalam rentang yang diperiksa, nomor tercetak = nomor PDF − 18. Seluruh halaman PDF 62–77 dirender memakai PyMuPDF pada skala 1,7× ke direktori sementara `/tmp/dzaki-visual-20260927-FczGVH/`, lalu **setiap gambar dibuka dan dilihat melalui `view_image`**. Ekstraksi teks dipakai sebagai bantuan pembacaan, bukan pengganti pemeriksaan visual. Detail Gambar 4.2 dan 4.13 dirender ulang dengan clip pada skala 3× dan juga dilihat melalui `view_image`.

| PDF | Indeks | Tercetak | Screenshot yang benar-benar dilihat | Bukti/objek visual |
| --- | --- | --- | --- | --- |
| 62 | 61 | 44 | [pdf-062.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-062.png) | Judul Bab 4, empat paragraf pembuka, judul 4.1, paragraf pengantar, awal 4.1.1 |
| 63 | 62 | 45 | [pdf-063.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-063.png) | Lanjutan 4.1.1, 4.1.2, 4.1.3, awal 4.1.4; seluruhnya naratif |
| 64 | 63 | 46 | [pdf-064.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-064.png) | Dua paragraf akhir 4.1.4; batas 4.2; Gambar 4.1 dan awal penjelasannya |
| 65 | 64 | 47 | [pdf-065.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-065.png) | Penjelasan Gambar 4.1; Gambar 4.2 arsitektur dan dimensi jaringan |
| 66 | 65 | 48 | [pdf-066.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-066.png) | Akhir 4.2; 4.3.1; Gambar 4.3 transformasi linear–normalisasi–ELU |
| 67 | 66 | 49 | [pdf-067.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-067.png) | 4.3.2; Gambar 4.4 ekstraktor fitur dan arah propagasi |
| 68 | 67 | 50 | [pdf-068.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-068.png) | 4.3.3; Gambar 4.5 klasifikasi kelas dan dua loss |
| 69 | 68 | 51 | [pdf-069.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-069.png) | 4.3.4; Gambar 4.6 klasifikasi domain dengan label semu |
| 70 | 69 | 52 | [pdf-070.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-070.png) | 4.4; Gambar 4.7 pembentukan label semu dan masukan label lama |
| 71 | 70 | 53 | [pdf-071.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-071.png) | 4.4.1; Gambar 4.8 alur klasterisasi dengan keputusan/loop |
| 72 | 71 | 54 | [pdf-072.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-072.png) | 4.4.2; Gambar 4.9 alur pembentukan matriks ketidaksesuaian |
| 73 | 72 | 55 | [pdf-073.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-073.png) | 4.4.3; Gambar 4.10 pencocokan dengan cabang keputusan |
| 74 | 73 | 56 | [pdf-074.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-074.png) | 4.5; Gambar 4.11 propagasi maju, cabang loss, dan penggabungan |
| 75 | 74 | 57 | [pdf-075.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-075.png) | 4.6; Gambar 4.12 propagasi mundur dan pembaruan bobot |
| 76 | 75 | 58 | [pdf-076.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-076.png) | 4.7; Gambar 4.13 orkestrasi pelatihan dalam dua kolom |
| 77 | 76 | 59 | [pdf-077.png](/tmp/dzaki-visual-20260927-FczGVH/pdf-077.png) | Akhir 4.7; 4.8; Gambar 4.14 inferensi |

Pembesaran yang juga benar-benar dilihat: [detail Gambar 4.2, PDF 65/47](/tmp/dzaki-visual-20260927-FczGVH/pdf-065-detail.png) dan [detail Gambar 4.13, PDF 76/58](/tmp/dzaki-visual-20260927-FczGVH/pdf-076-detail.png). Screenshot berada di `/tmp`, sehingga merupakan bukti sesi yang dapat hilang ketika lingkungan sementara dibersihkan; bukan artefak permanen proyek.

## 3. Fungsi, urutan, dan struktur aktual Bab 4.1

### 3.1 Pembuka Bab 4 — pisahkan dari 4.1

Pada PDF 62/tercetak 44, judul bab berada di tengah, kemudian empat paragraf sebelum judul 4.1. Fungsinya sebagai peta baca Bab Perancangan:

1. Menempatkan Bab 4 sebagai penghubung teori Bab 2 dan implementasi Bab 5, lalu mengenalkan karakteristik dan heterogenitas dataset.
2. Meringkas kerangka model, ekstraktor fitur, dan dua kepala prediksi.
3. Meringkas pelabelan domain semu yang iteratif.
4. Mengantar propagasi maju/mundur, pembaruan parameter, inferensi, dan evaluasi yang dirujuk ke Bab 6.

Jadi, Dzaki memang memiliki ringkasan lintas pipeline, tetapi letaknya pada pembuka bab dan diperinci dalam subbab berikutnya. Tidak tepat menghitung seluruh teks PDF 62 sebagai isi 4.1.

### 3.2 Isi 4.1 secara berurutan

| Unit | Posisi | Struktur paragraf dan fungsi |
| --- | --- | --- |
| Pengantar 4.1 | PDF 62/44 | Satu paragraf: menyebut tiga dataset, alasan pemilihan umum, dan peran dataset untuk pengembangan/pengujian lintas lingkungan |
| 4.1.1 ToN-IoT | PDF 62–63/44–45 | Satu paragraf yang terbelah halaman: asal/tahun, konteks IoT, jenis data, alat ekstraksi, jumlah/contoh fitur, jumlah dan persentase dua kelas, sitasi |
| 4.1.2 UNSW-NB15 | PDF 63/45 | Satu paragraf: asal/tahun, skenario pembentukan data, alat ekstraksi, jumlah/contoh fitur, komposisi kelas, sitasi |
| 4.1.3 CIC-IDS2018 | PDF 63/45 | Satu paragraf: lembaga/tahun, lingkungan simulasi dan aktivitas, alat ekstraksi, jumlah/contoh fitur, komposisi kelas, sitasi |
| 4.1.4 Teknik Ekstraksi Fitur | PDF 63–64/45–46 | Tiga paragraf: sintesis alat dan jumlah fitur; perbandingan karakter dataset; masalah perbedaan skema fitur serta rujukan standardisasi |

Susunan ini bergerak dari alasan pemilihan, deskripsi sumber satu per satu, lalu sintesis kebutuhan keseragaman masukan. Bagian akhir menjadi jembatan konseptual ke arsitektur 4.2. Namun, paragraf standardisasi masih melaporkan usulan penelitian terdahulu; bagian ini sendiri belum menetapkan secara eksplisit varian/skema final yang digunakan penulis.

### 3.3 Tabel, diagram, dan tata letak

Tidak ada tabel dan tidak ada diagram dalam 4.1. Angka fitur serta distribusi kelas disisipkan dalam paragraf, bukan disajikan sebagai tabel komparatif. Heading 4.1 dan 4.1.x tebal, sejajar kiri; isi rata kiri-kanan dengan inden baris pertama. Sitasi menutup deskripsi dataset. Paragraf ToN-IoT terputus antarhalaman; 4.1.4 juga melintas halaman. PDF 64/46 menampung akhir 4.1 dan awal 4.2 sekaligus, sehingga batas berdasarkan heading lebih dapat diandalkan daripada batas halaman.

Tingkat detail 4.1 cukup spesifik untuk **profil dataset** (asal, fitur, kelas), tetapi terbatas untuk **prosedur pengumpulan operasional**: pada bagian ini belum terlihat langkah memperoleh berkas, versi/berkas yang dipakai, seleksi sampel, penanganan duplikasi, atau jumlah akhir setelah pemrosesan. Keterangan ini adalah batas isi 4.1 yang diperiksa, bukan klaim bahwa informasi tersebut tidak ada di bagian lain skripsi.

## 4. Konteks visual 4.2–4.8: fungsi masing-masing representasi

### 4.2 — gambaran hubungan sistem dan arsitektur konkret

**Gambar 4.1, PDF 64/46:** diagram blok dari multi-dataset ke ekstraksi fitur, lalu dua cabang klasifikasi. Bingkai putus-putus memisahkan blok pelatihan dan generasi label domain semu. Di bawah cabang kelas terdapat loss klasifikasi dan entropy; cabang domain terhubung loss adversarial. Cabang kanan berisi ekstraksi fitur invarian, klasterisasi, dan pencocokan. Ini diagram hubungan komponen, bukan flowchart lengkap yang menunjukkan urutan epoch atau kapan model disimpan.

**Gambar 4.2, PDF 65/47:** arsitektur utama dilengkapi pembesaran konseptual tiga bagian jaringan. Label dimensi menunjukkan ekstraktor 39→64→32→16→10, klasifikasi kelas 10→2, dan klasifikasi domain 10→64→32→16→k. Panah besar menghubungkan modul ke detailnya; bingkai model dan generator label semu membedakan lingkup komponen. Fungsinya menjawab “model tersusun dari apa dan seberapa besar representasinya?”, bukan “bagaimana keseluruhan eksperimen berjalan?”. Detail ini benar-benar terbaca pada crop 3×.

Penjelasan Gambar 4.1 melintas PDF 64–65; penjelasan Gambar 4.2 melintas PDF 65–66. Karena itu, pembacaan diagram harus mencakup halaman lanjutan, bukan caption saja.

### 4.3 — pemecahan arsitektur menjadi modul

- **Gambar 4.3, PDF 66/48:** tensor masuk → transformasi linear → batch normalization → ELU → tensor keluar, dalam bingkai modul; legenda membedakan panah propagasi maju dan mundur.
- **Gambar 4.4, PDF 67/49:** beberapa modul linear berantai, keluaran bercabang ke klasifikasi domain/kelas, dan representasi GRL; legenda arah propagasi kembali digunakan.
- **Gambar 4.5, PDF 68/50:** fitur → lapisan klasifikasi C kelas → entropy loss dan cross-entropy loss.
- **Gambar 4.6, PDF 69/51:** fitur → modul linear berulang → klasifikasi D domain → cross-entropy loss, dengan label domain semu masuk dari atas.

Pola penulisan berulang: heading, diagram/caption, paragraf yang menyatakan tujuan modul, penjelasan urutan pengolahan, lalu peran keluaran atau mekanisme khusus. Umumnya tiga paragraf penjelasan pada setiap modul. Kekuatan strukturnya ialah keterhubungan diagram dan narasi; kekurangannya, beberapa kalimat tetap generik, misalnya “biasanya” pada penjelasan lapisan klasifikasi, bukan spesifikasi pilihan final.

### 4.4 — hierarki mekanisme khusus dan flowchart algoritmik

**Gambar 4.7, PDF 70/52** adalah overview generasi label semu: dataset → ekstraksi fitur lapisan N−2/N−1 → klasterisasi → pencocokan → label baru; label klaster lama masuk ke pencocokan. Rincian berikutnya berada di **Gambar 4.8, PDF 71/53** (keputusan pusat berubah dan panah ulang), **Gambar 4.9, PDF 72/54** (label baru/lama menjadi matriks ketidaksesuaian), dan **Gambar 4.10, PDF 73/55** (reduksi matriks, keputusan jumlah garis, penyesuaian ulang, pasangan optimal). Narasi terakhir berlanjut hingga PDF 74/56.

Yang dapat ditransfer hanya strategi dokumentasi **overview → subproses penting → masukan/keluaran eksplisit**. Prosedur ini khusus masalah domain Dzaki; tidak menjadi kebutuhan otomatis klasifikasi sex OPG.

### 4.5–4.6 — jalur komputasi pelatihan

**Gambar 4.11, PDF 74/56:** batch dan pseudo-label masuk, ekstraksi fitur, percabangan klasifikasi, perhitungan loss terpisah, penggabungan total loss, keluaran loss dan prediksi batch. Batang hitam menandai pemisahan/penggabungan jalur; narasi berlanjut PDF 75/57.

**Gambar 4.12, PDF 75/57:** total loss masuk, gradien dua classifier dihitung, bobot diperbarui, gradien domain dikalikan lambda negatif, lalu gradien dan bobot ekstraktor diperbarui, menghasilkan model terbarui. Narasi berlanjut PDF 76/58. Diagram ini lebih rinci daripada overview model, tetapi bukan bukti bahwa urutan program aktual persis demikian; kode tidak diperiksa.

### 4.7 — orkestrasi pelatihan

**Gambar 4.13, PDF 76/58:** dua kolom yang dihubungkan konektor A. Kolom kiri memuat dataset, inisialisasi variabel/parameter, pemisahan domain, pemuatan data **latih, uji, dan validasi**, inisialisasi model, laju pembelajaran, optimizer, dan scheduler. Kolom kanan memuat keputusan batas epoch, keputusan `epoch % 2 == 0`, generasi label semu bila benar, propagasi maju/mundur, penyimpanan dan keluaran model. Detail alur dikonfirmasi melalui crop 3×.

Diagram ini merupakan pembanding terdekat bagi tahap pelatihan dalam ringkasan pipeline Fatoni. Namun, beberapa rincian tidak boleh ditiru tanpa koreksi: cabang “Tidak” dari keputusan batas epoch tidak tergambar menuju keluaran/selesai; kenaikan epoch tidak terlihat; panah ulang berasal dari propagasi mundur sementara penyimpanan juga berada sesudahnya sehingga posisi penyimpanan dalam loop kurang tegas. Narasi PDF 77/59 menyatakan model disimpan setelah setiap epoch, tetapi diagram belum mengikat seluruh urutan tersebut secara tuntas.

### 4.8 — jalur inferensi yang dipisahkan

**Gambar 4.14, PDF 77/59:** mulai → data uji → ekstraktor fitur → klasifikasi kelas → keluaran kelas → selesai. Tidak ada classifier domain, loss, pembentukan label semu, atau pembaruan bobot pada jalur ini. Dua paragraf di bawahnya menjelaskan pengolahan data uji dan keluaran klasifikasi. Pemisahan training versus inference ini sangat berguna secara struktural bagi skripsi OPG.

## 5. Tingkat perincian rancangan dan catatan kritis

Penilaian keseluruhan: **rinci pada dekomposisi komponen dan visualisasi langkah, tetapi belum sepenuhnya operasional/replikatif dalam rentang ini**. Empat belas gambar (4.1–4.14) menyajikan beberapa tingkat abstraksi; tidak ada tabel dalam seluruh rentang PDF 62–77 yang dilihat.

Kekuatan yang dapat dijadikan teladan:

1. Urutan data → model → modul → prosedur → pelatihan → prediksi mudah ditelusuri.
2. Diagram hubungan komponen berbeda fungsi dari flowchart algoritmik; arsitektur disertai dimensi, sedangkan flowchart memakai mulai/selesai, proses, input/output, keputusan, loop, dan konektor.
3. Caption berada di bawah gambar dan narasi merujuk nomor gambar secara eksplisit.
4. Penjelasan tidak berhenti pada daftar nama komponen, melainkan menerangkan masukan, perpindahan representasi, keluaran, dan fungsi tahap.
5. Training dan inference tidak diperlakukan sebagai jalur yang identik.

Batas dan ketidakkonsistenan yang nyata:

| Temuan | Bukti | Implikasi editorial |
| --- | --- | --- |
| Pembuka menyebut label semu diperbarui setiap epoch; detail menyebut epoch genap | PDF 62/44 vs keputusan Gambar 4.13 PDF 76/58 dan narasi PDF 77/59 | Ringkasan dan prosedur rinci harus memakai frekuensi yang sama |
| Statistik 87,35% benign dan 12,65% serangan disebut “seimbang” | PDF 63/45; perbandingan “lebih seimbang” juga muncul PDF 64/46 | Statistik perlu ditafsirkan dengan istilah yang akurat; jangan menyalin klaim seimbang begitu saja |
| Fitur asli 44/49/75, rujukan standardisasi 12/43, tetapi input model 39 | PDF 63–64/45–46 vs Gambar 4.2 dan narasi PDF 65/47 | Dalam rentang ini jembatan seleksi/konversi menuju 39 belum dijelaskan secara operasional |
| Diagram memuat validasi; narasi pembagian data di halaman yang sama hanya menyebut latih/pengujian | Gambar 4.13 dan paragraf PDF 76/58 | Narasi dan diagram harus mencakup subset yang sama |
| Loop pelatihan belum lengkap secara visual | Gambar 4.13 PDF 76/58, crop detail | Tampilkan kenaikan epoch, cabang berhenti, dan checkpoint dalam loop yang tegas |
| Nama komponen pelatihan disebut, tetapi nilai/pilihan final belum tampak | PDF 76–77/58–59 | Overview boleh ringkas; rincian lain harus menyediakan konfigurasi yang dapat ditelusuri |

Catatan tambahan: pembuka menyebut dropout (PDF 62/44), tetapi Gambar 4.3 modul linear hanya menunjukkan transformasi linear, batch normalization, dan ELU (PDF 66/48). Posisi dropout belum dapat ditentukan dari gambar tersebut; ini bukan bukti dropout tidak dipakai. Begitu pula, claim manfaat generalisasi dalam narasi rancangan bukan hasil empiris yang telah diverifikasi oleh penelaahan ini.

## 6. Pelajaran transfer ke klasifikasi sex OPG EfficientNet-B4

Bagian ini adalah saran struktur dokumentasi untuk target yang disebut pengguna, **bukan hasil pemeriksaan draft Fatoni atau verifikasi dataset/model target**. Tidak ada usulan mengadopsi algoritma NIDS.

### 6.1 Pemetaan berdasarkan fungsi, bukan nomor

| Fungsi yang diperlukan pada ringkasan pipeline target | Pembanding Dzaki yang relevan | Transfer yang masuk akal |
| --- | --- | --- |
| Orientasi keseluruhan rancangan | Pembuka Bab 4 PDF 62/44; Gambar 4.1 PDF 64/46 | Nyatakan tujuan, tahap utama, dan hubungan antartahap sebelum rincian |
| Asal dan karakter data | 4.1 PDF 62–64/44–46 | Jelaskan sumber OPG, unit citra/subjek, dasar label sex, jumlah kelas, seleksi data dan batas penggunaan |
| Model dan representasi | Gambar 4.2 PDF 65/47; pola modul 4.3 | Sajikan citra masukan → backbone EfficientNet-B4 → kepala klasifikasi → keluaran; beri spesifikasi yang benar-benar dipilih |
| Proses belajar | 4.5–4.7 PDF 74–77/56–59, terutama Gambar 4.13 | Ringkas batch, forward, loss, pembaruan bobot, validasi, dan pemilihan checkpoint tanpa mekanisme domain khusus Dzaki |
| Prediksi | 4.8/Gambar 4.14 PDF 77/59 | Pisahkan citra uji, prapemrosesan yang sesuai, model terpilih, dan keluaran kelas/probabilitas dari proses belajar |
| Evaluasi | Pembuka Bab 4 merujuk Bab 6 PDF 62/44 | Nyatakan tempat/protokol evaluasi; isi metrik/evaluasi Dzaki di luar rentang ini tidak diperiksa |

Dengan pemetaan tersebut, Fatoni 4.1 dapat sah berupa overview pipeline meskipun Dzaki 4.1 hanya pengumpulan dataset. Pertanyaan evaluator yang tepat: apakah fungsi penting sudah terwakili, apakah urutannya benar, dan apakah setiap keputusan punya rujukan rincian? Bukan apakah jumlah anak subbab atau gambar identik.

### 6.2 Susunan paragraf dan visual yang disarankan

Untuk ringkasan pipeline target, pola minimum yang masuk akal ialah: paragraf tujuan/masukan/keluaran; diagram alur utama; penjelasan berurutan tentang data dan pelabelan, pembagian subset, prapemrosesan, model/pelatihan, kemudian inferensi/evaluasi. Untuk setiap tahap, gunakan pola **apa masuk → tindakan/keputusan → apa keluar → ke mana diteruskan**. Tutup dengan rujukan ke subbab detail agar overview tidak menjadi duplikasi seluruh bab.

Satu diagram overview cukup bila seluruh alur terbaca. Diagram model dan flowchart pelatihan tambahan hanya diperlukan bila masing-masing menjelaskan hubungan yang berbeda. Tidak perlu meniru jumlah 14 gambar atau membuat subbab khusus propagasi mundur jika tidak memberi nilai penjelasan pada metode target.

Hal yang layak dibuat eksplisit dalam rancangan target, dengan nilainya diisi berdasarkan penelitian aktual:

- Asal data, izin/ruang lingkup penggunaan, kriteria inklusi-eksklusi, sumber label sex, unit analisis, dan distribusi kelas. Jangan mengarang jumlah ataupun kualitas label.
- Pemisahan latih/validasi/uji; bila ada lebih dari satu citra per subjek, jelaskan pengelompokan subjek agar tidak melintas subset. Tunjukkan di mana seleksi/duplikasi ditangani.
- Prapemrosesan yang benar-benar digunakan: misalnya aturan ukuran, kanal, normalisasi, dan transformasi. Bedakan augmentasi training dari transformasi validasi/uji; jangan menetapkan teknik tertentu hanya karena contoh Dzaki memilikinya.
- Peran EfficientNet-B4, sumber/inisialisasi bobot, strategi pembekuan/fine-tuning, kepala klasifikasi dan bentuk keluaran. Pastikan narasi, diagram, dan implementasi menggunakan pilihan yang sama.
- Konfigurasi pelatihan (loss, optimizer, learning rate, batch size, batas epoch, scheduler bila dipakai), aturan validasi, kriteria checkpoint, dan kondisi berhenti; cantumkan nilainya di bagian detail atau tabel konfigurasi.
- Inferensi memakai model terpilih tanpa pembaruan bobot; aturan pemetaan keluaran ke label harus jelas. Evaluasi akhir dibedakan dari validasi untuk pemilihan model.

Saran tabel dataset atau konfigurasi adalah perbaikan dokumentasi target, **bukan sesuatu yang ditemukan pada 4.1 Dzaki**. Yang ditransfer dari Dzaki adalah kebutuhan menampilkan karakteristik dan keputusan; format penyajiannya dapat lebih ringkas daripada paragraf angka berulang.

### 6.3 Yang tidak ditransfer

Jangan mengadopsi input fitur tabular 39, label benign/attack, classifier domain, GRL, pembelajaran adversarial, entropy loss tambahan, K-Means, Kuhn-Munkres, label domain semu, atau pemisahan source/target domain hanya karena tercantum pada contoh Dzaki. Komponen tersebut menjawab masalah penelitian Dzaki, bukan kebutuhan bawaan klasifikasi sex OPG EfficientNet-B4. Tidak ada rekomendasi perubahan algoritma target dalam telaah ini.

## 7. Keterbatasan dan keputusan akhir

1. Semua halaman utama 4.1 dan semua halaman konteks PDF 62–77 telah dilihat secara visual. Pemeriksaan tidak hanya memakai teks hasil ekstraksi. Dua diagram yang kecil juga diperbesar.
2. Rentang ini tidak mencakup seluruh metodologi sebelumnya, implementasi Bab 5, hasil/evaluasi Bab 6, lampiran, atau kode. Informasi yang tidak tampak di rentang ini mungkin dijelaskan di sana.
3. Asal/tahun/angka dataset merupakan isi naskah, bukan fakta eksternal yang diverifikasi ulang. Telaah ini menilai struktur dan konsistensi internal, bukan melakukan audit bibliografi atau validasi algoritmik.
4. Screenshot adalah render halaman PDF, bukan tangkapan antarmuka pembaca PDF. Nomor halaman tercetak diperiksa pada footer gambar; nomor PDF berasal dari halaman yang dirender.
5. Belum ada penilaian langsung atas Fatoni. Pernyataan bahwa Fatoni 4.1 merangkum pipeline berasal dari arahan pengguna dan dipakai untuk menentukan pembanding fungsional.
6. Naskah sumber tidak diubah. Berkas gambar hanya dibuat di `/tmp`; satu-satunya berkas proyek yang ditambahkan adalah laporan ini melalui `apply_patch`.

**Keputusan akhir penelaah A:** gunakan Dzaki sebagai contoh penyusunan rancangan berlapis dan penghubungan gambar–narasi. Untuk mengevaluasi overview Fatoni 4.1, pakai keseluruhan fungsi pembuka dan 4.1–4.8 Dzaki, bukan menjadikan subbab Pengumpulan Dataset sebagai batas cakupan. Pertahankan pemisahan arsitektur, proses pelatihan, dan inferensi; tingkatkan kejelasan keputusan operasional dan konsistensi diagram tanpa membawa algoritma NIDS ke target OPG.
