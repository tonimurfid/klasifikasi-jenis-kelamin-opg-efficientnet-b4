# Audit hasil eksperimen dan bahan Bab VI

Tanggal pemeriksaan: 29 Oktober 2026. Ini laporan kerja internal, bukan teks yang langsung ditempel seluruhnya ke skripsi.

## 1. Sumber dan batas audit

Arsip sumber: `hasil_eksperimen_analisis.tar.gz`; SHA-256 `488924e77500ef737489c60f8ae8a664dfc5111ad1f677178414f06c3983e711`. Arsip berisi 204 berkas dan berasal dari study `beedb70b573b5a24`. Konfigurasi beku mencatat PyTorch 2.5.1+cu124, Torchvision 0.20.1+cu124, Python 3.12.12, GPU NVIDIA L40, batch 8, empat pekerja, dan mixed precision nonaktif. Identitas kode tercatat `3d45f1de46b2b86ab2493679f1dbdcdce12b2becf8b83bec08c2c1307a408948` pada revisi `38e60f8cd8962614bee05b2b63593a7998728813`.

Pembacaan arsip tidak mengekstrak berkas ke lokasi study aktif. Script audit tersendiri menghasilkan salinan tabel, grafik SVG, dan pasangan visualisasi pada `assets/analisis_eksperimen_20261029/`. Script tidak melakukan training, inferensi ulang, perubahan ambang, atau pemilihan ulang contoh citra. Jalankan ulang dengan `implementation/.venv/bin/python scripts/analyze_experiment_archive.py`.

| Pemeriksaan | Hasil |
|---|---|
| Hash seluruh 24 CSV prediksi terhadap registry evaluasi | Cocok |
| Penghitungan ulang seluruh metrik 24 slot dari CSV | Cocok persis |
| Identitas sumber/model/seed/konfigurasi/checkpoint pada baris CSV | Konsisten dengan slot evaluasi |
| Identitas sampel berulang dalam satu slot | Tidak ditemukan |
| Hash catatan empat kandidat pada setiap keputusan pemilihan | Cocok |
| Kandidat terpilih berdasarkan BA, BCE, lalu urutan | FKG UB C03; IIUM C01 |
| Panjang history dan checkpoint terakhir yang dipilih terhadap result | Cocok pada 17 run unik |
| Hash checkpoint yang dicatat pada alias terhadap run asal | Cocok |
| Rerata dan SD sampel seluruh baris tabel skenario | Cocok dalam toleransi 10⁻¹² |
| Rerata dan SD gap yang dihitung berpasangan per seed | Cocok dalam toleransi 10⁻¹² |
| Metadata Grad-CAM | 32 slot, 8 identitas, target mengikuti label acuan |

Audit lanjutan menggunakan perhitungan confusion matrix dan AUC pasangan positif–negatif yang terpisah dari implementasi metrik produksi. Penghitungan BCE dari logit CSV memakai toleransi absolut/relatif 10⁻⁶ terhadap rekaman float32. Audit juga memutar ulang aturan checkpoint dan patience per epoch, mengikat evaluasi ke registry pengembangan dan run final, serta mencocokkan identitas/label uji dengan manifest lokal yang hash-nya sesuai konfigurasi beku. Hasil formal pada `assets/analisis_eksperimen_20261029/audit.json` adalah **passed_with_warnings**, bukan klaim tanpa catatan. Seluruh 32 perbandingan probabilitas Grad-CAM melampaui toleransi pemeriksaan 10⁻⁶, tetapi keputusan kelas dan referensi checkpoint tetap sama.

Checkpoint biner sengaja tidak disertakan. Karena itu, audit **tidak** memverifikasi hash berkas bobot yang sebenarnya, menjalankan ulang prediksi, atau menjamin artefak berasal dari proses yang tidak dimodifikasi. Audit ini memeriksa konsistensi rekaman yang diterima. Tidak dilakukan QC baru, verifikasi usia individual, atau pencocokan ulang seluruh piksel dataset melalui arsip ini. Status `git_dirty` pada rekaman bukan bukti perubahan kode; sumber perubahan lokal tidak bisa ditentukan hanya dari status boolean. Pada percakapan eksekusi sebelumnya, folder dataset tak terlacak telah ditemukan sebagai penyebab status tersebut.

## 2. Jumlah percobaan dan keputusan tuning

Terdapat delapan run pencarian, dua sumber × empat kandidat, seluruhnya menggunakan seed 8128. Pelatihan final mempunyai 12 slot, tetapi hanya sembilan run unik: enam FKG UB (dua konfigurasi × tiga seed) dan tiga IIUM. Tiga slot selected IIUM merupakan alias baseline karena kandidat C01 sama dengan baseline. Dengan demikian, 17 history unik = delapan pencarian + sembilan final. Jangan menyebut pelatihan final sebagai 12 model independen.

| Sumber | Kandidat terpilih | LR | Weight decay | BA validasi pencarian | Hubungan baseline |
|---|---|---:|---:|---:|---|
| FKG UB | C03 | 0,0001 | 0,0001 | 91,67% | Berbeda pada weight decay |
| IIUM | C01 | 0,0001 | 0 | 96,05% | Sama; gunakan alias |

Terdapat 24 slot evaluasi = empat skenario × dua konfigurasi × tiga seed. Karena alias IIUM, hanya 18 pasangan checkpoint–set uji unik. Angka 32 pada Grad-CAM adalah jumlah slot pelaporan, bukan 32 citra atau 32 checkpoint independen.

## 3. Ringkasan hasil uji untuk Bab VI

Semua angka berikut merupakan rerata ± SD sampel antar-tiga-seed pada pembagian tetap. Nilai ditampilkan dalam persen; selisih dinyatakan dalam poin persentase.

| Skenario | Konfigurasi | Accuracy | Balanced accuracy | F1 kelas laki-laki |
|---|---|---:|---:|---:|
| E1: FKG UB → FKG UB | Baseline | 85,82 ± 3,25 | 83,24 ± 3,14 | 79,62 ± 4,45 |
| E1 | Selected | 82,98 ± 7,37 | 79,53 ± 7,51 | 74,58 ± 10,48 |
| E2: FKG UB → IIUM | Baseline | 71,08 ± 3,83 | 76,81 ± 2,65 | 71,30 ± 2,29 |
| E2 | Selected | 69,31 ± 2,42 | 75,11 ± 2,01 | 69,71 ± 1,76 |
| E3: IIUM → IIUM | Baseline/selected (alias) | 94,00 ± 0,81 | 94,15 ± 0,47 | 92,03 ± 0,92 |
| E4: IIUM → FKG UB | Baseline/selected (alias) | 56,03 ± 6,14 | 60,50 ± 4,49 | 58,19 ± 2,86 |

BA model FKG UB selected lebih rendah daripada baseline sebesar 3,70 poin pada E1 dan 1,70 poin pada E2. Pemilihan berdasarkan validasi tidak menjamin peningkatan pada test. Jangan mengganti pemenang pencarian atau menyebut baseline sebagai pemenang tuning hanya karena hasil test-nya lebih tinggi. Pemeriksaan kurva dapat memperlihatkan dinamika pelatihan, tetapi penurunan test saja tidak membuktikan penyebabnya adalah overfitting.

| Model sumber | Konfigurasi | Gap BA internal − lintas sumber |
|---|---|---:|
| FKG UB | Baseline | 6,43 ± 4,44 |
| FKG UB | Selected | 4,42 ± 8,55 |
| IIUM | Baseline/selected (alias) | 33,64 ± 4,66 |

Gap FKG UB selected yang lebih kecil tidak menunjukkan peningkatan absolut karena skor kedua skenario justru turun. Gap juga membandingkan set uji yang berbeda (47 FKG UB dan 189 IIUM), sehingga bukan pengukuran terisolasi efek perangkat. Untuk perbandingan model pada target sama, gunakan E1 versus E4 pada test FKG UB dan E2 versus E3 pada test IIUM.

Pada baseline, sensitivitas/spesifisitas E2 adalah 98,07%/55,56%, sedangkan E4 adalah 79,63%/41,38%. Laki-laki merupakan kelas positif. Pola ini menunjukkan banyak citra perempuan diprediksi laki-laki pada evaluasi lintas sumber. F1 yang dilaporkan adalah F1 kelas positif, bukan macro-F1. Confusion matrix untuk naskah sebaiknya ditampilkan per seed atau dengan label rerata yang eksplisit; angka rerata TP/FP/FN/TN pecahan bukan satu confusion matrix observasi nyata.

## 4. Peninjauan visual Grad-CAM

Delapan lembar pasangan ditinjau secara visual, masing-masing memuat empat slot: model FKG UB baseline/selected dan model IIUM baseline/selected. Ini pemeriksaan overlay berukuran ringkas, bukan audit anatomis oleh dokter gigi. Metadata target mengikuti label acuan: z untuk laki-laki dan −z untuk perempuan. Pada kesalahan prediksi, overlay kelas acuan tidak boleh disebut menjelaskan kelas prediksi yang salah.

| ID | Temuan visual deskriptif pada lembar pasangan |
|---|---|
| fkg_ub_000040 | Area berwarna hangat model FKG UB menyebar pada bagian atas-tengah radiograf; model IIUM lebih terkonsentrasi pada sisi kiri tampilan. |
| fkg_ub_000184 | Model FKG UB menyoroti bagian tengah dan bawah radiograf; model IIUM memperlihatkan area hangat pada sudut kanan bawah dan sebagian tepi di luar anatomi. |
| fkg_ub_000255 | Terdapat hotspot sudut kanan atas pada area padding di keempat slot; model IIUM juga memiliki aktivasi pada bagian tengah/bawah radiograf. |
| fkg_ub_000294 | Model FKG UB memiliki area hangat pada bagian bawah-kanan tampilan; model IIUM lebih luas pada sisi kiri dan tengah; hotspot padding kanan atas tetap terlihat. |
| iium_001179 | Model FKG UB menyoroti bagian tengah-atas dengan beberapa aktivasi tepi/padding; model IIUM lebih terkonsentrasi pada bagian kanan-atas radiograf. |
| iium_000292 | Model FKG UB memperlihatkan aktivasi sisi kiri dan padding bawah; model IIUM memperlihatkan area hangat sisi kanan radiograf. |
| iium_000021 | Model FKG UB didominasi hotspot padding kanan atas dengan aktivasi radiograf yang relatif lemah; model IIUM memperlihatkan area hangat lebih luas pada bagian bawah radiograf. |
| iium_001283 | Pola padding kanan atas menonjol pada model FKG UB; model IIUM mempunyai area hangat bilateral pada bagian bawah radiograf. |

Kanan/kiri pada tabel adalah sisi tampilan, bukan penetapan sisi anatomis pasien. Pada delapan lembar, overlay IIUM baseline dan selected tampak sama, sesuai penggunaan checkpoint alias. Warna dipetakan melalui normalisasi maksimum per citra; warna merah antargambar bukan besaran pengaruh absolut yang setara.

**Temuan penting:** perhatian pada padding/sudut luar radiograf menuntut pembahasan keterbatasan dan kemungkinan sensitivitas terhadap unsur non-anatomis. Ini belum membuktikan shortcut kausal: perlu memisahkan aktivasi model, interpolasi peta beresolusi rendah, dan cara rendering. Jangan menyatakan model telah mempelajari ciri anatomi tertentu hanya dari overlay ini. Delapan contoh yang dipilih sebelumnya tidak mewakili prevalensi seluruh set uji. Jika dilakukan pemeriksaan tambahan setelah test terbuka, tandai sebagai analisis eksploratif dan jangan gunakan untuk mengubah klaim hasil primer atau menyesuaikan model yang sama.

### 4.1 Selisih skor visualisasi terhadap evaluator

Penelaahan independen menemukan bahwa probabilitas visualisasi satu-citra tidak selalu identik dengan probabilitas evaluator batch. Selisih absolut maksimum pada arsip adalah **0,007418751716613769**, yaitu sekitar **0,742 poin persentase**, untuk `fkg_ub_000255`, model IIUM, baseline, seed 1103 (slot selected yang alias juga mewarisi perbedaan yang sama). CSV E4 mencatat 0,646409273147583, sedangkan metadata visualisasi mencatat 0,6538280248641968. Semua 32 slot tetap cocok pada label acuan, checkpoint yang dicatat, dan keputusan kelas pada ambang 0,5.

Selisih ini tidak boleh diterangkan sebagai sekadar pembulatan tanpa pemeriksaan tambahan di server dengan checkpoint yang sama. Kedua jalur memakai mode evaluasi, transformasi deterministik, dan sigmoid float32, tetapi arsip tidak cukup untuk mengisolasi penyebab perbedaannya. Untuk tabel kinerja, **CSV evaluasi tetap sumber skor resmi**; probabilitas metadata Grad-CAM hanya dicantumkan sebagai keluaran pemanggilan visualisasi, bukan pengganti skor test. Audit ini tidak mengubah prediksi atau metrik yang telah dibekukan.

### 4.2 Pemeriksaan komposisi overlay

Seluruh 32 overlay PNG diperiksa terhadap citra input dan heatmap PNG tersimpan menggunakan α = 0,4. Selisih kanal maksimum terhadap 0,6×input + 0,4×heatmap adalah sekitar **0,6 pada skala 8-bit 0–255**, konsisten dengan kuantisasi penyimpanan. Pemeriksaan ini memeriksa konsistensi komposisi gambar yang tersimpan, **bukan** menghitung ulang gradien atau membuktikan ketepatan atribusi. Pada peta warna jet, intensitas peta nol berwarna biru gelap, sehingga penumpangan peta nol tetap mewarnai citra; warna latar pada overlay bukan dengan sendirinya aktivasi positif.

## 5. Bahan dan urutan penulisan

1. Bab V baru menjelaskan kode aktual, bukan performa: lingkungan/config/seed → data → B4 → pelatihan/tuning → evaluator → Grad-CAM → alur eksekusi.
2. Bab VI: hasil tuning → riwayat pelatihan final → hasil E1–E4 → baseline/selected → gap dan variasi seed → Grad-CAM → keterbatasan.
3. Gunakan 17 grafik SVG per run yang dibuat dari history. Masing-masing memiliki panel BCE latih–validasi dan BA validasi; tidak ada kurva BA latih karena metrik itu tidak dicatat. Jangan merekayasa kurva yang tidak tersedia.
4. Untuk perbandingan lintas sumber, jelaskan variasi populasi, ukuran data latih, dan perbedaan model perangkat panoramik sebagai faktor yang mungkin berkontribusi. Desain ini tidak mengisolasi sebab perangkat dari faktor sumber lainnya.
5. Konfirmasi CPU, RAM, kapasitas GPU/driver apabila tabel spesifikasi lengkap diwajibkan. Informasi tersebut tidak ditaksir dari nama host. Bab V saat ini hanya menggunakan nilai yang terbukti pada artefak.

## 6. Acuan penyajian Dzaki

Bab V Dzaki berada pada halaman cetak 95–155 (PDF 113–173). Daftar isi dan contoh isi dibaca kembali; contoh halaman cetak 96 juga diperiksa secara visual. Kelompok utamanya adalah pemrosesan awal, pembuatan model, klasterisasi/pelabelan domain semu, serta trainer/evaluator. Pola yang diadaptasi adalah pengantar komponen → cuplikan bernomor Kode Sumber 5.x → penjelasan baris. Untuk naskah ini digunakan penjelasan **per blok baris**, sesuai pilihan peneliti. Modul khusus metode Dzaki tidak dipindahkan dan aturan pemilihan model penelitian ini tetap mengikuti validasi sumber, bukan meniru setiap keputusan metodologis skripsi pembanding.

## 7. Penyimpanan dan privasi

Arsip asli, checkpoint server, dan konfigurasi beku harus tetap dipertahankan sebagai bukti. Gambar pasangan Grad-CAM adalah turunan radiograf dan tidak otomatis layak dipublikasikan. Gambar pasangan di folder aset ditujukan untuk pemeriksaan lokal; jangan mengunggahnya ke GitHub tanpa memastikan izin publikasi. Script analisis dan dokumen tidak mengubah kode Python di paket eksperimen, konfigurasi beku, atau data sumber.

## 8. Penelaahan Bab V dan koreksi berbasis bukti

Empat penelaahan dipisahkan: audit artefak, kecocokan sumber kode terhadap naskah, acuan Dzaki secara tekstual/visual, serta konsistensi PDF P1 Bab I–IV. Temuan dan perbaikan utama:

| Temuan | Perbaikan yang diterapkan |
|---|---|
| Draf terlalu singkat pada komponen penelitian penting | Diperluas menjadi 25 cuplikan sumber aktual, bukan kode contoh model baru |
| Cuplikan langkah training belum mencapai pembaruan parameter | Ditambah pemeriksaan gradien dan step/update optimizer pada Kode Sumber 5.12 |
| Pembekuan konfigurasi disamakan dengan pencatatan hash kode | Diperjelas: freeze mengunci YAML/versi; inisialisasi study mengikat identitas kode |
| Pencocokan hash metadata berpotensi disamakan dengan hash ulang byte gambar | Dibedakan dengan validasi eksplisit --verify-images |
| Label acuan dalam tabel prediksi disebut label prediksi | Judul Kode Sumber 5.20 diperbaiki agar tidak ambigu |
| Selisih probabilitas Grad-CAM diasumsikan sangat kecil akibat pembulatan | Penyebab tidak dinyatakan; besar selisih dicatat dan batas interpretasi ditambahkan |
| Mekanisme Grad-CAM belum lengkap | Ditambahkan capture hook, bentuk 1.792×12×12, normalisasi aman terhadap nol, dan arti P(male) |
| Penghitungan slot dan run independen belum eksplisit | Dibedakan 8 tuning, 9 final unik, 12 final slots, 24 evaluation slots, 18 pasangan unik, 32 visualisasi |
| Informasi perangkat belum lengkap | CPU/RAM/driver tidak diisi berdasarkan asumsi; diminta dari peneliti |

Peta setiap cuplikan ke berkas/baris sumber, identitas kode, dan batas bukti tersedia pada [PETA_BUKTI_BAB5_20261029.md](PETA_BUKTI_BAB5_20261029.md). Catatan terhadap bab yang telah selesai disimpan terpisah pada [CATATAN_REVISI_BAB1_4_SETELAH_EKSPERIMEN_20261029.md](CATATAN_REVISI_BAB1_4_SETELAH_EKSPERIMEN_20261029.md). Perbedaan pentingnya: Bab V menjelaskan penerapan arsitektur tersedia untuk penelitian analitik; pola penjelasan kode Dzaki diadaptasi, tetapi modul baru dan keputusan metodologis penelitiannya tidak disalin.

### 8.1 Verifikasi setelah perbaikan

- `OPG_REAL_AUDIT=1 implementation/.venv/bin/python -m unittest discover -s implementation/tests -q`: **130 tes lolos**, tidak ada yang dilewati pada pelaksanaan pemeriksaan ini.
- Termasuk 28 tes audit arsip: rekaman yang dirusak dalam memori, ketidaksesuaian registry, alias, pemilihan kandidat, prediksi, metrik, pembagian, dan gambar ditolak. Pengujian juga memastikan pemeriksaan tetap aktif pada Python `-O` dan tidak memanggil pelatihan atau jaringan.
- Empat tes dokumentasi memastikan 25 cuplikan berasal dari urutan baris kode aktual, nomor cuplikan/tabel berurutan, dan penjelasan rentang baris tidak melampaui cuplikan.
- Pemeriksaan konstruksi model dengan inisialisasi acak pada CPU menegaskan 17.550.409 parameter, 1.792 fitur kepala, aktivasi akhir 1×1.792×12×12 untuk input 1×3×380×380, dan keluaran 1×1. Ini bukan pengulangan eksperimen dengan bobot penelitian.
- Penelaah kode-ke-naskah memberikan persetujuan terbatas setelah koreksi: tidak ditemukan ketidaksesuaian substantif sumber/prosa atau rentang baris pada versi yang ditelaah. Persetujuan ini bukan jaminan validitas klinis, autentisitas arsip, atau hasil yang bebas dari seluruh kesalahan yang belum diketahui.
