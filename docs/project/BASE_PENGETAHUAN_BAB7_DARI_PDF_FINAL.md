# Basis Pengetahuan Bab VII dari PDF Final

Disusun 28 November 2026 untuk perencanaan Bab VII, bukan teks kesimpulan siap tempel. Acuan naskah terbaru adalah `/home/ubuntu/Skripsi_FatoniMurfidSyaafii_Final.pdf`, 119 halaman, SHA256 `f890e2f1659ca553f53188d0773c5a08866a9edd10f6a6bb64a52b1c8e2aea70`. PDF tetap utuh. [Bukti terstruktur dan ekstraksi](assets/bab7_20261128/README.md) disimpan terpisah agar penulis berikutnya tidak bergantung pada ingatan percakapan.

## 1. Hierarki sumber dan masalah yang harus dipisahkan

1. **Rumusan masalah, ruang lingkup, istilah, dan uraian pelaksanaan:** PDF final terbaru, terutama Bab I–VI. Markdown lama tidak otomatis identik dengan naskah ini.
2. **Angka eksperimen:** arsip `hasil_eksperimen_analisis.tar.gz`, SHA256 `488924e77500ef737489c60f8ae8a664dfc5111ad1f677178414f06c3983e711`; CSV prediksi dan tabel ringkasan menjadi sumber kinerja, bukan skor dari pemanggilan Grad-CAM.
3. **Telaah FKG:** instrumen PDF, Excel respons, serta ZIP gambar/metadata dalam `qualitative_result/`. Ringkasan anonim dan hash sumber sudah tersedia dalam bukti Bab VI. Nama/NIM penilai tidak disalin ke dokumen ini.
4. **Dokumen pendukung:** [catatan draf Bab VI](CATATAN_DRAF_BAB6.md), [audit eksperimen](ANALISIS_HASIL_EKSPERIMEN_20261029.md), dan aset hasil. Bukti lama tetap memberi batas verifikasi, tetapi bukan pengganti isi PDF terbaru.

**Temuan prioritas:** PDF sudah mempunyai Bab VII pada halaman PDF 112–113 (cetak 100–101), tetapi membahas MoMLD/NIDS, ToN-IoT, CSE-CIC, UNSW-NB15, klasterisasi, dan label domain semu. Seluruh isi itu tidak menjawab penelitian Fatoni. Jangan mengambil angka, klaim peningkatan, atau saran algoritmenya sebagai hasil penelitian ini; ganti seluruh Bab VII ketika draf baru diterapkan.

**Konflik kualifikasi penilai:** PDF menulis “mahasiswa FKG tahap preklinik” pada halaman PDF 47, 105, 110, dan 111. Konfirmasi percakapan sebelumnya menyebut koas. Bukti instrumen hanya menetapkan bahwa formulir ditujukan kepada mahasiswa FKG. Jangan menyamakan kedua tahap pendidikan tersebut. Sampai peneliti mengonfirmasi, gunakan “satu penilai dari FKG”; jangan sebut dokter gigi atau pakar dan jangan mengubah isi sumber secara diam-diam.

## 2. Peta isi naskah terkini

| Bab | Halaman PDF | Halaman cetak | Pengetahuan yang dibawa ke Bab VII |
|---|---|---|---|
| I | 13–16 | 1–4 | Tiga rumusan masalah: penerapan, kinerja internal/lintas sumber, dan area sorotan Grad-CAM. Tujuan dan batas penelitian mengikuti ketiganya. |
| II | 17–40 | 5–28 | EfficientNet-B4, pembelajaran transfer, kepala biner, BCE, metrik, integritas pembagian, lintas sumber, Grad-CAM dan batas interpretasinya. Teori bukan temuan eksperimen baru. |
| III | 41–48 | 29–36 | Dua model sumber, empat skenario, pemilihan berdasarkan validasi sumber, tiga seed final, analisis deskriptif; tambahan 16 kasus bersifat purposif pasca-uji. |
| IV | 49–71 | 37–59 | Data, QC/praproses, pengelompokan split, rancangan pelatihan/prediksi, model biner, manualisasi ilustratif, dan peta Grad-CAM awal. |
| V | 72–93 | 60–81 | Implementasi PyTorch/Torchvision, konfigurasi beku, pelatihan, alias, evaluasi, dan visualisasi. Implementasi bukan arsitektur baru. |
| VI | 94–111 | 82–99 | Seluruh hasil, selisih, perubahan konfigurasi, pola kesalahan, dua analisis Grad-CAM, dan keterbatasan. Ini dasar substantif kesimpulan. |

Halaman PDF berarti urutan lembar dalam penampil PDF, bukan angka yang tercetak. Ekstraksi seluruh Bab I–VI tersedia untuk penelusuran; halaman PDF 14, 49, 97, dan 106 juga diperiksa secara visual bersama halaman Bab VII yang belum sesuai. Penelaahan ini berfokus pada landasan penyusunan penutup, bukan sertifikasi seluruh tata letak, referensi, atau etik penelitian.

## 3. Tiga pertanyaan yang harus dijawab kesimpulan

Rumusan masalah pada Subbab 1.2 (PDF 14/cetak 2) masih berjumlah **tiga**:

1. Bagaimana penerapan arsitektur deep learning EfficientNet-B4 untuk mengklasifikasikan jenis kelamin berdasarkan citra radiograf panoramik gigi dewasa?
2. Bagaimana performa EfficientNet-B4 pada pengujian internal dan lintas sumber FKG UB–IIUM?
3. Area citra apa yang tampak menjadi fokus model berdasarkan visualisasi Grad-CAM?

Jadi kesimpulan pertama tidak boleh dibuang hanya berdasarkan pembicaraan lama tentang penghapusan rumusan penerapan. PDF terbaru masih mempertahankannya. Jawab sebagai penerapan arsitektur tersedia dan protokol pengujian, bukan keberhasilan merancang arsitektur baru. Tuning adalah analisis pendukung pada jawaban kedua, bukan otomatis rumusan masalah keempat.

## 4. Data dan pelaksanaan yang dikunci

- Populasi penelitian berusia ≥18,0 tahun, termasuk tepat 18,0 tahun. Unit analisis adalah **citra**, bukan pasien unik terverifikasi.
- Data final: 1.573 citra, yaitu FKG UB 313 (195 perempuan/118 laki-laki) dan IIUM 1.260 (802 perempuan/458 laki-laki). Rentang usia pada Tabel 3.1: FKG UB 18,1–72,1; IIUM 18,0–76,6 tahun.
- Pelatihan/validasi/uji: FKG UB 219/47/47; IIUM 882/189/189. Dukungan kelas uji FKG UB 29 perempuan/18 laki-laki, IIUM 120 perempuan/69 laki-laki.
- Dua model sumber dilatih terpisah. Jumlah gabungan hanya inventarisasi, bukan model ketiga atau pelatihan gabungan.
- Citra identik dikeluarkan; citra terkait/nyaris sama dipertahankan dalam kelompok pembagian yang tidak melintasi subset. Terdapat 1.505 kelompok konservatif, bukan 1.505 pasien terverifikasi.
- Masukan abu-abu dipad menjadi persegi, diubah ke 380 × 380, direplikasi menjadi tiga kanal dan dinormalisasi. Augmentasi hanya pada pelatihan. Arsitektur EfficientNet-B4 pralatih ImageNet diadaptasi menjadi satu logit; semua parameter dilatih, BCEWithLogitsLoss dan Adam digunakan.
- Perempuan = 0; laki-laki = 1/kelas positif. Ambang sigmoid tetap 0,5. Tidak ada penyesuaian model, normalisasi, atau ambang menggunakan data uji target.
- Seed pencarian 8128; seed final 1103, 2207, 3301. Delapan pencarian unik, sembilan pelatihan final unik, 24 slot laporan uji, dan 18 pasangan checkpoint–set uji unik. Alias tidak menjadi replikasi independen.
- Metrik utama BA; akurasi, presisi, sensitivitas, spesifisitas, F1 kelas positif laki-laki, AUC-ROC dan matriks kebingungan melengkapi. SD adalah SD sampel antar-seed pada satu split tetap, bukan CI pasien. Tidak ada uji signifikansi yang dirancang.
- Tidak diterapkan oversampling, undersampling, SMOTE, atau pembobotan kelas pada loss. Jangan menulis hasil metode-metode itu sebagai eksperimen yang sudah dilakukan.
- **Perangkat menurut PDF baru, Subbab 4.1.1:** FKG UB menggunakan Acteon X-MIND prime 2D menurut informasi pihak FKG UB. Planmeca Romexis di IIUM disebut sebagai PACS, bukan identitas model unit panoramik. Jangan menyimpulkan model perangkat IIUM dari nama perangkat lunak tersebut. Pengaruh perangkat tidak diisolasi dari faktor sumber lain.

Dataset lokal telah dihapus atas permintaan peneliti setelah backup Drive diverifikasi. Pemulihan tersedia di `gdrive:all about skripsi/data/`; split tetap tersedia lokal. Tidak perlu memulihkan atau melatih ulang dataset hanya untuk menyusun Bab VII. Arsip hasil tidak menyertakan bobot model penelitian, sehingga pemeriksaan saat ini adalah konsistensi rekaman, bukan inferensi ulang.

## 5. Semua ringkasan hasil yang relevan

Seluruh nilai persen berikut adalah rerata ± SD antar-tiga-seed pada pembagian tetap. AUC disajikan pada skala persen; F1 adalah kelas positif, bukan macro-F1. Angka pada PDF Tabel 6.3–6.6 cocok dengan sumber hasil.

| Skenario | Konfigurasi | BA (%) | Akurasi (%) | Presisi (%) | Sensitivitas (%) | Spesifisitas (%) | F1 (%) | AUC-ROC (%) |
|---|---|---|---|---|---|---|---|---|
| E1 UB → UB | Baseline | 83,24 ± 3,14 | 85,82 ± 3,25 | 89,36 ± 9,37 | 72,22 ± 5,56 | 94,25 ± 5,27 | 79,62 ± 4,45 | 91,00 ± 3,55 |
| E1 | Terpilih | 79,53 ± 7,51 | 82,98 ± 7,37 | 88,10 ± 14,87 | 64,81 ± 8,49 | 94,25 ± 7,18 | 74,58 ± 10,48 | 89,91 ± 5,42 |
| E2 UB → IIUM | Baseline | 76,81 ± 2,65 | 71,08 ± 3,83 | 56,10 ± 3,34 | 98,07 ± 2,21 | 55,56 ± 7,09 | 71,30 ± 2,29 | 86,18 ± 1,74 |
| E2 | Terpilih | 75,11 ± 2,01 | 69,31 ± 2,42 | 54,54 ± 2,03 | 96,62 ± 1,67 | 53,61 ± 3,76 | 69,71 ± 1,76 | 86,53 ± 1,30 |
| E3 IIUM → IIUM | Baseline/terpilih, alias | 94,15 ± 0,47 | 94,00 ± 0,81 | 89,56 ± 2,44 | 94,69 ± 0,84 | 93,61 ± 1,73 | 92,03 ± 0,92 | 97,84 ± 0,51 |
| E4 IIUM → UB | Baseline/terpilih, alias | 60,50 ± 4,49 | 56,03 ± 6,14 | 46,07 ± 3,81 | 79,63 ± 6,42 | 41,38 ± 12,43 | 58,19 ± 2,86 | 68,45 ± 6,48 |

| Pasangan model yang sama | Konfigurasi | Selisih BA internal − lintas sumber, poin persentase |
|---|---|---|
| E1−E2, model FKG UB | Baseline | 6,43 ± 4,44 |
| E1−E2 | Terpilih | 4,42 ± 8,55 |
| E3−E4, model IIUM | Baseline/terpilih (alias) | 33,64 ± 4,66 |

Selisih dibentuk per seed terlebih dahulu. Jangan menghitung SD dengan mengurangkan SD antar-skenario. Model IIUM mempunyai skor internal tertinggi tetapi penurunan lintas sumber terbesar. Ini bukan pembuktian satu model unggul pada semua sumber. Selisih membandingkan dua set uji berbeda, bukan pasangan pasien atau efek alat yang terisolasi.

**Tuning:** C03 terpilih FKG UB (learning rate 0,00010, weight decay 0,00010; BA validasi 91,67%). C01 terpilih IIUM (0,00010 dan 0; BA validasi 96,05%) identik dengan baseline. Konfigurasi dipilih dari validasi sumber, bukan hasil uji. BA terpilih FKG UB lebih rendah dari baseline sebesar **3,70 ± 4,90 poin pada E1** dan **1,70 ± 0,79 poin pada E2**, dihitung berpasangan. Gap terpilih lebih kecil bukan perbaikan generalisasi absolut karena kedua skor turun. Jangan memilih ulang pemenang tuning berdasarkan uji.

**Pola kesalahan:** sensitivitas lintas sumber dapat tetap tinggi sementara spesifisitas turun. Pada baseline E2 98,07% vs 55,56%; E4 79,63% vs 41,38%. Dengan kelas positif laki-laki, banyak citra perempuan diprediksi laki-laki. Pada seed 1103, E2 baseline mempunyai TP/FP/FN/TN = 69/63/0/57 dan E4 = 15/16/3/13. Angka satu seed adalah ilustrasi hitungan, bukan pengganti rerata tiga seed.

Seluruh 24 baris hasil per seed, 112 baris ringkasan metrik, 28 baris selisih, dan delapan hasil kandidat disimpan dalam aset terstruktur; jangan menjejalkan semuanya ke penutup. Jumlah baris tersebut diperiksa dari sumber saat pengumpulan, bukan diasumsikan sebagai jumlah model independen.

## 6. Dua kelompok Grad-CAM

| Aspek | Delapan citra awal | Telaah B01–B16 |
|---|---|---|
| Seleksi | Peringkat SHA-256 sebelum melihat prediksi; dua per sumber–label | Purposif pasca-uji; kriteria kasus benar dan salah berbeda |
| Model | Kedua sumber × baseline/terpilih; 32 slot, dengan alias IIUM | Model selected sesuai sumber, seed 1103 |
| Target | Label acuan; pada kesalahan bukan penjelasan kelas prediksi | Kelas yang diprediksi |
| Keluaran yang dapat disimpulkan | Variasi lokasi visual menurut contoh dan model | Penilaian individual atas area sorotan pada contoh yang dipilih |
| Batas | Delapan contoh bukan prevalensi pola seluruh set uji | Satu penilai, tanpa ROI independen, bukan validasi klinis |

Lapisan `features.8` menghasilkan representasi 1.792 × 12 × 12 pada input 380 × 380. Peta diinterpolasi bilinear, dinormalisasi per citra, lalu diberi warna jet dengan kontribusi overlay 40%. Padding tetap bagian input dan visualisasi. Warna merah tidak mewakili ukuran absolut yang setara antarcitra. Puncak di padding tidak membuktikan ketergantungan prediksi secara kausal. Ada selisih probabilitas visualisasi awal vs evaluator sampai 0,00742, dengan keputusan kelas tetap pada seluruh 32 slot; penyebab belum dibuktikan dari artefak yang tersedia.

Hasil B01–B16 berdasarkan satu respons lengkap P01:

| Kategori | n/16 | Persentase | Kasus |
|---|---|---|---|
| Relevan | 2 | 12,5% | B02, B05 |
| Sebagian relevan | 10 | 62,5% | B01, B04, B09–B16 |
| Tidak relevan | 4 | 25,0% | B03, B06, B07, B08 |
| Tidak dapat dinilai | 0 | 0% | — |

P01 menyebut dentoalveolar, mandibula, regio nasal, sinus maksilaris, dan area nonanatomi. Kesimpulan dapat menjawab area yang tampak disorot, tetapi tidak boleh menyatakan model berhasil mengukur atau menemukan ciri biologis penentu jenis kelamin. “Sebagian relevan” bukan “tervalidasi”. Empat puncak di padding (B03/B06/B08/B12) berasal dari metadata, bukan kategori P01. Jawaban B10 mengulang sisi kiri; B12 menyebut maksila pada area tetapi mandibula pada alasan. Keduanya belum diklarifikasi dan tidak boleh diubah sepihak. Perbedaan kategori regio nasal juga tidak dihapus untuk menciptakan keseragaman.

Komposisi paket seimbang secara total (4 laki-laki benar, 4 perempuan benar, 4 laki-laki salah, 4 perempuan salah), tetapi bukan satu kasus tiap kombinasi pada tiap skenario: kasus benar E1/E2 seluruhnya perempuan, kasus benar E3/E4 seluruhnya laki-laki. Karena contoh benar mempertimbangkan aktivasi mandibula, tidak sah menyimpulkan hubungan statistik kebenaran prediksi dengan kewajaran anatomi dari paket ini. Satu citra beririsan dengan kelompok awal; total kedua kelompok adalah 23 citra unik, bukan 24. P01 bukan gold standard lokalisasi dan tidak ada reliabilitas antarpenilai yang dapat dihitung.

## 7. Batas kesimpulan dan tindak lanjut

Kesimpulan dibatasi dua sumber, satu pembagian tetap, tiga seed, pengelompokan konservatif citra, pencarian terbatas, dan penilaian satu orang pada contoh purposif. Tidak ada klaim signifikansi statistik, pengaruh kausal etnis/perangkat, perbaikan pasti dari tuning, keunggulan universal B4, atau kesiapan klinis/forensik operasional.

Saran harus berasal dari keterbatasan yang benar-benar ada: validasi eksternal serta verifikasi kelompok pasien, pencarian hiperparameter lebih kuat berdasarkan validasi sumber, pemeriksaan pengaruh padding yang terkontrol, penilaian lebih dari satu dokter gigi dengan ROI independen, dan evaluasi ketidakseimbangan/kalibrasi pada data pengembangan saja. Semua itu merupakan pekerjaan masa depan, bukan hasil yang boleh ditambahkan ke Bab VI.

Selain Bab VII yang belum sesuai, bagian awal PDF masih mempunyai teks contoh pada prakata, abstrak, abstract, dan tanggal pengesahan. Ini catatan kesiapan naskah akhir, bukan alasan mengubah hasil atau hambatan menyusun rencana penutup. Jangan menyatakan PDF sudah siap dikumpulkan hanya karena nama berkasnya “Final”.
