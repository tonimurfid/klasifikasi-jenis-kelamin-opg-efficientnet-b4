# Prompt penulisan dan penyempurnaan Bab V untuk GPT

Salin bagian **PROMPT SIAP KIRIM** di bawah ke percakapan GPT tujuan setelah melampirkan berkas. Nama/lokasi pada komputer ini tidak membuat GPT lain otomatis dapat membaca berkas tersebut; unggah lampirannya secara langsung.

## Lampiran yang disiapkan

Empat lampiran utama:

1. `Skripsi_FatoniMurfidSyaafii_235150207111014_P1.pdf` — naskah penelitian sendiri, Bab I–IV.
2. `Skripsi_DzakiRafifMalik_215150207111004.pdf` — contoh bentuk penyajian Bab V.
3. `PERENCANAAN_PENULISAN_BAB5_UNTUK_GPT.md` — pedoman penulisan terkini, bukan rencana implementasi lama yang masih berstatus sebelum eksperimen.
4. `bab5_implementasi_draft.md` — bahan awal dengan 25 cuplikan kode aktual yang sudah dicocokkan dengan implementasi.

Sangat disarankan ikut melampirkan:

- `ANALISIS_HASIL_EKSPERIMEN_20261029.md` — bukti pemeriksaan dan keterbatasan, bukan materi untuk memindahkan seluruh hasil ke Bab V.
- `PETA_BUKTI_BAB5_20261029.md` — pemetaan cuplikan ke sumber kode.
- `CATATAN_REVISI_BAB1_4_SETELAH_EKSPERIMEN_20261029.md` — mencegah penulis mengulangi kekeliruan yang diketahui dari PDF P1.

Tidak perlu mengunggah dataset, token, environment Python, atau checkpoint untuk pekerjaan editorial ini. Radiograf dan overlay tidak diperlukan untuk menyusun Bab V. Jika meminta verifikasi kode baru di luar cuplikan draf, lampirkan sumber kode terkait secara terpisah; peta bukti saja tidak menggantikan akses kode tersebut.

---

## PROMPT SIAP KIRIM

Anda bertugas sebagai pendamping penulisan akademik dan penelaah teknis skripsi saya. Saya meminta Anda menyempurnakan **Bab V — Implementasi** dalam bahasa Indonesia, berdasarkan seluruh lampiran yang saya berikan.

Judul penelitian saya:

**Klasifikasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4**

### A. Pahami penelitian dan sumber terlebih dahulu

1. Baca PDF skripsi saya `Skripsi_FatoniMurfidSyaafii_235150207111014_P1.pdf`, terutama Bab III dan IV, untuk memahami pertanyaan penelitian, data, rancangan, dan batas pembahasannya.
2. Baca **Bab V skripsi Dzaki Rafif Malik**, `Skripsi_DzakiRafifMalik_215150207111004.pdf`, sebagai acuan bentuk penulisan. Bab tersebut berada pada halaman cetak 95–155, atau halaman PDF 113–173 bila dihitung mulai 1. Bila sarana vision tersedia, lihat juga render halaman, khususnya contoh pengantar, kotak kode bernomor, caption, dan penjelasan kode. Jangan mengaku melihat halaman secara visual apabila hanya membaca ekstraksi teks.
3. Baca Markdown perencanaan dan draf Bab V terlampir. Draf ini sudah ada dan memuat cuplikan implementasi aktual; pekerjaan Anda adalah menyempurnakannya, bukan mengarang eksperimen atau membuat kode pengganti agar naskah terlihat lebih panjang.
4. Gunakan catatan audit serta peta bukti jika dilampirkan. Jangan menganggap jalur berkas yang disebut di dalamnya otomatis tersedia di lingkungan Anda.

**Perbedaan penelitian yang wajib dipertahankan:** Dzaki membahas pengembangan kerangka/model sesuai topiknya, dengan komponen domain generalization dan label domain semu. Penelitian saya berfokus pada analisis kinerja dan generalisasi lintas sumber dari penerapan EfficientNet-B4 yang sudah tersedia. Saya tidak mengusulkan arsitektur CNN baru. Penyesuaian kepala menjadi satu logit tidak boleh dinaikkan menjadi klaim kebaruan arsitektur.

Ambil pola penyajian Dzaki: **tujuan komponen → cuplikan Kode Sumber 5.x → penjelasan per blok baris → hubungan dengan prosedur penelitian**. Jangan menyalin paragraf, algoritma, parameter, pembagian data, jumlah halaman, ataupun modul domain classifier/GRL/klasterisasi/loss khusus Dzaki yang tidak ada pada penelitian saya. Bab V Dzaki bukan dasar untuk mengganti metode penelitian saya.

### B. Batas pekerjaan

- Susun Bab V lengkap dalam Markdown, mengikuti struktur pada lampiran perencanaan.
- Bab V menjelaskan penerapan program dan konfigurasi aktual. Kurva pelatihan, nilai performa E1–E4, perbandingan skor, serta interpretasi anatomis Grad-CAM adalah materi Bab VI.
- Jangan mengubah Bab I–IV, dataset, model, threshold, atau keputusan eksperimen. Jika menemukan pertentangan, tulis catatan terpisah dengan lokasi dan usulan koreksi minimal.
- Bedakan rancangan awal pada PDF P1 dari pelaksanaan. Misalnya batch awal 16 adalah nilai rancangan, sedangkan batch aktual yang dibekukan adalah 8; jangan mengarang bahwa 16 gagal karena kehabisan memori.
- Jangan menjadikan hasil test sebagai dasar memilih ulang hiperparameter atau mengganti konfigurasi selected.
- Tabel konfigurasi, distribusi data, dan jumlah run/slot boleh dimuat sebagai dokumentasi implementasi; jangan mencampurkannya dengan pembahasan keunggulan performa.

### C. Ketepatan teknis dan bukti

Ikuti seluruh nilai terkunci pada Markdown perencanaan. Khususnya: satu logit; perempuan=0/laki-laki=1; BCE berbasis logit tanpa sigmoid terpisah sebelum loss; Adam; seluruh parameter dilatih; threshold 0,5; empat skenario; tidak ada model gabungan; tiga seed final pada split yang tetap.

Cuplikan kode yang sudah dicocokkan dengan sumber harus dipertahankan perilakunya. Jangan mengganti nama fungsi, argumen, urutan operasi, atau API agar terlihat lebih rapi lalu menyajikannya seolah kode yang dijalankan. Cuplikan boleh dipilih ulang dari sumber yang benar-benar dilampirkan; setiap perubahan harus dicatat. Jika sumber tidak tersedia, jangan mengarang kode tambahan. Jelaskan konteks cuplikan agar potongan fungsi tidak diperlakukan sebagai program mandiri.

Nomor baris dalam penjelasan dihitung dari baris pertama cuplikan. Periksa ulang setelah pengeditan; jangan tertukar dengan nomor baris berkas sumber. Pertahankan indentasi dan batasi lebar tampilan. Pada Word, nomor baris diletakkan terpisah dari kode, bukan ditambahkan sebagai karakter program.

Berhati-hatilah pada tiga perbedaan berikut:

1. Freeze mengunci konfigurasi dan versi perangkat lunak; inisialisasi study merekam serta mengikat hash kode.
2. Mencocokkan hash yang tercantum pada metadata tidak sama dengan menghitung hash ulang byte citra. Yang kedua memerlukan validasi eksplisit `--verify-images`.
3. Konsistensi catatan checkpoint tidak sama dengan memverifikasi berkas bobot atau menjalankan ulang model. Checkpoint biner tidak terdapat dalam paket audit yang telah ditelaah.

### D. Bahasa dan penyajian akademik

- Gunakan bahasa Indonesia baku sesuai KBBI dan kaidah ejaan yang berlaku. Jaga istilah teknis tetap konsisten; jangan menerjemahkan nama API di dalam kode.
- Istilah asing yang belum diserap ditulis miring dalam narasi, misalnya *fine-tuning*, *batch*, *epoch*, *checkpoint*, *seed*, dan *weight decay*. Nama produk, identitas model, dan nama fungsi tidak perlu dimiringkan secara serampangan; fungsi ditulis sebagai kode inline.
- Rujukan nomor diawali huruf kapital dan dicetak tebal, misalnya “sebagaimana ditunjukkan pada **Tabel 5.1**”, “pada **Gambar 5.1**”, dan “pada **Kode Sumber 5.1**”. Buat caption dan penomoran konsisten.
- Jelaskan kode per kelompok baris, bukan setiap baris rutin secara berulang. Terangkan masukan, proses, keluaran, serta alasan langkah tersebut diperlukan dalam penelitian.
- Paragraf harus mengembangkan satu gagasan dengan cukup utuh. Hindari paragraf satu-dua kalimat yang terfragmentasi, tetapi jangan mengarang aturan universal jumlah kata minimum atau menambah kalimat kosong demi panjang naskah.
- Jangan memuat percakapan, instruksi pengguna, nama agen, riwayat bantuan AI, TODO, path lokal/server, token, status kerja internal, atau daftar keputusan yang belum selesai dalam tubuh bab akademik. Kekurangan bukti ditaruh pada catatan penulis terpisah, bukan diisi dengan dugaan.
- Jangan mengarang referensi, DOI, spesifikasi perangkat, jumlah pasien, hasil uji, atau izin etik. Gunakan rujukan relevan yang benar-benar tersedia dan diperlukan; bila membutuhkan sumber baru yang tidak dapat diperiksa, catat kebutuhan itu secara terpisah.

### E. Keterbatasan yang tidak boleh disembunyikan

Ikuti batas audit pada perencanaan. Jangan menulis bahwa seluruh masalah telah teratasi atau bahwa model siap secara klinis. Probabilitas pada metadata Grad-CAM berbeda dari evaluator hingga sekitar 0,00742 pada arsip yang diperiksa, walaupun keputusan kelas dan identitas checkpoint cocok. Jangan menganggap penyebabnya pasti pembulatan atau mengubah nilai agar sama. Skor resmi kinerja berasal dari CSV evaluasi; pemeriksaan ini bukan tugas menjalankan ulang inferensi.

Target Grad-CAM mengikuti label acuan, sedangkan probabilitas yang disimpan tetap P(laki-laki). Peta pada sampel salah klasifikasi tidak otomatis menjelaskan kelas prediksi. Jangan mengubah visualisasi menjadi diagnosis atau klaim kausal.

### F. Keluaran yang saya minta

1. Ringkasan singkat pemahaman dan pola Bab V Dzaki yang diadaptasi, di luar naskah akademik.
2. **Bab V lengkap dalam Markdown**, siap ditinjau untuk dimasukkan ke skripsi, bukan sekadar outline.
3. Catatan perubahan dari draf awal, pemeriksaan konsistensi, dan informasi yang masih perlu saya lengkapi, dalam bagian terpisah.
4. Jika ada konflik dengan Bab I–IV, catat lokasi dan redaksi koreksi minimal tanpa mengubah bab tersebut secara diam-diam.

Kerjakan berdasarkan lampiran yang bisa Anda akses. Ajukan pertanyaan hanya jika ada fakta atau keputusan penting yang benar-benar belum tersedia; jangan meminta ulang informasi yang sudah ada. Jika PDF acuan atau draf kode tidak dapat dibaca, jelaskan batas tersebut sebelum mengklaim bahwa gaya/implementasinya telah diperiksa. Jangan menjanjikan nol kesalahan; tampilkan pemeriksaan konkret yang dilakukan.
