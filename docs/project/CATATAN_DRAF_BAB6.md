# Catatan pendamping draf Bab VI

Status 20 November 2026. Catatan ini bukan bagian narasi skripsi. [Draf lengkap](../skripsi/chapters/bab6_hasil_dan_pembahasan_draft.md) mengikuti rencana Bab VI yang sudah diperbarui; [aset dan lampiran lokal](assets/bab6/README.md) memberi bahan pemeriksaan angka, gambar, dan jawaban asli.

## Yang telah tersedia dan dipakai

- Arsip hasil eksperimen, konfigurasi yang tercatat, dan CSV uji telah diperiksa ulang menggunakan audit tanpa penulisan ulang sumber. Status `passed_with_warnings`: metrik uji dan ringkasan konsisten, tetapi seluruh probabilitas Grad-CAM awal berbeda dari evaluator lebih dari toleransi 10⁻⁶; selisih maksimum 0,0074187517166137695. Keputusan kelas tetap sama. Penyebab belum dipastikan. Bobot penelitian tidak tersedia untuk inferensi ulang lokal.
- Grafik BA dan selisih menampilkan tiga seed serta rerata ± SD sampel. Tidak ada interval kepercayaan pasien, uji signifikansi baru, kalibrasi ulang, pencarian ulang, atau perubahan data.
- Empat contoh visualisasi awal dipilih sebagai citra pertama tiap strata sumber–label dari urutan asli, bukan berdasarkan sorotan. ID tampilan C01–C04 berbeda dari B01–B16; pemetaan C disimpan privat. Delapan contoh lengkap tersedia pada lampiran.
- PDF instrumen aktual berjumlah 49 halaman. Seluruh 32 gambar yang disematkan cocok dengan pasangan B01–B16 pada ZIP melalui perbandingan gambar terkompresi; ZIP berisi 48 PNG dan metadata. Instrumen meminta area secara teks bebas, bukan kotak pilihan anatomi.
- Excel memuat satu respons lengkap, tanpa jawaban kosong pada 48 isian kasus. Penilai dikodekan P01. Berdasarkan konfirmasi peneliti, P01 adalah mahasiswa tahap pendidikan profesi kedokteran gigi (*koas*), dan hanya satu penilai yang digunakan. Istilah dalam naskah adalah “penilai dari FKG”, bukan dokter gigi/pakar.
- Hasil: 2 relevan, 10 sebagian relevan, 4 tidak relevan, 0 tidak dapat dinilai. Delapan contoh benar terdiri atas 2 relevan dan 6 sebagian relevan; delapan contoh salah terdiri atas 4 sebagian relevan dan 4 tidak relevan. Jangan melakukan inferensi hubungan kedua hal itu karena kriteria seleksinya berbeda.

## Klarifikasi yang masih diperlukan

1. **B10:** jawaban area mengulang “mandibula kiri”. Tetap disimpan verbatim dan tidak diubah menjadi bilateral. Alasan aslinya juga berakhir dengan huruf “T”; jangan melengkapi kata yang tidak ada.
2. **B12:** jawaban area menyebut maksila bilateral, alasan menyebut mandibula. Draf menandai perbedaan tanpa menentukan jawaban yang benar. Kategori tetap “Sebagian relevan”. Klarifikasi dapat dicatat sebagai adendum bertanggal, bukan menimpa Excel asli.
3. **Perbedaan penilaian regio nasal:** B07/B08 tidak relevan, B13/B15 sebagian relevan. Tidak otomatis dianggap kesalahan; jangan menyamakan kategori tanpa penjelasan penilai. Draf membatasi klaim konsistensi karena hanya satu penilai.
4. **Literatur pada jawaban:** respons P01 menyebut rujukan, tetapi draf tidak mengadopsi klaim biologis atau sitasinya sebagai fakta baru. Jika ingin memasukkan ke argumentasi ilmiah, periksa sumber asli dan tambahkan sitasi yang benar terlebih dahulu.
5. **Izin dan anonimisasi:** panel tetap dapat memuat petunjuk alat atau sumber. Izin penggunaan/publikasi gambar dan jawaban perlu dikonfirmasi sebelum draf bergambar dibagikan. Tidak ada unggahan otomatis ke GitHub, Drive, atau layanan lain. Jangan menganggap kesiapan teknis gambar sebagai persetujuan etik/publikasi.

## Penyelarasan Bab I–V sebelum final

| Bagian | Penyesuaian yang dibutuhkan, tanpa mengubahnya sekarang |
|---|---|
| Bab I | Pastikan rumusan masalah dan tujuan masih sesuai keputusan peneliti mengenai penerapan arsitektur dan analisis. Jangan menulis kontribusi sebagai arsitektur baru. |
| Bab II | Pertahankan batas Grad-CAM sebagai visualisasi kelas. Jika menyertakan pembahasan anatomi tambahan, periksa sumber primer; jangan memakai pendapat P01 sebagai bukti biologis umum. |
| Bab III | Tambahkan telaah eksploratif pasca-uji oleh satu penilai dari FKG pada tahap profesi, instrumen aktual teks bebas, kategori relevansi, komposisi strata nyata, dan seleksi purposif yang berbeda untuk benar/salah. Pertahankan protokol delapan contoh awal sebagai analisis terpisah. |
| Bab IV | Jelaskan dua target peta: label acuan pada contoh awal, kelas prediksi pada paket tambahan. Pertahankan seluruh bidang input termasuk padding. Jangan menyebut B01–B16 sebagai pemilihan acak sebelum melihat heatmap. |
| Bab V | Dokumentasikan ekspor tambahan sebagai jalur terpisah yang tidak mengubah study beku: dua checkpoint selected seed 1103, manifest B, geometri persegi, metadata dan instrumen yang dinilai. |

## Pemeriksaan dan keterlacakan

`scripts/build_bab6_assets.py` menghasilkan tabel dan panel dari sumber asli. `PRIVATE_evidence.json` mencatat SHA256 sumber dan pemetaan tampilan; `PRIVATE_case_responses.csv` menyimpan jawaban per kasus tanpa nama/NIM. Keduanya tidak dipublikasikan. Pengujian `test_bab6_documentation.py` memeriksa tabel terhadap aset sumber, tautan, urutan caption, anonimisasi penilai, dan pemetaan kasus.

Skor uji tidak dihitung dari respons P01. Proporsi kategori selalu memakai penyebut 16 kasus, bukan jumlah pasien populasi atau 16 penilai. Analisis bersifat deskriptif. Seluruh perubahan dalam pekerjaan ini terbatas pada draf Bab VI, rencana, catatan, aset turunannya, dan pengujian; Bab I–V, dataset, checkpoint, serta form yang sudah dinilai tidak diubah.

### Hasil verifikasi akhir

- Draf sekitar 6.468 kata, mencakup 10 tabel utama dan 6 gambar utama. Lampiran lokal memuat hasil tiap seed, transkrip anonim verbatim, serta seluruh delapan contoh visualisasi awal.
- `implementation/.venv/bin/python -m unittest discover -s implementation/tests -p test_bab6_documentation.py -q`: 11 pengujian lulus.
- `OPG_REAL_AUDIT=1 implementation/.venv/bin/python -m unittest discover -s implementation/tests -q`: 145 pengujian lulus, tanpa pengujian yang dilewati pada workspace lengkap ini.
- Tabel 6.1–6.9 dicocokkan otomatis terhadap hasil pembentukan tabel sumber. Tabel 6.10 merupakan ringkasan jawaban, sedangkan transkrip lengkap tetap dipertahankan pada lampiran dan CSV privat.
- Dua grafik dan empat panel utama ditinjau secara visual. Angka pada grafik berasal dari hasil tiap seed; pemetaan C01–C04 dicocokkan dengan narasi sumber–label.
- Hash arsip eksperimen, Excel respons, PDF instrumen, dan ZIP gambar diperiksa tetap sama setelah pekerjaan. Tidak ada inferensi ulang menggunakan checkpoint dan tidak ada klaim seluruh kesalahan ilmiah dapat dicegah hanya oleh tes ini.
- Berkas gambar, transkrip, dan pemetaan privat pada aset draf diabaikan Git. Tidak ada commit, push, atau unggahan eksternal otomatis.
