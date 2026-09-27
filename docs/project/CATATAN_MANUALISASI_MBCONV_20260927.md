# Catatan perluasan manualisasi EfficientNet — 27 September 2026

Dokumen kerja dan bukti pemeriksaan; bukan bagian naskah skripsi.

## Cakupan perubahan

[Bab IV aktif](../skripsi/chapters/bab4_perancangan_draft.md) mempertahankan dua bagian besar. Bagian 4.1 tidak diubah pada perluasan ini. Bagian 4.2 diperluas dari contoh kepala klasifikasi menjadi sembilan subbagian:

1. Pemetaan tahap dan dimensi EfficientNet-B4 serta definisi jaringan kecil.
2. Konvolusi awal, batch normalization (BN), dan SiLU.
3. Forward MBConv: ekspansi, depthwise, SE, proyeksi, stochastic depth, dan residual.
4. Konvolusi akhir, pooling, dropout, dan kepala satu logit.
5. BCE berbasis logit.
6. Backward dari kepala sampai kernel konvolusi awal dan masukan.
7. Pembaruan satu parameter konvolusi awal dengan Adam.
8. Metrik dari sepuluh sampel sintetis terpisah.
9. Grad-CAM lokal dari skor kelas, bukan gradien fungsi objektif.

Keseluruhan bab mempunyai enam subbagian 4.1 dan sembilan subbagian 4.2, tiga gambar, sebelas tabel, serta 26 persamaan bernomor. Versi sebelum perluasan disimpan di [arsip manualisasi](../skripsi/archive/bab4_sebelum_manualisasi_mbconv_20260927.md). Catatan draf sebelumnya tetap disimpan sebagai riwayat, bukan klaim hasil verifikasi terbaru.

Semua nilai perhitungan merupakan contoh sintetis. Jaringan kecil mewakili jenis operasi, bukan arsitektur penelitian baru dan bukan perhitungan numerik setiap blok B4. Rasio ekspansi kecil 2 dipakai untuk memudahkan penelusuran, bukan menggantikan rasio B4 sebenarnya. Pemetaan B4 memuat 32 blok MBConv pada tujuh tahap sesuai konfigurasi Torchvision; angka ini diperiksa dari rumus konfigurasi, bukan melalui instansiasi model yang telah dilatih.

Tidak mengubah Bab I–III, PDF proposal, dataset, split, atau rilis Hugging Face. Tidak menjalankan pelatihan atau memperoleh hasil performa penelitian. Nilai operasional yang masih berupa usulan di 4.1 tidak dianggap sudah optimal atau sudah disetujui hanya karena contoh numerik selesai.

## Verifikasi numerik

[Skrip pemeriksaan](../../scripts/verify_manualisasi_efficientnet.py) menggunakan diferensiasi otomatis skalar yang diimplementasikan secara lokal dan beda hingga pusat. Tidak memerlukan PyTorch, tidak membaca dataset, dan tidak menggunakan bobot pralatih. Rekaman hasil disimpan pada [numeric_trace.json](assets/manualisasi_mbconv_20260927/numeric_trace.json).

Perintah reproduksi dari akar repositori:

```bash
python3 scripts/verify_manualisasi_efficientnet.py --verify --output docs/project/assets/manualisasi_mbconv_20260927/numeric_trace.json
```

| Pemeriksaan | Hasil |
| --- | --- |
| Parameter ilustratif dan elemen masukan | 77 parameter dan 48 elemen masukan; 125 gradien diperiksa |
| Beda hingga pusat | Langkah 10⁻⁶; galat absolut maksimum sekitar 1,35 × 10⁻¹⁰ |
| Logit / probabilitas / BCE pelatihan | 0,444670821768 / 0,609371429558 / 0,495327296434 |
| Gradien kernel pusat awal, kanal pertama | −0,000613076901336 |
| Adam untuk parameter tersebut | 1/30 → 0,0334333317022 |
| Rumus backward BN | Cocok dengan diferensiasi otomatis; mempertimbangkan ketergantungan rerata dan varians |
| SE dan residual | Dua jalur SE serta penjumlahan gradien jalur residual diperiksa secara terpisah |
| Grad-CAM lokal | Gradien skor kelas cocok; peta setelah ReLU hanya positif pada lokasi kanan bawah |
| Sepuluh sampel evaluasi terpisah | TP 3, FN 1, FP 2, TN 4; balanced accuracy 0,7083333333; AUC 0,875 |

Mask dropout dan stochastic depth dipertahankan tetap saat pengujian gradien. Gradien yang sangat kecil tidak dibulatkan menjadi nol sebelum verifikasi. Gradien input ditampilkan untuk menelusuri propagasi balik, bukan untuk memperbarui citra. Statistik tersimpan BN dibedakan dari parameter terlatih; contoh memakai BN pelatihan dengan empat observasi spasial per kanal.

Grad-CAM memakai peta fitur contoh yang sudah dihitung, lalu kepala lokal dalam mode inferensi tanpa dropout. Karena itu logit lokal berbeda dari logit contoh pelatihan. Ini bukan klaim forward ulang seluruh jaringan dalam mode inferensi. Gradien Grad-CAM berasal dari skor kelas, bukan BCE; probabilitas dan loss pelatihan tidak dipakai sebagai skor Grad-CAM.

## Pemeriksaan struktur dan visual

Rujukan Tabel/Gambar dalam naskah memakai kapital dan tebal. Istilah asing dicetak miring pada uraian; formula tetap menggunakan notasi matematika. Diagram disusun dengan Mermaid dan rumus diperiksa melalui render KaTeX lokal, bukan melalui Word.

Render sementara terdiri dari 26 halaman. Pemeriksaan visual langsung dilakukan pada halaman 11, 14, 15, 19, 20, 22, 23, dan 26, mencakup awal pemetaan B4, BN, diagram MBConv, BCE/backward, tabel gradien, Adam, dan Grad-CAM. Tidak diklaim sebagai pemeriksaan visual satu per satu seluruh halaman. PDF render dan diagram tersedia dalam [folder bukti manualisasi](assets/manualisasi_mbconv_20260927/README.md). Penggantian kata “pooled” menjadi “hasil agregasi” dilakukan pada penyuntingan akhir dan render kemudian diperbarui.

Render ini merupakan pratinjau lokal, bukan format final Word atau PDF skripsi. Penempatan tabel lintas halaman, caption, dan persamaan tetap perlu diperiksa saat ekspor ke naskah final. Pemeriksaan gradien membuktikan konsistensi hitungan contoh, bukan validitas implementasi EfficientNet-B4, kualitas dataset, ataupun performa klasifikasi.

## Rujukan teknis

- [Tan dan Le (2019), EfficientNet](https://proceedings.mlr.press/v97/tan19a.html).
- [Kode resmi Torchvision EfficientNet](https://docs.pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html): konfigurasi B4, MBConv, pooling, dropout, dan kepala klasifikasi.
- [Kode resmi SqueezeExcitation](https://docs.pytorch.org/vision/main/_modules/torchvision/ops/misc.html).
- [PyTorch BatchNorm2d](https://docs.pytorch.org/docs/main/generated/torch.nn.BatchNorm2d.html): varians forward berbias versus statistik tersimpan tak berbias.
- [PyTorch BCEWithLogitsLoss](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html).
- [Kingma dan Ba, Adam](https://arxiv.org/abs/1412.6980), tahun konferensi 2015.
- [Selvaraju et al., Grad-CAM](https://arxiv.org/abs/1610.02391), tahun konferensi 2017.
- [Fawcett (2006), artikel asli](https://www.math.ucdavis.edu/~saito/data/roc/fawcett-roc.pdf): AUC dan pemeringkatan pasangan.

Dokumentasi diperiksa pada 27 September 2026. Halaman dokumentasi `main` bukan versi pustaka eksperimen yang sudah dikunci. Rujukan tambahan Bab IV tetap harus dimasukkan ke daftar pustaka naskah final; daftar pustaka khusus Bab I–III tidak diubah diam-diam.
