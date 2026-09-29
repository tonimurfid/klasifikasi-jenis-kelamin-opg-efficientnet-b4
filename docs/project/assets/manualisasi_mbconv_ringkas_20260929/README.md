# Manualisasi ringkas EfficientNet-B4 — contoh input dan kernel 5×5

Spreadsheet utama untuk mempelajari perhitungan adalah [manualisasi_efficientnet_contoh_ringkas_5x5.xlsx](manualisasi_efficientnet_contoh_ringkas_5x5.xlsx). Contoh ini menggunakan **input sintetis satu kanal berukuran 5×5**, *stem* 3×3, dan **satu blok MBConv ilustratif dengan konvolusi *depthwise* berkernel 5×5**. Posisi tengah pada *depthwise* menghitung `SUMPRODUCT` dari seluruh 25 elemen peta fitur dan 25 bobot kernel. Ini mengajarkan jenis operasi, **bukan** menghitung seluruh blok EfficientNet-B4.

Buka tab `Mulai_Di_Sini`, kemudian `Rumus_Step`. Tab kedua menjelaskan 23 langkah: nama lapisan, rumus matematika, nilai contoh yang terhubung, arti langkah, tautan ke sel rinci, dan rumus Excel asli pada sel tersebut. Tab lain mengelompokkan hitungan sesuai arsitektur: `Input_5x5`, `Stem_3x3`, `MBConv_5x5`, `Head_Loss`, dan `Balik_Adam`. Angka kuning adalah masukan/parameter contoh yang dapat diubah; formula akan menghitung ulang di aplikasi spreadsheet. Jika mengubahnya, nilai referensi tetap pada tab `Check` memang akan berbeda.

Propagasi mundur numerik dibatasi pada BCE → kepala klasifikasi → *global average pooling* dan satu langkah Adam pada bobot kepala. Ini **bukan** klaim bahwa pelatihan hanya memperbarui kepala; gradien lengkap jaringan kecil tetap tersedia sebagai [workbook audit rinci](../manualisasi_mbconv_20260929/manualisasi_efficientnet_b4_rumus_lengkap.xlsx). Contoh kepala inferensi lokal dan Grad-CAM memakai peta fitur dari *forward* mode pelatihan; bukan evaluasi ulang seluruh jaringan dengan statistik BN tersimpan. Tidak ada radiograf pasien, bobot pralatih, atau hasil eksperimen E1–E4 di spreadsheet.

Versi ringkas mempunyai **746 sel rumus** di balik 23 langkah penjelasan. Semua 746 rumus dihitung ulang oleh mesin formula independen dan cocok dengan nilai cache sampai selisih absolut terbesar `3,55 × 10⁻¹⁵`; delapan pemeriksaan silang pada tab `Check` lolos. Sebagai uji keterhubungan, mengubah satu nilai input tengah dari `1,3` menjadi `1,4` pada salinan percobaan mengubah BCE dari `0,522131` menjadi `0,522096`. Aplikasi Excel/LibreOffice belum dipakai untuk kalkulasi ulang native, jadi lakukan itu saat membuka berkas, terutama setelah mengganti sel kuning.

Reproduksi dari akar repo pada lokasi keluaran baru:

```bash
python3 -m venv /tmp/manualisasi-ringkas-venv
/tmp/manualisasi-ringkas-venv/bin/pip install openpyxl xlsxwriter formulas
/tmp/manualisasi-ringkas-venv/bin/python scripts/build_manualisasi_efficientnet_ringkas.py --output /tmp/manualisasi_ringkas_ulang.xlsx
/tmp/manualisasi-ringkas-venv/bin/python scripts/audit_manualisasi_efficientnet_full.py --workbook /tmp/manualisasi_ringkas_ulang.xlsx
```
