# Paket untuk persiapan unggahan Google Drive

Gunakan `gradcam_form_16_padding_v2.zip`. Ekstrak di komputer Anda sebelum mengunggah isinya ke Drive; Apps Script memerlukan ID masing-masing gambar, bukan ID ZIP.

Isi ZIP:

- `images/`: 32 PNG, yaitu 16 pasangan `Kxx_radiograf.png` dan `Kxx_overlay.png`. Byte gambar tidak diubah dari ZIP server v2.
- `manifest_cases.csv`: 16 baris K01–K16; ID Drive kosong, seluruh status pemeriksaan `false`, target `predicted`.

Unggah gambar ke folder Drive privat. Isi ID Drive gambar pada CSV, kemudian unggah CSV dan gunakan ID-nya pada `CONFIG.MANIFEST_DRIVE_FILE_ID` di `Code.gs`. Jangan membuat gambar publik hanya untuk memasukkannya ke form.

**Ini paket persiapan, bukan persetujuan pembagian kepada penilai.** Metadata v2 yang sesuai dan peta numerik belum diterima. Pemeriksaan anonimisasi serta penyamaran sumber juga masih tertunda. Jangan mengubah status pemeriksaan menjadi `true` sebelum selesai diverifikasi; jangan membagikan form lebih dahulu.

Tidak ada label aktual, prediksi, skenario, atau metadata rahasia yang disertakan sebagai berkas manifest. Namun penanda sumber pada piksel masih mungkin terlihat.
