# Grad-CAM 16 kasus — panduan aktif

## Mulai dari sini

Versi aktif adalah **padding v2**: seluruh bidang persegi dipertahankan pada radiograf, heatmap, dan overlay. Tidak ada pemilihan ulang kasus atau checkpoint, pemotongan padding, atau normalisasi ulang untuk memaksakan warna merah.

**Gambar v2 sudah diterima; metadata v2 yang sesuai dan peta numeriknya belum diterima.** File metadata yang dikirim bersama ZIP v2 ternyata identik dengan metadata v1, sehingga dipisahkan. Jangan membagikan form sebelum provenance dan anonimisasi/blinding selesai diperiksa.

| Kebutuhan | Berkas/folder |
|---|---|
| Paket generator untuk dikirim ke server | `PRIVATE_generator_gradcam16_padding_v2.zip` |
| **ZIP 32 gambar + manifest kosong untuk persiapan Drive** | `drive_upload/gradcam_form_16_padding_v2.zip` |
| Panduan unggah ke Drive | [drive_upload/README.md](drive_upload/README.md) |
| ZIP hasil v2 yang diterima | `received/padding_v2/qualitative_gradcam_16_padding_v2.zip` |
| Metadata yang tidak cocok dengan versi v2 | `received/unmatched_metadata/` |
| Perintah server dan penjelasan output | [PADDING_V2.md](PADDING_V2.md) |
| Generator aktif | `render_case_assets.py` |
| Pembuat paket transfer | `build_server_generator_bundle.py` |
| Pembuat paket persiapan Drive | `prepare_drive_upload.py` |
| Apps Script Google Form | `Code.gs` dan `appsscript.json` |
| Template manifest gambar penilai | `manifest_cases_template.csv` |
| Seleksi dan pemetaan rahasia | `private_selection/` |
| Hasil server v1, metadata, dan generator lama | `archive/v1_native_crop/` |
| Salinan gambar/ZIP redundan dan cache lama | `trash/redundant_20261116/` |

Paket generator dan `private_selection/` memuat informasi rahasia peneliti. Jangan membagikannya kepada penilai. Source dataset, checkpoint, dan hasil study beku tidak diubah.

## Protokol yang tetap

- Empat skenario UB → UB, UB → IIUM, IIUM → IIUM, IIUM → UB; masing-masing empat kombinasi jenis kelamin aktual dan prediksi benar/salah.
- Model selected per sumber dipilih dari validasi sumber; seed final pertama 1103. Selected IIUM merupakan alias baseline.
- Ambang 0,5; target peta adalah kelas prediksi; layer `features.8`; normalisasi `per_image_max`; jet; alpha overlay 0,4.
- Seed seleksi 20261116; seed urutan form 20261117. Tidak memilih berdasarkan keindahan heatmap.
- Terisi 16 kasus dengan 16 radiograf dan kelompok tercatat berbeda. Kelompok tersebut bukan jaminan identitas 16 pasien unik yang sudah diverifikasi.
- Ini telaah kualitatif tambahan pasca-uji, berbeda dari analisis delapan citra bertarget label acuan pada protokol lama. Dokumentasikan sebagai tambahan, bukan penggantian diam-diam.
- Penilaian FKG adalah telaah kewajaran anatomis, bukan gold standard lokalisasi.

## Setup form setelah gambar v2 diperiksa

1. Periksa metadata diagnostik v2 serta teks identitas dan penanda sumber pada piksel. Nama K01–K16 tidak menjamin anonimisasi.
2. Gunakan pasangan `Kxx_radiograf.png` dan `Kxx_overlay.png`. Padding merupakan area non-anatomis dan tetap ditampilkan. Heatmap terpisah tidak wajib masuk form.
3. Unggah gambar ke Drive sesuai izin penelitian. Isi ID Drive pada manifest tujuh kolom; jangan gunakan `researcher_mapping.csv` sebagai manifest penilai.
4. Ubah `anonymization_reviewed`, `blinding_reviewed`, dan `overlay_verified` menjadi `true` hanya setelah benar-benar diperiksa. `overlay_target` tetap `predicted`.
5. Di Apps Script, gunakan `Code.gs` dan scope pada `appsscript.json`. Isi `CONFIG.MANIFEST_DRIVE_FILE_ID` dengan ID CSV manifest. Untuk gambar/manifest versi baru, gunakan `CONFIG.VERSION` baru agar draf lama tetap aman.
6. Jalankan `createGradcamDraft`. Link edit/responden dicetak di log; form dibuat tertutup dan tidak dipublikasikan otomatis. Jika placeholder masih tampil, periksa ID Drive dan tiga status pemeriksaan, bukan sekadar mengubah status agar lolos.
7. Jika proses terhenti, jalankan `diagnoseGradcamDraft` dan periksa error. Resume hanya untuk draf dengan manifest/konfigurasi yang sama dan belum dinilai; jangan menimpa form yang sudah menerima respons.

## Arsip dan pemulihan

Tidak ada berkas dihapus saat perapian. [RIWAYAT_PERAPIAN.md](RIWAYAT_PERAPIAN.md) memetakan lokasi lama ke lokasi baru. Receipt historis dipertahankan apa adanya, sehingga path lama yang tercatat di dalam receipt tetap merupakan catatan waktu pembentukannya.

`select_cases.py` dan `collect_selected_originals.py` tetap dipertahankan untuk reproduksibilitas. Jangan menjalankannya sekadar untuk merapikan folder karena dapat membuat ulang ekspor lama.

Dokumentasi panjang versi sebelumnya tersimpan di `archive/v1_native_crop/README_historical.md`; petunjuk path/output di sana bersifat historis, bukan perintah aktif v2.
