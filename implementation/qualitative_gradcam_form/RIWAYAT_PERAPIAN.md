# Riwayat perapian — 16 November 2026

Cakupan hanya paket `implementation/qualitative_gradcam_form/`. Tidak ada perubahan dataset sumber, checkpoint, study beku, atau pemilihan kasus. Tidak ada penghapusan. Pemindahan menggunakan nama tujuan yang tidak menimpa berkas lama.

Semua path berikut relatif terhadap root paket.

| Lokasi lama | Lokasi sekarang | Alasan |
|---|---|---|
| `qualitative_gradcam_16.zip` | `archive/v1_native_crop/qualitative_gradcam_16.zip` | Hasil server v1; penting sebagai bukti, bukan paket aktif |
| `qualitative_gradcam_16_PRIVATE_generation_metadata.json` | `archive/v1_native_crop/qualitative_gradcam_16_PRIVATE_generation_metadata.json` | Metadata pasangan hasil v1, tetap privat |
| `PRIVATE_generator_gradcam16.zip` | `archive/v1_native_crop/PRIVATE_generator_gradcam16.zip` | Generator lama, digantikan padding v2 |
| `README.md` versi panjang | `archive/v1_native_crop/README_historical.md` | Dokumentasi historis; README aktif disederhanakan |
| `images_16_cases/` | `trash/redundant_20261116/images_16_cases/` | Salinan radiograf tanpa heatmap; bukan paket form terbaru |
| `images_16_cases.zip` | `trash/redundant_20261116/images_16_cases.zip` | ZIP redundan salinan radiograf |
| `gradcam_form_16_kasus.zip` | `trash/redundant_20261116/gradcam_form_16_kasus.zip` | Subset 32 PNG v1 yang belum disetujui untuk penilai |
| `__pycache__/` | `trash/redundant_20261116/__pycache__/` | Cache dapat dibuat ulang; bukan artefak penelitian |

Untuk memulihkan, pindahkan berkas dari lokasi sekarang ke lokasi lama setelah memastikan lokasi lama belum berisi berkas lain. Jangan menimpa versi baru. Trash tetap memakai ruang disk sampai pengguna memutuskan penghapusan terpisah.

## Perapian lanjutan hasil v2

- Dari root repo `qualitative_gradcam_16_padding_v2.zip` dipindahkan ke `received/padding_v2/qualitative_gradcam_16_padding_v2.zip` pada root paket.
- Dari root repo `qualitative_gradcam_16_PRIVATE_generation_metadata.json` dipindahkan ke `received/unmatched_metadata/qualitative_gradcam_16_PRIVATE_generation_metadata.json`. JSON ini identik dengan metadata v1, bukan metadata v2 terverifikasi.
- Dibuat `drive_upload/gradcam_form_16_padding_v2.zip` sebagai turunan untuk persiapan unggahan: 32 PNG tanpa perubahan byte dan manifest kosong dengan status pemeriksaan false. Bukti privat dan heatmap terpisah tidak masuk paket Drive. Tidak dibuat salinan PNG terurai di workspace agar tidak menambah duplikasi yang tidak perlu.
- `private_selection/`, generator, Apps Script, dan dataset sumber tetap di lokasi semula.
