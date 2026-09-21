# Log debat dan revisi Bab IV

Dokumen ini mencatat putaran peninjauan oleh dua agent yang diminta peneliti: **reviewer kritis** dan **penulis/reviser**. Objeknya adalah [`Bab IV Perancangan`](../skripsi/chapters/bab4_perancangan_draft.md). Pembandingan dilakukan dengan PDF proposal Fatoni dan Bab IV skripsi Dzaki. Dataset, antrean QC, citra, dan metadata **tidak diubah** selama proses ini.

## Kriteria penerimaan

Reviewer kritis diminta menyatakan puas hanya bila tidak ada temuan kritis/major yang masih dapat diselesaikan di tahap drafting. Isu yang benar-benar bergantung pada keputusan dosen pembimbing atau manifest dataset final harus diberi penanda jelas, tidak disamarkan sebagai fakta. Naskah harus mempertahankan empat skenario internal/lintas sumber, baseline versus tuning, beberapa seed, dan ketiadaan model gabungan. Klaim performa atau hasil Grad-CAM yang belum diukur tidak boleh muncul.

## Putaran 0 — pembacaan independen

Agent penulis menilai struktur awal sudah sesuai arah penelitian, tetapi menemukan tiga area yang harus diperbaiki: penanda status sementara terlalu sering mengganggu alur naskah; pilihan desain yang belum disetujui perlu dipisahkan lebih tegas dari keputusan final; dan penjelasan aliran model/pelatihan/manualisasi perlu lebih operasional agar setara dengan fungsi Bab IV pada skripsi pembanding. Agent penulis belum mengubah berkas pada putaran ini.

## Putaran 1 — temuan reviewer kritis

**Putusan awal: belum layak disebut naskah final.** Reviewer menerima pilihan empat skenario tanpa model gabungan dan penundaan angka dataset, tetapi menemukan hal-hal berikut.

| Tingkat | Temuan | Respons yang diminta kepada penulis |
| --- | --- | --- |
| Kritis | Bab I–III pada PDF masih memuat eksperimen gabungan, angka tahap data yang berbeda, serta klaim satu citra mewakili satu pasien. | Nyatakan gerbang penyelarasan antarbab secara eksplisit; jangan menyebut Bab IV sudah final sebelum PDF direvisi/disetujui. |
| Kritis | Keputusan QC tertunda tanpa protokol keputusan, asal label, usia 18,0, deidentifikasi, dan otorisasi penggunaan yang dapat diaudit. | Rancang daftar bukti/keputusan yang wajib ada sebelum manifest final; jangan mengasumsikan hasilnya. |
| Mayor | Potensi citra/subjek berkaitan lintas dua sumber belum mempunyai aturan kegagalan sebelum split. | Tetapkan audit komponen lintas sumber serta aturan karantina/penanganan konflik yang diputuskan sebelum tes. |
| Mayor | Tuning, seed, checkpoint, dan ambang belum dijelaskan sebagai urutan keputusan yang dapat direproduksi. | Tuliskan prosedur seleksi dan penanda parameter/anggaran yang masih perlu persetujuan. |
| Mayor | Kedua sumber berbagi subset uji untuk evaluasi internal dan lintas sumber sehingga keputusan tingkat proyek bisa bocor. | Bekukan semua keputusan dua sumber sekaligus sebelum **tes pertama**; perubahan setelah tes harus dinyatakan eksploratif. |
| Mayor | Penanda/teks pada citra dan hilangnya resolusi anatomi akibat resize belum dijadikan gerbang praproses. | Rancang inspeksi sebelum tes dan aturan penanganan yang sama lintas sumber. |
| Mayor | Metrik tanpa penyebut, variasi seed, dan interval ketidakpastian belum lengkap. | Nyatakan dukungan kelas, nilai tidak terdefinisi, unit bootstrap, serta pasangan seed/tes. |
| Mayor | Perbandingan Grad-CAM baseline–tuned dapat memakai foto/kelas target berbeda. | Gunakan panel berpasangan untuk perbandingan dan pisahkan analisis kesalahan kelas prediksi. |
| Minor | Manualisasi sintetis, sitasi pembanding, dan versi pustaka perlu diposisikan lebih jujur. | Sebut ilustrasi, bukan validasi; tetapkan pemeriksaan Bab V dan referensi/versi yang ditelusuri. |

Agent penulis menerima daftar tersebut untuk merevisi **hanya** Bab IV. Gerbang yang menunggu dosen pembimbing tidak akan dianggap terselesaikan oleh penyuntingan naskah. Putaran berikutnya harus meminta reviewer kritis menilai ulang versi hasil revisi sebagai **draf kondisional**, terpisah dari penilaian kesiapan naskah final atau pembukaan data uji.

### Standar penerimaan draf kondisional dari reviewer

Reviewer menjelaskan bahwa kepuasan atas **draf kondisional** tidak mensyaratkan angka dataset atau keputusan QC sekarang. Yang wajib tampak pada Markdown ialah: batas otoritas perubahan tanpa pooled di bagian awal; status penundaan dataset yang tidak ambigu; aturan masa depan untuk asal label/usia, izin, dan keterkaitan citra dua sumber; daftar hal yang harus dibekukan sebelum salah satu E1–E4 dibuka; serta batas klaim metrik, transfer gap, dan Grad-CAM. Persetujuan pembimbing, manifest final, penyelarasan Bab I–III, implementasi, dan hasil nyata tetap merupakan gerbang setelah draf diterima. Putusan yang sah kelak adalah “draf kondisional diterima”, **bukan** “metodologi telah tervalidasi” atau “skripsi siap diuji”.

## Putaran 1 — respons dan revisi agent penulis

Agent penulis merevisi hanya [`Bab IV Perancangan`](../skripsi/chapters/bab4_perancangan_draft.md). Perubahan yang dilaporkannya: peringatan lintas bab ditempatkan di awal; syarat asal label, usia 18,0, izin/deidentifikasi, reviewer dan adjudikator QC dirumuskan sebagai gerbang; keterkaitan citra lintas dua sumber dirancang diaudit sebelum split dengan karantina komponen ambigu; urutan tuning/seed/checkpoint/ambang ditulis lebih operasional; satu pembekuan global diperlukan sebelum tes E1–E4; audit petunjuk identitas/label dan perlindungan anatomi ditambahkan; metrik tidak terdefinisi, variasi seed, dan interval dibedakan; perbandingan Grad-CAM dibuat berpasangan; contoh hitung diberi status sintetis; serta referensi skripsi Dzaki ditambahkan. Semua pilihan numerik yang belum disetujui tetap bertanda `[PERLU DIKUNCI]`, dan keputusan dataset tetap `[MENUNGGU DOSPEM]`.

Reviewer kritis menilai ulang versi tersebut dan menyatakan **belum puas sebagai draf kondisional**, dengan dua masalah yang masih dapat diperbaiki tanpa menyentuh dataset:

1. Gerbang persetujuan perubahan desain belum cukup tegas. Bab IV harus menyatakan bahwa empat skenario tanpa pooled masih rancangan kerja, **belum** persetujuan perubahan proposal; pelatihan/pengujian menunggu persetujuan pembimbing **dan** gerbang data, bukan hanya QC.
2. Metrik utama telah diusulkan, tetapi **perbandingan utama** belum diidentifikasi. Pilihan antara efek tuning, selisih internal–lintas sumber, atau seluruhnya deskriptif wajib ditetapkan sebelum E1–E4; nilai/arah perbandingannya tidak perlu diputuskan dalam draf ini.

Reviewer menyatakan temuan lain sudah cukup ditangani untuk standar draf kondisional. Dua poin ini dikirim kembali kepada agent penulis untuk putaran kedua.

## Putaran 2 — respons agent penulis

Agent penulis menambahkan gerbang otorisasi di pembuka Bab IV: rancangan empat skenario tanpa pooled **belum** merupakan perubahan proposal yang disetujui; pelatihan, tuning, dan tes mensyaratkan persetujuan pembimbing **serta** penyelesaian gerbang data. Pada Bagian 4.6–4.7 penulis juga memisahkan pilihan **metrik utama** dari **perbandingan/inferensi primer**. Pilihan efek tuning, transfer gap, atau seluruh perbandingan deskriptif harus dikunci sebelum tes pertama, termasuk arah selisih dan agregasi sumber/seed. Penanda terbuka dan catatan akhir diperbarui mengikuti dua keputusan tersebut, lalu dikirim kembali kepada reviewer kritis.

## Putusan akhir reviewer kritis

**PUAS SEBAGAI DRAF KONDISIONAL.** Setelah membaca ulang versi Bab IV hasil putaran kedua, reviewer menyatakan tidak ada lagi hambatan yang dapat diselesaikan hanya dengan mengedit Markdown. Gerbang otorisasi desain dan data telah ditulis eksplisit; perbandingan primer atau status deskriptif juga wajib dikunci sebelum tes pertama. Putusan ini **bukan** persetujuan menjalankan pelatihan/pengujian dan **bukan** penilaian bahwa skripsi final siap diserahkan.

Syarat yang masih terbuka: persetujuan pembimbing atas perubahan proposal tanpa model gabungan; adjudikasi QC/asal label/usia/izin; manifest dan split final berversi; angka konfigurasi/seed/ambang serta rencana analisis yang dibekukan; pemeriksaan implementasi; dan penyelarasan Bab I–III. Tidak ada dataset atau PDF proposal yang diubah dalam proses debat ini.
