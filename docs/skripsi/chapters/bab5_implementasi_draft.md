# BAB V IMPLEMENTASI

Bab ini menjelaskan penerapan rancangan penelitian dalam program klasifikasi jenis kelamin berdasarkan radiograf panoramik gigi dewasa menggunakan EfficientNet-B4. Penelitian berfokus pada analisis kinerja model pada pengujian internal dan lintas sumber serta perbandingan konfigurasi *baseline* dengan konfigurasi hasil penyesuaian hiperparameter. Implementasi model bukan pengembangan arsitektur baru, melainkan penerapan arsitektur yang tersedia dengan penyesuaian kepala klasifikasi untuk tugas penelitian. Komponen program meliputi pengelolaan konfigurasi, pemuatan citra, praproses, pelatihan, evaluasi, dan visualisasi Grad-CAM. Uraian berfokus pada proses yang dijalankan oleh program, sedangkan nilai kinerja dan interpretasi hasil pengujian dibahas pada bab berikutnya. Cuplikan kode disajikan pada bagian yang menentukan perilaku metode, dengan penjelasan berdasarkan kelompok baris yang saling berkaitan; nomor baris dihitung mulai dari baris pertama setiap cuplikan, termasuk baris kosong apabila ada.

## 5.1 Lingkungan dan Konfigurasi Implementasi

### 5.1.1 Perangkat Keras dan Perangkat Lunak

Implementasi dikembangkan menggunakan Python dan kerangka kerja PyTorch, sedangkan arsitektur beserta bobot pralatih EfficientNet-B4 dimuat melalui Torchvision. Pelatihan dijalankan pada GPU NVIDIA L40 dengan perangkat CUDA. Seluruh parameter model dilatih menggunakan komputasi presisi tunggal, tanpa mengaktifkan *automatic mixed precision*. Penggunaan perangkat dan versi perangkat lunak dicatat pada setiap percobaan untuk menjaga keterlacakan lingkungan eksekusi. Rangkuman lingkungan yang tercatat ditunjukkan pada **Tabel 5.1**.

**Tabel 5.1 Lingkungan implementasi yang tercatat**

| Komponen | Nilai |
|---|---|
| GPU | NVIDIA L40 |
| Sistem operasi/kernel | Linux, kernel 6.1.0-43-amd64, glibc 2.36 |
| Python | 3.12.12 |
| PyTorch | 2.5.1+cu124 |
| Torchvision | 0.20.1+cu124 |
| CUDA yang dilaporkan PyTorch | 12.4 |
| cuDNN yang dilaporkan program | 90100 |
| NumPy | 2.5.2 |
| Pillow | 12.3.0 |
| PyYAML | 6.0.3 |
| Presisi | Float32; *mixed precision* tidak aktif |

### 5.1.2 Pengelolaan Konfigurasi

Pengaturan penelitian dikelola melalui berkas YAML yang diperiksa sebelum setiap tahap eksekusi. Pemeriksaan mencakup sumber data, pengodean label, identitas manifest, pembagian data, *seed*, hiperparameter, serta aturan evaluasi. Konfigurasi rancangan dibedakan dari konfigurasi yang telah dibekukan agar nilai yang masih berupa rencana tidak digunakan secara diam-diam pada eksperimen. Setelah uji teknis berhasil, konfigurasi operasional dibekukan bersama versi perangkat lunak aktual dan digunakan sebagai acuan seluruh percobaan dalam satu rangkaian eksperimen.

Pembekuan mengunci konfigurasi operasional, identitas manifest, dan versi perangkat lunak. Ketika rangkaian eksperimen diinisialisasi, program merekam dan mengikat identitas kode yang digunakan. Dengan demikian, perubahan implementasi atau pembagian data di tengah rangkaian tidak diperlakukan sebagai kelanjutan eksperimen yang sama. Setiap percobaan menyimpan konfigurasi efektif, identitas sumber, *seed*, hiperparameter, dan informasi lingkungan. Mekanisme ini digunakan untuk menelusuri hubungan antara model yang dilatih, hasil validasi yang menentukan pemilihannya, dan prediksi yang dihasilkan ketika evaluasi.

```python
if software_versions() != config["runtime"]["software_versions"]:
    raise ConfigError("Runtime versions differ from the frozen YAML; use its original environment")
directory = study_directory(config)
signature = {"configuration_sha256": config_digest(config), "source_sha256": source_digest(),
             "inclusion_sha256": config["data"]["inclusion_sha256"],
             "split_sha256": config["data"]["split_sha256"]}
```

**Kode Sumber 5.1 Pemeriksaan lingkungan dan pembentukan identitas eksperimen**

Baris 1–2 menolak eksekusi ketika versi perangkat lunak berbeda dari konfigurasi yang dibekukan. Baris 3 menentukan lokasi keluaran berdasarkan identitas konfigurasi. Baris 4–6 membentuk tanda pengenal yang mencakup konfigurasi, kode, manifest inklusi, dan manifest pembagian. Pada percobaan yang telah dimulai, tanda pengenal tersebut dibandingkan dengan rekaman sebelumnya. Pemeriksaan ini mendeteksi perubahan terhadap berkas yang diikat oleh identitas tersebut, tetapi bukan pengganti verifikasi izin penggunaan data maupun pengawasan seluruh tindakan operator.

**Tabel 5.2 Pengaturan operasional yang digunakan pada eksperimen**

| Komponen | Pengaturan |
|---|---|
| Ukuran masukan | 3 × 380 × 380 |
| Ukuran *batch* | 8; *batch* terakhir tetap diproses |
| Pekerja pemuat data | 4; pekerja persisten nonaktif |
| Pelatihan parameter | Seluruh parameter *backbone* dan kepala |
| Dropout kepala klasifikasi | 0,4 |
| Batas pelatihan | 25 *epoch* |
| Penghentian dini | Patience 5; min_delta 0 untuk BA validasi |
| Fungsi objektif | BCE berbasis *logit*; tanpa bobot kelas atau pos_weight |
| Baseline | Adam, LR 0,0001; *weight decay* 0 |
| Kelas positif dan ambang | Laki-laki = 1; probabilitas ≥0,5 |
| Penyesuaian ambang pada target | Tidak dilakukan |

Pengaturan pada **Tabel 5.2** berlaku sama bagi kedua sumber, kecuali pasangan laju pembelajaran dan *weight decay* yang memang menjadi variabel pencarian. Pilihan ukuran *batch* merupakan pengaturan operasional yang dikunci, bukan kandidat yang dipilih kembali berdasarkan hasil uji. Penggunaan *dropout* dan *stochastic depth* mengikuti model Torchvision, sedangkan penelitian ini tidak menambahkan modul adaptasi domain atau pelatihan pada gabungan kedua sumber.

### 5.1.3 Pengendalian Keacakan

Pengendalian keacakan diterapkan pada Python, NumPy, PyTorch, dan pemuatan data. Setiap percobaan dimulai dalam proses Python baru dengan `PYTHONHASHSEED` dan pengaturan ruang kerja cuBLAS yang telah ditetapkan sebelum inisialisasi CUDA. *Seed* pembagian data adalah 20260929, *seed* pencarian hiperparameter adalah 8128, sedangkan pelatihan final menggunakan 1103, 2207, dan 3301. Ketiga pelatihan final menggunakan manifest pembagian yang sama; perubahan *seed* tidak membangkitkan pembagian latih, validasi, dan uji yang baru.

```python
environment = dict(os.environ, PYTHONHASHSEED=str(seed), CUBLAS_WORKSPACE_CONFIG=":4096:8")
command = [sys.executable, "-m", "opg", "_fit", "--config", str(Path(config_path).resolve()),
           "--source", source, "--kind", kind, "--configuration", configuration, "--seed", str(seed)]
for retry in range(config["training"]["failed_run_policy"]["max_infrastructure_retries"] + 1):
    process = subprocess.run(command, env=environment, check=False)
```

**Kode Sumber 5.2 Peluncuran percobaan pada proses dengan *seed* yang ditetapkan**

Baris 1 menyiapkan variabel lingkungan sebelum proses baru dimulai. Baris 2–3 menyertakan sumber, tahap, konfigurasi, dan *seed* secara eksplisit pada perintah percobaan. Baris 4–5 menjalankan proses sesuai batas pengulangan yang tersedia; bagian lanjutan fungsi memeriksa apakah hasil berhasil atau kegagalan tergolong boleh diulang. Pengaturan ini tidak mengasumsikan bahwa pemanggilan ulang suatu fungsi di proses lama selalu mengembalikan seluruh keadaan acak ke kondisi awal.

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)
return torch.Generator().manual_seed(seed)
```

**Kode Sumber 5.3 Pengaturan keacakan pada percobaan**

Baris 1–5 menginisialisasi generator bilangan acak Python, NumPy, dan PyTorch, termasuk generator CUDA apabila tersedia. Baris 6–8 mengatur perilaku deterministik operasi yang didukung dan menonaktifkan pemilihan algoritma cuDNN berbasis *benchmark*. Baris 9 menghasilkan generator yang digunakan dalam pemuatan data. Pekerja pemuat data memperoleh *seed* Python dan NumPy yang diturunkan dari `torch.initial_seed()`. Pengaturan tersebut mendukung keterulangan pada lingkungan yang dicatat, tetapi tidak dinyatakan sebagai jaminan hasil identik pada semua perangkat dan versi pustaka.

## 5.2 Implementasi Pemrosesan dan Pemuatan Data

### 5.2.1 Pembacaan Manifest dan Pembagian Data

Program membaca citra yang telah memenuhi keputusan inklusi penelitian melalui manifest beku. Data berasal dari Fakultas Kedokteran Gigi Universitas Brawijaya dan Kulliyyah of Dentistry, International Islamic University Malaysia. Pemeriksaan metadata mencocokkan identitas citra, sumber, label, usia tercatat minimal 18,0 tahun, hash yang dicatat, dan kelompok pembagian. Pemeriksaan byte setiap berkas citra dilakukan melalui tahap validasi dengan opsi `--verify-images`; pembacaan metadata biasa tidak menghitung ulang seluruh byte citra. Manifest pembagian kemudian menentukan keanggotaan setiap citra pada bagian latih, validasi, atau uji. Program tidak melakukan pengacakan ulang pembagian ketika kandidat hiperparameter atau *seed* pelatihan berubah.

Jumlah citra yang digunakan adalah 1.573 dengan 1.505 kelompok konservatif. Kelompok tersebut merupakan pengikat pembagian untuk citra yang berkaitan, bukan jumlah pasien terverifikasi. Seluruh anggota satu kelompok dipertahankan dalam bagian yang sama. Selain mencegah tumpang tindih kelompok, pemeriksaan memastikan bahwa pemuatan data tidak menghitung salinan inventaris gabungan sebagai sampel tambahan. Rincian pembagian yang digunakan ditunjukkan pada **Tabel 5.3**.

**Tabel 5.3 Distribusi citra pada pembagian beku**

| Sumber | Bagian | Perempuan | Laki-laki | Jumlah |
|---|---|---:|---:|---:|
| FKG UB | Latih | 137 | 82 | 219 |
| FKG UB | Validasi | 29 | 18 | 47 |
| FKG UB | Uji | 29 | 18 | 47 |
| IIUM | Latih | 562 | 320 | 882 |
| IIUM | Validasi | 120 | 69 | 189 |
| IIUM | Uji | 120 | 69 | 189 |

```python
common = {"sample_id", "source", "label", "split_group_id", "sha256"}
inclusion = _csv(inputs["inclusion_manifest"], common | {"age_years", "file_name"}, "inclusion_manifest")
split = _csv(inputs["split_manifest"], common | {"split"}, "split_manifest")
_same_ids(inclusion, split, "inclusion/split")
```

**Kode Sumber 5.4 Pemeriksaan identitas pada manifest inklusi dan pembagian**

Baris 1 menetapkan kolom identitas yang harus tersedia pada kedua manifest. Baris 2–3 membaca catatan inklusi dan pembagian melalui fungsi yang menolak identitas berulang, kolom tidak lengkap, atau baris tidak sah. Baris 4 mensyaratkan kesamaan himpunan identitas citra. Pada tahap selanjutnya, label, sumber, kelompok, dan hash setiap citra dibandingkan dengan metadata sumber. Penggabungan tersebut merupakan pemeriksaan keterlacakan, bukan proses penentuan ulang label jenis kelamin dari citra.

Target pembagian adalah 70%/15%/15% pada setiap sumber, dengan mempertahankan kelompok dan distribusi label. Proporsi aktual dapat mendekati target karena satu kelompok tidak dipecah untuk memenuhi persentase tepat. Kelompok yang digunakan berasal dari pengelompokan konservatif yang tersedia; pemeriksaan tidak menjamin terdeteksinya semua keterkaitan pasien yang tidak tercantum. Pembersihan serta keputusan inklusi yang telah dijelaskan pada Bab IV tidak diulang berdasarkan keluaran model atau tingkat kesulitan prediksi pada bagian uji.

### 5.2.2 Praproses dan Augmentasi

Praproses dimulai dengan menyesuaikan orientasi yang tercatat dalam metadata EXIF dan mengubah citra menjadi *grayscale*. Program tidak menaksir orientasi anatomi dari isi citra. Selanjutnya, sisi yang lebih pendek diberi *padding* hitam simetris hingga citra berbentuk persegi, kemudian ukuran citra diubah menjadi 380 × 380 piksel menggunakan interpolasi bicubic. Proses ini tidak menggunakan pemotongan tengah untuk membentuk masukan persegi sehingga cakupan citra asli dipertahankan pada tahap penyesuaian bentuk.

Augmentasi hanya diterapkan pada data latih, dengan urutan transformasi affine, kecerahan, dan kontras. Transformasi affine mencakup rotasi maksimum 5° dan translasi maksimum 3% pada masing-masing sumbu. Faktor kecerahan dan kontras diambil dari rentang 0,9–1,1, sedangkan peluang penerapan setiap operasi adalah 0,5. Transformasi ini dibatasi sebagai variasi ringan; penerapan rotasi atau translasi tetap dapat mengubah bagian tepi yang terlihat, sehingga tidak disamakan dengan jaminan tanpa kehilangan cakupan setelah augmentasi. Data validasi dan uji tidak menerima transformasi acak.

Setelah transformasi spasial dan intensitas, citra diubah menjadi tiga kanal identik untuk menyesuaikan bentuk masukan model pralatih. Tensor kemudian dinormalisasi menggunakan rerata [0,485; 0,456; 0,406] dan simpangan baku [0,229; 0,224; 0,225]. Ketiga kanal berasal dari citra *grayscale* yang sama; perbedaan nilai tensor setelah normalisasi merupakan akibat statistik normalisasi per kanal, bukan informasi warna asli radiograf.

```python
image = ImageOps.exif_transpose(image).convert("L")
width, height = image.size
edge = max(width, height)
horizontal, vertical = edge - width, edge - height
image = F.pad(image, [horizontal // 2, vertical // 2,
                      horizontal - horizontal // 2, vertical - vertical // 2],
              fill=self.config["padding"]["fill_value"])
image = F.resize(image, self.config["output_size"],
                 interpolation=self.interpolation, antialias=True)
```

**Kode Sumber 5.5 Penyesuaian bentuk citra sebelum augmentasi dan normalisasi**

Baris 1–4 menyiapkan citra satu kanal dan menghitung selisih ukuran terhadap sisi terpanjang. Baris 5–7 membagi selisih tersebut pada kedua sisi citra; apabila selisih ganjil, salah satu sisi menerima tambahan satu piksel. Baris 8–9 mengubah ukuran hasil *padding* menggunakan interpolasi yang tersimpan dalam konfigurasi. Operasi normalisasi dilakukan setelah tahap augmentasi khusus data latih, bukan sebelum perubahan intensitas.

```python
for operation in aug["operation_order"]:
    if torch.rand(()).item() >= aug["probabilities"][operation]:
        continue
    if operation == "affine":
        angle = self._uniform(-aug["rotation_degrees"], aug["rotation_degrees"])
        tx, ty = aug["translation_fraction"]
        translate = [round(self._uniform(-tx, tx) * image.width),
                     round(self._uniform(-ty, ty) * image.height)]
        image = F.affine(image, angle, translate, 1.0, [0.0, 0.0],
                         interpolation=self.interpolation,
                         fill=self.config["padding"]["fill_value"])
```

**Kode Sumber 5.6 Peluang penerapan dan pembentukan transformasi affine**

Baris 1–3 menjalankan urutan augmentasi dan pengambilan keputusan penerapan masing-masing operasi. Nilai acak diambil dari generator PyTorch yang dikendalikan melalui *seed* pekerja. Baris 4–8 menentukan sudut rotasi dan besar translasi yang dibulatkan ke piksel, sedangkan baris 9–11 menerapkan transformasi dengan skala satu dan tanpa *shear*. Cabang berikutnya pada fungsi melakukan perubahan kecerahan dan kontras dengan rentang yang telah dikunci. Data latih tidak ditambah sebagai berkas salinan permanen; variasi dihasilkan ketika citra diakses selama pelatihan.

```python
tensor = F.to_tensor(image.convert("RGB"))
norm = self.config["normalization"]
return F.normalize(tensor, norm["mean"], norm["std"])
```

**Kode Sumber 5.7 Konversi kanal dan normalisasi tensor**

Baris 1 mengubah citra satu kanal menjadi representasi tiga kanal dan membentuk tensor dengan susunan kanal–tinggi–lebar. Baris 2–3 membaca statistik normalisasi dan menerapkannya pada setiap kanal. Konversi ke tensor mengubah intensitas citra delapan bit menjadi rentang 0–1 sebelum normalisasi. Setelah normalisasi, tensor tidak harus berada pada rentang tersebut; pemeriksaan yang diperlukan adalah bentuk yang sesuai dan nilai yang terhingga.

### 5.2.3 Kelas Dataset dan DataLoader

Kelas dataset menghubungkan catatan manifest dengan pembacaan berkas citra. Setiap akses sampel menghasilkan tensor citra, label numerik, identitas sampel, dan sumber data. Label perempuan dikodekan sebagai 0 dan laki-laki sebagai 1, menggunakan tipe float32 untuk perhitungan BCE. Bentuk tensor harus 3 × 380 × 380 dan seluruh nilainya harus terhingga. Identitas sampel dipertahankan sepanjang proses agar hasil prediksi tetap dapat dikaitkan dengan citra yang dievaluasi.

```python
def __getitem__(self, index):
    record = self.records[index]
    with Image.open(record.path) as image:
        tensor = self.transform(image)
    if tensor.shape != (3, 380, 380) or not torch.isfinite(tensor).all():
        raise ValueError(f"Invalid input tensor for {record.sample_id}")
    return {"image": tensor, "label": torch.tensor(float(record.label), dtype=torch.float32),
            "sample_id": record.sample_id, "source": record.source}
```

**Kode Sumber 5.8 Pembacaan dan pembentukan satu sampel dataset**

Baris 1–4 mengambil catatan berdasarkan indeks dan membaca citra dalam konteks yang menutup berkas setelah transformasi. Baris 5–6 menolak tensor dengan bentuk yang tidak sesuai atau nilai tidak terhingga. Baris 7–8 mengembalikan citra, label, serta identitas yang digunakan untuk pencatatan. Label berasal dari metadata yang disertakan pada penelitian; program tidak mengestimasi label ataupun usia melalui penampakan radiograf.

```python
return DataLoader(dataset, batch_size=config["training"]["batch_size"],
                  shuffle=split == "train", drop_last=False,
                  num_workers=config["runtime"]["num_workers"],
                  worker_init_fn=seed_worker, generator=generator,
                  pin_memory=config["runtime"]["device"] == "cuda",
                  persistent_workers=False)
```

**Kode Sumber 5.9 Pembentukan pemuat data**

Baris 1–2 menentukan ukuran *batch* dan pengacakan urutan hanya untuk bagian latih. `drop_last=False` mempertahankan *batch* terakhir meskipun jumlah sampelnya kurang dari delapan. Baris 3–4 mengatur empat pekerja pemuat data beserta fungsi inisialisasi keacakannya. Baris 5–6 mengatur memori untuk transfer CUDA dan siklus hidup pekerja. Akses bagian uji memerlukan penanda tahap evaluasi yang eksplisit pada fungsi pembentuk pemuat data.

## 5.3 Implementasi Model EfficientNet-B4

### 5.3.1 Bobot Pralatih dan Kepala Klasifikasi

Model menggunakan EfficientNet-B4 dengan bobot `EfficientNet_B4_Weights.IMAGENET1K_V1`. Implementasi memeriksa kesesuaian statistik normalisasi dengan bobot tersebut sebelum membentuk model. Lapisan klasifikasi terakhir yang semula digunakan untuk kelas ImageNet diganti menjadi lapisan linear dengan 1.792 fitur masukan dan satu keluaran. Model tidak diperlakukan sebagai arsitektur baru; penyesuaian dilakukan untuk menerapkan model yang tersedia pada tugas klasifikasi biner penelitian ini.

```python
model = efficientnet_b4(weights=weights if pretrained else None,
                        dropout=config["model"]["dropout_probability"], progress=False)
features = model.classifier[1].in_features
if features != 1792:
    raise ValueError("Unexpected B4 feature dimension")
model.classifier[1] = nn.Linear(features, 1)
for parameter in model.parameters():
    parameter.requires_grad_(True)
return model
```

**Kode Sumber 5.10 Pemuatan model dan penyesuaian kepala klasifikasi**

Baris 1–2 membentuk model dengan bobot dan probabilitas *dropout* yang ditetapkan konfigurasi. Baris 3–6 memeriksa dimensi fitur dan mengganti lapisan linear akhir menjadi satu keluaran. Baris 7–9 mengaktifkan pembelajaran seluruh parameter, termasuk ekstraktor fitur, sehingga prosesnya merupakan *fine-tuning* menyeluruh. Model setelah penyesuaian memiliki 17.550.409 parameter yang dapat dilatih dan menghasilkan satu *logit* untuk setiap citra.

Fitur hasil ekstraktor diagregasi menggunakan komponen model bawaan sebelum dilewatkan ke *dropout* dengan probabilitas 0,4 dan lapisan linear yang telah disesuaikan. Penelitian tidak menuliskan kembali implementasi setiap blok MBConv sebagai modul baru, karena operasi tersebut menggunakan implementasi Torchvision. Penjelasan matematis dan contoh perhitungan operasi pada Bab IV melengkapi pemahaman model, sedangkan bagian ini menunjukkan cara arsitektur tersebut dipanggil dan disesuaikan pada program aktual.

### 5.3.2 Fungsi Objektif dan Pengoptimasi

Fungsi objektif yang digunakan adalah *binary cross-entropy* berbasis *logit*. Program mengimplementasikannya melalui `binary_cross_entropy_with_logits`, yang menerima keluaran linear secara langsung dan setara secara fungsi dengan `BCEWithLogitsLoss` pada pengaturan yang sama. Sigmoid tidak ditambahkan sebagai lapisan keluaran sebelum perhitungan fungsi objektif tersebut. Pembobotan kelas dan *resampling* tidak diterapkan; distribusi kelas dipertahankan dan evaluasi mencakup ukuran kinerja yang mempertimbangkan kedua kelas.

Pengoptimasi yang digunakan adalah Adam dengan β₁ = 0,9, β₂ = 0,999, dan ε = 10⁻⁸. Konfigurasi *baseline* menggunakan laju pembelajaran 0,0001 dan *weight decay* 0. Kedua parameter terakhir menjadi pasangan kandidat pada pencarian hiperparameter. Seluruh parameter yang dapat dilatih disertakan dalam pengoptimasi, sedangkan laju pembelajaran kandidat dipertahankan selama percobaan tanpa penjadwal laju pembelajaran tambahan.

```python
return torch.optim.Adam(model.parameters(), lr=settings["baseline"]["learning_rate"],
                        weight_decay=settings["baseline"]["weight_decay"],
                        betas=tuple(adam["betas"]), eps=adam["epsilon"])
```

**Kode Sumber 5.11 Inisialisasi Adam dari konfigurasi efektif**

Baris 1 menyertakan parameter model dan laju pembelajaran yang berlaku pada percobaan. Baris 2–3 menambahkan *weight decay*, koefisien momen, dan epsilon. Nama kunci `baseline` pada objek konfigurasi efektif merupakan tempat parameter yang dibaca pengoptimasi; pada percobaan pencarian atau *selected*, nilainya telah diisi dengan pasangan hiperparameter percobaan tersebut. Dengan demikian, penggunaan nama kunci itu tidak berarti semua percobaan dipaksa menggunakan nilai *baseline* awal. Adam yang dipanggil adalah `torch.optim.Adam`, bukan AdamW.

### 5.3.3 Propagasi Maju dan Mundur

Propagasi maju menghasilkan tensor satu *logit* per sampel, kemudian bentuknya disamakan dengan label untuk menghitung BCE. Propagasi mundur menghitung gradien fungsi objektif terhadap parameter, dan Adam memperbarui parameter berdasarkan gradien tersebut. Program membedakan mode pelatihan dan evaluasi untuk mengatur perilaku *batch* normalization, *dropout*, dan *stochastic depth*. Dengan demikian, penggunaan bobot yang sama tidak berarti bahwa perilaku semua lapisan identik pada kedua mode.

```python
optimizer.zero_grad(set_to_none=True)
with torch.autocast(device_type=device, enabled=scaler.is_enabled()):
    logits = binary_logits(model, images)
    if logits.shape != labels.shape or labels.dtype != torch.float32:
        raise ValueError("BCE labels must be float32 and match the logits")
    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
if not torch.isfinite(loss):
    raise ValueError("Nonfinite training BCE")
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
for name, parameter in model.named_parameters():
    if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
        raise ValueError(f"Missing/nonfinite training gradient: {name}")
scaler.step(optimizer)
scaler.update()
```

**Kode Sumber 5.12 Perhitungan fungsi objektif dan gradien pada satu *batch***

Baris 1 mengosongkan gradien sebelum pemrosesan *batch* baru. Baris 2–6 menjalankan propagasi maju, memeriksa kesesuaian label, dan menghitung BCE. Baris 7–10 memeriksa nilai fungsi objektif dan menghitung gradien. Baris 11–13 menolak gradien yang hilang atau tidak terhingga, kemudian baris 14–15 menjalankan pembaruan parameter. Walaupun fungsi mendukung pengaturan presisi campuran, fitur tersebut dinonaktifkan pada eksperimen ini sehingga *scaler* tidak melakukan penskalaan numerik aktif. Bentuk masukan adalah B × 3 × 380 × 380; keluaran model B × 1 diubah menjadi vektor B agar sesuai dengan label, dengan B merupakan ukuran *batch* aktual.

## 5.4 Implementasi Pelatihan dan Penyesuaian Hiperparameter

### 5.4.1 Pelatihan dan Validasi per Epoch

Setiap *epoch* memproses seluruh citra latih sumber menggunakan *batch* berukuran delapan. Fungsi pelatihan mengaktifkan mode pelatihan, sedangkan validasi dijalankan dalam mode evaluasi tanpa penghitungan gradien. BCE per *epoch* dihitung berdasarkan jumlah sampel, bukan rerata sederhana atas rerata setiap *batch*. Cara ini mempertahankan bobot setiap citra ketika *batch* terakhir berukuran lebih kecil. Validasi menghitung probabilitas, prediksi, dan metrik pada seluruh sampel sumber yang telah ditetapkan sebagai bagian validasi.

Batas pelatihan adalah 25 *epoch* dengan *patience* lima. Riwayat setiap *epoch* mencatat BCE latih, BCE validasi, metrik validasi, keputusan penyimpanan *checkpoint*, penghitung stagnasi, dan waktu komputasi. Pencatatan tersebut digunakan untuk memeriksa proses pelatihan serta hubungan antara *epoch* terpilih dan penghentian dini. Riwayat ini tidak digunakan untuk memilih model berdasarkan hasil uji.

```python
model.eval()
total_loss, labels_all, probabilities, predictions = 0.0, [], [], []
with torch.no_grad():
    for batch in loader:
        images, labels = batch["image"].to(device), batch["label"].to(device)
        with torch.autocast(device_type=device, enabled=mixed_precision):
            logits = binary_logits(model, images)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
```

**Kode Sumber 5.13 Mode evaluasi dan perhitungan BCE validasi**

Baris 1–3 mengaktifkan mode evaluasi dan menonaktifkan pencatatan gradien untuk inferensi. Baris 4–8 memproses setiap *batch* dan menjumlahkan BCE sampel menggunakan `reduction="sum"`. Pada bagian lanjutan fungsi, jumlah BCE dibagi dengan total sampel validasi. Pada pelatihan, BCE rerata *batch* dikalikan jumlah sampel sebelum diakumulasikan. Kedua cara tersebut menghasilkan pembobotan per citra yang konsisten, tanpa memberi bobot berlebihan kepada *batch* terakhir yang lebih kecil.

### 5.4.2 Pemilihan Checkpoint dan Penghentian Dini

Checkpoint dipilih berdasarkan *balanced accuracy* validasi tertinggi. Jika nilainya sama, BCE validasi yang lebih rendah menjadi pemecah seri, sedangkan kondisi yang sepenuhnya sama mempertahankan *epoch* yang lebih awal. Penghitung *patience* hanya diulang ketika *balanced accuracy* meningkat secara ketat. Oleh karena itu, perbaikan BCE pada *balanced accuracy* yang sama dapat mengganti *checkpoint* tanpa mengulang penghitung stagnasi. Perbedaan kedua aturan tersebut memungkinkan *checkpoint* terbaik berada mendekati *epoch* penghentian.

```python
key = (-ba, bce, epoch)
save = self.best_key is None or key < self.best_key
if save:
    self.best_key = key
if ba > self.best_ba + self.min_delta:
    self.best_ba = ba
    self.stale_epochs = 0
else:
    self.stale_epochs += 1
return save, self.stale_epochs >= self.patience
```

**Kode Sumber 5.14 Pemilihan *checkpoint* dan pembaruan penghitung stagnasi**

Baris 1–4 menyusun urutan prioritas *balanced accuracy*, BCE, dan *epoch* untuk menentukan *checkpoint*. Tanda negatif pada BA memungkinkan seluruh urutan dibandingkan secara menaik. Baris 5–9 mengatur penghitung stagnasi berdasarkan peningkatan BA saja, dengan `min_delta` bernilai nol pada eksperimen ini. Baris 10 mengembalikan keputusan penyimpanan dan penghentian. Nilai BA/BCE harus terdefinisi dan terhingga sebelum cuplikan dijalankan; ketidakabsahan nilai tidak diperlakukan sebagai skor nol.

Sebagai ilustrasi terpisah dari hasil eksperimen, misalkan BA terbaik sebelumnya 0,80, BCE 0,50, dan penghitung stagnasi nol. Jika *epoch* berikutnya menghasilkan BA 0,80 dan BCE 0,45, *checkpoint* diganti tetapi penghitung stagnasi menjadi satu. Jika BA kemudian meningkat menjadi 0,81, penghitung kembali nol meskipun BCE-nya 0,55. Contoh ini menunjukkan bahwa pemilihan *checkpoint* dan penghentian dini mempunyai prioritas yang berkaitan, tetapi bukan aturan yang sepenuhnya identik. Angka ilustrasi tersebut tidak digunakan sebagai hasil penelitian.

```python
payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
           "rng": capture_rng_state(generator), "scaler": scaler.state_dict(),
           "config": {k: v for k, v in config.items() if not k.startswith("_")},
           "metadata": dict(metadata, epoch=epoch, val_bce=val["bce"],
                            val_metrics=val["metrics"])}
with temporary.open("xb") as stream:
    torch.save(payload, stream)
os.replace(temporary, checkpoint)
```

**Kode Sumber 5.15 Penyimpanan *state* dan penggantian *checkpoint* terbaik**

Baris 1–5 menyatukan parameter model, *state* Adam, *state* keacakan, *scaler*, konfigurasi, dan metadata pemilihan. Baris 6–8 membuat berkas sementara secara eksklusif, menyimpan isinya, lalu menggantikan *checkpoint* terbaik pada percobaan yang sama. Penggantian dilakukan setelah penyimpanan selesai agar pembaca tidak menerima *checkpoint* yang baru tertulis sebagian. Hash *checkpoint* selanjutnya dicatat pada hasil run dan diperiksa kembali ketika evaluasi; hash yang tercantum saja tidak menggantikan kebutuhan menyimpan berkas *checkpoint* aslinya.

### 5.4.3 Pencarian Hiperparameter

Pencarian dilakukan terpisah untuk kedua sumber menggunakan *seed* 8128. Setiap kandidat dimulai dari bobot pralatih yang sama dan hanya menggunakan bagian latih serta validasi sumbernya sendiri. Empat pasangan kandidat pada **Tabel 5.4** diterapkan dengan anggaran dan aturan pemilihan yang sama. Pemisahan ini mencegah pemilihan hiperparameter berdasarkan skor sumber target yang seharusnya baru digunakan pada evaluasi lintas sumber.

**Tabel 5.4 Kandidat pencarian hiperparameter**

| Kandidat | Laju pembelajaran | Weight decay |
|---|---:|---:|
| C01 | 0,0001 | 0 |
| C02 | 0,00003 | 0 |
| C03 | 0,0001 | 0,0001 |
| C04 | 0,00003 | 0,0001 |

Setelah semua kandidat selesai, program memilih *balanced accuracy* validasi tertinggi, kemudian BCE terendah, dan urutan kandidat jika keduanya sama. Keputusan tersebut disimpan bersama identitas hasil pencarian yang mendasarinya. Nama konfigurasi *selected* menunjukkan bahwa konfigurasi dipilih berdasarkan prosedur validasi, bukan bahwa hasil ujinya pasti lebih tinggi daripada *baseline*. Nilai pencarian dan pembandingan hasil akhir dibahas pada bab hasil dan pembahasan.

```python
for current in sources:
    for index, candidate in enumerate(config["search"]["candidates"]):
        run = launch_fit(config, config_path, study, current, "search", candidate["id"],
                         config["reproducibility"]["search_seed"])
    selection = selection_payload(config, study, current)
```

**Kode Sumber 5.16 Pelaksanaan pencarian terpisah pada setiap sumber**

Baris 1–4 menjalankan setiap kandidat secara berurutan dengan sumber dan *seed* pencarian yang ditentukan. Baris 5 membentuk keputusan pemilihan setelah catatan semua kandidat pada sumber tersebut tersedia dan diverifikasi. Kesamaan anggaran berarti jumlah kandidat dan batas *epoch* sama, bukan jumlah *epoch* aktual yang harus identik, karena penghentian dini bergantung pada riwayat validasi masing-masing run. Penggunaan satu *seed* pencarian membatasi keputusan konfigurasi pada hasil validasi *seed* tersebut; tiga *seed* final tidak mengubah kembali pemenang pencarian.

### 5.4.4 Pelatihan Final dan Penggunaan Alias

Baseline dan konfigurasi terpilih dilatih kembali dari bobot pralatih pada tiga *seed* final. Pelatihan ini tidak melanjutkan parameter hasil pencarian hiperparameter. Ketika konfigurasi terpilih sama dengan *baseline*, program menggunakan satu hasil pelatihan untuk kedua posisi pelaporan pada *seed* yang sama dan mencatat hubungan tersebut sebagai alias. Alias tidak dihitung sebagai pengulangan independen. Ketentuan ini mempertahankan struktur pembandingan tanpa menggandakan komputasi maupun jumlah bukti eksperimen.

```python
target = result_path(study, current, "selected", seed)
alias = dict(baseline, configuration="selected", alias_of=str(
    result_path(study, current, "baseline", seed).relative_to(study)))
if not target.exists():
    write_json(target, alias)
```

**Kode Sumber 5.17 Pencatatan alias ketika *selected* identik dengan *baseline***

Baris 1–3 membentuk catatan *selected* yang merujuk hasil *baseline* pada sumber dan *seed* yang sama. Baris 4–5 menerbitkan catatan jika belum tersedia, sedangkan pada pemanggilan berikutnya fungsi memeriksa kesamaan catatan yang sudah ada. Cuplikan hanya dijalankan setelah kesamaan pasangan hiperparameter dipastikan. Apabila konfigurasinya berbeda, program menjalankan pelatihan *selected* yang baru dan tidak membentuk alias.

Pengulangan otomatis dibatasi paling banyak satu kali untuk jenis gangguan infrastruktur yang diizinkan. Kesalahan model, kehabisan memori, atau kegagalan yang tidak tergolong dapat diulang menghentikan rangkaian untuk diperiksa. Run selesai dapat digunakan kembali setelah identitas dan integritas hasilnya diperiksa. Implementasi tidak menyediakan pemulihan otomatis dari tengah *epoch*, sehingga keberadaan *state* pengoptimasi dalam *checkpoint* tidak boleh disamakan dengan tersedianya fitur melanjutkan pelatihan parsial.

## 5.5 Implementasi Prediksi dan Evaluasi

### 5.5.1 Pembentukan Prediksi dan Skenario Pengujian

Probabilitas kelas laki-laki dihitung dengan sigmoid terhadap *logit* float32. Prediksi bernilai 1 apabila probabilitas minimal 0,5 dan bernilai 0 jika di bawahnya. Ambang tersebut dipertahankan pada seluruh sumber, konfigurasi, dan *seed*. Evaluasi uji baru diizinkan setelah pemilihan konfigurasi dan seluruh slot pelatihan final selesai serta tercatat dalam registry pengembangan. Data target tidak digunakan untuk melakukan *fine-tuning* atau menyesuaikan ambang sebelum pengukuran lintas sumber.

Empat skenario pada **Tabel 5.5** diterapkan menggunakan model sumber yang sama untuk pengujian internal dan lintas sumbernya. E1 dan E2 menggunakan *checkpoint* model FKG UB, sedangkan E3 dan E4 menggunakan *checkpoint* model IIUM pada konfigurasi dan *seed* yang bersesuaian. Data uji yang sama dipertahankan ketika membandingkan model pada satu sumber target.

**Tabel 5.5 Pemetaan skenario evaluasi**

| Skenario | Sumber pelatihan | Sumber pengujian | Jumlah citra uji |
|---|---|---|---:|
| E1 | FKG UB | FKG UB | 47 |
| E2 | FKG UB | IIUM | 189 |
| E3 | IIUM | IIUM | 189 |
| E4 | IIUM | FKG UB | 47 |

```python
scores = binary_probabilities(logits).cpu().tolist()
targets = labels.to(dtype=torch.int64).cpu().tolist()
total_loss += loss.item()
labels_all.extend(targets)
probabilities.extend(scores)
for sample_id, label, logit, probability in zip(batch["sample_id"], targets,
                                              logits.float().cpu().tolist(), scores):
    predictions.append({"sample_id": sample_id, "label": label, "logit": logit,
                        "probability": probability, "prediction": int(probability >= threshold)})
```

**Kode Sumber 5.18 Pembentukan catatan prediksi per citra**

Baris 1–5 mengumpulkan probabilitas hasil sigmoid float32, label acuan, dan akumulasi fungsi objektif. Baris 6–9 mengaitkan setiap keluaran dengan identitas sampel dan menerapkan ambang yang dikunci. Probabilitas yang disimpan selalu merepresentasikan kelas laki-laki; nilai kecil tidak berarti model menghasilkan kelas yang tidak dikenal. Identitas skenario, sumber model, konfigurasi, *seed*, dan *checkpoint* ditambahkan pada tahap penulisan tabel evaluasi.

Fungsi `binary_probabilities` secara khusus menjalankan `torch.sigmoid(logits.float())`. Konversi float32 dilakukan sebelum sigmoid agar pembentukan probabilitas tetap konsisten, termasuk ketika fungsi dipakai pada konfigurasi yang mendukung presisi campuran. Kelas tidak dipilih dengan `argmax` atas satu keluaran karena operasi tersebut tidak menghasilkan keputusan biner yang dimaksud; keputusan diperoleh dengan membandingkan probabilitas kelas positif terhadap ambang 0,5.

### 5.5.2 Metrik dan Pencatatan Prediksi

Evaluator mencatat identitas citra, label acuan, *logit*, probabilitas, prediksi, sumber model, konfigurasi, *seed*, dan identitas *checkpoint*. Kelas laki-laki menjadi kelas positif, sehingga sensitivitas merupakan proporsi citra laki-laki yang diprediksi dengan benar dan spesifisitas merupakan proporsi citra perempuan yang diprediksi dengan benar. Balanced *accuracy* dihitung sebagai rerata sensitivitas dan spesifisitas. Metrik pendamping meliputi *accuracy*, *precision*, *F1-score*, AUC-ROC, dan confusion matrix.

Nilai yang tidak terdefinisi dicatat secara eksplisit beserta alasannya. Contohnya, *precision* tidak terdefinisi ketika tidak ada prediksi positif, sedangkan *F1-score* tetap dapat bernilai nol jika terdapat kesalahan klasifikasi yang membuat penyebut rumus F1 tidak nol. Program tidak mengganti seluruh nilai tidak terdefinisi dengan nol secara seragam. AUC-ROC dihitung dari skor probabilitas, bukan dari label hasil ambang, dengan kontribusi setengah untuk pasangan skor yang sama.

```python
precision = ratio("precision", tp, tp + fp, "No predicted male samples (TP+FP=0)")
sensitivity = ratio("sensitivity", tp, male, "No male labels (TP+FN=0)")
specificity = ratio("specificity", tn, female, "No female labels (TN+FP=0)")
if sensitivity is None or specificity is None:
    balanced_accuracy = None
    reasons["balanced_accuracy"] = "Both female and male labels are required"
else:
    balanced_accuracy = (sensitivity + specificity) / 2
```

**Kode Sumber 5.19 Perhitungan metrik dengan pemeriksaan nilai tidak terdefinisi**

Baris 1–3 menghitung metrik yang menggunakan kelas positif dan negatif sesuai pengodean penelitian. Fungsi `ratio` menolak pembagian dengan penyebut nol melalui keluaran `None` serta alasan yang eksplisit. Baris 4–8 mensyaratkan kedua sensitivitas kelas tersedia sebelum menghitung *balanced accuracy*. F1 yang dilaporkan merupakan F1 kelas laki-laki, bukan *macro-F1*. Ketika hasil ditulis ke JSON, nilai tidak terdefinisi direpresentasikan sebagai `null`; pada CSV nilainya dituliskan sebagai `NA`.

```python
for p in predictions:
    if int(p["label"]) != expected[p["sample_id"]].label:
        raise ConfigError("Prediction label differs from frozen metadata")
```

**Kode Sumber 5.20 Pencocokan label acuan pada tabel prediksi dengan metadata uji yang dikunci**

Baris 1–3 memperlihatkan salah satu pemeriksaan sebelum agregasi: label acuan pada tabel prediksi harus sama dengan catatan citra uji. Pemeriksaan lain mencakup cakupan identitas tepat satu kali, sumber target, konfigurasi, *seed*, hash CSV, identitas *checkpoint*, dan kesesuaian metrik yang dihitung ulang. Hash menjamin konsistensi byte terhadap catatan pembanding yang tersedia, tetapi tidak dengan sendirinya menjamin kebenaran label asal penelitian.

### 5.5.3 Agregasi Antar-Seed dan Selisih Kinerja

Hasil setiap konfigurasi dan skenario diringkas menggunakan rerata dan simpangan baku sampel dari tiga *seed*. Simpangan baku tersebut menggambarkan variasi pelatihan pada pembagian data tetap, bukan ketidakpastian populasi atau interval kepercayaan akibat pengambilan sampel pasien. Sebelum ringkasan dihitung, program memeriksa kembali hash CSV, identitas prediksi, *checkpoint* terkait, dan kesesuaian metrik yang dihitung ulang dari prediksi per citra.

Selisih internal dan lintas sumber dihitung sebagai E1−E2 untuk model FKG UB dan E3−E4 untuk model IIUM. Perhitungan dilakukan terlebih dahulu pada *seed* yang sama, kemudian diringkas menjadi rerata dan simpangan baku selisih. Simpangan baku gap tidak dihitung melalui pengurangan simpangan baku dua skenario. Analisis ini bersifat deskriptif, sehingga perbedaan skor tidak secara otomatis dinyatakan signifikan secara statistik.

```python
paired = []
for seed in seeds:
    a, b = indexed[left, configuration, seed][metric], indexed[right, configuration, seed][metric]
    paired.append(None if a is None or b is None else a - b)
summaries[metric] = _summary(paired)
```

**Kode Sumber 5.21 Penghitungan gap berpasangan sebelum agregasi**

Baris 1–4 mengurangkan skor internal dan lintas sumber pada *seed* yang bersesuaian serta mempertahankan pasangan tidak terdefinisi. Baris 5 menghitung rerata, simpangan baku sampel, jumlah pasangan sah, dan jumlah pasangan tidak terdefinisi melalui fungsi ringkasan. Confusion matrix tidak digabungkan seolah setiap *seed* memakai pasien uji yang berbeda. E1 dan E4 memakai citra uji FKG UB yang sama, sedangkan E2 dan E3 memakai citra uji IIUM yang sama; karena itu, jumlah prediksi lintas-*seed* tidak sama dengan jumlah citra uji unik.

Di dalam `_summary`, hanya nilai yang bukan `None` yang digunakan untuk menghitung rerata. Simpangan baku dihitung melalui `statistics.stdev` jika tersedia lebih dari satu nilai sah, sehingga penyebutnya n−1. Jika hanya satu nilai sah, rerata tetap tersedia tetapi simpangan baku tidak terdefinisi. Fungsi juga mencatat `valid_count` dan `undefined_count`; ringkasan tidak menyamarkan berkurangnya jumlah *seed* sah sebagai tiga pengulangan lengkap.

## 5.6 Implementasi Visualisasi Grad-CAM

### 5.6.1 Aktivasi dan Gradien Kelas Target

Grad-CAM diterapkan pada lapisan `features.8`, yaitu lapisan spasial terakhir sebelum agregasi fitur. Model berada pada mode evaluasi, tetapi penghitungan gradien terhadap aktivasi tetap diaktifkan. Target mengikuti label acuan citra: skor z untuk kelas laki-laki dan −z untuk kelas perempuan. Dengan demikian, pada citra yang salah diklasifikasikan, peta menunjukkan kontribusi terhadap kelas acuan yang ditetapkan, bukan penjelasan langsung bagi kelas prediksi yang salah tersebut.

```python
signs = labels.to(device=logits.device, dtype=logits.dtype) * 2 - 1
scores = logits.reshape(-1) * signs
gradients, = torch.autograd.grad(
    scores.sum(), activation, allow_unused=True, create_graph=False
)
```

**Kode Sumber 5.22 Pembentukan skor dan gradien kelas acuan**

Baris 1 mengubah label 0 dan 1 menjadi tanda −1 dan +1. Baris 2 membentuk skor kelas acuan dari keluaran biner model. Baris 3–5 menghitung gradien skor terhadap aktivasi lapisan target. Penghitungan tersebut tidak diikuti langkah pengoptimasi, sehingga visualisasi tidak memperbarui bobot model. Fungsi juga memeriksa keterhubungan gradien dan mengembalikan mode lapisan setelah proses selesai.

Aktivasi lapisan target ditangkap melalui `register_forward_hook`, lalu kait tersebut dilepas pada blok `finally` setelah perhitungan. Pada masukan 380 × 380, keluaran spasial `features.8` berukuran B × 1.792 × 12 × 12 sebelum agregasi global. Pemanggilan `torch.autograd.grad` menghitung turunan skor terhadap aktivasi tersebut tanpa menjalankan langkah Adam atau menambahkan gradien baru pada penyangga gradien parameter model. Hal ini membedakan pembentukan visualisasi dari satu langkah pelatihan.

### 5.6.2 Pembentukan Heatmap dan Overlay

Bobot setiap kanal diperoleh dari rerata spasial gradien. Aktivasi kemudian dijumlahkan dengan pembobotan kanal dan dikenai ReLU untuk mempertahankan kontribusi positif terhadap skor target. Peta diperbesar ke ukuran masukan menggunakan interpolasi bilinear dan dinormalisasi terhadap maksimum per citra. Peta yang seluruhnya nol tetap dipertahankan sebagai nol; normalisasi tidak dibuat untuk memaksa munculnya area aktif. Peta warna jet ditumpangkan pada citra terpraproses menggunakan transparansi 0,4.

```python
weights = gradients.to(dtype).mean(dim=(2, 3), keepdim=True)
cams = (weights * activation.detach().to(dtype)).sum(dim=1, keepdim=True).relu()
```

**Kode Sumber 5.23 Pembobotan kanal dan pembentukan peta aktivasi positif**

Baris 1 menghitung rerata gradien pada dua dimensi spasial untuk setiap kanal. Baris 2 mengalikan bobot kanal dengan aktivasi, menjumlahkan kanal, dan menerapkan ReLU. Hasil ini masih berupa peta pada resolusi lapisan target, bukan peta segmentasi beresolusi piksel asli. Pembesaran bilinear memperhalus tampilan, tetapi tidak menciptakan ketelitian lokalisasi anatomis yang tidak tersedia pada aktivasi awal.

```python
cams = F.interpolate(cams, size=images.shape[-2:], mode="bilinear",
                     align_corners=False).squeeze(1)
if not torch.isfinite(cams).all().item():
    raise ValueError("Grad-CAM maps must contain only finite values")
if normalization == "per_image_minmax":
    cams = cams - cams.amin(dim=(1, 2), keepdim=True)
scale = cams.amax(dim=(1, 2), keepdim=True)
# Avoid division by zero without suppressing tiny positive maps.
return (cams / torch.where(scale > 0, scale, torch.ones_like(scale))).detach()
```

**Kode Sumber 5.24 Interpolasi dan normalisasi peta yang aman terhadap maksimum nol**

Baris 1–4 memperbesar peta ke ukuran masukan dan memeriksa keterhinggaan nilainya. Baris 5–6 merupakan dukungan fungsi untuk normalisasi minimum–maksimum yang tidak dipakai pada konfigurasi penelitian ini. Baris 7–9 menghitung maksimum per citra dan menormalkan peta tanpa membagi dengan nol. Pada pengaturan `per_image_max`, peta nol tetap nol dan peta positif tidak dikurangi nilai minimumnya. Sebelum gambar ditumpangkan, normalisasi citra masukan dibalik menggunakan statistik kanal, lalu warna peta dicampurkan sebagai (1−α) kali intensitas citra ditambah α kali warna peta. *Padding* tetap terlihat karena visualisasi mengikuti keseluruhan bidang masukan yang diterima model.

Visualisasi menggunakan delapan identitas citra uji yang telah ditetapkan sebelum prediksi dan *seed* 1103. Identitas dipilih menurut urutan hash SHA-256, masing-masing dua citra untuk setiap kombinasi sumber dan label, bukan berdasarkan benar atau salahnya prediksi. Setiap citra divisualisasikan menggunakan kedua model sumber pada *baseline* dan konfigurasi terpilih, sehingga terdapat 32 slot pelaporan. Jika *checkpoint* yang digunakan merupakan alias, kesamaan visualisasi tidak dianggap bukti kestabilan dari dua model independen. Normalisasi dilakukan per citra, sehingga warna maksimum tidak dapat dibandingkan langsung sebagai besar pengaruh absolut antar-model atau antar-citra.

Nilai nol pada peta tidak berarti *overlay* identik dengan citra masukan, karena peta warna jet memberikan warna dasar tersendiri dan penumpangan menggunakan transparansi tetap. Probabilitas pada metadata visualisasi dihitung melalui inferensi satu citra dan tetap menyatakan peluang kelas laki-laki, termasuk ketika kelas target peta adalah perempuan. Probabilitas tersebut dibedakan dari skor pada CSV evaluasi yang dihitung melalui inferensi *batch*. Kesesuaian identitas, label, hasil klasifikasi, dan besar selisih skor perlu diperiksa; penyebab selisih tidak disimpulkan hanya dari rekaman tersebut. Peta tidak dimaknai sebagai diagnosis, segmentasi struktur, ataupun bukti bahwa suatu bagian citra menyebabkan klasifikasi secara kausal. Makna visual dan keterbatasannya dibahas pada bab hasil, bukan digunakan untuk memilih ulang model berdasarkan data uji.

## 5.7 Implementasi Alur Eksekusi dan Pemeriksaan

Alur program memisahkan validasi data, uji teknis, pembekuan konfigurasi, pencarian hiperparameter, pelatihan final, evaluasi, agregasi, dan Grad-CAM. Pemisahan ini memastikan bahwa memulai pencarian tidak secara otomatis membuka data uji. Fungsi uji teknis menggunakan satu *batch* data latih masing-masing sumber untuk memeriksa pemuatan bobot, bentuk tensor, keterhinggaan fungsi objektif, keberadaan gradien, dan pembaruan parameter. Pilihan `--check-checkpoint` menambahkan pemeriksaan penyimpanan serta pemuatan ulang *checkpoint*. Pemeriksaan tersebut merupakan pemeriksaan implementasi, bukan pengukuran kinerja penelitian. Laporan uji teknis dipisahkan dari hasil run pencarian dan final agar keberhasilan diagnostik tidak dilaporkan sebagai hasil pelatihan penelitian.

```python
study = ensure_study(config)
require_development(config, study)
configure_run(config["reproducibility"]["final_seeds"][0])
device = config["runtime"]["device"]
directory = new_output(study, "evaluation")
```

**Kode Sumber 5.25 Pemeriksaan penyelesaian pengembangan sebelum evaluasi uji**

Baris 1–2 memeriksa identitas eksperimen dan registry yang mensyaratkan keputusan pemilihan kedua sumber serta seluruh slot pelatihan final. Baris 3 mengatur lingkungan acak saat tahap evaluasi dimulai; hal ini tidak mengganti *seed* pelatihan yang melekat pada masing-masing *checkpoint*. Baris 4–5 menyiapkan perangkat dan keluaran evaluasi yang baru. Tidak terdapat pembaruan parameter atau pemilihan hiperparameter berdasarkan hasil target pada tahap ini.

Setelah pengembangan selesai, evaluator menghubungkan setiap prediksi dengan *checkpoint* yang dipilih dan konfigurasi yang dibekukan. Penggunaan alias dicatat agar jumlah posisi pelaporan dapat dibedakan dari jumlah model unik yang dilatih. Program menyimpan prediksi per citra, ringkasan per *seed*, agregasi antar-*seed*, gap berpasangan, serta metadata visualisasi. Artefak tersebut menjadi dasar penyusunan hasil dan pembahasan pada bab selanjutnya tanpa mengubah parameter model berdasarkan hasil data uji yang telah diketahui.

**Tabel 5.6 Urutan pelaksanaan dan keluaran yang diperiksa**

| Tahap | Data yang digunakan | Keluaran dan pemeriksaan utama |
|---|---|---|
| Validasi | Manifest, metadata, dan berkas citra | Kesesuaian metadata dan kelompok; hash byte citra diperiksa ketika --verify-images aktif |
| Uji teknis | Satu *batch* latih setiap sumber | Bentuk tensor, BCE terhingga, gradien, pembaruan kepala, pemuatan ulang *checkpoint* |
| Pembekuan konfigurasi | Konfigurasi dan lingkungan aktual | Pengaturan lengkap beserta identitas versi |
| Pencarian | Latih dan validasi sumber | Empat hasil kandidat per sumber dan keputusan terpilih |
| Pelatihan final | Latih dan validasi sumber | Baseline/*selected* pada tiga *seed*, *checkpoint*, history, dan alias |
| Evaluasi | Uji FKG UB dan IIUM | Prediksi tiap citra dan metrik empat skenario |
| Agregasi | Rekaman prediksi dan metrik | Verifikasi ulang, rerata/SD, dan gap berpasangan |
| Grad-CAM | Delapan citra uji yang ditetapkan | Masukan terpraproses, *heatmap*, *overlay*, dan metadata target |

Pemeriksaan pada **Tabel 5.6** membedakan integritas teknis dan validitas ilmiah. Kesesuaian hash, kelengkapan hasil, serta keberhasilan propagasi memastikan program menjalankan prosedur yang ditetapkan, tetapi tidak membuktikan bahwa model telah siap digunakan secara klinis atau bahwa setiap potensi perancu telah dikendalikan. Analisis penelitian tetap dibatasi oleh dua sumber yang diamati, pembagian data tetap, kelompok konservatif yang tersedia, dan sifat deskriptif pembandingan antar-*seed*.

Pelaksanaan menghasilkan delapan run pencarian dan sembilan run pelatihan final unik. Sembilan run final tersebut mengisi dua belas slot pelaporan karena tiga slot *selected* IIUM merujuk *baseline* yang sama pada masing-masing *seed*. Evaluasi mempunyai 24 slot pelaporan dengan 18 pasangan *checkpoint*–set uji unik. Grad-CAM menghasilkan 32 slot dari delapan citra, bukan 32 citra berbeda. Jumlah tersebut menjelaskan keluaran pelaksanaan, bukan penambahan pengulangan independen pada analisis statistik.

Pada pemeriksaan konsistensi rekaman setelah eksperimen, seluruh 24 tabel prediksi mempunyai cakupan identitas yang sesuai dengan bagian uji dan metriknya dapat dihitung ulang dari prediksi per citra. Pemeriksaan tersebut dibedakan dari pemuatan ulang model: konsistensi rekaman prediksi tidak dengan sendirinya membuktikan ulang seluruh bobot *checkpoint* apabila berkas bobot tidak disertakan dalam paket pemeriksaan. Hasil pengujian unit dengan data sintetis juga hanya menguji perilaku program, bukan mengukur kinerja klasifikasi pada radiograf penelitian.
