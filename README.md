# Klasifikasi Jenis Sampah Menggunakan Transfer Learning dan Super Resolution Berbasis Web Streamlit

Proyek akhir mata kuliah Pembelajaran Mesin (Chapter 5, Kelompok 4).
Aplikasi web yang mengenali jenis sampah dari foto atau kamera. Model
memprediksi **10 kelas sumber**, lalu hasilnya dikelompokkan menjadi **5 kategori
pemilahan** beserta saran pembuangannya.

- Demo video: [tempel link YouTube di sini]
- Dokumentasi tampilan aplikasi: folder [`dokumentasi/`](dokumentasi/)

## Latar Belakang Singkat

Pemilahan sampah dari sumbernya penting agar daur ulang berjalan efektif, tetapi
banyak orang sulit menentukan jenis sampah dan tempat pembuangannya. Proyek ini
membuat model klasifikasi gambar dan aplikasi web yang membantu pengguna
mengetahui kategori sampah secara cepat.

## Fitur Utama

- **Unggah foto**: memilih foto sampah dari perangkat.
- **Kamera**: mengambil foto langsung lewat browser.
- **Kamera real-time**: prediksi terus-menerus pada video, dengan FPS dan smoothing.
- **Super Resolution (SR)**: memperjelas foto kecil sebelum diklasifikasikan.
- **Ambang keyakinan**: hasil dengan confidence rendah ditandai kurang yakin.
- **Saran pembuangan** sesuai kategori (pada mode unggah foto dan kamera).

## Dataset

Dua dataset Kaggle digabung:

| Dataset | Penulis | Link |
|---|---|---|
| Garbage Classification | Mostafa Abla | https://www.kaggle.com/datasets/mostafaabla/garbage-classification |
| Garbage Classification V2 | Suman Kunwar | https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2 |

Subkelas kaca (green, brown, white glass) digabung menjadi `glass`. Dari dataset V2
hanya folder `Original` yang dipakai agar versi ukuran lain dari gambar yang sama
tidak terhitung dobel.

**Ringkasan data**

- Gambar awal: 27.774, setelah cleaning: **19.135** (8.639 duplikat identik dihapus, 0 gambar rusak).
- Pembagian (stratified, seed 42): train 13.392 (69,99%), validation 2.867 (14,98%), test 2.876 (15,03%).
- Ukuran masukan model: 224×224 piksel.

**10 kelas sumber dan jumlah gambarnya (setelah cleaning)**

| Kelas | Jumlah | Kategori |
|---|---:|---|
| clothes | 5.325 | anorganik_lainnya |
| glass | 2.633 | anorganik_daur_ulang |
| shoes | 1.977 | anorganik_lainnya |
| plastic | 1.828 | anorganik_daur_ulang |
| paper | 1.784 | anorganik_daur_ulang |
| cardboard | 1.592 | anorganik_daur_ulang |
| metal | 1.087 | anorganik_daur_ulang |
| biological | 1.045 | organik |
| battery | 945 | B3 |
| trash | 919 | residu |

**5 kategori pemilahan**

| Kategori | Kelas sumber | Jumlah gambar |
|---|---|---:|
| organik | biological | 1.045 |
| B3 | battery | 945 |
| anorganik_daur_ulang | glass, cardboard, paper, plastic, metal | 8.924 |
| anorganik_lainnya | clothes, shoes | 7.302 |
| residu | trash | 919 |

Data tidak seimbang (`clothes` 27,83%, `trash` 4,80%), sehingga dipakai *class weight*.

## Metode

### 1. Pra-pemrosesan data

1. **Audit dan cleaning**: setiap gambar diperiksa (file rusak) dan dihitung hash
   SHA-256 untuk menemukan duplikat identik. Konflik label pada gambar identik
   dicek manual. Satu gambar dipertahankan dari tiap kelompok duplikat.
2. **Pemetaan label**: 10 kelas sumber dipetakan ke 5 kategori
   (`configs/class_mapping_10_to_5.json`).
3. **Split** train/validation/test = 70:15:15 dengan seed 42.
4. **Resize** ke 224×224 dengan mempertahankan rasio dan padding putih.
5. **Class weight** dihitung dari data train saja:
   `bobot = N / (K × jumlah gambar kelas)`, dengan K = 10.

| Kelas | Bobot | Kelas | Bobot |
|---|---:|---|---:|
| biological | 1,83 | metal | 1,75 |
| battery | 2,03 | clothes | 0,36 |
| glass | 0,72 | shoes | 0,98 |
| cardboard | 1,23 | trash | 2,08 |
| paper | 1,07 | plastic | 1,04 |

### 2. Transfer learning dan fine-tuning

Tiga arsitektur dengan bobot ImageNet dibandingkan: **MobileNetV2, EfficientNetB0,
dan ResNet50V2**. Arsitektur: *backbone* → Global Average Pooling → Dropout 0,3 →
Dense 10 (softmax).

Training dua fase:

- **Fase 1 (latih head)**: backbone dibekukan, 8 epoch, Adam, learning rate 1e-3.
- **Fase 2 (fine-tuning)**: 30 layer terakhir dibuka (BatchNorm tetap beku),
  maksimal 15 epoch, learning rate 1e-5.
- Pengaturan bersama: batch 32, seed 42, EarlyStopping (patience 4),
  ReduceLROnPlateau ×0,5, augmentasi hanya pada data train (flip horizontal,
  rotasi ±14°, brightness ±15%), dan class weight.

Model dipilih berdasarkan **data validation**, lalu dilaporkan pada **data test**.

### 3. Model terpilih dan ekspor

**MobileNetV2** dipilih karena seimbang antara akurasi, ukuran, dan kecepatan.
Model diekspor ke **TFLite FP16** (4,48 MB) yang dipakai aplikasi.
Masukan model adalah gambar RGB 224×224 bertipe `float32` dengan nilai piksel
0–255. Normalisasi sudah ada di dalam model, jadi **jangan** membagi piksel
dengan 255 (lihat `models/PREPROCESSING_NOTES_10.md`).

### 4. Super Resolution

- Eksperimen: gambar 224 diperkecil dengan bicubic ke 112 px (x2), 75 px (x3),
  dan 56 px (x4), lalu dibesarkan kembali dengan nearest, bicubic, **ESPCN**, dan
  **FSRCNN**. Kualitas diukur dengan PSNR dan SSIM, lalu gambar diklasifikasikan
  dengan MobileNetV2.
- Metode dipilih per skala berdasarkan macro-F1 pada data validation, dan hanya
  dipakai jika lebih baik dari bicubic: **x2 ESPCN, x3 FSRCNN, x4 ESPCN**.
- Di aplikasi, SR aktif jika opsinya dicentang dan **sisi pendek gambar kurang
  dari 224 piksel**. Skala yang dipilih adalah skala terkecil (2, 3, atau 4)
  yang membuat sisi pendek mencapai minimal 224 piksel. Model SR (`.pb`) ada di
  `models/sr/` dan dijalankan lewat OpenCV `dnn_superres`.

### 5. Alur aplikasi

```text
Input (unggah / kamera / real-time)
  → resize 224×224 (padding putih)
  → Super Resolution (jika sisi pendek < 224 px)
  → MobileNetV2 TFLite FP16 (10 kelas)
  → pemetaan 10 kelas ke 5 kategori
  → hasil: kategori, confidence, saran pembuangan, FPS (real-time)
```

Confidence kategori dihitung dengan menjumlahkan probabilitas kelas-kelas yang
termasuk dalam kategori tersebut.

## Hasil

### Perbandingan arsitektur (data test, 10 kelas)

| Arsitektur | Parameter | Ukuran TFLite FP32 | Waktu latih | Akurasi | Macro-F1 | Akurasi 5 kategori | Latensi |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MobileNetV2** | 2,27 jt | 8,9 MB | 77 mnt | 93,88% | 92,80% | 97,98% | 4,0 ms |
| EfficientNetB0 | 4,06 jt | 16,1 MB | 107 mnt | 94,47% | 93,36% | 97,84% | 8,3 ms |
| ResNet50V2 | 23,59 jt | 94,2 MB | 169 mnt | 93,81% | 92,58% | 97,77% | 65,5 ms |

EfficientNetB0 sedikit lebih akurat pada 10 kelas, tetapi MobileNetV2 dua kali
lebih cepat dan hampir setengah ukurannya, serta unggul pada 5 kategori.
ResNet50V2 terlalu berat tanpa akurasi yang lebih baik.

### Kinerja model aplikasi (MobileNetV2 TFLite FP16, data test 2.876 gambar)

| Tingkat | Akurasi | Presisi (macro) | Recall (macro) | F1 (macro) |
|---|---:|---:|---:|---:|
| 10 kelas | 93,95% | 92,55% | 93,05% | 92,75% |
| 5 kategori | 97,84% | 94,80% | 96,82% | 95,75% |

- Kelas dengan F1 tertinggi: clothes (98,9%). Terendah: plastic (87,9%),
  metal (88,4%), dan paper (89,8%).
- Pada 5 kategori, presisi terendah ada pada residu (84,1%).
- Confusion matrix dan laporan per kelas: `reports/models/10_classes/`.

### Super Resolution (data test, macro-F1 5 kategori)

| Skala | Metode terpilih | Macro-F1 val | Macro-F1 test dengan SR | Macro-F1 test dengan bicubic |
|---|---|---:|---:|---:|
| x2 (112 px) | ESPCN | 0,9476 | 92,99% | 91,48% |
| x3 (75 px) | FSRCNN | 0,9228 | 91,80% | 88,60% |
| x4 (56 px) | ESPCN | 0,8833 | 87,47% | 85,43% |

Sebagai pembanding, gambar asli tanpa diperkecil mencapai macro-F1 95,68%, jadi
SR memulihkan sebagian penurunan akibat resolusi rendah. Contoh kualitas pada x2:
PSNR 30,08 dB (bicubic), 30,84 dB (ESPCN), 31,12 dB (FSRCNN). Detail lengkap ada
di `reports/sr/`.

## Struktur Repositori

```text
ML-GarbageClassification/
├── 01_JULIAN_data_preprocessing.ipynb
├── 02_SYAUQI_model_training.ipynb
├── 03_FAWAZ_super_resolution.ipynb
├── 04_LARAS_realtime_streamlit.ipynb
├── app.py
├── requirements.txt
├── configs/
│   └── class_mapping_10_to_5.json
├── datasets/
│   ├── raw/
│   └── processed/
│       ├── cleaned_original/
│       ├── images_224/
│       ├── train_224.csv
│       ├── val_224.csv
│       └── test_224.csv
├── dokumentasi/
├── models/
│   ├── 10_classes/
│   ├── sr/
│   ├── garbage_classifier_10.keras
│   ├── garbage_classifier_10_fp16.tflite
│   ├── garbage_classifier_10_fp32.tflite
│   ├── labels_10.json
│   └── PREPROCESSING_NOTES_10.md
├── reports/
│   ├── figures/
│   ├── models/10_classes/
│   ├── sr/
│   └── class_weights_10_summary.csv
└── scripts/
    ├── calculate_class_weight_10.py
    ├── train_10_classes.py
    └── validate_resize.py
```

Folder `datasets/raw/`, `cleaned_original/`, dan `images_224/` bersifat lokal dan
tidak disimpan ke Git.

## Cara Menggunakan

### 1. Instalasi

Gunakan Python 3.10–3.12 (sesuai dukungan TensorFlow 2.16–2.17):

```bash
python -m pip install -r requirements.txt
```

### 2. Menyiapkan data (hanya jika ingin mengulang training)

1. Unduh kedua dataset dari link di bagian [Dataset](#dataset) dan letakkan di
   `datasets/raw/` (nama subfolder mengikuti konfigurasi di notebook 01).
2. Jalankan `01_JULIAN_data_preprocessing.ipynb` untuk cleaning, pemetaan, split,
   dan resize. Notebook ini menghasilkan `cleaned_original/`, `images_224/`, serta
   `train_224.csv`, `val_224.csv`, dan `test_224.csv`.

File manifest CSV di `datasets/processed/` sudah tersedia di repositori. Gambar
tidak disertakan, sehingga perlu disiapkan dengan langkah di atas.

### 3. Menghitung class weight

```bash
python scripts/calculate_class_weight_10.py
```

Skrip membaca `datasets/processed/train_224.csv` dan menyimpan hasil ke:

- `datasets/processed/class_weights_10.json`
- `reports/class_weights_10_summary.csv`

### 4. Training

```bash
python scripts/train_10_classes.py
```

Untuk pemeriksaan cepat dengan subset kecil:

```bash
python scripts/train_10_classes.py --quick-test
```

Training membandingkan MobileNetV2, EfficientNetB0, dan ResNet50V2. Artefak final
deployment adalah MobileNetV2:

- `models/garbage_classifier_10.keras`
- `models/garbage_classifier_10_fp32.tflite`
- `models/garbage_classifier_10_fp16.tflite`

Laporan perbandingan ada di `reports/models/10_classes/`.

### 5. Menjalankan aplikasi

```bash
streamlit run app.py
```

Buka alamat yang tampil di terminal (biasanya `http://localhost:8501`). Aplikasi
memuat:

- `models/garbage_classifier_10_fp16.tflite`
- `models/labels_10.json`
- `configs/class_mapping_10_to_5.json`

Model harus memiliki output softmax 10 kelas dengan urutan yang sama seperti
`models/labels_10.json`. Notebook `04_LARAS_realtime_streamlit.ipynb` memeriksa
artefak dan menjalankan `app.py`.

### 6. Memakai aplikasi

Pilih sumber gambar di halaman utama:

| Mode | Cara pakai | Yang ditampilkan |
|---|---|---|
| Unggah foto | Pilih foto (JPG, JPEG, PNG, atau WEBP) dari perangkat. Disarankan satu objek per foto. | Kategori, kelas terdeteksi, confidence, saran pembuangan, tabel probabilitas 5 kategori |
| Kamera | Izinkan akses kamera di browser, lalu ambil foto. | Sama seperti unggah foto |
| Kamera real-time | Izinkan akses kamera, tekan **START**. Tekan **STOP** untuk berhenti. | Kategori, confidence, dan FPS di atas video |

Pengaturan di sidebar:

| Pengaturan | Rentang | Fungsi |
|---|---|---|
| Ambang keyakinan | 0,50–0,95 (awal 0,60) | Jika confidence lebih kecil dari ambang, aplikasi menampilkan peringatan kurang yakin (kuning) sebagai ganti saran pembuangan. Berlaku untuk unggah foto dan kamera. |
| Smoothing real-time | 0,10–0,90 (awal 0,70) | Menstabilkan prediksi antar-frame di kamera real-time. Nilai lebih besar memberi bobot lebih pada frame sebelumnya. |
| Target FPS kamera | 5–15 (awal 8) | Mengatur seberapa sering frame diproses. Kecepatan sebenarnya bergantung pada perangkat. |
| Gunakan SR untuk foto kecil | Centang/tidak | Mengaktifkan Super Resolution untuk gambar yang sisi pendeknya kurang dari 224 piksel. |

## Keterbatasan dan Pengembangan

**Keterbatasan**

- Satu gambar hanya mendapat satu label, belum bisa mengenali beberapa sampah sekaligus.
- Hanya mengenali 10 jenis sampah, benda lain tetap dipaksa masuk salah satu kelas.
- Data tidak seimbang, kategori organik, B3, dan residu jauh lebih sedikit.
- Kecepatan kamera real-time bergantung pada perangkat (sekitar 6,9 FPS pada pengujian kami).

**Pengembangan**

- Menambahkan deteksi objek agar beberapa sampah dapat dikenali dengan kotak per kategori.
- Menambah data dengan variasi latar dan pencahayaan, terutama pada kelas yang masih lemah.
- Menambah jenis sampah, mengoptimalkan kecepatan, dan men-deploy aplikasi secara online.

## Tim

| Nama | NIM | Bagian |
|---|---|---|
| Muhammad Julianda Numan | 24051204079 | Data dan pra-pemrosesan |
| Syauqi Ihsan Ramadhan | 24051204110 | Model klasifikasi |
| Fawazurayhan | 24051204107 | Super Resolution dan evaluasi |
| Larasati Dwi Ariyanti Putri | 24051204118 | Pipeline real-time dan aplikasi Streamlit |

## Catatan Lisensi Dataset

Dataset gambar mentah dan hasil olahan tidak boleh diunggah ulang tanpa
memastikan izin lisensi dan hak penggunaan dari penyedia dataset.