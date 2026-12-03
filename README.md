# Klasifikasi Jenis Sampah — Data Preprocessing

Repository ini berisi dokumentasi dan implementasi tahap **Data & Processing** untuk proyek klasifikasi gambar sampah. Tahap ini menyiapkan dataset agar dapat digunakan secara konsisten oleh anggota kelompok yang mengerjakan klasifikasi, Super-Resolution, dan aplikasi real-time.

> **Status:** preprocessing dataset telah diselesaikan dan divalidasi. Tahap pelatihan model dan integrasi aplikasi dikerjakan pada bagian proyek masing-masing.

## 1. Deskripsi Proyek

Proyek ini mengembangkan sistem klasifikasi gambar sampah menggunakan pendekatan *machine learning/deep learning*. Pada tahap Data & Processing, dua dataset gambar digabungkan, diperiksa kualitasnya, dibersihkan dari duplikat identik, dipetakan menjadi lima kategori akhir, lalu dibagi menjadi data train, validation, dan test.

Tujuan preprocessing:

- Memeriksa jumlah dan integritas gambar pada kedua sumber dataset.
- Mengidentifikasi file gambar yang rusak dan duplikat identik menggunakan SHA-256.
- Meninjau gambar duplikat yang memiliki label berbeda.
- Menyiapkan dataset bersih tanpa mengubah data mentah.
- Melakukan EDA untuk melihat distribusi kelas dan contoh gambar.
- Menyamakan label menjadi lima kategori proyek.
- Membuat pembagian data yang konsisten untuk seluruh anggota.
- Membuat salinan gambar berukuran 224 × 224 piksel untuk klasifikasi.
- Menghitung *class weight* berdasarkan data training.

Notebook utama: [`01_data_preprocessing.ipynb`](./01_data_preprocessing.ipynb)

## 2. Sumber Dataset

Dataset yang digunakan berasal dari Kaggle:

| Dataset | Sumber | Folder yang digunakan | Kelas sumber |
|---|---|---|---:|
| Garbage Classification (12 classes) | [Mostafa Abla — Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) | Dataset hasil ekstraksi ke `datasets/raw/mostafa/` | 12 |
| Garbage Classification V2 | [Suman Kunwar — Kaggle](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) | Hanya folder `Original` ke `datasets/raw/sumn2u/` | 10 |

Pada dataset Sumn2u, folder `Standardized_256` dan `Standardized_384` tidak digunakan. Proyek ini menggunakan folder `Original` sebagai sumber gambar agar proses resizing dapat dikendalikan sendiri dan resolusi sumber tetap tersedia untuk eksperimen Super-Resolution.

### Jumlah gambar hasil audit lokal

Jumlah berikut adalah hasil penghitungan file pada salinan dataset yang digunakan dalam proyek ini:

| Sumber | Jumlah gambar lokal |
|---|---:|
| Mostafa | 15.515 |
| Sumn2u | 12.259 |
| **Total awal** | **27.774** |

Jumlah lokal tersebut dicatat dari hasil audit folder dataset. Angka pada salinan lokal dapat berbeda dari ringkasan di halaman dataset; karena itu, jumlah hasil audit lokal digunakan sebagai acuan eksperimen proyek ini.

### Lisensi dan atribusi

- Halaman dataset Mostafa mencantumkan lisensi *Database: Open Database, Contents: © Original Authors*. Deskripsi dataset juga menyatakan bahwa sebagian gambar dikumpulkan melalui *web scraping* dan hak atas gambar tersebut tetap berada pada fotografer/pemilik aslinya. Karena itu, jangan menganggap seluruh gambar otomatis bebas untuk didistribusikan ulang.
- Untuk dataset Sumn2u, periksa bagian **License** pada halaman Kaggle saat mengunduh atau menggunakan ulang dataset. README ini tidak memberikan lisensi baru atas gambar-gambar sumber.
- Cantumkan kedua sumber tersebut dalam laporan akademik. Jangan mengunggah ulang gambar mentah atau hasil olahannya ke repository publik sebelum ketentuan lisensi dan hak penggunaan dipastikan.

## 3. Hasil Preprocessing

### 3.1 Audit dan cleaning

| Pemeriksaan | Hasil |
|---|---:|
| Total file awal | 27.774 |
| Gambar valid/unik setelah pemeriksaan hash | 19.135 |
| Duplikat identik yang dikecualikan | 8.639 |
| Gambar rusak | 0 |
| Duplikat dengan label berbeda yang ditinjau | 3 |
| Total gambar pada `cleaned_original` | 19.135 |

Duplikat identik dideteksi menggunakan SHA-256. Untuk tiga kelompok duplikat dengan label berbeda, keputusan label ditinjau secara manual dan dicatat pada laporan cleaning. Dataset mentah tetap dipertahankan; proses cleaning membuat salinan ke folder `cleaned_original`.

### 3.2 Distribusi 10 kelas setelah cleaning

| Kelas sumber | Jumlah gambar |
|---|---:|
| battery | 945 |
| biological | 1.045 |
| cardboard | 1.592 |
| clothes | 5.325 |
| glass | 2.633 |
| metal | 1.087 |
| paper | 1.784 |
| plastic | 1.828 |
| shoes | 1.977 |
| trash | 919 |
| **Total** | **19.135** |

### 3.3 Pemetaan menjadi lima kategori proyek

| Kategori akhir | Kelas sumber | Jumlah gambar |
|---|---|---:|
| `organik` | biological | 1.045 |
| `B3` | battery | 945 |
| `anorganik_daur_ulang` | glass, cardboard, paper, plastic, metal | 8.924 |
| `anorganik_lainnya` | clothes, shoes | 7.302 |
| `residu` | trash | 919 |
| **Total** | **10 kelas sumber** | **19.135** |

Urutan label yang disepakati untuk digunakan secara konsisten:

1. `organik`
2. `B3`
3. `anorganik_daur_ulang`
4. `anorganik_lainnya`
5. `residu`

Konfigurasi pemetaan tersimpan di `configs/class_mapping.json`.

### 3.4 Pembagian dataset

Pembagian dilakukan secara stratified per kategori dengan rasio target 70:15:15 dan random seed `42`.

| Subset | Jumlah gambar | Persentase aktual |
|---|---:|---:|
| Train | 13.392 | 69,99% |
| Validation | 2.867 | 14,98% |
| Test | 2.876 | 15,03% |
| **Total** | **19.135** | **100%** |

Pemeriksaan menunjukkan tidak ada `image_id` yang tumpang tindih antar-subset. Gunakan manifest split yang sama; jangan membuat pembagian baru untuk setiap bagian proyek.

### 3.5 Resizing dan class weight

- Ukuran input hasil preprocessing: **224 × 224 piksel**.
- Metode: mempertahankan *aspect ratio* dan menambahkan padding putih; gambar tidak diregangkan.
- Gambar beresolusi asli tetap disimpan pada `cleaned_original`.
- Seluruh 19.135 gambar berhasil di-resize dan divalidasi; tidak ada file gagal.
- *Class weight* dihitung hanya dari 13.392 gambar training menggunakan rumus `N / (K × jumlah_sampel_kelas)`.

| Kategori | Jumlah train | Class weight |
|---|---:|---:|
| `organik` | 731 | 3,664022 |
| `B3` | 661 | 4,052042 |
| `anorganik_daur_ulang` | 6.246 | 0,428818 |
| `anorganik_lainnya` | 5.111 | 0,524046 |
| `residu` | 643 | 4,165474 |

Bobot ini disediakan untuk membantu proses training. Validation dan test tidak digunakan untuk menghitung bobot.

## 4. Struktur Folder

Struktur repository yang disarankan:

```text
ML-GarbageClassification/
├── 01_data_preprocessing.ipynb
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   └── class_mapping.json
│
├── datasets/
│   ├── raw/                         # lokal; tidak di-commit
│   │   ├── mostafa/
│   │   └── sumn2u/
│   │
│   └── processed/
│       ├── cleaned_original/        # lokal; tidak di-commit
│       ├── images_224/              # lokal; tidak di-commit
│       ├── all_metadata.csv
│       ├── mapped_metadata.csv
│       ├── train.csv
│       ├── val.csv
│       ├── test.csv
│       ├── split_metadata.csv
│       ├── train_224.csv
│       ├── val_224.csv
│       ├── test_224.csv
│       └── class_weights.json
│
├── reports/
│   ├── figures/
│   │   ├── class_distribution.png
│   │   └── sample_images.png
│   ├── image_audit.csv
│   ├── duplicate_label_conflicts.csv
│   ├── cleaning_log.csv
│   ├── class_mapping_summary.csv
│   ├── split_summary.csv
│   └── class_weights_summary.csv
│
└── scripts/
    ├── audit_dataset.py
    ├── check_images.py
    ├── analyze_duplicates.py
    ├── preview_conflicts.py
    ├── create_clean_dataset.py
    ├── validate_cleaned.py
    ├── eda_dataset.py
    ├── map_categories.py
    ├── split_dataset.py
    ├── resize_dataset.py
    ├── validate_resize.py
    └── calculate_class_weights.py
```

> Nama/lokasi beberapa file dapat menyesuaikan kondisi repository aktual. Notebook utama saat ini diletakkan di root proyek. Folder gambar berukuran besar tetap disimpan secara lokal atau melalui penyimpanan bersama tim, bukan di Git biasa.

## 5. Menyiapkan Environment dan Dataset

### Persyaratan

- Python 3.10 atau lebih baru (gunakan versi Python yang sama secara konsisten dalam tim).
- Jupyter Notebook atau ekstensi Jupyter pada VS Code.
- Pillow dan Matplotlib untuk pemrosesan serta visualisasi gambar.

Install dependensi dasar:

```bash
python -m pip install pillow matplotlib jupyter ipykernel
```

Jika tersedia `requirements.txt`, gunakan:

```bash
python -m pip install -r requirements.txt
```

### Menyiapkan dataset lokal

1. Unduh kedua dataset dari tautan Kaggle pada bagian **Sumber Dataset**.
2. Ekstrak dataset Mostafa ke `datasets/raw/mostafa/`.
3. Dari dataset Sumn2u, gunakan hanya folder `Original` dan letakkan isinya di `datasets/raw/sumn2u/`.
4. Pastikan folder kelas berada langsung di bawah masing-masing folder sumber.
5. Buka `01_data_preprocessing.ipynb` dari root proyek dan jalankan cell secara berurutan.

Folder `datasets/raw/`, `cleaned_original/`, dan `images_224/` tidak disimpan di GitHub. Anggota yang ingin menjalankan ulang pipeline perlu memperoleh dataset sumber melalui Kaggle dan menjalankan notebook/script preprocessing.

## 6. Panduan Handover untuk Anggota Kelompok

### Anggota 2 — Image Classification

Gunakan:

- Gambar pada `datasets/processed/images_224/train/`, `val/`, dan `test/`.
- Manifest `train_224.csv`, `val_224.csv`, dan `test_224.csv`.
- `configs/class_mapping.json` untuk pemetaan dan urutan label.
- `datasets/processed/class_weights.json` untuk bobot kelas saat training.

Hal yang perlu dijaga:

- Gunakan split dan urutan label yang sama seperti preprocessing ini.
- Pastikan preprocessing saat inferensi sama dengan preprocessing training: input 224 × 224 dengan aspect ratio dipertahankan dan padding putih.
- Gunakan class weight hanya pada proses training, bukan untuk menghitung metrik validation/test.
- Laporkan metrik per kelas, macro F1-score, confusion matrix, serta waktu/biaya komputasi agar model dapat dibandingkan.

### Anggota 3 — Super-Resolution

Gunakan:

- Gambar resolusi asli dari `datasets/processed/cleaned_original/`.
- Manifest `train.csv`, `val.csv`, dan `test.csv` atau `split_metadata.csv`.
- `image_id` dan `final_category` untuk mencocokkan gambar dengan split serta label yang sama.

Hal yang perlu dijaga:

- Jangan membuat split baru; gunakan pembagian yang sama dengan anggota klasifikasi.
- Jangan menimpa gambar resolusi asli.
- Definisikan dengan jelas cara membuat input resolusi rendah (*low-resolution*) dan target resolusi tinggi (*high-resolution*).
- Bandingkan hasil menggunakan PSNR/SSIM dan, bila memungkinkan, ukur dampak SR terhadap performa klasifikasi dengan konfigurasi evaluasi yang sama.

### Anggota 4 — Real-Time Application

Gunakan:

- Model final dari anggota klasifikasi.
- Urutan label dalam `configs/class_mapping.json`.
- Ukuran input dan prosedur preprocessing yang sama dengan model training.

Hal yang perlu dijaga:

- Nama dan urutan output model harus cocok dengan lima kategori proyek.
- Terapkan resize/padding secara konsisten sebelum inferensi.
- Uji aplikasi dengan gambar unggahan dan kamera; catat confidence, waktu/FPS, serta kasus prediksi yang keliru.
- Teks rekomendasi pemilahan harus mengikuti definisi kategori yang disepakati kelompok.

### Untuk seluruh anggota

- Jangan mengubah `train.csv`, `val.csv`, `test.csv`, atau label mapping secara sepihak.
- Jangan mencampur gambar yang sama ke train dan test. Jika dataset diubah, ulangi deduplikasi dan splitting lalu komunikasikan perubahan kepada seluruh anggota.
- Simpan hasil eksperimen, konfigurasi, dan metrik masing-masing pada folder atau branch yang disepakati.
- Jangan commit dataset gambar mentah/hasil olahan berukuran besar, token Kaggle, atau file kredensial.

## 7. File Output Penting

| File/folder | Kegunaan |
|---|---|
| `01_data_preprocessing.ipynb` | Dokumentasi dan eksekusi pipeline preprocessing |
| `all_metadata.csv` | Metadata gambar setelah cleaning |
| `mapped_metadata.csv` | Metadata dengan lima kategori final |
| `train.csv`, `val.csv`, `test.csv` | Manifest pembagian data resolusi asli |
| `train_224.csv`, `val_224.csv`, `test_224.csv` | Manifest gambar hasil resizing |
| `class_weights.json` | Bobot kelas untuk training |
| `class_mapping.json` | Pemetaan kelas dan urutan label |
| `cleaning_log.csv` | Catatan file yang dipertahankan/dikecualikan dan alasannya |
| `split_summary.csv` | Ringkasan distribusi subset |
| `class_weights_summary.csv` | Ringkasan jumlah train dan bobot kelas |
| `reports/figures/` | Grafik EDA dan contoh gambar |

## 8. Catatan Reproducibility

- Random seed untuk data splitting: `42`.
- Deduplikasi: SHA-256 (mendeteksi file identik secara byte; tidak otomatis mendeteksi gambar serupa yang disimpan dengan kompresi/ukuran berbeda).
- Ukuran input klasifikasi: `224 × 224`.
- Padding: putih, dengan proporsi gambar dipertahankan.
- Class weight: dihitung dari train saja.
- Data gambar tidak disertakan di repository; manifest CSV dan laporan digunakan sebagai dokumentasi hasil proses.

**Penting:** path pada manifest perlu tetap berupa path relatif terhadap root proyek agar dapat digunakan oleh anggota lain di Windows, Linux, atau Google Colab. Jika manifest yang ada masih menggunakan separator/path khusus Windows, normalisasikan path saat membaca atau ekspor ulang path relatif sebelum dibagikan.
