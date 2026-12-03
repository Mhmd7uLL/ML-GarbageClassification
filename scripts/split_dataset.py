from pathlib import Path
from collections import defaultdict, Counter
import csv
import random

# ==========================================
# KONFIGURASI
# ==========================================

INPUT_FILE = Path(
    "datasets/processed/mapped_metadata.csv"
)

OUTPUT_DIR = Path("datasets/processed")
REPORT_DIR = Path("reports")

SEED = 42

CLASS_ORDER = [
    "organik",
    "B3",
    "anorganik_daur_ulang",
    "anorganik_lainnya",
    "residu"
]

# ==========================================
# 1. BACA MAPPED METADATA
# ==========================================

with open(
    INPUT_FILE,
    newline="",
    encoding="utf-8-sig"
) as file:
    records = list(csv.DictReader(file))

if not records:
    raise ValueError("Metadata kosong.")

required_columns = {
    "image_id",
    "final_category",
    "processed_path"
}

missing_columns = required_columns - set(records[0])

if missing_columns:
    raise ValueError(
        f"Kolom metadata tidak ditemukan: {missing_columns}"
    )

# Pastikan setiap image_id unik
image_ids = [row["image_id"] for row in records]

if len(image_ids) != len(set(image_ids)):
    raise ValueError("Terdapat image_id duplikat.")

# ==========================================
# 2. KELOMPOKKAN BERDASARKAN KATEGORI
# ==========================================

class_groups = defaultdict(list)

for row in records:
    category = row["final_category"]

    if category not in CLASS_ORDER:
        raise ValueError(
            f"Kategori tidak dikenal: {category}"
        )

    class_groups[category].append(row)

if set(class_groups) != set(CLASS_ORDER):
    raise ValueError("Ada kategori yang tidak memiliki data.")

# ==========================================
# 3. STRATIFIED DATA SPLITTING
# ==========================================

rng = random.Random(SEED)

split_records = {
    "train": [],
    "val": [],
    "test": []
}

for category in CLASS_ORDER:

    images = class_groups[category].copy()

    # Acak data pada setiap kategori
    rng.shuffle(images)

    total = len(images)

    train_count = int(total * 0.70)
    val_count = int(total * 0.15)

    train_data = images[:train_count]

    val_data = images[
        train_count:train_count + val_count
    ]

    test_data = images[
        train_count + val_count:
    ]

    # Tambahkan informasi split
    for split_name, subset in [
        ("train", train_data),
        ("val", val_data),
        ("test", test_data)
    ]:

        for row in subset:
            new_row = row.copy()
            new_row["split"] = split_name

            split_records[split_name].append(new_row)

# ==========================================
# 4. VALIDASI TIDAK ADA DATA OVERLAP
# ==========================================

split_ids = {
    name: {row["image_id"] for row in subset}
    for name, subset in split_records.items()
}

if split_ids["train"] & split_ids["val"]:
    raise ValueError("Data overlap antara train dan val.")

if split_ids["train"] & split_ids["test"]:
    raise ValueError("Data overlap antara train dan test.")

if split_ids["val"] & split_ids["test"]:
    raise ValueError("Data overlap antara val dan test.")

total_split = sum(
    len(subset) for subset in split_records.values()
)

if total_split != len(records):
    raise ValueError("Jumlah data hasil splitting tidak sesuai.")

# ==========================================
# 5. SIMPAN CSV SETIAP SUBSET
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fieldnames = list(records[0].keys()) + ["split"]

for split_name, subset in split_records.items():

    output_file = OUTPUT_DIR / f"{split_name}.csv"

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(subset)

# Gabungkan seluruh data dengan informasi split
all_split_records = []

for split_name in ["train", "val", "test"]:
    all_split_records.extend(
        split_records[split_name]
    )

with open(
    OUTPUT_DIR / "split_metadata.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_split_records)

# ==========================================
# 6. BUAT LAPORAN DISTRIBUSI SPLIT
# ==========================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

summary = []

print("========== HASIL DATA SPLITTING ==========")

for split_name in ["train", "val", "test"]:

    subset = split_records[split_name]
    counts = Counter(
        row["final_category"] for row in subset
    )

    percentage = len(subset) / len(records) * 100

    print(
        f"\n{split_name.upper():<10}: "
        f"{len(subset):>6} gambar ({percentage:.2f}%)"
    )

    for category in CLASS_ORDER:

        count = counts[category]

        summary.append({
            "split": split_name,
            "category": category,
            "total_images": count
        })

        print(f"  {category:<25}: {count:>5}")

summary_file = REPORT_DIR / "split_summary.csv"

with open(
    summary_file,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "category",
            "total_images"
        ]
    )

    writer.writeheader()
    writer.writerows(summary)

print("\n========== VALIDASI ==========")
print("Total data awal :", len(records))
print("Total hasil split:", total_split)
print("Random seed     :", SEED)
print("Data overlap    : 0")
print("Status          : BERHASIL")

print("\nFile tersimpan di:", OUTPUT_DIR)
print("Laporan:", summary_file)
