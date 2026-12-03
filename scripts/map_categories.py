from pathlib import Path
from collections import Counter
import csv
import json

# ==========================================
# KONFIGURASI
# ==========================================

INPUT_FILE = Path("datasets/processed/all_metadata.csv")

OUTPUT_FILE = Path(
    "datasets/processed/mapped_metadata.csv"
)

SUMMARY_FILE = Path(
    "reports/class_mapping_summary.csv"
)

CONFIG_FILE = Path(
    "configs/class_mapping.json"
)

# Pemetaan 10 kelas menjadi 5 kategori
CLASS_MAPPING = {
    "biological": "organik",
    "battery": "B3",

    "glass": "anorganik_daur_ulang",
    "cardboard": "anorganik_daur_ulang",
    "paper": "anorganik_daur_ulang",
    "plastic": "anorganik_daur_ulang",
    "metal": "anorganik_daur_ulang",

    "clothes": "anorganik_lainnya",
    "shoes": "anorganik_lainnya",

    "trash": "residu"
}

CLASS_ORDER = [
    "organik",
    "B3",
    "anorganik_daur_ulang",
    "anorganik_lainnya",
    "residu"
]

# ==========================================
# 1. BACA METADATA
# ==========================================

with open(
    INPUT_FILE,
    newline="",
    encoding="utf-8-sig"
) as file:
    records = list(csv.DictReader(file))

if not records:
    raise ValueError("Metadata kosong.")

# Pastikan seluruh kelas memiliki mapping
unknown_classes = {
    row["category"] for row in records
} - set(CLASS_MAPPING)

if unknown_classes:
    raise ValueError(
        f"Kelas belum memiliki mapping: {unknown_classes}"
    )

# ==========================================
# 2. TAMBAHKAN KATEGORI AKHIR
# ==========================================

counts = Counter()

for row in records:
    original_class = row["category"]

    final_category = CLASS_MAPPING[original_class]

    row["final_category"] = final_category

    counts[final_category] += 1

# ==========================================
# 3. SIMPAN MAPPED METADATA
# ==========================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    fieldnames = list(records[0].keys())

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(records)

# ==========================================
# 4. SIMPAN RINGKASAN KATEGORI
# ==========================================

SUMMARY_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    SUMMARY_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["category", "total_images"]
    )

    writer.writeheader()

    for category in CLASS_ORDER:
        writer.writerow({
            "category": category,
            "total_images": counts[category]
        })

# ==========================================
# 5. SIMPAN KONFIGURASI MAPPING
# ==========================================

CONFIG_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

config = {
    "class_mapping": CLASS_MAPPING,
    "class_order": CLASS_ORDER
}

with open(
    CONFIG_FILE,
    "w",
    encoding="utf-8"
) as file:
    json.dump(config, file, indent=4)

# ==========================================
# 6. TAMPILKAN HASIL
# ==========================================

print("========== HASIL MAPPING ==========")

for category in CLASS_ORDER:
    print(
        f"{category:<25}: "
        f"{counts[category]:>6} gambar"
    )

print("-" * 40)
print(f"TOTAL                     : {sum(counts.values())} gambar")

print("\nMetadata       :", OUTPUT_FILE)
print("Summary        :", SUMMARY_FILE)
print("Mapping config :", CONFIG_FILE)
