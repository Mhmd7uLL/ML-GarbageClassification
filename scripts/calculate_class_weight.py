from pathlib import Path
from collections import Counter
import csv
import json

# ==========================================
# KONFIGURASI
# ==========================================

INPUT_FILE = Path("datasets/processed/train_224.csv")

OUTPUT_JSON = Path(
    "datasets/processed/class_weights.json"
)

OUTPUT_CSV = Path(
    "reports/class_weights_summary.csv"
)

CLASS_ORDER = [
    "organik",
    "B3",
    "anorganik_daur_ulang",
    "anorganik_lainnya",
    "residu"
]

# ==========================================
# 1. BACA DATA TRAINING
# ==========================================

with open(
    INPUT_FILE,
    newline="",
    encoding="utf-8-sig"
) as file:
    records = list(csv.DictReader(file))

if not records:
    raise ValueError("Data training kosong.")

# ==========================================
# 2. HITUNG JUMLAH SETIAP KATEGORI
# ==========================================

class_counts = Counter(
    row["final_category"] for row in records
)

unknown_classes = set(class_counts) - set(CLASS_ORDER)
missing_classes = set(CLASS_ORDER) - set(class_counts)

if unknown_classes or missing_classes:
    raise ValueError(
        f"Kategori tidak sesuai. "
        f"Unknown: {unknown_classes}, "
        f"Missing: {missing_classes}"
    )

total_samples = len(records)
num_classes = len(CLASS_ORDER)

# ==========================================
# 3. HITUNG CLASS WEIGHT
# ==========================================

class_weights = {}

for category in CLASS_ORDER:

    count = class_counts[category]

    weight = total_samples / (
        num_classes * count
    )

    class_weights[category] = round(weight, 6)

# ==========================================
# 4. SIMPAN JSON
# ==========================================

OUTPUT_JSON.parent.mkdir(
    parents=True,
    exist_ok=True
)

result = {
    "method": "balanced",
    "formula": "N / (K * class_count)",
    "training_samples": total_samples,
    "num_classes": num_classes,
    "class_order": CLASS_ORDER,
    "class_counts": dict(class_counts),
    "class_weights": class_weights
}

with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8"
) as file:
    json.dump(result, file, indent=4)

# ==========================================
# 5. SIMPAN SUMMARY CSV
# ==========================================

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "category",
            "training_images",
            "class_weight"
        ]
    )

    writer.writeheader()

    for category in CLASS_ORDER:
        writer.writerow({
            "category": category,
            "training_images": class_counts[category],
            "class_weight": class_weights[category]
        })

# ==========================================
# 6. TAMPILKAN HASIL
# ==========================================

print("========== CLASS WEIGHT SUMMARY ==========")

for category in CLASS_ORDER:
    print(
        f"{category:<25}: "
        f"{class_counts[category]:>6} gambar | "
        f"Weight: {class_weights[category]:.6f}"
    )

print("\nTotal training images:", total_samples)
print("Number of classes:", num_classes)

print("\nJSON tersimpan :", OUTPUT_JSON)
print("CSV tersimpan  :", OUTPUT_CSV)
