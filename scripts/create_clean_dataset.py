from pathlib import Path
from collections import defaultdict, Counter
import csv
import shutil

# ==========================================
# KONFIGURASI
# ==========================================

AUDIT_FILE = Path("reports/image_audit.csv")

OUTPUT_DIR = Path("datasets/processed/cleaned_original")
METADATA_FILE = Path("datasets/processed/all_metadata.csv")
LOG_FILE = Path("reports/cleaning_log.csv")

# Tiga konflik yang sudah diperiksa secara visual.
# Gunakan satu gambar yang labelnya dipilih.
CONFLICT_CHOICES = {
    "/mostafa/white-glass/white-glass129.jpg",
    "/mostafa/white-glass/white-glass412.jpg",
    "/mostafa/plastic/plastic556.jpg",
}

# ==========================================
# FUNGSI NORMALISASI KELAS
# ==========================================

def normalize_class(class_name):
    if class_name in {
        "glass",
        "brown-glass",
        "green-glass",
        "white-glass"
    }:
        return "glass"

    return class_name


def normalize_path(path):
    return path.replace("\\", "/").lower()


# ==========================================
# 1. BACA HASIL AUDIT
# ==========================================

if not AUDIT_FILE.exists():
    raise FileNotFoundError(AUDIT_FILE)

with open(AUDIT_FILE, newline="", encoding="utf-8-sig") as file:
    records = list(csv.DictReader(file))

if not records:
    raise ValueError("File audit kosong.")

# Kelompokkan berdasarkan SHA-256
groups = defaultdict(list)

for row in records:
    if row["status"] == "corrupt":
        continue

    digest = row["sha256"]

    if not digest:
        raise ValueError(
            f"SHA-256 kosong: {row['path']}"
        )

    groups[digest].append(row)

print(f"Total file audit : {len(records)}")
print(f"Grup gambar unik : {len(groups)}")


# ==========================================
# 2. TENTUKAN GAMBAR YANG DIPERTAHANKAN
# ==========================================

selected_images = {}

for digest, group in groups.items():

    categories = {
        normalize_class(row["class"])
        for row in group
    }

    # Jika tidak ada konflik label,
    # pilih gambar pertama yang berstatus valid.
    if len(categories) == 1:
        selected = next(
            (
                row for row in group
                if row["status"] == "valid"
            ),
            None
        )

        if selected is None:
            raise ValueError(
                f"Tidak ditemukan gambar valid: {digest}"
            )

    else:
        # Konflik label: gunakan keputusan manual.
        selected = next(
            (
                row for row in group
                if any(
                    normalize_path(row["path"]).endswith(choice)
                    for choice in CONFLICT_CHOICES
                )
            ),
            None
        )

        if selected is None:
            raise ValueError(
                f"Konflik belum ditentukan: {digest}"
            )

    selected_images[digest] = selected


# ==========================================
# 3. PERSIAPAN FOLDER OUTPUT
# ==========================================

if OUTPUT_DIR.exists() and any(
    path.is_file() for path in OUTPUT_DIR.rglob("*")
):
    raise RuntimeError(
        "Folder cleaned_original sudah berisi file. "
        "Amankan atau ubah nama folder tersebut "
        "sebelum menjalankan ulang script."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 4. SALIN GAMBAR TERPILIH
# ==========================================

metadata = []
class_counts = Counter()
retained_paths = {}

for digest, selected in selected_images.items():

    source_path = Path(selected["path"])

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    category = normalize_class(selected["class"])

    output_class_dir = OUTPUT_DIR / category
    output_class_dir.mkdir(parents=True, exist_ok=True)

    # Nama file menggunakan hash agar tidak bentrok.
    extension = source_path.suffix.lower()
    output_path = output_class_dir / f"{digest}{extension}"

    shutil.copy2(source_path, output_path)

    retained_paths[digest] = selected["path"]
    class_counts[category] += 1

    metadata.append({
        "image_id": digest,
        "source_dataset": selected["source"],
        "original_class": selected["class"],
        "category": category,
        "original_path": selected["path"],
        "processed_path": str(output_path),
        "sha256": digest,
        "width": selected["width"],
        "height": selected["height"]
    })


# ==========================================
# 5. BUAT CLEANING LOG
# ==========================================

cleaning_log = []

for digest, group in groups.items():

    selected = selected_images[digest]
    target_class = normalize_class(selected["class"])

    for row in group:

        same_file = row is selected

        if same_file:
            action = "KEEP"
            reason = "Unique representative"
        else:
            current_class = normalize_class(row["class"])

            if current_class == target_class:
                action = "EXCLUDE"
                reason = "Exact duplicate with same label"
            else:
                action = "EXCLUDE"
                reason = "Exact duplicate with conflicting label"

        cleaning_log.append({
            "source_dataset": row["source"],
            "original_class": row["class"],
            "path": row["path"],
            "status": row["status"],
            "action": action,
            "reason": reason,
            "duplicate_of": row["duplicate_of"],
            "retained_original_path": selected["path"],
            "retained_category": target_class,
            "sha256": digest
        })


# ==========================================
# 6. SIMPAN LAPORAN
# ==========================================

METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(
    METADATA_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=metadata[0].keys()
    )
    writer.writeheader()
    writer.writerows(metadata)

with open(
    LOG_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=cleaning_log[0].keys()
    )
    writer.writeheader()
    writer.writerows(cleaning_log)


# ==========================================
# 7. RINGKASAN HASIL
# ==========================================

print("\n========== CLEANING SUMMARY ==========")

print(f"Total gambar raw    : {len(records)}")
print(f"Gambar dipertahankan: {len(metadata)}")
print(f"Gambar dikecualikan : {len(records) - len(metadata)}")

print("\n========== JUMLAH PER KELAS ==========")

for category, count in sorted(class_counts.items()):
    print(f"{category:<20}: {count:>6} gambar")

print("\nFolder output :", OUTPUT_DIR)
print("Metadata      :", METADATA_FILE)
print("Cleaning log  :", LOG_FILE)
