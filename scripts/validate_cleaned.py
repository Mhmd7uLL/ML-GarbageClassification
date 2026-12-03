from pathlib import Path
from collections import Counter
import csv
from PIL import Image

DATA_DIR = Path("datasets/processed/cleaned_original")
METADATA_FILE = Path("datasets/processed/all_metadata.csv")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 1. Hitung gambar langsung dari folder
disk_counts = Counter()

for class_dir in DATA_DIR.iterdir():
    if class_dir.is_dir():
        images = [
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        ]
        disk_counts[class_dir.name] = len(images)

# 2. Baca metadata
with open(METADATA_FILE, newline="", encoding="utf-8-sig") as f:
    metadata = list(csv.DictReader(f))

metadata_counts = Counter(
    row["category"] for row in metadata
)

missing_files = []
corrupt_files = []

for row in metadata:
    path = Path(row["processed_path"])

    if not path.exists():
        missing_files.append(str(path))
        continue

    try:
        with Image.open(path) as img:
            img.verify()
    except Exception:
        corrupt_files.append(str(path))

# 3. Tampilkan hasil
print("========== VALIDASI DATASET ==========")
print("Total file di folder :", sum(disk_counts.values()))
print("Total metadata       :", len(metadata))
print("File tidak ditemukan :", len(missing_files))
print("File rusak           :", len(corrupt_files))

print("\n========== JUMLAH PER KELAS ==========")

for category in sorted(set(disk_counts) | set(metadata_counts)):
    disk = disk_counts[category]
    meta = metadata_counts[category]

    status = "MATCH" if disk == meta else "MISMATCH"

    print(f"{category:<20}: {disk:>5} | Metadata: {meta:>5} | {status}")

print("\n========== HASIL AKHIR ==========")

if (
    sum(disk_counts.values()) == len(metadata)
    and disk_counts == metadata_counts
    and not missing_files
    and not corrupt_files
):
    print("VALIDASI BERHASIL!")
else:
    print("VALIDASI PERLU DIPERIKSA KEMBALI.")
