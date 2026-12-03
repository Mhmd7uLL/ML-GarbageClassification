from pathlib import Path
from PIL import Image
import hashlib
import csv
from collections import Counter

DATASET_DIR = Path("datasets/raw")
REPORT_DIR = Path("reports")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

REPORT_DIR.mkdir(exist_ok=True)

seen_hashes = {}
records = []
status_counter = Counter()

for source in ["mostafa", "sumn2u"]:
    source_dir = DATASET_DIR / source

    for class_dir in sorted(source_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        for file_path in class_dir.rglob("*"):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            relative_path = str(file_path)

            try:
                with Image.open(file_path) as img:
                    width, height = img.size
                    img.verify()

            except Exception as error:
                status = "corrupt"
                duplicate_of = ""
                image_hash = ""
                width = 0
                height = 0

            else:
                digest = hashlib.sha256()

                with open(file_path, "rb") as file:
                    for chunk in iter(
                        lambda: file.read(1024 * 1024), b""
                    ):
                        digest.update(chunk)

                image_hash = digest.hexdigest()

                if image_hash in seen_hashes:
                    status = "exact_duplicate"
                    duplicate_of = seen_hashes[image_hash]
                else:
                    status = "valid"
                    duplicate_of = ""
                    seen_hashes[image_hash] = relative_path

            records.append({
                "source": source,
                "class": class_dir.name,
                "path": relative_path,
                "status": status,
                "duplicate_of": duplicate_of,
                "sha256": image_hash,
                "width": width,
                "height": height
            })

            status_counter[status] += 1

            if status != "valid":
                print(f"{status.upper()}: {relative_path}")

output_file = REPORT_DIR / "image_audit.csv"

with open(output_file, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=records[0].keys()
    )
    writer.writeheader()
    writer.writerows(records)

print("\n========== HASIL AUDIT ==========")
print(f"Total gambar       : {len(records)}")
print(f"Gambar valid       : {status_counter['valid']}")
print(f"Duplikat identik   : {status_counter['exact_duplicate']}")
print(f"Gambar rusak       : {status_counter['corrupt']}")
print(f"\nLaporan tersimpan: {output_file}")
