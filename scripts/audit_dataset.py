from pathlib import Path

DATASET_DIR = Path("datasets")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

for source in ["mostafa", "sumn2u"]:
    source_dir = DATASET_DIR / source

    print(f"\n{'=' * 45}")
    print(f"DATASET: {source.upper()}")
    print(f"{'=' * 45}")

    total = 0

    for class_dir in sorted(source_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        images = [
            file for file in class_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        count = len(images)
        total += count

        print(f"{class_dir.name:<20} : {count:>6} gambar")

    print("-" * 45)
    print(f"{'TOTAL':<20} : {total:>6} gambar")
