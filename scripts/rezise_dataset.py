from pathlib import Path
from PIL import Image, ImageOps
import csv

# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path("datasets/processed")
OUTPUT_DIR = BASE_DIR / "images_224"

SPLITS = ["train", "val", "test"]

IMAGE_SIZE = (224, 224)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ==========================================
# FUNGSI RESIZING
# ==========================================

def resize_image(input_path, output_path):
    with Image.open(input_path) as img:
        img.load()

        # Menangani gambar transparan
        if (
            img.mode in ("RGBA", "LA")
            or (
                img.mode == "P"
                and "transparency" in img.info
            )
        ):
            rgba = img.convert("RGBA")

            background = Image.new(
                "RGBA",
                rgba.size,
                (255, 255, 255, 255)
            )

            background.alpha_composite(rgba)
            img = background.convert("RGB")

        else:
            img = img.convert("RGB")

        # Resize dengan mempertahankan aspect ratio
        resized = ImageOps.pad(
            img,
            IMAGE_SIZE,
            method=Image.Resampling.LANCZOS,
            color=(255, 255, 255)
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        resized.save(
            output_path,
            format="JPEG",
            quality=95,
            optimize=True
        )

# ==========================================
# PROSES SETIAP SPLIT
# ==========================================

for split in SPLITS:

    input_csv = BASE_DIR / f"{split}.csv"
    output_csv = BASE_DIR / f"{split}_224.csv"

    if not input_csv.exists():
        raise FileNotFoundError(input_csv)

    with open(
        input_csv,
        newline="",
        encoding="utf-8-sig"
    ) as file:
        records = list(csv.DictReader(file))

    if not records:
        raise ValueError(f"{split}.csv kosong.")

    processed_records = []
    failed_images = []

    print(f"\n========== {split.upper()} ==========")

    for index, row in enumerate(records, start=1):

        source_path = Path(row["processed_path"])

        if (
            not source_path.exists()
            or source_path.suffix.lower() not in EXTENSIONS
        ):
            failed_images.append(str(source_path))
            continue

        category = row["final_category"]
        image_id = row["image_id"]

        output_path = (
            OUTPUT_DIR
            / split
            / category
            / f"{image_id}.jpg"
        )

        try:
            resize_image(source_path, output_path)

            new_row = row.copy()
            new_row["resized_path"] = str(output_path)

            processed_records.append(new_row)

        except Exception as error:
            failed_images.append(
                f"{source_path} | {error}"
            )

        if index % 1000 == 0:
            print(f"Processed: {index}/{len(records)}")

    # Simpan manifest hasil resizing
    if not processed_records:
        raise RuntimeError(
            f"Tidak ada gambar berhasil diproses pada {split}."
        )

    fieldnames = list(records[0].keys()) + ["resized_path"]

    with open(
        output_csv,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(processed_records)

    print(f"Total input     : {len(records)}")
    print(f"Berhasil resize : {len(processed_records)}")
    print(f"Gagal           : {len(failed_images)}")

    if failed_images:
        print("Contoh file gagal:")
        for path in failed_images[:10]:
            print(path)

    if failed_images:
        raise RuntimeError(
            f"Resizing {split} belum lengkap. "
            "Periksa file yang gagal sebelum melanjutkan."
        )

print("\n========== RESIZING SELESAI ==========")
print("Ukuran target : 224 x 224")
print("Metode        : Aspect ratio + padding")
print("Output        :", OUTPUT_DIR)
