from pathlib import Path
from collections import Counter
import csv
import random
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# KONFIGURASI
# ==========================================

DATA_DIR = Path("datasets/processed/cleaned_original")
METADATA_FILE = Path("datasets/processed/all_metadata.csv")
FIGURE_DIR = Path("reports/figures")

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. MEMBACA METADATA
# ==========================================

with open(
    METADATA_FILE,
    newline="",
    encoding="utf-8-sig"
) as file:
    metadata = list(csv.DictReader(file))

class_counts = Counter(
    row["category"] for row in metadata
)

total_images = len(metadata)

print("========== DATASET SUMMARY ==========")
print("Total gambar:", total_images)
print("Jumlah kelas:", len(class_counts))

# ==========================================
# 2. DISTRIBUSI JUMLAH GAMBAR
# ==========================================

sorted_counts = sorted(
    class_counts.items(),
    key=lambda item: item[1],
    reverse=True
)

labels = [item[0] for item in sorted_counts]
values = [item[1] for item in sorted_counts]

plt.figure(figsize=(11, 6))

plt.bar(labels, values)

plt.title("Distribusi Jumlah Gambar per Kelas")
plt.xlabel("Kelas")
plt.ylabel("Jumlah Gambar")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "class_distribution.png",
    dpi=300
)

plt.show()
plt.close()

# ==========================================
# 3. VISUALISASI CONTOH GAMBAR
# ==========================================

from PIL import ImageOps

fig, axes = plt.subplots(
    5, 2,
    figsize=(12, 16)
)

rng = random.Random(42)

for ax, category in zip(axes.flat, sorted(class_counts)):

    class_dir = DATA_DIR / category

    images = sorted([
        path for path in class_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    ])

    if not images:
        ax.set_title(category.title())
        ax.axis("off")
        continue

    selected_image = rng.choice(images)

    with Image.open(selected_image) as img:
        img = img.convert("RGB")

        # Menyamakan area tampilan tanpa
        # mengubah rasio asli gambar.
        img = ImageOps.pad(
            img,
            (320, 220),
            method=Image.Resampling.LANCZOS,
            color="white"
        )

        ax.imshow(img)

    ax.set_title(
        f"{category.title()}\n"
        f"{class_counts[category]:,} images",
        fontsize=11,
        pad=10
    )

    ax.axis("off")

fig.suptitle(
    "Representative Images per Class",
    fontsize=16,
    y=0.99
)

plt.tight_layout(
    rect=[0, 0, 1, 0.97],
    h_pad=2.5,
    w_pad=1.5
)

plt.savefig(
    FIGURE_DIR / "sample_images.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ==========================================
# 4. RINGKASAN PERSENTASE
# ==========================================

print("\n========== CLASS DISTRIBUTION ==========")

for category, count in sorted_counts:
    percentage = count / total_images * 100

    print(
        f"{category:<15}: "
        f"{count:>5} images "
        f"({percentage:.2f}%)"
    )

print("\nVisualisasi tersimpan di:", FIGURE_DIR)
