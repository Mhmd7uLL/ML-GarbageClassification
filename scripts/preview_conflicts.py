from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import csv
import textwrap

input_file = Path("reports/duplicate_label_conflicts.csv")
output_file = Path("reports/conflict_preview.jpg")

with open(input_file, newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

if not rows:
    print("Tidak ada konflik label.")
    raise SystemExit

width = 1100
card_height = 320
margin = 20

canvas = Image.new(
    "RGB",
    (width, len(rows) * card_height + margin * 2),
    "white"
)

draw = ImageDraw.Draw(canvas)

for i, row in enumerate(rows):
    y = margin + i * card_height

    image_path = Path(row["duplicate_path"])

    with Image.open(image_path) as img:
        thumbnail = ImageOps.contain(
            img.convert("RGB"),
            (380, 240)
        )

    canvas.paste(thumbnail, (30, y + 45))

    draw.text(
        (440, y + 20),
        f"Konflik {i + 1}: "
        f"{row['original_class']} -> {row['duplicate_class']}",
        fill="black"
    )

    original_path = textwrap.wrap(
        row["original_path"], width=75
    )
    duplicate_path = textwrap.wrap(
        row["duplicate_path"], width=75
    )

    draw.text(
        (440, y + 65),
        "Lokasi pertama:",
        fill="black"
    )
    draw.text(
        (440, y + 90),
        "\n".join(original_path),
        fill="black"
    )

    draw.text(
        (440, y + 165),
        "Lokasi duplikat:",
        fill="black"
    )
    draw.text(
        (440, y + 190),
        "\n".join(duplicate_path),
        fill="black"
    )

canvas.save(output_file)

print(f"Preview tersimpan: {output_file}")
