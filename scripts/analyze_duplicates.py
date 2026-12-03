from pathlib import Path
from collections import Counter
import csv

audit_file = Path("reports/image_audit.csv")
conflict_file = Path("reports/duplicate_label_conflicts.csv")

# Menyatukan nama subkelas kaca menjadi satu kelas
def normalize_class(name):
    if name in {
        "glass",
        "brown-glass",
        "green-glass",
        "white-glass"
    }:
        return "glass"

    return name


same_class = 0
conflict_count = 0
conflict_pairs = Counter()
conflict_rows = []

with open(audit_file, newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["status"] != "exact_duplicate":
            continue

        duplicate_class = normalize_class(row["class"])

        original_path = Path(row["duplicate_of"])
        original_class = normalize_class(
            original_path.parent.name
        )

        if duplicate_class == original_class:
            same_class += 1
        else:
            conflict_count += 1

            pair = (original_class, duplicate_class)
            conflict_pairs[pair] += 1

            conflict_rows.append({
                "original_class": original_class,
                "duplicate_class": duplicate_class,
                "original_path": row["duplicate_of"],
                "duplicate_path": row["path"]
            })

print("========== ANALISIS DUPLIKAT ==========")
print(f"Duplikat dengan kelas sama : {same_class}")
print(f"Duplikat beda kelas        : {conflict_count}")

print("\n========== PASANGAN KONFLIK ==========")

for (original, duplicate), count in conflict_pairs.items():
    print(f"{original} -> {duplicate}: {count}")

if conflict_rows:
    with open(
        conflict_file,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=conflict_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(conflict_rows)

    print(f"\nDetail konflik tersimpan: {conflict_file}")
