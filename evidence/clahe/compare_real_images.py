"""Write real_images.csv: Zest CLAHE vs OpenCV on 20 images per dataset (ADR 0005).

    python evidence/clahe/compare_real_images.py    # needs ZEST_CLAHE_DATA, see README.md"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "tests")]
from clahe_real import DATASETS, Comparison, compare  # noqa: E402

rows = [compare(dataset) for dataset in DATASETS]
with open(HERE / "real_images.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(Comparison._fields)
    writer.writerows(rows)
for row in rows:
    print(row)
