"""Zest CLAHE vs OpenCV on real images (ADR 0005). Writes real_images.csv (20 images per
dataset) and original_images.csv (5 images per dataset that were not resized).

    python evidence/clahe/compare_real_images.py    # needs ZEST_CLAHE_DATA, see README.md"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "tests")]
from clahe_real import (  # noqa: E402
    DATASETS, ORIGINALS, SAMPLE, SAMPLE_ORIGINALS, Comparison, compare)

for file_name, folders, size in (("real_images.csv", DATASETS, SAMPLE),
                                 ("original_images.csv", ORIGINALS, SAMPLE_ORIGINALS)):
    rows = [compare(dataset, folders, size) for dataset in folders]
    with open(HERE / file_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(Comparison._fields)
        writer.writerows(rows)
    for row in rows:
        print(row)
