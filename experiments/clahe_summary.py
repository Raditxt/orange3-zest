"""Summarize the per-image answers written by clahe_significance.py.

Accuracy (CA) of the original, HE and CLAHE images, the difference in points, and the
exact two-sided McNemar test for each pair, per dataset and class setup.

    python experiments/clahe_summary.py <folder with aptos512, ddr512 and messidor512>

Writes experiments/results/clahe_summary.csv and clahe_summary.md. The per-image CSVs
are not in the repo: their image column contains the class folder, i.e. the label."""
import csv
import sys
from pathlib import Path

from scipy.stats import binomtest

RESULTS = Path(__file__).resolve().parent / "results"
DATASETS = {"APTOS 2019": "aptos512", "DDR": "ddr512", "Messidor-2": "messidor512"}
METHODS = {"original": "asli", "HE": "HE", "CLAHE": "CLAHE"}  # name -> CSV column part
PAIRS = (("original", "HE"), ("original", "CLAHE"), ("HE", "CLAHE"))


def summarize(root):
    rows = []
    for dataset, folder in DATASETS.items():
        with open(root / folder / "jawaban_per_gambar.csv", newline="", encoding="utf-8") as f:
            images = list(csv.DictReader(f))
        n = len(images)
        for classes in (5, 2):
            right = {m: [int(r[f"benar_{col}_{classes}kelas"]) for r in images]
                     for m, col in METHODS.items()}
            for a, b in PAIRS:
                gained = sum(y > x for x, y in zip(right[a], right[b]))  # wrong in A, right in B
                lost = sum(x > y for x, y in zip(right[a], right[b]))  # right in A, wrong in B
                p = binomtest(gained, gained + lost).pvalue if gained + lost else 1.0
                rows.append({"dataset": dataset, "classes": classes, "n": n, "A": a, "B": b,
                             "ca_A": f"{100 * sum(right[a]) / n:.2f}",
                             "ca_B": f"{100 * sum(right[b]) / n:.2f}",
                             "diff_points": f"{100 * (gained - lost) / n:+.2f}",
                             "gained": gained, "lost": lost, "mcnemar_p": f"{p:.3g}"})
    return rows


def main():
    rows = summarize(Path(sys.argv[1]))
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "clahe_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# CLAHE and HE vs original images", "",
             "CA in percent, difference = B - A in percentage points. Gained: wrong in A and right "
             "in B; lost: the reverse. p: exact two-sided McNemar test, not corrected for multiple "
             "comparisons. Setup: see [the experiments README](../README.md).", "",
             "| Dataset | Classes | n | A | B | CA A | CA B | Diff | Gained | Lost | p |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in rows]
    (RESULTS / "clahe_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
