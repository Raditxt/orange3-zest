"""PROTOTYPE, throwaway: random search as a baseline for the author's KMA2D.m.

Run:  D:\\Orange\\python.exe experiments/kma_random_baseline.py

POST HOC: written after the results of part A were known. It describes them and
tests no hypothesis. See section 10 of docs/research/komodo-mlipir.md.

Random search gets the evaluations KMA2D.m really performed, not the smaller
number it counts. There are 10 KMA runs per function and 30 random search runs,
so each KMA run's number is used as the budget of three random search runs.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

import kma_prototype as kma

SEEDS = range(200, 230)  # not used by any earlier run
RESULTS = Path(__file__).parent / "results"
FUNCTIONS = {"F1": "Sphere", "F9": "Rastrigin"}


def random_search(name, budget, seed):
    kma.BUDGET = budget  # Problem reads this constant on every call
    return kma.run(name, 10, True, "random", seed)[0]


def main():
    with open(RESULTS / "kma_octave_raw.csv", encoding="utf-8") as file:
        kma_runs = [row for row in csv.DictReader(file) if row["optimum"] == "shifted"]

    raw = []
    for function, name in FUNCTIONS.items():
        runs = [row for row in kma_runs if row["function"] == function]
        full = np.array([float(row["error"]) for row in runs])
        budgets = [int(runs[i % len(runs)]["performed"]) for i in range(len(SEEDS))]
        rand = np.array([random_search(name, b, s) for b, s in zip(budgets, SEEDS)])
        assert rand[0] == random_search(name, budgets[0], SEEDS[0]), "not reproducible"
        raw += [[name, 10, s, b, repr(float(e))] for s, b, e in zip(SEEDS, budgets, rand)]

        print(f"{name} 10D shifted, budgets {min(budgets)}-{max(budgets)}")
        for label, e in (("KMA2D.m", full), ("random", rand)):
            print(f"  {label:<8} n={len(e):<3} median {np.median(e):.3e}  best {e.min():.3e}  worst {e.max():.3e}")
        p = mannwhitneyu(full, rand, alternative="two-sided").pvalue
        print(f"  median ratio {np.median(rand) / np.median(full):.3g}, rank-sum p = {p:.2g} (unadjusted, post hoc)")

    with open(RESULTS / "kma_random_baseline_raw.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["function", "dimensions", "seed", "evaluations", "error"])
        writer.writerows(raw)


if __name__ == "__main__":
    main()
