"""PROTOTYPE, throwaway: parthenogenesis radius 0.1 against 0.5 in KMA phase 1.

Run:  D:\\Orange\\python.exe experiments/kma_radius.py

The paper gives the radius as 0.1 on p. 5 and 0.5 on p. 12; the author's code
uses 0.5. Hypotheses B1-B4 and their pass criteria are in section 10 of
docs/research/komodo-mlipir.md, committed before the first run.

The algorithm, the problems and the shift come unchanged from kma_prototype.py
(session 1). Only its ALPHA constant is set from here.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import mannwhitneyu

import kma_prototype as kma

SEEDS = range(100, 130)
CASES = [(name, m) for name in kma.FUNCTIONS for m in (2, 10)]
VARIANTS = ("paper", "author")
SIGNIFICANCE = 0.05
RAW = Path(__file__).parent / "results" / "kma_radius_raw.csv"

# Label -> (method of kma_prototype.run, radius). Random search has no radius.
METHODS = {f"{v} {a}": (v, a) for v in VARIANTS for a in (0.1, 0.5)}
METHODS["random"] = ("random", None)


def run(name, m, label, seed):
    method, radius = METHODS[label]
    if radius is not None:
        kma.ALPHA = radius  # update_female reads this constant on every call
    return kma.run(name, m, True, method, seed)[0]


def holm(p):
    """Holm-adjusted p-values: controls the chance of any false positive."""
    p = np.asarray(p)
    order = np.argsort(p)
    stepped = p[order] * np.arange(len(p), 0, -1)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(np.maximum.accumulate(stepped), 1)
    return adjusted


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print(f"Budget {kma.BUDGET}, seeds {SEEDS.start}-{SEEDS.stop - 1}, shifted optimum\n")

    errors = {}
    print(f"{'problem':<15}{'method':<12}{'median':>11}{'best':>11}{'worst':>11}{'solved':>8}")
    for name, m in CASES:
        for label in METHODS:
            e = np.array([run(name, m, label, seed) for seed in SEEDS])
            assert e[0] == run(name, m, label, SEEDS[0]), "not reproducible"
            errors[name, m, label] = e
            print(
                f"{name + ' ' + str(m) + 'D':<15}{label:<12}{np.median(e):>11.3e}"
                f"{e.min():>11.3e}{e.max():>11.3e}{np.sum(e <= kma.SOLVED):>5}/{len(e)}"
            )

    with open(RAW, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["function", "dimensions", "method", "seed", "error"])
        for (name, m, label), e in errors.items():
            writer.writerows([name, m, label, s, repr(float(v))] for s, v in zip(SEEDS, e))

    # Each pair asks: is the first method better than the second?
    pairs = [(f"{v} 0.1", f"{v} 0.5") for v in VARIANTS]
    pairs += [(f"{v} {a}", "random") for a in (0.1, 0.5) for v in VARIANTS]
    pairs += [("author 0.1", "paper 0.1")]
    tests = [(first, second, case) for first, second in pairs for case in CASES]
    p = holm([
        mannwhitneyu(errors[*case, first], errors[*case, second], alternative="two-sided").pvalue
        for first, second, case in tests
    ])

    better = {}
    print(f"\nRank-sum tests, Holm-adjusted over all {len(tests)}. Ratio = median(second) / median(first)")
    for (first, second, case), p_adjusted in zip(tests, p):
        ratio = np.median(errors[*case, second]) / np.median(errors[*case, first])
        better[first, second, case] = ratio > 1 and p_adjusted < SIGNIFICANCE
        outcome = "same" if p_adjusted >= SIGNIFICANCE else "better" if ratio > 1 else "worse"
        print(f"  {first:<11} vs {second:<10} {case[0]:<10}{case[1]:>3}D"
              f"{ratio:>10.2f}  p = {p_adjusted:<10.2g}{outcome}")

    def count(first, second):
        return sum(better[first, second, case] for case in CASES)

    def author_better(name):
        return [better["author 0.1", "paper 0.1", (name, m)] for m in (2, 10)]

    verdicts = {
        "B1": all(count(f"{v} 0.1", f"{v} 0.5") >= 3 for v in VARIANTS),
        "B2": all(count(f"{v} 0.1", "random") >= 3 for v in VARIANTS),
        "B3": all(count(f"{v} 0.5", "random") < 3 for v in VARIANTS),
        "B4": all(author_better("Rastrigin")) and not any(author_better("Sphere")),
    }
    print("\nProblems (of 4) where the first method is better:")
    for first, second in pairs:
        print(f"  {first} vs {second}: {count(first, second)}")
    for label, passed in verdicts.items():
        print(f"{label}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
