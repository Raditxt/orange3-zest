"""GUI evidence: Orange PCA widget output vs Zest PCA output saved from the GUI.

For each setting, compare the files in evidence/pca/:
  heart_pca_<setting>_scores.pkl      vs heart_zestpca_<setting>_scores.pkl      (Save Data)
  heart_pca_<setting>_components.npy  vs heart_zestpca_<setting>_components.npy  (Python Script)
The heart_pca_* reference is the Orange PCA GUI evidence of 20 Nov 2026 (same settings). Compared
with compare() (test rules in docs/orange-pca-internals.md, rtol=1e-5 atol=1e-8).

Run from the repo root with Orange's bundled Python:
    python evidence/pca/compare_zest_gui.py
Exits 0 if all are identical within the spec tolerance, 1 if any differ or are missing.
"""
import sys
from pathlib import Path

import numpy as np
from Orange.data import Table

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from pca_compare import compare, zero_variance_count  # noqa: E402

EVIDENCE = ROOT / "evidence" / "pca"
DATA, DATASET = "heart", "heart_disease"
SETTINGS = ["norm-on_25pc"]


def load(widget, setting):
    stem = f"{DATA}_{widget}_{setting}"
    scores = Table(str(EVIDENCE / f"{stem}_scores.pkl")).X
    comps = np.load(EVIDENCE / f"{stem}_components.npy")
    return comps, scores


def main():
    n_null = zero_variance_count(Table(DATASET))
    ok = True
    for setting in SETTINGS:
        try:
            ref_c, ref_s = load("pca", setting)
            got_c, got_s = load("zestpca", setting)
        except FileNotFoundError as err:
            print(f"[{setting}] FILE MISSING: {err.filename}")
            ok = False
            continue
        if ref_c.shape != got_c.shape or ref_s.shape != got_s.shape:
            print(f"[{setting}] SHAPES DIFFER: components {ref_c.shape} vs {got_c.shape}, "
                  f"scores {ref_s.shape} vs {got_s.shape}")
            ok = False
            continue
        rows = compare(ref_c, ref_s, got_c, got_s, n_null)
        bad = [r for r in rows if not r["allclose"]]
        worst = max(r["max_diff"] for r in rows)
        status = "IDENTICAL" if not bad else "DIFFERENT"
        print(f"[{setting}] {status}: components {ref_c.shape}, scores {ref_s.shape}, "
              f"max difference {worst:.3g}")
        for r in bad:
            print(f"    {r['kind']} PC{r['pc']}: max {r['max_diff']:.3g}")
        ok = ok and not bad
    print("ALL IDENTICAL within the spec tolerance" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
