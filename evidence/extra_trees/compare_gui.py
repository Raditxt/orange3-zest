"""GUI evidence for claim 3c: Test and Score Results saved from the GUI vs the script.

For each dataset whose .pkl is in evidence/extra_trees/:
  - print CA and AUC per learner, recomputed from the .pkl (must match the Test and
    Score table in the screenshot);
  - rerun the same cross-validation from the script (tests/extra_trees_evidence.py) and compare the
    probabilities per test row (np.allclose rtol=1e-5 atol=1e-8) and the predictions.

Run from the repo root with Orange's bundled Python:
    python evidence/extra_trees/compare_gui.py
Exits 0 if all datasets are present and identical, 1 if any differ or are missing.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
import extra_trees_evidence as ev  # noqa: E402
from datasets import load_table  # noqa: E402


def main():
    ok = True
    for data, dataset in ev.DATASETS.items():
        try:
            gui = ev.load_gui_results(data)
        except FileNotFoundError as err:
            print(f"[{data}] FILE MISSING: {Path(err.filename).name}")
            ok = False
            continue
        print(f"[{data}] {len(gui.actual)} rows, 10-fold stratified")
        for name, (ca, auc) in ev.scores(gui).items():
            print(f"    {name:<17} CA {ca:.3f}  AUC {auc:.3f}")
        rows = ev.compare(gui, ev.rerun(load_table(dataset)))
        for r in rows:
            same = r["allclose"] and r["same_predictions"]
            print(f"    script vs GUI {r['learner']:<17} "
                  f"{'IDENTICAL' if same else 'DIFFERENT'}, max difference {r['max_diff']:.3g}")
            ok = ok and same
    print("ALL IDENTICAL" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
