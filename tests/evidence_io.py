"""Read the Orange 3.40.0 GUI evidence in evidence/pca/ (see evidence/pca/README.md)."""
import csv
from pathlib import Path

import numpy as np
from Orange.data import Table

EVIDENCE = Path(__file__).resolve().parent.parent / "evidence" / "pca"


def _read_csv(name):
    """Header + rows. Save Data writes the CSV without type annotation rows."""
    with open(EVIDENCE / name, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def read_scores_csv(name):
    """Columns PC1..PCk from the Transformed Data output; the class column is dropped."""
    header, rows = _read_csv(name)
    cols = [j for j, h in enumerate(header) if h.startswith("PC")]
    return np.array([[float(r[j]) for j in cols] for r in rows])


def read_components_csv(name):
    """(PC x feature loadings, variance ratio per PC) from the Components output.
    The `components` column (PC names) is dropped; `variance` = explained_variance_ratio_."""
    header, rows = _read_csv(name)
    assert header[:2] == ["components", "variance"], header[:2]
    loadings = np.array([[float(v) for v in r[2:]] for r in rows])
    ratio = np.array([float(r[1]) for r in rows])
    return loadings, ratio


def read_scores_pkl(name):
    """X of the Table pickled by Save Data (the Transformed Data output)."""
    return Table(str(EVIDENCE / name)).X


def read_components_npy(name):
    """components_ (k x p) written by Python Script: np.save(..., in_data.X)."""
    return np.load(EVIDENCE / name)
