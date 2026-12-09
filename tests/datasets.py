"""Dataset uji: bawaan Orange, atau bank-full (UCI) dari luar repo."""
import os
from pathlib import Path

import pytest
from Orange.data import Domain, Table

# bank-full tidak disimpan di repo (docs/orange-pca-internals.md, batas cakupan);
# default = salinan di repo magang-datamining, bisa diganti lewat env ZEST_BANK_FULL.
BANK_FULL = Path(os.environ.get(
    "ZEST_BANK_FULL",
    Path(__file__).resolve().parents[2] / "magang-datamining" / "datasets" / "bank-full.csv"))

# wine dari sklearn.datasets.load_wine (178 x 13, kelas 59/71/48), disimpan sekali ke
# tests/data/wine.tab dengan float repr Python supaya X persis sama (ADR 0004, 3b).
# Orange 3.40.0 tidak punya dataset bawaan "wine" (Table("wine") -> file not found).
WINE = Path(__file__).resolve().parent / "data" / "wine.tab"


def load_table(name):
    """Dataset bawaan Orange, "wine" dari WINE, atau "bank-full" dari BANK_FULL
    dengan `y` sebagai kelas (target tidak ikut PCA). Skip bila file bank-full tidak
    ada."""
    if name == "wine":
        return Table(str(WINE))
    if name != "bank-full":
        return Table(name)
    if not BANK_FULL.exists():
        pytest.skip(f"bank-full tidak ditemukan: {BANK_FULL}")
    raw = Table(str(BANK_FULL))
    y = raw.domain["y"]
    return raw.transform(Domain([a for a in raw.domain.attributes if a is not y], y))


def sparse_flagged(table):
    """Salinan dengan X tetap dense, tetapi semua atribut berflag sparse=True
    (Continuize membuat X-nya sparse)."""
    attrs = [var.copy() for var in table.domain.attributes]
    for var in attrs:
        var.sparse = True
    domain = Domain(attrs, table.domain.class_vars)
    return Table.from_numpy(domain, table.X, table.Y)
