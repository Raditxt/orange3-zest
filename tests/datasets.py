"""Test datasets: built into Orange, or bank-full (UCI) from outside the repo."""
import os
from pathlib import Path

import pytest
from Orange.data import Domain, Table

# bank-full is not stored in the repo (docs/orange-pca-internals.md, scope limits);
# default = the copy in the magang-datamining repo, override with env ZEST_BANK_FULL.
BANK_FULL = Path(os.environ.get(
    "ZEST_BANK_FULL",
    Path(__file__).resolve().parents[2] / "magang-datamining" / "datasets" / "bank-full.csv"))

# wine from sklearn.datasets.load_wine (178 x 13, classes 59/71/48), saved once to
# tests/data/wine.tab with Python float repr so X is exactly the same (ADR 0004, claim 3b).
# Orange 3.40.0 has no built-in "wine" dataset (Table("wine") -> file not found).
WINE = Path(__file__).resolve().parent / "data" / "wine.tab"


def load_table(name):
    """A dataset built into Orange, "wine" from WINE, or "bank-full" from BANK_FULL
    with `y` as the class (the target is left out of PCA). Skips if the bank-full file
    is missing."""
    if name == "wine":
        return Table(str(WINE))
    if name != "bank-full":
        return Table(name)
    if not BANK_FULL.exists():
        pytest.skip(f"bank-full not found: {BANK_FULL}")
    raw = Table(str(BANK_FULL))
    y = raw.domain["y"]
    return raw.transform(Domain([a for a in raw.domain.attributes if a is not y], y))


def sparse_flagged(table):
    """A copy whose X stays dense while every attribute is flagged sparse=True
    (Continuize makes its X sparse)."""
    attrs = [var.copy() for var in table.domain.attributes]
    for var in attrs:
        var.sparse = True
    domain = Domain(attrs, table.domain.class_vars)
    return Table.from_numpy(domain, table.X, table.Y)
