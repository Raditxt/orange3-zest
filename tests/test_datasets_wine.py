"""tests/data/wine.tab adalah salinan persis sklearn load_wine (ADR 0004, 3b)."""
import numpy as np
from sklearn.datasets import load_wine

from datasets import load_table


def test_wine_tab_sama_persis_dengan_load_wine():
    ref = load_wine()
    table = load_table("wine")
    np.testing.assert_array_equal(table.X, ref.data)
    np.testing.assert_array_equal(table.Y, ref.target)
    assert [a.name for a in table.domain.attributes] == ref.feature_names
    assert table.domain.class_var.values == tuple(ref.target_names)
    np.testing.assert_array_equal(np.bincount(table.Y.astype(int)), [59, 71, 48])
