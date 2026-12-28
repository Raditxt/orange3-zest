"""Pass criterion 2 of ADR 0005: maximum pixel difference 0 on 20 real images per dataset.
Local only: set ZEST_CLAHE_DATA (see evidence/clahe/README.md)."""
import os

import pytest

from clahe_real import DATASETS, SAMPLE, VARIABLE, compare, dataset_folder


@pytest.mark.skipif(not os.environ.get(VARIABLE),
                    reason=f"{VARIABLE} is not set; the images are not in the repo")
@pytest.mark.parametrize("dataset", DATASETS)
def test_equals_opencv(dataset):
    assert dataset_folder(dataset), f"{DATASETS[dataset]} not found in {VARIABLE}"
    result = compare(dataset)
    assert result.images == SAMPLE
    assert (result.max_diff_gray, result.max_diff_clahe) == (0, 0)
