"""Pass criterion 2 of ADR 0005: maximum pixel difference 0 on 20 real images per dataset,
and on 5 images per dataset that were not resized.
Local only: set ZEST_CLAHE_DATA (see evidence/clahe/README.md)."""
import os

import pytest

from clahe_real import (
    DATASETS, ORIGINALS, SAMPLE, SAMPLE_MPO, SAMPLE_ORIGINALS, VARIABLE, compare, compare_mpo,
    dataset_folder)


pytestmark = pytest.mark.skipif(
    not os.environ.get(VARIABLE),
    reason=f"{VARIABLE} is not set; the images are not in the repo")


@pytest.mark.parametrize("dataset", DATASETS)
def test_equals_opencv(dataset):
    assert dataset_folder(DATASETS[dataset]), f"{DATASETS[dataset]} not found in {VARIABLE}"
    result = compare(dataset)
    assert result.images == SAMPLE
    assert (result.max_diff_gray, result.max_diff_clahe) == (0, 0)


@pytest.mark.parametrize("dataset", ORIGINALS)
def test_equals_opencv_at_original_size(dataset):
    if dataset_folder(ORIGINALS[dataset]) is None:
        pytest.skip(f"{ORIGINALS[dataset]} not found in {VARIABLE}")
    result = compare(dataset, ORIGINALS, SAMPLE_ORIGINALS)
    assert result.images == SAMPLE_ORIGINALS
    assert (result.max_diff_gray, result.max_diff_clahe) == (0, 0)


def test_mpo_files_equal_opencv():
    """Reading as well: the first picture, as cv2.imread reads it."""
    if dataset_folder(ORIGINALS["DDR"]) is None:
        pytest.skip(f"{ORIGINALS['DDR']} not found in {VARIABLE}")
    result, read_diff = compare_mpo()
    assert result.images == SAMPLE_MPO
    assert (read_diff, result.max_diff_gray, result.max_diff_clahe) == (0, 0, 0)
