"""zestcore.clahe vs OpenCV (ADR 0005). Pass criterion: maximum pixel difference 0.

cv2 is imported directly, so a missing package fails here instead of skipping."""
import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from zestcore import clahe as module
from zestcore.clahe import clahe, to_gray

CLIPS = (0.0, 0.5, 1.0, 2.0, 3.7, 40.0)
GRIDS = ((8, 8), (1, 1), (3, 5), (16, 32), (64, 64))  # (columns, rows)


def synthetic_images():
    rng = np.random.default_rng(0)
    rows, cols = np.mgrid[0:240, 0:320]
    gradient = ((rows + cols) % 256).astype(np.uint8)
    return {
        "gradient_240x320": gradient,  # divisible by 8 x 8
        "dark_240x320": (gradient // 4 + rng.integers(0, 20, gradient.shape)).astype(np.uint8),
        "constant_64x64": np.full((64, 64), 77, np.uint8),
        "random_241x323": rng.integers(0, 256, (241, 323), dtype=np.uint8),
        "random_240x323": rng.integers(0, 256, (240, 323), dtype=np.uint8),  # one side divisible
        "random_241x320": rng.integers(0, 256, (241, 320), dtype=np.uint8),
        "random_5x100": rng.integers(0, 256, (5, 100), dtype=np.uint8),
        "random_3x3": rng.integers(0, 256, (3, 3), dtype=np.uint8),
        "random_1x1": rng.integers(0, 256, (1, 1), dtype=np.uint8),
    }


IMAGES = synthetic_images()


def max_diff(a, b):
    assert a.shape == b.shape
    return int(np.abs(a.astype(int) - b.astype(int)).max())


@pytest.mark.parametrize("name", IMAGES)
@pytest.mark.parametrize("grid", GRIDS, ids=str)
@pytest.mark.parametrize("clip", CLIPS)
def test_clahe_equals_opencv(name, grid, clip):
    image = IMAGES[name]
    original = image.copy()
    got = clahe(image, clip, grid)
    assert got.dtype == np.uint8
    assert max_diff(got, cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(image)) == 0
    np.testing.assert_array_equal(image, original)  # the input is not modified


def test_defaults_are_those_of_the_experiment():
    image = IMAGES["dark_240x320"]
    np.testing.assert_array_equal(clahe(image), clahe(image, 2.0, (8, 8)))


def test_both_axes_are_padded_when_one_is_not_divisible():
    """OpenCV's behaviour that looks like a bug (ADR 0005, section 2). Padding only the
    axis that needs it gives a different image, so this test guards the deliberate choice."""
    image = IMAGES["random_240x323"]
    only_width = np.pad(image, ((0, 0), (0, 8 - 323 % 8)), mode="reflect")
    ref = cv2.createCLAHE(2.0, (8, 8)).apply(image)
    assert max_diff(clahe(image), ref) == 0
    assert max_diff(clahe(only_width)[:, :323], ref) > 0


def test_gray_equals_opencv_on_all_colours():
    """All 256^3 colours, one red level at a time to keep memory low."""
    green, blue = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    worst = 0
    for red in range(256):
        rgb = np.stack([np.full_like(green, red), green, blue], axis=-1).astype(np.uint8)
        worst = max(worst, max_diff(to_gray(rgb), cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))
    assert worst == 0


def test_gray_uses_rgb_order():
    assert to_gray(np.array([[[255, 0, 0]]], np.uint8))[0, 0] == 76  # red, not blue (29)


def test_gray_image_is_unchanged():
    levels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    np.testing.assert_array_equal(to_gray(np.stack([levels] * 3, axis=-1)), levels)


@pytest.mark.parametrize("image", [
    np.zeros((4, 4), np.uint16), np.zeros((4, 4), float), np.zeros((4, 4, 3), np.uint8),
    np.zeros((0, 4), np.uint8)], ids=["uint16", "float", "3-D", "empty"])
def test_clahe_rejects_other_input(image):
    with pytest.raises(ValueError):
        clahe(image)


@pytest.mark.parametrize("clip, grid", [(-1, (8, 8)), (np.nan, (8, 8)), (2, (0, 8)), (2, (8, 0))])
def test_clahe_rejects_bad_settings(clip, grid):
    with pytest.raises(ValueError):
        clahe(np.zeros((4, 4), np.uint8), clip, grid)


@pytest.mark.parametrize("image", [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 4), np.uint8),
                                   np.zeros((4, 4, 3), np.uint16)])
def test_gray_rejects_other_input(image):
    with pytest.raises(ValueError):
        to_gray(image)


def test_core_imports_only_numpy():
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported == {"numpy"}
