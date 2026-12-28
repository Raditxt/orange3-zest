"""Zest CLAHE vs OpenCV on real images (ADR 0005, pass criterion 2). Used by the test and by
evidence/clahe/compare_real_images.py. The images are not in the repo."""
import os
import random
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from orangecontrib.zest.clahe import read_rgb
from zestcore.clahe import clahe, to_gray

# Folder names as in the experiment (experiments/README.md)
DATASETS = {"Kvasir v2": "kvasir-mini", "APTOS 2019": "aptos512/asli", "DDR": "ddr512/asli",
            "Messidor-2": "messidor512/asli"}
# The downloaded files, not resized by us. The Messidor-2 copy on Kaggle is 512 x 512 itself.
ORIGINALS = {"Kvasir v2": "kvasir-dataset-v2", "APTOS 2019": "aptos-raw", "DDR": "ddr-raw",
             "Messidor-2": "messidor-raw"}
VARIABLE = "ZEST_CLAHE_DATA"
SAMPLE, SAMPLE_ORIGINALS, SEED = 20, 5, 0


class Comparison(NamedTuple):
    dataset: str
    images: int
    not_divisible: int  # images whose size is not divisible by 8 x 8, so they are padded
    max_diff_gray: int
    max_diff_clahe: int
    largest: str  # width x height of the largest image in the sample


def dataset_folder(name):
    """The folder with this name in one of the folders in ZEST_CLAHE_DATA (separated by ; on
    Windows), or None."""
    roots = [Path(r) for r in os.environ.get(VARIABLE, "").split(os.pathsep) if r]
    return next((r / name for r in roots if (r / name).is_dir()), None)


def compare(dataset, folders=DATASETS, size=SAMPLE):
    """Both implementations get the same decoded pixels, at the default settings."""
    files = sorted(p for p in dataset_folder(folders[dataset]).rglob("*")
                   if p.suffix.lower() in (".png", ".jpg"))
    sample = random.Random(SEED).sample(files, size)
    padded = gray_diff = clahe_diff = 0
    largest = (0, 0)
    for path in sample:
        rgb = read_rgb(path)
        gray, ref = to_gray(rgb), cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray_diff = max(gray_diff, _max_diff(gray, ref))
        ref = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(ref)
        clahe_diff = max(clahe_diff, _max_diff(clahe(gray), ref))
        padded += any(side % 8 for side in gray.shape)
        largest = max(largest, gray.shape, key=lambda shape: shape[0] * shape[1])
    return Comparison(dataset, len(sample), padded, gray_diff, clahe_diff,
                      f"{largest[1]}x{largest[0]}")


def _max_diff(a, b):
    return int(np.abs(a.astype(int) - b.astype(int)).max())
