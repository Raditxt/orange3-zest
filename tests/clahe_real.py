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
VARIABLE = "ZEST_CLAHE_DATA"
SAMPLE, SEED = 20, 0


class Comparison(NamedTuple):
    dataset: str
    images: int
    not_divisible: int  # images whose size is not divisible by 8 x 8, so they are padded
    max_diff_gray: int
    max_diff_clahe: int


def dataset_folder(dataset):
    """The dataset's folder in one of the folders in ZEST_CLAHE_DATA (separated by ; on
    Windows), or None."""
    roots = [Path(r) for r in os.environ.get(VARIABLE, "").split(os.pathsep) if r]
    return next((r / DATASETS[dataset] for r in roots if (r / DATASETS[dataset]).is_dir()), None)


def compare(dataset):
    """Both implementations get the same decoded pixels, at the default settings."""
    files = sorted(p for p in dataset_folder(dataset).rglob("*")
                   if p.suffix.lower() in (".png", ".jpg"))
    sample = random.Random(SEED).sample(files, SAMPLE)
    padded = gray_diff = clahe_diff = 0
    for path in sample:
        rgb = read_rgb(path)
        gray, ref = to_gray(rgb), cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray_diff = max(gray_diff, _max_diff(gray, ref))
        ref = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(ref)
        clahe_diff = max(clahe_diff, _max_diff(clahe(gray), ref))
        padded += any(side % 8 for side in gray.shape)
    return Comparison(dataset, len(sample), padded, gray_diff, clahe_diff)


def _max_diff(a, b):
    return int(np.abs(a.astype(int) - b.astype(int)).max())
