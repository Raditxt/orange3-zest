# Evidence: Zest CLAHE vs OpenCV on real images

Pass criterion 2 of [ADR 0005](../../docs/adr/0005-zest-clahe-widget.md): maximum pixel
difference 0 on at least 20 images per dataset, at the default settings (clip limit 2.0,
grid 8 × 8). **Result: passed**, recorded on 28 Dec 2026
([`real_images.csv`](real_images.csv)):

| Dataset | Images | Size not divisible by 8 × 8 | Max. difference, grayscale | Max. difference, CLAHE |
|---|---|---|---|---|
| Kvasir v2 | 20 | 0 | 0 | 0 |
| APTOS 2019 | 20 | 15 | 0 | 0 |
| DDR | 20 | 17 | 0 | 0 |
| Messidor-2 | 20 | 20 | 0 | 0 |

The third column counts the images that need OpenCV's padding rule (ADR 0005, section 2).

The same comparison on images that were not resized
([`original_images.csv`](original_images.csv)), also at the default settings:

| Dataset | Images | Largest image | Size not divisible by 8 × 8 | Max. difference, grayscale | Max. difference, CLAHE |
|---|---|---|---|---|---|
| Kvasir v2 | 5 | 720 × 576 | 0 | 0 | 0 |
| APTOS 2019 | 5 | 3216 × 2136 | 4 | 0 | 0 |
| DDR | 5 | 1380 × 1382 | 1 | 0 | 0 |
| Messidor-2 | 5 | 512 × 512 | 0 | 0 | 0 |
| DDR, MPO files | 10 | 2992 × 2000 | 0 | 0 | 0 |

The Messidor-2 files are 512 × 512 as downloaded: the Kaggle copy was already preprocessed, so
this row does not cover the camera's resolution.

MPO files are JPEG files with more than one picture, of which the first is used; 119 of the
12,524 original DDR files are MPO. For these 10 files reading was compared too: `read_rgb` and
`cv2.imread` give the same pixels (maximum difference 0).

## Settings tested

| Images | Clip limits | Grids (columns × rows) | Where |
|---|---|---|---|
| Real, both tables above | 2.0 | 8 × 8 | `tests/test_clahe_real_images.py`, local only |
| 9 synthetic, 1 × 1 to 323 × 241 pixels | 0, 0.5, 1, 2, 3.7, 40 | 8 × 8, 1 × 1, 3 × 5, 16 × 32, 64 × 64 | `tests/test_zestcore_clahe.py`, also in CI: all 270 combinations, maximum difference 0 |

Other settings have not been compared on real images.

- Reference: OpenCV 5.1.0 (`opencv-python-headless` 5.1.0.95), `cv2.cvtColor` and
  `cv2.createCLAHE`.
- Environment: Orange's bundled Python 3.12.12, NumPy 2.1.3, Pillow 12.0.0.
- Both implementations get the same pixels, decoded by the add-on, so the comparison does
  not depend on the JPEG decoder.
- Sample: 20 images per dataset (5 for the images that were not resized, 10 for the MPO
  files), drawn at random with seed 0. The Kvasir images come from the subset of 50 images per class. The APTOS, DDR and Messidor-2 images are the cropped
  copies of at most 512 pixels from the [experiment](../../experiments/README.md); the second
  table uses the downloaded files.

This shows that the pixels are identical. It does not show that CLAHE improves
classification.

## Running it again

The images are not in the repo. `ZEST_CLAHE_DATA` lists one or more folders, separated by
`;` on Windows, that together contain `kvasir-mini`, `aptos512/asli`, `ddr512/asli` and
`messidor512/asli`, and for the images that were not resized `kvasir-dataset-v2`, `aptos-raw`,
`ddr-raw` and `messidor-raw` (the test skips those that are missing):

```powershell
$env:ZEST_CLAHE_DATA = "C:\path\to\clahe-data"
python -m pytest tests/test_clahe_real_images.py -q
python evidence/clahe/compare_real_images.py
```

Without the variable the test is skipped, as in CI.

## GUI evidence

Tested by hand in Orange 3.40.0 on 28 Dec 2026 with original APTOS 2019 photos (not resized),
clip limit 2.0 and grid 8 × 8. Workflow: [`clahe_gui.ows`](clahe_gui.ows), Import Images →
Zest CLAHE → Image Viewer, with a second Image Viewer on the input ("Sebelum" = before,
"Sesudah" = after).

| Test | Input rows | Output rows | PNG files written | Message | Screenshot |
|---|---|---|---|---|---|
| Normal run, 2 class folders | 10 | 10 | 10, class subfolders kept | none | [`gui_success.png`](gui_success.png) |
| One file deleted after the import | 10 | 9 | 9, in a new folder ending in `_2`; the first folder still has 10 | warning that names the skipped file | [`gui_warning_skipped.png`](gui_warning_skipped.png) |
| Cancel during the run, first time | 100 | no output | 21 | warning that names the incomplete folder | [`gui_cancelled.png`](gui_cancelled.png) (one of the two cancelled runs) |
| Cancel during the run, second time | 100 | no output | 16 | same warning | see above |

No `.tmp` files were left after the cancelled runs.

- The gray boxes in the screenshots were added afterwards to hide local folder paths. They
  are not part of the widget.
- The folder in `clahe_gui.ows` is a placeholder (`C:/path/to/clahe-data/aptos-gui-test`):
  select your own folder in Import Images, then press Apply in Zest CLAHE.
- The photos and the resulting PNG files are not in the repo.
- These runs check the widget's behaviour. The pixels are compared in the tables at the top.

Not tested in the GUI, only by automated tests (`tests/test_owzestclahe.py`): Cancel before
any image is finished, and closing Orange during a run (the test calls `onDeleteWidget`, as
Orange does when it closes).
