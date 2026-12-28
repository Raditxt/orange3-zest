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

- Reference: OpenCV 5.1.0 (`opencv-python-headless` 5.1.0.95), `cv2.cvtColor` and
  `cv2.createCLAHE`.
- Environment: Orange's bundled Python 3.12.12, NumPy 2.1.3, Pillow 12.0.0.
- Both implementations get the same pixels, decoded by the add-on, so the comparison does
  not depend on the JPEG decoder.
- Sample: 20 images per dataset, drawn at random with seed 0. The Kvasir images come from
  the subset of 50 images per class. The APTOS, DDR and Messidor-2 images are the cropped
  copies of at most 512 pixels from the [experiment](../../experiments/README.md), not the
  originals.

This shows that the pixels are identical. It does not show that CLAHE improves
classification.

## Running it again

The images are not in the repo. `ZEST_CLAHE_DATA` lists one or more folders, separated by
`;` on Windows, that together contain `kvasir-mini`, `aptos512/asli`, `ddr512/asli` and
`messidor512/asli`:

```powershell
$env:ZEST_CLAHE_DATA = "C:\path\to\clahe-data"
python -m pytest tests/test_clahe_real_images.py -q
python evidence/clahe/compare_real_images.py
```

Without the variable the test is skipped, as in CI.

## GUI evidence

Not recorded yet.
