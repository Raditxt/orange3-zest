# Experiments

- `extra_trees_3b.py`: Zest Extra Trees vs scikit-learn, claim 3b of
  [ADR 0004](../docs/adr/0004-keluarga-extdt-pohon-dasar-numpy.md). Results in
  `results/3b_*`.
- `kma_prototype.py`, `kma_radius.py`, `kma_random_baseline.py`: throwaway prototypes, phase 1
  of the Komodo Mlipir Algorithm (KMA) and random search on test functions. Raw data in
  `results/kma_radius_raw.csv` and `results/kma_random_baseline_raw.csv`.
  `results/kma_octave_raw.csv` comes from the author's own MATLAB code, which is not in the
  repo.
- `kma_tuner_prototype.py`: throwaway prototype, KMA phase 1 for tuning C and gamma of the
  SVM, against random search, a grid and the default SVM. Raw data in
  `results/kma_tuner_raw.csv`. Sonar and Ionosphere are not in the repo; the script reads
  them from `kma-tuner-data/` next to the repo folder. Rules, data sources and results of all
  KMA scripts: [`docs/research/komodo-mlipir.md`](../docs/research/komodo-mlipir.md).
- `ber_prototype.py`: throwaway prototype, our reading of Al-Biruni Earth Radius against
  random search. Rules and results in
  [`docs/research/al-biruni.md`](../docs/research/al-biruni.md), raw data in
  `results/ber_raw.csv`, and in `results/ber_c_raw.csv` for the post hoc version BER-C.
- `ber_feature_selection.py`: throwaway prototype, the same BER for choosing columns on six
  UCI datasets, against random search, Orange's Rank and all columns. Rules, data sources
  and results in
  [`docs/research/al-biruni-feature-selection.md`](../docs/research/al-biruni-feature-selection.md),
  raw data in `results/ber_fs_raw.csv`. The datasets are not in the repo; set `BER_DATA` to
  the folder that holds them (layout in section 9.8 of that note).
- `ber_fs_posthoc.py`: post hoc numbers from the same raw data: SPECT with scikit-learn's
  handling of equal distances, fitness reached and clipped positions.
- `clahe_*`: contrast enhancement with CLAHE before image classification, described below.

## CLAHE

Does CLAHE, or plain histogram equalization (HE), change classification accuracy on
retinal images compared with the original images? Results:
[`results/clahe_summary.md`](results/clahe_summary.md) (also as CSV).

**The experiment results use OpenCV's `cv2.createCLAHE`**, called from the Python Script
widget (`clahe_orange_script.py`), not the NumPy prototype. The prototype
(`clahe_numpy_prototype.py`) gives output identical to OpenCV 5.1.0 (maximum pixel
difference 0) on 36 combinations of synthetic grayscale input: 3 images × 4 clip limits ×
3 tile grids. It has not been compared on the dataset images.

### Setup

- Images: black borders cropped, longest side reduced to 512 pixels, saved as PNG (APTOS
  2019, DDR, Messidor-2).
- Enhancement: L channel of LAB; CLAHE with clip limit 2.0 and an 8 × 8 tile grid.
- Classification: SqueezeNet embedding, Logistic Regression (ridge, C=1), stratified
  10-fold cross-validation, `random_state=42`.
- 5 classes: the original grades. 2 classes: grade 0 vs grades 1-4.

### Files

| File | Purpose |
|---|---|
| `clahe_numpy_prototype.py` | CLAHE in pure NumPy; run it to compare with OpenCV |
| `clahe_orange_script.py` | Python Script widget code: CLAHE or HE, plus image quality metrics |
| `clahe_prepare_aptos.py`, `clahe_prepare_ddr.py`, `clahe_prepare_messidor.py` | Crop, resize and sort the images into class folders |
| `clahe_significance.py` | Repeats the classification and writes the per-image answers |
| `clahe_summary.py` | Turns the per-image answers into the summary and McNemar tests |
| `clahe_kvasir.ows`, `clahe_aptos.ows`, `clahe_ddr.ows`, `clahe_messidor.ows` | Orange workflows |

The workflows need the Image Analytics add-on and `opencv-python-headless`. Their folder
paths are placeholders (`C:/path/to/clahe-data/...`): select your own folder in each
Import Images widget.

### Limitations

- The raw result table for Kvasir is not available, so no Kvasir numbers are reported
  here. Only the workflow is included; it uses a subset of 50 images per class.
- The per-image answers are not included, because their file names contain the class label.
- The p-values are not corrected for multiple comparisons.

### Data

The datasets are not stored in this repo.

| Dataset | Source |
|---|---|
| Kvasir v2 | <https://datasets.simula.no/kvasir/> |
| APTOS 2019 | <https://www.kaggle.com/c/aptos2019-blindness-detection> |
| DDR | Another copy on Kaggle, not the original release: <https://www.kaggle.com/datasets/mariaherrerot/ddrdataset>. The 12522 images listed in `DR_grading.csv` are used; 2 images not listed there are skipped. |
| Messidor-2 | Images and labels (`messidor_data.csv`) from another copy on Kaggle, not the original release: <https://www.kaggle.com/datasets/mariaherrerot/messidor2preprocess> (1744 images) |
