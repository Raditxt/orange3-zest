# GUI evidence: Zest Extra Trees vs Orange Tree and Random Forest (3c)

Claim 3c of [ADR 0004](../../docs/adr/0004-keluarga-extdt-pohon-dasar-numpy.md): how
Zest Extra Trees performs next to Orange's Tree and Random Forest in Test and Score.
This is a usefulness check, not a correctness claim; correctness is 3a (tests) and 3b
(`experiments/`).

Recorded with Orange 3.40.0 (Python 3.12.12, NumPy 2.1.3, scikit-learn 1.5.2) on
Windows 11, the same environment as [`evidence/pca/`](../pca/README.md).

## Workflow

One workflow per dataset, same shape (`<data>_et_3c_workflow.png`):

File → Zest Extra Trees, Tree, Random Forest, Random Forest 100 → Test and Score →
Python Script

| Dataset | File | Rows × attributes | Class |
|---|---|---|---|
| iris | `iris.tab` (built-in) | 150 × 4 | 3 classes |
| wine | `tests/data/wine.tab` (copy of scikit-learn's `load_wine`) | 178 × 13 | 3 classes |
| heart | `heart_disease.tab` (built-in) | 303 × 13 | `diameter narrowing`, 2 classes (164:139) |

bank-full is left out. Zest Extra Trees grows about one tree per 9 s on data that size,
so 10 folds × 100 trees would take hours in the GUI. It can be added once the tree is
faster.

## Settings

| Widget | Setting | Value |
|---|---|---|
| Zest Extra Trees | all | defaults: 100 trees, K = √p rounded, do not split subsets smaller than 2, split score from the paper |
| Tree | all | defaults: binary trees, min. 2 instances in leaves, do not split subsets smaller than 5, max. depth 100, stop when majority reaches 95% |
| Random Forest | Replicable training | **ON** (changed from the default) |
| Random Forest | other | defaults: 10 trees, do not split subsets smaller than 5 |
| Random Forest 100 | node title | renamed from "Random Forest (1)" |
| Random Forest 100 | Number of trees | **100** |
| Random Forest 100 | other | as Random Forest, Replicable training ON |
| Test and Score | Cross validation | **10 folds** (changed from the default 5), Stratified ON |

No learner has a preprocessor attached, so each uses its own defaults. Zest Extra Trees
and both Random Forests run `HasClass`, `Continuize`, `RemoveNaNColumns`, `SklImpute`
(the `SklLearner` default list). Tree has no preprocessors and handles discrete
attributes and missing values itself.

Results do not change between runs:

- Test and Score splits with `random_state=42`, fixed in the widget code, not a GUI
  setting.
- The Zest Extra Trees widget has no seed control; the learner's default
  `random_state=0` is always used.
- Tree is deterministic.
- Replicable training gives both Random Forests `random_state=0`.

Random Forest keeps Orange's default of 10 trees, which is what a user gets without
changing anything. Zest Extra Trees uses 100, the default in Geurts et al. (2006).
Random Forest 100 is added so the comparison also covers an ensemble of the same size.

## Saving the results

Test and Score's **Evaluation Results** output goes to the **Object** input of Python
Script, which pickles it:

```python
import pickle
from pathlib import Path

import orangecontrib.zest

DATA = "iris"  # iris, wine or heart

repo = Path(orangecontrib.zest.__file__).resolve().parents[2]
out = repo / "evidence" / "extra_trees" / f"{DATA}_et_3c_results.pkl"
with open(out, "wb") as f:
    pickle.dump(in_object, f)
print(out.name, in_object.learner_names, in_object.probabilities.shape)
```

The repo folder is found through the installed add-on (`pip install -e .`), so the
script has no machine-specific path.

The pickled object is the `Results` Test and Score builds by merging one `Results` per
learner. That merged object has `score_by_folds=True`, while the table in the widget
scores each learner's own `Results` with `score_by_folds=False` (AUC over all test rows
at once, not averaged per fold). `tests/extra_trees_evidence.py` sets it back to
`False` before scoring, so the numbers match the table.

## Checking

```
python evidence/extra_trees/compare_gui.py
```

For each dataset it prints CA and AUC per learner, computed from the `.pkl`, and reruns
the same cross-validation from a script (`tests/extra_trees_evidence.py`) to check that
the GUI probabilities match (`np.allclose`, rtol=1e-5, atol=1e-8) and the predictions
are equal. `tests/test_evidence_extra_trees.py` does the same in the test suite, and
also checks that the script's learners have the same parameters as the ones the widgets
create.

## Results

10-fold stratified cross-validation, scores from the `.pkl` (same as the Test and Score
tables). For every dataset and learner the GUI probabilities equal the script rerun,
maximum difference 0.

| CA / AUC | Zest Extra Trees | Tree | Random Forest | Random Forest 100 |
|---|---|---|---|---|
| iris | 0.947 / 0.995 | 0.933 / 0.963 | 0.947 / 0.988 | 0.953 / 0.994 |
| wine | 0.989 / 1.000 | 0.944 / 0.954 | 0.966 / 0.998 | 0.989 / 1.000 |
| heart | 0.809 / 0.882 | 0.746 / 0.708 | 0.795 / 0.893 | 0.815 / 0.907 |

Zest Extra Trees scores well above Tree on all three datasets. Against Random Forest
with Orange's default 10 trees it has equal or higher CA and higher AUC except on heart,
where its AUC is 0.011 lower. Against Random Forest with 100 trees it is level on wine,
close on iris, and lower on heart (CA 0.006, AUC 0.025). These are single runs on small
datasets with no repetitions or significance test, so they show that Zest Extra Trees
is usable next to Orange's tree models, not that one is better.

## Files

| File | Contents |
|---|---|
| `<data>_et_3c.ows` | workflow with widget settings |
| `<data>_et_3c_results.pkl` | Test and Score Evaluation Results (Orange `Results`) |
| `<data>_et_3c_workflow.png` | workflow canvas |
| `<data>_et_3c_testscore.png` | Test and Score window |

| `compare_gui.py` | prints the scores and compares the `.pkl` with the script rerun |

Two edits were made to the `.ows` files after recording, both outside the widgets'
model settings:

- The File widget's list of recent files was cut to the dataset used, stored relative
  to the Orange datasets folder (iris, heart) or to the workflow folder (wine,
  `../../tests/data/wine.tab`). The recorded list held absolute paths of the recording
  machine and of other datasets.
- In `iris_et_3c.ows` the Python Script node had kept Orange's template script, because
  the workflow was saved before the editor text was stored. It was replaced with the
  script above (`DATA = "iris"`), which is the one that wrote `iris_et_3c_results.pkl`.
