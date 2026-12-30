# Adding an algorithm to Zest

This guide describes how a new model is added to Orange3-Zest: where the code goes, how
errors reach the user, how the widget is registered, and what counts as proof that the
model is correct. Design decisions behind these rules are in [`docs/adr/`](adr/).

Zest PCA and Zest Extra Trees are the reference implementations. When this guide is
unclear, read their code: `zestcore/pca.py`, `orangecontrib/zest/pca.py`,
`orangecontrib/zest/widgets/owzestpca.py` for a projector, and the matching
`extra_trees` files for a learner.

## Adoption procedure

Follow these steps for every proposed algorithm. The linked sections hold the details.

| Step | Result | Continue or stop |
|---|---|---|
| 1. Check the proposal ([1](#1-scope), [2](#2-before-writing-code)) | The paper, the family, the use and the reference | Stop if there is no paper, or if there is neither a reference implementation nor a public dataset with published numbers. Exception: a metaheuristic with neither may still enter the spike, because its formulas are checked by hand and its usefulness against random search (as for Al-Biruni). |
| 2. Check existing code ([below](#if-code-already-exists)) | Its licence, and whether it is rewritten or only a reference | If the licence does not allow copying, continue from the paper. |
| 3. Try it out ([rules](#trying-it-out-procedure-step-3)) | A Python Script trial, or for a metaheuristic the [spike](#metaheuristic--optimization-evidence-rules-established-no-widget-yet) with its note | Trial: stop only if its result cannot be an Orange output. Spike: stop unless it passes its committed rules. |
| 4. Write the ADR ([2](#2-before-writing-code), [7](#7-proving-correctness)) | The adapter shape, the claim and the pass criterion | Continue when the ADR is accepted. |
| 5. Build the core ([3](#3-three-layers), [7](#7-proving-correctness), [8](#8-tests)) | `zestcore/<model>.py` with tests | Continue when the core part of the ADR's criterion is met. Parts that need the adapter or the GUI are checked in steps 6 and 7. |
| 6. Build the adapter and widget ([3](#3-three-layers) to [6](#6-registering-the-widget), [8](#8-tests)) | A widget in the Zest category | Continue when the adapter and widget tests pass and the adapter part of the criterion is met. |
| 7. Record GUI evidence ([7](#7-proving-correctness), [9](#9-definition-of-done)) | `evidence/<model>/` | Done when the GUI part of the criterion is met and every item in section 9 is checked. |

### Trying it out (procedure step 3)

You should run existing Python code in a Python Script widget before you build a widget. This
advice rests on one case, CLAHE, and the trial is not evidence for the widget. Skip the trial
if there is no Python code or if Orange already has the widget. If you skip it for another
reason, record the reason in the ADR. If the script does not run on Orange's bundled Python,
continue from the paper.

### If a criterion fails (procedure steps 5 to 7)

Fix any bug first. Then follow the ADR. If it sets no rule, use the default from
[ADR 0004](adr/0004-keluarga-extdt-pohon-dasar-numpy.md):

- **The cause is proven:** continue, and state the claim as it is, with the difference and its
  cause.
- **The cause is unknown, or the result is not informative:** stop until the supervisor has been
  told.

### If code already exists

- **Rewrite in NumPy** everything that goes into `zestcore/`. This follows from the two-layer
  rule in [`CLAUDE.md`](../CLAUDE.md). For example, [ADR 0004](adr/0004-keluarga-extdt-pohon-dasar-numpy.md)
  rejected wrapping scikit-learn for the ExtDT family (option 1b).
- **Use a library as a reference only**, as with scikit-learn for Extra Trees and OpenCV for
  CLAHE. Section 2 says where a reference may be used.
- **If pure NumPy is not realistic**, for example for deep learning, the algorithm is out of
  scope for Zest, unless an ADR also changes the two-layer rule in `CLAUDE.md`.
- **Check the licence against GPL-3.0** before you copy or translate code. A translation is a
  derived work too. If there is no licence, or it is not compatible, do neither and write the
  algorithm from the paper. Run such code only outside the repo, and only if its terms allow
  it. Only the results and the source go into the repo.
  - *C4.5 Release 8* may not be distributed without permission, so its code stays out
    ([note](research/c45-threshold-snap.md)).
  - *The KMA authors' code* has a three-clause BSD licence, which is compatible if the notice is
    kept. That does not settle `levy.m` and `Evaluation.m`: both contain work by others whose
    terms are not stated ([KMA note], section 5.4).

### How far each algorithm got

| Algorithm | Last step | Why |
|---|---|---|
| PCA | 7, widget | Identical to Orange's PCA within the `np.allclose` tolerance for p ≤ 1000 and n ≥ 10p, except the null-space components, which are not compared ([ADR 0001](adr/0001-jalur-dekomposisi-pca.md)). No Python Script trial. |
| Extra Trees | 7, widget | Equivalent in distribution to scikit-learn, not identical: [claim 3b passed](../experiments/results/3b_summary.md) on three datasets with the `entropy` score. The widget's default is the paper's score. No Python Script trial. |
| CLAHE | 7, widget | Pixel-identical to OpenCV ([ADR 0005](adr/0005-zest-clahe-widget.md)). The Python Script trial used OpenCV on the L channel of LAB, the widget works on grayscale. |
| Komodo Mlipir | 3, no widget for the use tested | Phase 1, tuning C and gamma of the SVM: beat random search on 0 of 4 datasets (3 needed). Phase 2 was not tested inside Orange. |
| Al-Biruni | 3, no widget for the use tested | BER-A, selecting features for k-NN: beat random search on 0 of 6 datasets (4 needed). |

Stopping at procedure step 3 rejects a version for one use, not the algorithm. A new use may
be tried in a new spike, with its own rules committed first (section 4).

## 1. Scope

| Family | Example | Status |
|---|---|---|
| Projector / transform | Zest PCA | Established |
| Classifier / learner | Zest Extra Trees | Established ([ADR 0004](adr/0004-keluarga-extdt-pohon-dasar-numpy.md)) |
| Metaheuristic / optimization | Komodo Mlipir, Al-Biruni Earth Radius, PSO (not tried) | Evidence rules established by two spikes; no widget yet |
| Image processing | Zest CLAHE | Established ([ADR 0005](adr/0005-zest-clahe-widget.md)) |

Sections 2, 3 and 5-9 apply to every family. Section 4 covers what differs per family.
A metaheuristic first has to pass the spike in section 4; its ADR and sections 3 and 5-9
follow only after a pass.

## 2. Before writing code

1. **Start from a paper.** Each model is implemented from its original publication, and
   that publication is cited.
2. **Pick a reference to compare against.** Use Orange's own implementation if there is
   one. Otherwise use scikit-learn or another reference implementation. A reference may be
   used in `tests/` and in scripts in `experiments/`, never in `zestcore/` or
   `orangecontrib/`. If its licence is not compatible with GPL-3.0, run it only outside the
   repo. If there is no reference, reproduce the paper's reported metrics on a public dataset
   in a notebook. A metaheuristic with neither a reference nor published numbers may still
   enter the spike: its formulas are checked by hand. Every metaheuristic also needs random
   search as a baseline: the reference or the hand check shows that the code is correct,
   random search whether the algorithm is useful (section 4).
3. **Read the reference's source.** Check how it actually behaves (preprocessing,
   defaults, edge cases) in the installed version, and write the findings down with a
   script that proves them. See `docs/orange-pca-internals.md` and
   `docs/proofs/pca_internals_check.py`.
4. **Write an ADR** in `docs/adr/` covering the adapter shape, any custom preprocessing,
   and the correctness claim with its pass criterion. For a metaheuristic the ADR comes
   after the spike; until then the note and its committed rules take its place.

## 3. Three layers

| Layer | Location | Responsibility |
|---|---|---|
| Core | `zestcore/<model>.py` | The algorithm, in pure NumPy, on numeric arrays. No Orange or scikit-learn imports. |
| Adapter | `orangecontrib/zest/<model>.py` | Orange classes around the core: preprocessing, domains, input validation. |
| Widget | `orangecontrib/zest/widgets/owzest<model>.py` | Settings, messages, outputs. Calls only the adapter. |

- Every formula lives in the core, including small ones such as projecting new data
  (`zestcore.transform`).
- The widget never imports `zestcore`. If it needs something from the core, the adapter
  re-exports it. `tests/test_owzestpca.py` checks this.
- Preprocessing uses Orange's preprocessors in the adapter, so the core receives
  ready-to-use numeric data ([ADR 0002](adr/0002-batas-preprocessing.md)). A model that
  must handle missing values or discrete attributes itself records that exception in
  its ADR.

## 4. Adapter pattern per family

### Projector / transform (established)

Based on Zest PCA ([ADR 0003](adr/0003-output-widget-dan-transform.md)).

- Subclass Orange's `Projector` and `DomainProjection`, the same pair Orange's PCA uses.
  New data passed through Apply Domain is then preprocessed with the training
  statistics automatically.
- Store the fit result in a new, immutable object on every `fit()`, not on the
  projector. Otherwise refitting changes models that were already produced.
- `transform(X)` uses only statistics from the fit. Orange transforms tables in chunks
  of up to 5000 rows, so any statistic computed from `X` is a statistic of one chunk.
  Test with a table larger than 5000 rows.
- Classes that end up in an output domain are defined at module level and have a pickle
  round-trip test.

### Classifier / learner (established)

Based on [ADR 0004](adr/0004-keluarga-extdt-pohon-dasar-numpy.md),
`orangecontrib/zest/extra_trees.py` and `orangecontrib/zest/widgets/owzestextratrees.py`.

- Subclass Orange's `Learner` and `Model`. New data reaches the model through Predictions
  or Test and Score.
- Preprocessors connected in the widget *replace* the learner's defaults instead of
  adding to them. Missing values or discrete columns can therefore reach the adapter, so
  the adapter validates its input (section 5).
- Refuse a class type the model cannot handle in `incompatibility_reason`. Orange's
  learner widgets check it before fitting.
- When comparing with the core, predict on rows that were not used for training. A model
  that fits its training data perfectly gives the same predictions there whatever the
  seed or settings.
- Avoid Orange's `Fitter` until regression is needed: on the regression path it drops
  the `preprocessors` argument unless the regression learner declares it.
- The widget subclasses Orange's `OWBaseLearner`, which brings the Data and Preprocessor
  inputs and the Learner and Model outputs. The learner sets `__returns__` to its model
  class. Settings go to the learner in `create_learner`, with the learner's defaults.
- `OWBaseLearner.update_model` catches every exception and calls `show_fitting_failed`.
  Override that method to map each dedicated exception to its own message, and leave
  any other exception to the base class's "Fitting failed" message. This is the one
  place where section 5's "do not catch `Exception`" is left to Orange.
- GUI evidence comes from Test and Score. Its Evaluation Results output goes to the
  Object input of a Python Script that pickles it, and a script in `tests/` reruns the
  same cross-validation (`evidence/extra_trees/`). The merged `Results` Test and Score
  sends has `score_by_folds=True`; set it to `False` before scoring, or AUC will not
  match the widget's table.
- Make every learner in the comparison reproducible: a fixed seed in the Zest learner,
  Replicable training in Random Forest. Test and Score's folds are always seeded (42).

### Metaheuristic / optimization (evidence rules established, no widget yet)

Based on the spikes for Komodo Mlipir ([KMA note]) and Al-Biruni Earth Radius ([BER note],
[BER feature selection note]). The BER notes and prototypes are on the branch
`spike/al-biruni`, not on `main`. Neither tested version passed, so neither algorithm has a
widget:

| Version tested | Use | Better than random search | Wins needed | Outcome |
|---|---|---|---|---|
| KMA phase 1: the paper's search with five individuals, without its later phase with a larger population (phase 2) | Tune C and gamma of the SVM, 196 evaluations | 0 of 4 datasets | 3, and more conditions | No widget |
| BER-A: our reading of the 2023 paper | Select features for k-NN, 5000 evaluations | 0 of 6 datasets, against either of two random searches | 4 against each, and more conditions | No widget recommended |

The full conditions are in section 11 of the KMA note and section 8.5 of the BER feature
selection note. Under its committed rules, BER-A did not beat Orange's Rank with
cross-validation on any dataset either, and lost to it on one. These results hold for the
versions, uses, budgets and datasets tested, not for the algorithms in general.

**The spike, in order.** Work on a branch `spike/<model>`, with a throwaway prototype in
`experiments/` and a note in `docs/research/`.

1. **Read the paper, and the authors' code if there is any.** Note every contradiction and
   gap, how many evaluations one iteration costs, and whether a formula favours a fixed
   point such as the origin. Done when the note lists every choice the paper leaves open and
   every deviation from the paper.
2. **Choose the use**, and with it the adapter shape and the baselines (table below).
3. **Commit the rules before the first scored run:** hypotheses, datasets, seeds, budget,
   baselines, the smallest difference that matters, the verdict per dataset (win, loss, tie
   or unclear, from an interval or a test) and the condition for a pass. Seeds are not added
   later. Any analysis added after the results is marked *post hoc* and does not change the
   verdict.
4. **Test the search on functions with a shifted optimum**, against random search. Shift each
   dimension by a different amount, and keep the optimum away from 0 and 1. Results with the
   original optimum do not count as evidence, because it often lies where the formulas pull:
   - *BER-A* won 24 of 24 cases with the original optimum, at the origin or at (1, ..., 1), and
     5 of 24 shifted.
   - *The KMA authors' code* solved 20 of 20 runs at the origin and 0 of 20 shifted. It could
     still search: it clearly beat random search on both shifted functions (*post hoc*).

   If the algorithm wins in many dimensions, also compare it with random points in the inner
   half of the range, because staying near the centre can look like searching. A poor result
   in this step is reported; the verdict comes from step 5.
5. **Test the use on real data**, against the baselines below. Score on rows that the search
   never saw: the search's own score is optimistic and is never shown as model performance.
6. **Apply the committed rules.** On a pass, write the ADR, then build the core, adapter and
   widget from section 3 on; the prototype is not reused. Otherwise the note with its verdict
   is the deliverable, and no widget is built.

**Checks before the scored runs**

- Each formula gives the values worked out by hand or from its closed form.
- Every search method uses exactly the same number of evaluations, counted by our own
  counter. The KMA authors' code performs about 20% more than it reports.
- The same seed gives the same result.
- For an algorithm meant to have no preferred point: shifting the coordinates and the bounds
  together gives the same result, within a tolerance fixed beforehand (KMA: 1e-9).
- Replacing the test rows does not change what the search selects.

**Use, adapter and baselines**

| Use | Adapter shape | Baselines | Tried? |
|---|---|---|---|
| Tune a learner | Orange `Learner` that tunes on every fit, so that in Test and Score the test fold never influences the parameters | random search, the learner's defaults, a grid if there are few parameters | Prototype works, not shown to be useful: tuning beat the default SVM on 1 of 4 datasets, 2 were needed |
| Select features | Not decided | random search, random search with a random number of columns, Orange's Rank with the number of columns chosen by cross-validation, all columns | Script only, no Orange adapter |
| Optimize a user's own function | None: users who can write the function already have Python Script | | No, rejected in the KMA spike |

**Seed.** The seed is a parameter of the learner (`random_state`). It drives the search, the
inner folds and the model inside. Repeated runs were identical on one machine; other machines
were not tested.

**Pitfalls found**

- Parameters that differ by 4e-15 changed the SVM's AUC by up to 0.011. Round them just before
  the model, not inside the search.
- `SVMLearner` has no `random_state` argument. Set `learner.params["random_state"]` after
  construction.
- `CrossValidation` pools all folds before computing AUC; the mean over folds can differ (by up
  to 0.003 at one setting). State which one is used.
- k-NN on 0/1 columns has many equal distances, so state the rule for them. Scoring the chosen
  columns with another rule changed 4 of 6 verdicts on one dataset, though not the overall
  answer (*post hoc*, searches not repeated).

**Still open**

- Progress and cancelling. `OWBaseLearner` trains in the GUI thread, and Test and Score calls
  a learner without a progress callback.
- The adapter for feature selection.
- Uses with many dimensions and cheap evaluations. Clustering with the k-means objective was
  rejected after reading the literature, without an experiment. Projection pursuit is the first
  candidate, untested and on weak evidence ([note](research/metaheuristic-use-cases.md)).
- Full KMA (phase 2) inside Orange. Only the authors' own code was run, on test functions.

[KMA note]: research/komodo-mlipir.md
[BER note]: https://github.com/Raditxt/orange3-zest/blob/bd5251c9871e11781ef6b0b59c423da9f81790e0/docs/research/al-biruni.md
[BER feature selection note]: https://github.com/Raditxt/orange3-zest/blob/bd5251c9871e11781ef6b0b59c423da9f81790e0/docs/research/al-biruni-feature-selection.md

### Image processing (established)

Based on [ADR 0005](adr/0005-zest-clahe-widget.md), `orangecontrib/zest/clahe.py` and
`orangecontrib/zest/widgets/owzestclahe.py`.

- Images go in and out as files, with a table that points to them: a string meta with
  `attributes["type"] == "image"` and an `origin` folder, as Import Images creates it. The
  widget relies on this format but does not import Orange3-ImageAnalytics.
- The adapter is a set of functions, not an Orange base class: nothing is fitted, and new
  data is processed by running the widget on it.
- The core works on arrays. Only the adapter reads and writes files, with Pillow.
- Write to a new folder next to the source and never overwrite. Write each file under a
  temporary name first, so that an error leaves only complete files.
- Accept a short list of formats and check the bit depth in the file's own header. Pillow
  silently reduces 16-bit colour images to 8 bits.
- One unusable image does not stop the others: it is a reported, removed row. The run stops
  only if the next image would fail too: full disk, output folder not writable, or too little
  memory.
- Run in a worker thread (`ConcurrentWidgetMixin`), started by a button, and call
  `shutdown()` in `onDeleteWidget`. An exception raised in `on_exception` leaves the widget
  busy, so show unexpected errors as a message there and log them.
- Compare with the reference on arrays, so that decoder versions do not matter.
- GUI evidence is the `.ows` and screenshots of a normal run, a run with a skipped image and a
  cancelled run, with the row and file counts in the README (`evidence/clahe/`). There is no
  `.pkl`: the output table only points to files. Do not commit dataset images, and replace
  local folder paths in the `.ows`, including Import Images' list of recent folders, with a
  placeholder.

## 5. Rejecting bad input

1. The adapter raises a dedicated exception for each kind of input it rejects, as a
   module-level subclass of `ValueError` (for example `NoUsableAttributesError`,
   `SparseDataError` in `orangecontrib/zest/pca.py`).
2. The widget catches each one and shows its own error message. Catch specific classes
   first and plain `ValueError` last, since the dedicated exceptions (and NumPy's
   `LinAlgError`) are `ValueError` subclasses. Do not catch `Exception`.
3. Checks that only need the input table (no attributes, too few rows) run in the widget
   before fitting. Checks that depend on the preprocessed data run in the adapter.
4. Warnings raised by the core are shown as widget warnings. A warning that describes the
   result (such as `ShapeWarning`) is cleared when there is no result.
5. When fitting fails, the widget clears its outputs.

The widget never parses error text from NumPy, scikit-learn or Orange.

## 6. Registering the widget

- Put the module in `orangecontrib/zest/widgets/`. The entry points in `pyproject.toml`
  already make Orange discover it under the Zest category.
- Add an SVG icon to `orangecontrib/zest/widgets/icons/` and set
  `icon = "icons/<Name>.svg"`.
- Name the widget "Zest <Model>".
- Do not add an `__init__.py` directly in `orangecontrib/`; it is a namespace package.

## 7. Proving correctness

- Write the pass criterion before running the comparison: reference, settings and
  tolerance.
- "Identical" means `np.allclose` at the stated tolerance, with the maximum difference
  reported.
- Compare through the same code path the reference uses. Zest PCA scores, for example,
  come from `model(data)`, as in Orange's PCA widget.
- State conventions that make outputs differ legitimately (sign of PCA components,
  random seeds). For randomized models, claim equivalence in distribution, with the
  criterion fixed in advance.
- If results differ, report the difference and its cause. Do not loosen the tolerance
  to pass.
- Store GUI evidence in `evidence/<model>/`: the `.ows` workflow, screenshots, and
  outputs as `.pkl` (image processing differs, see section 4). CSV exported by Orange is
  rounded to about six significant digits and cannot prove identity.

## 8. Tests

- [ ] Core: results against the reference or a brute-force computation; rejected edge
  cases.
- [ ] Adapter: results through the reference's code path; new data; pickle round trip;
  each dedicated exception; tables over 5000 rows if there is a transform.
- [ ] Widget (`WidgetTest`, Qt offscreen): outputs against the Orange widget with the
  same settings, or against the adapter called directly when Orange has no such widget
  (Zest Extra Trees); each message; outputs cleared after an error; icon and category
  found through the entry point.
- [ ] Evidence: saved GUI outputs equal the scripted result.

## 9. Definition of done

- [ ] `pytest tests` passes on Orange's bundled Python.
- [ ] `ruff check .` passes.
- [ ] CI is green.
- [ ] The ADR is accepted and notes any decisions made during implementation.
- [ ] GUI evidence is in `evidence/<model>/`.
- [ ] `CLAUDE.md` "Current stage" mentions the model.
- [ ] This guide is updated if the model established or changed a pattern.
