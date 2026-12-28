# Adding an algorithm to Zest

This guide describes how a new model is added to Orange3-Zest: where the code goes, how
errors reach the user, how the widget is registered, and what counts as proof that the
model is correct. Design decisions behind these rules are in [`docs/adr/`](adr/).

Zest PCA and Zest Extra Trees are the reference implementations. When this guide is
unclear, read their code: `zestcore/pca.py`, `orangecontrib/zest/pca.py`,
`orangecontrib/zest/widgets/owzestpca.py` for a projector, and the matching
`extra_trees` files for a learner.

## 1. Scope

| Family | Example | Status |
|---|---|---|
| Projector / transform | Zest PCA | Established |
| Classifier / learner | Zest Extra Trees | Established ([ADR 0004](adr/0004-keluarga-extdt-pohon-dasar-numpy.md)) |
| Metaheuristic / optimization | Komodo Mlipir, Al-Biruni Earth Radius, PSO | Open |
| Image processing | Zest CLAHE | Established ([ADR 0005](adr/0005-zest-clahe-widget.md)) |

Sections 2, 3 and 5-9 apply to every family. Section 4 covers what differs per family.
For the open family it only lists the questions that need answering, since there is no
implementation yet to base rules on.

## 2. Before writing code

1. **Start from a paper.** Each model is implemented from its original publication, and
   that publication is cited.
2. **Pick a reference to compare against.** Use Orange's own implementation if there is
   one. Otherwise use scikit-learn or another reference implementation (only in
   `tests/`). If neither exists, reproduce the paper's reported metrics on a public
   dataset in a notebook.
3. **Read the reference's source.** Check how it actually behaves (preprocessing,
   defaults, edge cases) in the installed version, and write the findings down with a
   script that proves them. See `docs/orange-pca-internals.md` and
   `docs/proofs/pca_internals_check.py`.
4. **Write an ADR** in `docs/adr/` covering the adapter shape, any custom preprocessing,
   and the correctness claim with its pass criterion.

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

### Metaheuristic / optimization (open)

- What does the widget produce: selected features, a tuned learner, or the optimum of a
  user-defined objective? Each maps to a different Orange base class and output.
- Where does the random seed live, and are results reproducible across machines?
- With no Orange equivalent, what is the reference: the paper's benchmark results, a
  reference implementation, or a use-case notebook?
- Long runs may need progress reporting and cancellation in the widget.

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
