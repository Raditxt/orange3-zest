# Adding an algorithm to Zest (golden rule)

Version 1, 7 Dec 2026, matched to commit `6d9e8c4`. Each rule names its source (an ADR,
CLAUDE.md, or the Zest PCA code); when a source changes, update the rule here too.

## 1. Purpose and scope

This guide is the standard path for adding a new model to Orange3-Zest. It is written
for three readers: Raditya, future contributors, and Claude Code sessions working in this
repo. It collects rules that are otherwise spread over CLAUDE.md, ADRs 0002-0004 and the
Zest PCA code, so a new model starts from them instead of rediscovering them.

It covers four model families:

| Family | Example models | Pattern status (section 4) |
|---|---|---|
| Projector / transform | Zest PCA | proven |
| Classifier / learner | ExtDT family (pilot: Zest Extra Trees) | provisional |
| Metaheuristic / optimization | Komodo Mlipir, Al-Biruni Earth Radius, Firefly, PSO | open |
| Image processing | CLAHE | open |

Sections 3 and 5-9 apply to every family. Section 4 is family-specific.

## 2. Before writing code

1. **Ground the model in a paper.** Every Zest model is specified from its original
   (primary) publication, cited as the official journal or proceedings version
   (principle of 26 Nov 2026; citation rule in ADR 0004, "Official names").
2. **Choose the reference to compare against**, in this order:
   - Orange, if Orange has an equivalent (Zest PCA vs Orange PCA).
   - scikit-learn or another reference implementation, used only in `tests/` (Zest
     Extra Trees vs `ExtraTreesClassifier`).
   - If neither exists, a use case notebook on a public dataset with the metrics the
     paper reports.
3. **Dissect the reference before designing.** Read the installed source
   (`D:\Orange\Lib\site-packages\`, not GitHub master) and prove each claim with a
   script: `docs/orange-<model>-internals.md` plus `docs/proofs/<model>_internals_check.py`
   (section 7). Examples: `docs/orange-pca-internals.md`, `docs/orange-tree-internals.md`.
4. **Record the design in an ADR** in `docs/adr/` (status `proposed`, then `accepted`
   by Raditya): the adapter shape (section 4), any exception to ADR 0002, the
   correctness claim with its criterion (section 7), and the official model name.
5. **Small steps.** Explain the approach before code, one checkable step at a time
   (CLAUDE.md, Working with Raditya).

## 3. The three layers (hard rule)

Every Zest model is split into three layers. Each layer only calls the one below it.

| Layer | Where | What it does | What it must not do |
|---|---|---|---|
| 1. Core | `zestcore/<model>.py` | The algorithm, in pure NumPy, on ready-to-use numeric arrays | `import Orange`, `import sklearn` |
| 2. Adapter | `orangecontrib/zest/<model>.py` | Orange classes that wrap the core: preprocessing, domains, typed exceptions | Contain the algorithm's formulas |
| 3. Widget | `orangecontrib/zest/widgets/owzest<model>.py` | Settings, calling the adapter, `Msg` messages, sending outputs | Import `zestcore` directly |

Sources: CLAUDE.md "Two-layer structure"; ADR 0003, Consequences ("Template for ExtDT:
the three-layer pattern"). CLAUDE.md counts layers 2 and 3 together as the "Orange
widget layer"; the rule is the same.

- A formula used by the widget's outputs lives in `zestcore`, even when it is short.
  Example: `zestcore.transform` exists so that the projection formula is not written in
  the adapter (ADR 0003, Consequences).
- The widget imports names it needs from the adapter, never from `zestcore`. The
  adapter re-exports them if needed (`ShapeWarning` in `orangecontrib/zest/pca.py:12-14`).
  Enforced by `test_widget_tidak_mengimpor_zestcore_langsung`
  (`tests/test_owzestpca.py`).
- Preprocessing goes through Orange preprocessors in the adapter, and `zestcore` takes
  ready-to-use numeric X (ADR 0002, Decision). A model that genuinely needs its own
  preprocessing (for example NaN or discrete attributes handled inside the algorithm)
  is an exception to ADR 0002 and must be written down in that model's ADR before
  coding. ADR 0004 Question 4 is the first such case.

## 4. Adapter pattern per model family

Each family has its own adapter shape. The status label says how much of the pattern
has been tested in this repo:

- **proven**: implemented, tested and backed by GUI evidence.
- **provisional**: decided in an accepted ADR, not implemented yet. Expect corrections
  when the first model is built; promote to *proven* in this file once it is.
- **open**: no precedent. Only the questions are listed; there are no rules yet, so
  that this guide does not decide what a future ADR should.

### 4.1 Projector / transform: proven (Zest PCA)

Source: ADR 0003, Decision and Implementation notes; code in
`orangecontrib/zest/pca.py`.

- A `Projector` subclass (`ZestPCA`) and a `DomainProjection` subclass
  (`ZestPCAModel`), mirroring Orange's `PCA`/`PCAModel`. `Projector.__call__` runs the
  preprocessors and stores `pre_domain`, so new data (Apply Domain) is preprocessed with
  training statistics without extra code.
- The fitted state lives in a **separate, immutable object created fresh in every
  `fit()`** (`ZestPCAFit`), not on the projector. Using the projector itself made an old
  model change after a refit and broke pickling (`docs/proofs/proj_forms_check.py`).
- **`transform(X)` only uses statistics from the fit**, never statistics of the X it is
  given. Orange calls compute_value in chunks of at most 5000 rows, so a statistic of X
  is a statistic of the chunk (bank-full: 10 calls). Test on a table with more than
  5000 rows.
- Every class that ends up in an output domain is defined at module level and has a
  pickle round-trip test (`test_pickle_bolak_balik`).

### 4.2 Classifier / learner: provisional (ExtDT family, pilot Zest Extra Trees)

Source: ADR 0004 (accepted 3 Dec 2026), Context, Questions 2, 4, 5; ADR 0003,
Consequences. Not implemented yet.

- A `Learner`/`Model` pair. `Learner.__call__` runs the preprocessors and stores
  `original_domain` (`Orange/base.py:124-162`); new data reaches the model through
  `Model.data_to_model_domain` (`Orange/base.py:343-386`) via the Predictions or Test
  and Score widgets. The compute_value machinery of 4.1 is not used.
- **Preprocessors from the widget replace the learner's defaults**, they are not added
  (`Orange/base.py:53-58`). For a non-`Fitter` learner the widget only shows "Ignoring
  default preprocessing". Data the defaults would have fixed (NaN, discrete values) can
  therefore reach the adapter, so the adapter validates its input and raises typed
  exceptions (section 5) under every option.
- **No `Fitter` in the pilot** (ADR 0004, 5a). A `Fitter` drops the `preprocessors`
  argument on the regression path when the regression learner's `__init__` does not name
  it (finding T2b-1, `Orange/modelling/base.py:82-86`). Question 5 is reopened when
  regression is added.
- The core contract is fixed from the pilot so later family members add code instead
  of changing it: `build_tree(X, y, w, *, score, propose_splits, should_stop, rng)` with
  2-D `y`, row weights `w`, and `is_discrete`/`n_values` slots; the pilot rejects NaN
  with a clear message (ADR 0004, 2a and 4c).
- Correctness has three layers: deterministic parts identical, ensemble
  distributionally equivalent to sklearn under a criterion written in advance, and
  usefulness against Orange's Tree and Random Forest (ADR 0004, 3a + 3b + 3c).

### 4.3 Metaheuristic / optimization: open (Komodo Mlipir, Al-Biruni Earth Radius, Firefly, PSO)

No precedent in the repo. To be answered in an ADR after the Komodo Mlipir spike; this
guide gets a v2 then.

- **Adapter shape.** What does the widget deliver: a feature selection step (a
  preprocessor or a reduced table), a learner that tunes another learner's settings,
  or a general optimizer over a user-given objective? Each maps to a different Orange
  base class and a different output signal.
- **Randomness.** Where the seed lives (setting, `rng` argument to the core, as in
  ADR 0004 2a), and whether results are reproducible across runs and machines.
- **Correctness claim.** Orange has no equivalent. Is the reference the paper's
  benchmark functions and reported numbers, a reference implementation, or a use case
  notebook with the paper's metrics? A distributional claim needs its criterion fixed
  in advance (as in ADR 0004 3b).
- **Run time.** The PCA widget fits synchronously (`owzestpca.py:91`). Many iterations
  over a population may need progress, cancel, and a background task.

### 4.4 Image processing: open (CLAHE)

No precedent in the repo. Image models were deferred in the 17 Nov 2026 discussion;
their priority is still to be confirmed with Prof. Irfan.

- **Ecosystem.** Does a CLAHE widget build on the Orange3-ImageAnalytics add-on and its
  way of passing images, or stand alone?
- **Input and output.** Orange tables hold rows of features, not pixel arrays. What
  goes in (image paths, a folder, arrays) and what comes out (processed image files,
  a table of paths, features)?
- **Correctness reference.** Which existing implementation and which images serve as
  the comparison, and what tolerance applies to integer pixel values?

## 5. Rejected input: typed exception in the adapter, `Msg` in the widget

Pattern settled in T2a-polish item 4 (30 Nov 2026) and T2a-polish-2a (1 Dec 2026);
history in `docs/orange-pca-internals.md`, "Rancangan OWZestPCA" item 2. Reference
implementation: `orangecontrib/zest/pca.py:17-23, 60-78` and
`orangecontrib/zest/widgets/owzestpca.py:40-130`.

1. **The adapter raises a typed exception** for each data condition it rejects. The
   class is a subclass of `ValueError`, defined at module level and listed in
   `__all__`. Examples: `NoUsableAttributesError`, `SparseDataError`. The widget never
   matches on error text from NumPy, sklearn or Orange.
2. **The widget maps each exception to its own `Msg`.** The `except` clauses go from
   specific to general, with plain `ValueError` last, because the typed exceptions and
   `np.linalg.LinAlgError` are all `ValueError` subclasses (`owzestpca.py:100-111`).
   The last `ValueError` clause shows the original text (`fit_failed`). Other
   exception types get their own clause only when there is a known case
   (`OverflowError` → `value_too_large`). There is no `except Exception`; anything
   else is not caught (`test_exception_lain_tidak_ditangkap`).
3. **Conditions that can be checked on the input table are checked in the widget**
   before calling the adapter: no attributes, too few rows (`_check_data`,
   `owzestpca.py:122-130`). A condition that depends on what preprocessing produces
   belongs in the adapter. Sparse data was first a widget check and moved to the
   adapter (`SparseDataError`) because preprocessing can turn a dense table sparse
   and the reverse (T2a-polish-2a).
4. **Warnings from `zestcore` become a widget `Warning` `Msg`.** The widget records
   them with `warnings.catch_warnings`, shows the model's own warning class (here
   `ShapeWarning`) as a `Msg`, and re-emits any other warning unchanged
   (`_show_warnings`, `owzestpca.py:145-151`).
5. **A failed fit clears the outputs.** Nothing from an earlier successful fit stays on
   the output (`test_error_mengosongkan_output_lama`).
6. **GUI text stays Indonesian** (CLAUDE.md, Language). Docstrings and code comments
   in the existing modules are Indonesian too; new `.md` files are English.

## 6. Widget registration

What makes a widget appear in Orange's canvas under the Zest category:

- `pyproject.toml` already declares both entry points: `orange3.addon` →
  `orangecontrib.zest`, and `orange.widgets` → `orangecontrib.zest.widgets` (category
  "Zest"). A new widget module in `orangecontrib/zest/widgets/` is discovered without
  changing `pyproject.toml`.
- Category metadata (`NAME`, `DESCRIPTION`, `BACKGROUND`, `ICON`) is in
  `orangecontrib/zest/widgets/__init__.py`. Do not change it per model.
- Each widget has its own SVG icon in `orangecontrib/zest/widgets/icons/`, named after
  the widget (`ZestPCA.svg`), set with `icon = "icons/<Name>.svg"`. The existing
  `package-data` glob (`icons/*.svg`) ships it in a wheel; without it, only an editable
  install would find the icon.
- Widget `name` is "Zest <Model>", using the official name from the model's ADR (for
  example "Zest Extra Trees", ADR 0004 "Official names").
- `orangecontrib/` is a namespace package: never add an `__init__.py` directly in it.
- After changing entry points or package data, reinstall (`pip install -e . --no-deps`
  with `D:\Orange\python.exe`) and check with a test like
  `test_ikon_dan_kategori_dari_entry_point`, which goes through the same discovery path
  as the canvas.

## 7. Proving correctness

The claim for each model is written in its ADR before the implementation, and proven
with numbers afterwards.

- **Write the pass criterion before looking at the numbers**: what is compared, against
  which reference, with which tolerance and settings. A criterion chosen after seeing
  the result is a loose tolerance in disguise (ADR 0004, 3b).
- **"Identical"** means `np.allclose` with the tolerance stated, plus the maximum
  difference reported. Stage 1 used `rtol=1e-5, atol=1e-8` (`tests/test_owzestpca.py`
  docstring). Bit-identity is only recorded as an observation (ADR 0003, Decision).
- **Compare through the same path as the reference.** Zest PCA scores are taken through
  compute_value (`model(data)`), the same path OWPCA uses, not from the fit result
  (ADR 0003, Decision).
- **Nondeterminism and conventions are stated, not hidden.** PCA signs use a
  deterministic convention and a documented tie rule (`docs/orange-pca-internals.md`).
  Randomized models claim distributional equivalence with a criterion fixed in advance
  (ADR 0004, Question 3).
- **A result that is not identical is a finding.** Write down the cause; do not widen
  the tolerance to make it pass (CLAUDE.md, Technical principles).
- **Dissect the reference first.** Each claim about the reference's internals lives in
  `docs/orange-<model>-internals.md` and is backed by a check script in
  `docs/proofs/<model>_internals_check.py` that exits 0
  (`docs/proofs/pca_internals_check.py`, `tree_internals_check.py`).
- **GUI evidence** goes in `evidence/<model>/`: the `.ows` workflow, screenshots, and the
  outputs as `.pkl` (and `.npy` for plain arrays). CSV from Save Data is written with
  `%g` (about 6 significant digits), so it cannot prove identity on its own. A
  `README.md` in the folder records the environment and the widget settings read from
  the `.ows` (`evidence/pca/README.md`).

## 8. Tests checklist

Tests live in `tests/`, where Orange and scikit-learn may be imported as references.
Names follow the existing files: `test_zestcore_<model>.py`, `test_zest_<model>.py`,
`test_owzest<model>.py`, `test_evidence_<model>.py`.

- [ ] **Core** (`zestcore`): results against the reference or a brute-force
  computation, edge cases the core rejects (for example n < 2), and core warnings.
- [ ] **Adapter**: results through the same path as the Orange reference; new data
  (Apply Domain for projectors, Predictions for learners); a table over 5000 rows when
  `transform` is involved (section 4.1); pickle round trip of the model and output
  domain; each typed exception (section 5).
- [ ] **Widget** (`orangewidget.tests.base.WidgetTest`, Qt offscreen as in CI): outputs
  against the Orange widget with the same settings, each `Msg`, outputs cleared after an
  error, settings changes that should or should not refit, the widget not importing
  `zestcore`, and icon + category found through the entry point (section 6).
- [ ] **Evidence**: GUI outputs in `evidence/<model>/` equal the script result
  (`tests/test_evidence_pca.py`).
- [ ] Data that is not in the repo (bank-full) is skipped with a reason, not failed.

## 9. Done checklist

A model is done when all of these hold:

- [ ] `pytest tests` passes with `D:\Orange\python.exe`.
- [ ] `ruff check .` is clean. CI does not run ruff yet (planned in T2a-polish-2b), so run
  it locally.
- [ ] CI (`.github/workflows/tests.yml`) is green on the pull request.
- [ ] The model's ADR is `accepted`, with implementation notes for anything decided
  while coding.
- [ ] GUI evidence and its `README.md` are in `evidence/<model>/`.
- [ ] CLAUDE.md "Current stage" mentions the new model.
- [ ] This guide is updated if the model changed a pattern: promote a status (open →
  provisional → proven) or correct a rule that turned out wrong.
