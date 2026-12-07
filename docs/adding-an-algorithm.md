# Adding an algorithm to Zest (golden rule)

<!-- SECTIONS 1-2 -->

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

<!-- SECTION 4 -->
<!-- SECTIONS 8-9 -->
