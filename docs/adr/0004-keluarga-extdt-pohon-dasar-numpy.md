---
status: accepted
---

# ExtDT model family on top of a NumPy base tree

## Context

Prof. Irfan's direction (23 Nov 2026): the first Stage 2 model is the "extended decision
tree" (ExtDT). The T2b review found that this term does not point to a single algorithm
but to several candidates. The reference, Orange 3.40.0's Tree, has already been
dissected in `docs/orange-tree-internals.md` (Claims 1-7). This ADR builds on ADR 0002
(preprocessing through Orange preprocessors) and ADR 0003 (three-layer pattern:
zestcore, then an Orange adapter, then a thin widget; for ExtDT the adapter is a
`Learner`/`Model` pair).

Facts that bind all the options below. Paths relative to
Orange's `Lib\site-packages\`.

- **Orange's Tree is not sklearn.** The Tree widget uses Orange's `TreeLearner`:
  information gain in bits, threshold = the largest data value on the left side, NaN is
  not imputed, and discrete attributes are handled directly (Claims 1-5).
- **sklearn `ExtraTreesClassifier` (1.5.2).**
  - The threshold is drawn uniformly at random in [min, max] of the feature at the node
    (`sklearn/tree/_splitter.pyx:785-792`).
  - The criterion can only be `gini`, `entropy`, or `log_loss`
    (`sklearn/tree/_classes.py:941`). The normalized score 2I/(Hs+Hc) from Geurts et al.
    (2006) is not available. A new criterion can only be added as a Cython `Criterion`
    subclass, not in NumPy.
  - NaN is rejected, because `allow_nan` only applies to `splitter="best"`
    (`_classes.py:1085-1090`). Checked: fitting with one NaN gives `ValueError: Input X
    contains NaN`.
- **Orange's pattern for wrapping sklearn.** `RandomForestLearner` is a `SklLearner`
  (`Orange/classification/random_forest.py:42-44`) with the default preprocessors
  `HasClass, Continuize, RemoveNaNColumns, SklImpute` (`Orange/base.py:549-553`).
  Discrete attributes are one-hot encoded and NaNs imputed before reaching sklearn.
- **Preprocessors from the widget replace the default preprocessors.** The rule is in
  `Orange/base.py:53-58`. The exception is a `Fitter` learner, which is given
  `use_default_preprocessors = True` (`Orange/widgets/utils/owlearnerwidget.py:203-204`).
  For non-Fitter learners, the widget only shows the info message "Ignoring default
  preprocessing" (`owlearnerwidget.py:87-91, 216-219`).
- **Finding T2b-1 (Claim 1).** In a `Fitter`, the `preprocessors` kwarg is dropped on the
  regression path, because the regression `__init__` has no parameter with that name
  (`Orange/modelling/base.py:82-86`).

## Decision

Raditya decided (26 Nov 2026; translated from Indonesian):

> ExtDT is built as a family of models on top of one NumPy base tree, in this order:
> Extra Trees (pilot, Geurts 2006, compared against sklearn `ExtraTreesClassifier`)
> → multi-label DT → C4.5 (compared against Weka J48) → UDT → Extension DT (preceded by
> further research: find a public dataset + reference numbers).

Prof. Irfan approved the ExtDT family plan on 27 Nov 2026. On 3 Dec 2026 Raditya
accepted this ADR with the following options for the five questions below (the option
text further down is kept as written, for the record):

| Question | Chosen | In one line |
|---|---|---|
| 1. From scratch or wrap sklearn | **1c** | NumPy base tree in zestcore with two score modes, `entropy` (compared with sklearn) and `paper` (2I/(Hs+Hc)) |
| 2. Base tree boundary | **2a** | Strategy functions `build_tree(X, y, w, *, score, propose_splits, should_stop, rng)`; 2-D `y` and row weights `w` are in the contract from the pilot |
| 3. Pilot correctness claim | **3a + 3b + 3c** | Deterministic parts identical; ensemble distributionally equivalent to sklearn, with the "equivalent" criterion written before the experiment; usefulness vs Orange's Tree and RF |
| 4. Missing values and discrete attributes | **4c** | Pilot uses Orange preprocessing (Continuize + Impute); the contract already carries `is_discrete`/`n_values`; NaN is rejected with a clear message |
| 5. Preprocessors on the regression path | **5a** | Classification-only pilot, no `Fitter`; Question 5 is reopened when regression is added |

### Official names

"ExtDT" (Extended Decision Tree) is the name of the **family**, after Prof. Irfan's
term. It is never used for a single model. The members:

| Official name | Algorithm | Primary source |
|---|---|---|
| Zest Extra Trees | Extremely randomized trees (pilot) | Geurts, Ernst, Wehenkel 2006, *Machine Learning* 63(1) |
| Zest Multi-label Tree | ML-C4.5 | Clare & King 2001, PKDD, LNCS 2168 |
| Zest C4.5 | C4.5 | Quinlan 1993 (book); continuous attributes: Quinlan 1996, *JAIR* 4 |
| Zest UDT | Decision tree for uncertain data | Tsang et al. 2011, *IEEE TKDE* 23(1) |
| Zest Extenics DT | Extenics-based extension decision tree | No canonical paper yet (research file, section B) |

"Extension DT" is renamed **Zest Extenics DT** so that it cannot be confused with the
family name ExtDT. Raditya's 26 Nov quote above keeps the old wording.

Citation rule: the algorithm of each member is specified from its original (primary)
paper, cited as the official journal or proceedings version, not the copy URL that was
read. More recent papers can be added in the report's literature review as a
complement, not as a replacement.

## Question 1. Write from scratch (NumPy) or wrap sklearn

### 1a. Base tree written from scratch in zestcore (pure NumPy)

- Consistent with CLAUDE.md and ADR 0003: zestcore holds the algorithm, the adapter only
  wraps.
- The 2I/(Hs+Hc) score can be written directly, as can C4.5 gain ratio, multi-label
  entropy, and UDT fractional weights. All family members share the same code.
- Pilot results will not be identical to sklearn, because the random number generator
  and the order of attribute sampling differ. Only distributional equivalence can be
  claimed (Question 3).
- Speed risk: node building runs in Python. Extra Trees is relatively light (one random
  threshold per candidate attribute, can be vectorized per node), but a 100-tree
  ensemble on bank-full (45211 rows) has never been measured. The time must be measured,
  not assumed.

### 1b. Wrap sklearn `ExtraTreesClassifier` like `RandomForestLearner`

- Least code (the `SklLearner` pattern). For the same seed, results are identical to
  sklearn, and fast.
- There is no code in zestcore, so the rule "orangecontrib only wraps zestcore" is
  broken, or a written exception is needed.
- The paper's 2I/(Hs+Hc) score cannot be used without writing a Cython `Criterion`. As a
  result the pilot becomes "sklearn's Extra Trees", not the Geurts 2006 version.
- Nothing can be reused by C4.5, UDT, or multi-label. The "one base tree" decision only
  takes effect from the second member, so the pilot does not test the base tree at all.

### 1c. NumPy base tree with a selectable score: `entropy` and `paper`

Same as 1a, plus an `entropy` score mode (plain information gain, like
`criterion="entropy"` in sklearn) next to the paper's 2I/(Hs+Hc) score.

- The comparison with sklearn can be split into two steps:
  1. `entropy` mode vs sklearn: differs only in random numbers.
  2. `paper` mode vs `entropy` mode: differs only in the score function.
  In 1a, these two differences are mixed into one number.
- The cost is one extra score function with its tests. In the widget, this mode can be
  hidden.

## Question 2. Base tree boundary and extension points

The goal is that E/D/C (the next members) only *add* code, not *change* the base tree.
The four extension points from the brief (split criterion, threshold selector, stopping
rule, ensemble aggregation) turn out not to be enough. The table below maps what each
member needs. The source is general knowledge of these algorithms and has not been
rechecked against each paper (see Status).

| Need | Extra Trees | Multi-label | C4.5 | UDT | Extension DT |
|---|---|---|---|---|---|
| Split criterion | 2I/(Hs+Hc) | multi-label entropy | gain ratio | weighted entropy | ? |
| Threshold selector | random in node [min, max] | exhaustive | best cut by gain, stored as the largest training value ≤ midpoint (whole training set) | exhaustive over pdf points | ? |
| Attribute selection | K random | all | all | all | ? |
| Target y shape | 1 class column | **n × L matrix** | 1 column | 1 column | ? |
| Row weights | no | no | **yes** (fractional missing) | **yes** (fractional tuples) | ? |
| Multiway discrete split | optional | optional | **yes** | ? | ? |
| Post-build | no | no | **pruning** | ? | ? |
| Ensemble aggregation | yes | no | no | no | ? |

What the four points from the brief do not cover is marked in bold:

- **Target shape.** Multi-label changes the leaf from "count per class" to "frequency
  per label". If the base tree assumes a 1-D y, the second member already has to change
  the base tree.
- **Row weights.** C4.5 and UDT split one row across several branches with fractional
  weights. If weights are not there from the start, the third member has to change the
  base tree.
- **Pruning.** This is a step after the tree is built, not part of the stopping rule.

### 2a. Strategy functions (callable parameters)

`build_tree(X, y, w, *, score, propose_splits, should_stop, rng)` in zestcore. Each
family member is a set of functions. Ensembling and pruning are separate functions that
call or take a tree.

- Pure NumPy, and each function can be tested on its own against brute-force numbers,
  as in `tree_internals_check.py`.
- Consistency between functions is not enforced by the structure. For example, a
  multi-label score given a 1-D y only fails at run time, so upfront validation is
  needed.

### 2b. Base class with overridden methods

`BaseTree` has `_score`, `_propose_splits`, `_should_stop`, and `_leaf_value`. Each
family member is a subclass.

- Easier to read for readers used to OOP, and fits Orange's `Learner`/`Model` pair.
- There is a risk of inheritance coupling. Subclasses often end up depending on the
  internal call order, so a change in `BaseTree` can silently break other members.

### 2c. Data contract only, no shared framework

The base tree only defines the node structure (arrays `feature`, `threshold`,
`children`, `value`, `weight`) and the prediction function. Each member writes its own
builder.

- Simplest for the pilot, and the node contract is still shared.
- The recursion logic and stopping rules are duplicated in every member. This departs
  from the intent of the "one base tree" decision.

Consequence for all options: if a 2-D `y` and `w` are not in the contract from the
pilot, the "add, not change" promise does not hold for multi-label or C4.5. These two
add no meaningful pilot code (y can be `(n, 1)` and w can be all 1), but they must be
tested from the start.

## Question 3. Pilot correctness claim

Pilot results cannot be identical to sklearn (Question 1). Per CLAUDE.md, that is a
valid finding and its cause must be written down. There are three layers of claims,
which can be taken partly or all together.

### 3a. Deterministic components: identical

This covers the score function vs brute-force computation, the threshold always lying
in the node's [min, max], the stopping rule, and predictions of a hand-built tree.
Results are tested with `np.allclose` and the maximum difference is reported, as in
Stage 1. This claim is strong and cheap.

### 3b. Ensemble: distributionally equivalent to sklearn

- Matched settings: `n_estimators`, `max_features` = K, `min_samples_split` = n_min,
  `bootstrap=False`, `criterion="entropy"` (compared with the `entropy` mode in 1c).
- Experiment design: R seeds × repeated stratified k-fold CV (for example 10 × 10), then
  mean ± sd of accuracy/AUC per dataset.
- **The "equivalent" criterion must be written before looking at the numbers.** For
  example: mean difference < x, or a paired per-fold test with a given threshold. Setting
  the criterion after seeing the numbers amounts to covering a difference with a loose
  tolerance.
- Known differences that must be recorded:
  - The RNG and the order of attribute sampling differ.
  - sklearn skips constant attributes when drawing K attributes.
  - Aggregation differs. sklearn averages probabilities, while Geurts 2006 uses majority
    voting for classification (§2.1, p. 6; checked 3 Dec 2026, claim 2).
  - K rounding differs. The paper rounds √n to the nearest integer (§2.2.2.5, p. 8),
    sklearn takes the floor.

### 3c. Performance vs Orange's Tree and Random Forest

Comparison through Test and Score with the same folds, plus `.ows` evidence. This is not
a correctness claim but a usefulness claim. The reference settings must be stated:

- Tree uses the widget defaults (`binarize=True`, etc., Claim 1).
- RF uses Continuize + SklImpute.

Consequence: 3a + 3b prove "the implementation is correct", 3c answers "is it useful".
Without 3b, the pilot claim is only "plausible". Without 3a, a failure in 3b is hard to
trace to its cause.

## Question 4. Missing values and discrete attributes: in the tree or in preprocessing

ADR 0002 sets preprocessing through Orange preprocessors, with zestcore only taking
ready-to-use numeric X, "unless a model genuinely needs special preprocessing". Orange's
Tree itself falls under that exception, since it has no preprocessors (Claims 1, 3, 5).

### 4a. Handled in the tree

zestcore takes X with NaN, plus simple metadata as plain NumPy arrays: `is_discrete` and
`n_values` per column.

- This is the only way C4.5 can be compared with J48, which has multiway discrete
  splits and fractional missing handling internally. UDT also needs a special
  representation.
- This becomes the first exception to ADR 0002, and it must be written down. zestcore
  starts carrying column metadata, which ADR 0002 option 1 avoided.
- The adapter still uses `HasClass` (rows with a NaN target are dropped). This is the
  same as Orange, Claim 5a.

### 4b. Orange preprocessing (the `SklLearner` pattern: Continuize + Impute)

- Fully consistent with ADR 0002, and zestcore stays smallest.
- The pilot comparison with sklearn is fair, because sklearn also takes one-hot,
  already-imputed data.
- One-hot changes Extra Trees' behavior. The K random attributes are drawn from the
  indicator columns, not from the original attributes, so discrete attributes with many
  values are picked more often. This departs from Geurts, which handles categorical
  attributes directly.
- C4.5 and UDT will still need 4a later, so the zestcore input contract changes midway.

### 4c. Staged: the pilot uses 4b, the input contract already has slots for 4a

`build_tree` takes `is_discrete`/`n_values` from the start (pilot: all continuous) and
allows NaN in the contract. The pilot itself rejects NaN with a clear message.

- The pilot stays simple, and later members only add without changing function
  signatures.
- Some parameters are unused in the pilot, and that has to be explained when defending
  the code.

Consequence for all options: if the adapter has default preprocessors and the user
connects a Preprocess widget, the default preprocessors are **replaced**, not added to
(`Orange/base.py:53-58`). Under option 4b, this means NaN can reach zestcore through the
GUI. Input validation in the adapter or in zestcore is required under every option.

## Question 5. Preprocessors lost on the regression path

Finding T2b-1: a `Fitter` drops the `preprocessors` kwarg if the regression learner's
`__init__` does not name it. For ExtDT, this means preprocessors from the widget are
lost with no message at all if the adapter uses a `Fitter` and its regression learner
forgets to name that parameter.

### 5a. Classification-only pilot, no `Fitter`

`ZestExtraTreesLearner` is directly a classification `Learner`.

- The problem does not arise in the pilot. Extra Trees does have a regression variant,
  but the sklearn reference is classification.
- The problem is only postponed. As soon as regression is added, Question 5 comes back.
  Non-Fitter learners also do not get `use_default_preprocessors = True` from the widget
  (Question 4).

### 5b. Own `Fitter`, both learners must accept `preprocessors` + a marker test

Both `__init__` methods name `preprocessors` explicitly. The test mirrors
`check_claim1`: the marker must reach the classification learner **and** the regression
learner.

- One widget can serve both target types, like the Tree widget, and the default
  preprocessors stay active because of the Fitter (`owlearnerwidget.py:203-204`).
- More code, and the marker test must be maintained for every family member.

### 5c. No Preprocessor input from the widget

Preprocessors are fixed in the learner class, and the widget does not forward a
Preprocessor input.

- The problem disappears entirely and the behavior is easy to explain.
- Unlike every Orange learner widget, which has a Preprocessor input
  (`owlearnerwidget.py:92`). Users used to connecting Preprocess will be surprised that
  the input is missing.

Consequence for all options: the adapter shape chosen becomes the template for every
family member, so the choice should be made before the pilot. The marker test (5b) can
be added under any option and is cheap.

## Status

### Handoff 26 Nov 2026 (T2b-2)

**Done**

- Draft of this ADR (status `proposed`), with Raditya's family-order decision and five
  questions with their options. No zestcore code.
- The sklearn 1.5.2 and Orange 3.40.0 facts in the Context section were checked against
  the installed code. The NaN fact for `ExtraTreesClassifier` was checked by running a
  fit.
- Notion: the T2b task notes were filled in and its status set to Done. A 📊 Report was
  sent to the PM.

**Unverified / needs attention**

- The paper claims in this ADR were originally written from general knowledge, because
  the research file did not exist yet when the draft was made. The cross-check against
  `docs/research/extdt-kandidat-rujukan.md` (commit e312660) is in the section "Paper
  claim cross-check against the research file" below. Options and recommendations were
  not changed.
- Canonical names: fixed on 3 Dec 2026, see "Official names" in the Decision section.
  There is no `GLOSSARY.md`; the Decision section is the reference for now.

### Paper claim cross-check against the research file (26 Nov 2026)

Label meanings:

- **matches**: the content is the same as in the research file, and the research file
  does not mark it [unverified].
- **differs**: the research file states something else.
- **unverified**: the research file does not discuss it, or marks it [unverified].

The research file itself is not a primary source, so the label "matches" means
consistent with the research file, not checked directly against the PDF.

| No | Claim in ADR 0004 (location) | Research file content | Status |
|---|---|---|---|
| 1 | Extra Trees score in Geurts 2006 = 2I/(Hs+Hc), not in sklearn (Context, 1b, 1c, Q2 table) | Section A: the paper uses normalized information gain 2·I/(H_s+H_c), sklearn gini/entropy/log_loss | **matches** |
| 2 | Geurts 2006 uses majority voting, sklearn averages probabilities (3b) | Not discussed at all | **unverified**: still needs checking against the Geurts PDF |
| 3 | C4.5 threshold = largest data value ≤ midpoint (Q2 table) | Section D only mentions gain ratio, fractional missing, pruning CF=0.25, subtree raising, and the MDL correction. The threshold rule is not mentioned | **unverified**. What **matches** the Q2 table: gain ratio, weights for fractional missing, and pruning |
| 4 | UDT needs row weights (fractional tuples), weighted entropy, exhaustive threshold over pdf points (Q2 table) | Section C: UDT searches splits over pdf intervals (s=100 sample points). The `sample_weight` approach is called "only an approximation, not UDT-style split search over pdf intervals (inference)". Fractional tuples are not mentioned | **partly differs**: split search over the pdf matches, but the research file states that row weights alone are not enough for UDT. Fractional tuples **unverified** |
| 5 | Multi-label: multi-label entropy (Clare & King 2001), target n × L, leaf = frequency per label (Q2 table, Q2 point "Target shape") | Section E: entropy −Σ[p log p + q log q] and the leaf holds a **set of labels**. Gain vs gain ratio and the leaf labeling rule **[unverified]** | Entropy **matches**. Leaf content **differs**: the paper says a set of labels, the ADR says frequency per label. Leaf labeling rule **unverified** |

### Claims 2-5 checked against the papers (3 Dec 2026, T2b-2)

How the check was done: the PDFs are not stored in the repo (copyright). Each paper was
read as extracted text from the URL listed in the research file. Quotes are verbatim
from that text; math symbols in the extraction are sometimes garbled, so formulas are
paraphrased and marked as such. A model summary of a PDF was not accepted as evidence.

| No | Source read | What the paper says | Verdict for the ADR text |
|---|---|---|---|
| 2 | Geurts, Ernst, Wehenkel 2006, *Machine Learning* 63:3-42 ([PDF](https://www.personal.soton.ac.uk/cz1y20/Reading_Group/mlts-2024s/week10/Extremely_randomized_trees.pdf)) | §2.1, p. 6: "The predictions of the trees are aggregated to yield the final prediction, by majority vote in classification problems and arithmetic average in regression problems." §2.2.2.7, p. 8 repeats it: "we used majority vote for classification problems". §2.2.2.5, p. 8: "K = √n in classification, rounded to the closest integer" | **Confirmed.** Geurts aggregates by majority vote; sklearn averages probabilities. Also settles the K rounding that the research file marked [unverified]: the paper rounds to the nearest integer, sklearn takes the floor. Both differences go into 3b |
| 3 | Quinlan 1996, "Improved Use of Continuous Attributes in C4.5", JAIR 4:77-90 ([arXiv cs/9603103](https://arxiv.org/abs/cs/9603103)) | §2, p. 78: "Every pair of adjacent values suggests a potential threshold t = (vi + vi+1)/2". "The threshold that yields the best value of the splitting criterion is then selected." §3, p. 80: "the threshold t is chosen instead to maximize gain" (gain picks t; gain ratio, with the MDL correction, then compares attributes) | **Not confirmed.** The paper only describes midpoints as candidates. It says nothing about replacing the midpoint with the largest training value ≤ midpoint. That rule needs the C4.5 book (1993) or the R8 / J48 source. Until then, the Q2 table entry reads "midpoint (snapping to a data value: unverified)". New detail for C4.5: t is chosen by gain, not by gain ratio |
| 4 | Tsang et al. 2011, *IEEE TKDE* 23(1) ([HKU PDF](https://repository.hku.hk/bitstream/10722/152447/1/Content.pdf)) | §3.2: "we split tx into two fractional tuples tL and tR." "Tuple tL is assigned a weight of wL" (paraphrase of the formula: wL = wx · pL, pL = pdf mass left of the split point). §5.1, Def. 6: class counts take "into account both the probability of occurrence of that class in the interval and the tuples' weights". §4.2: "there are at most ms − 1 possible split points" (s pdf sample points per tuple); §5.3: entropy is computed "for all pdf sample points" | **Confirmed.** UDT needs row weights (fractional tuples, weight = parent weight × pdf mass), weighted entropy, and a split search over pdf sample points. This is consistent with the research file: row weights are needed, and they are not enough on their own, because the pdf of each fractional tuple is also carried down the tree. The entropy formula (Eq. 1) is written without weights; the weighted counts come from Def. 6 |
| 5 | Clare & King 2001, PKDD, LNCS 2168 ([Springer PDF](https://link.springer.com/content/pdf/10.1007/3-540-44794-6_4.pdf)) | §2.2: entropy "−Σ ((p(ci) log p(ci)) + (q(ci) log q(ci)))" with q(ci) = 1 − p(ci). Gain: "considering the information gain"; the term "gain ratio" does not appear. Items in several classes: "we count it twice". Leaves: "allow leaves of the tree to potentially be a set of class labels" | **Entropy confirmed. Leaf content differs.** The paper's leaf is a set of labels, and the rule for choosing that set is not given. The ADR's "frequency per label" is our design choice, not the paper's: the base tree stores per-label frequencies, and the multi-label member turns them into a label set with a rule that we must define and document. Criterion is plain information gain (not gain ratio) |

Consequences for the text above (option text unchanged, as this check only corrects
facts):

- Q2 table, C4.5 threshold: midpoint per Quinlan 1996; snapping to a data value was still
  unverified on 3 Dec. Confirmed on 30 Dec 2026, see "Claim 3 checked against the source
  code" below.
- Q2 table, multi-label: the leaf stores frequency per label (our choice); the paper
  outputs a set of labels with an unspecified selection rule.
- 3b: the aggregation difference (majority vote vs probability average) and the K
  rounding difference (nearest vs floor) are now confirmed and must be listed as known
  differences.

### Claim 3 checked against the source code (30 Dec 2026)

**Verdict: confirmed, with one precision.** C4.5 picks the cut at a midpoint, then stores
the largest value of the attribute that is ≤ that midpoint. The search covers the
**whole training set**, not only the rows in the node. This supersedes the "not
confirmed" verdict for claim 3 in the table above. Sources and line numbers:
`docs/research/c45-threshold-snap.md`.

| Source | Midpoint | Snap | Rows searched |
|---|---|---|---|
| C4.5 Release 8 (Quinlan) | `contin.c:160` | `contin.c:189`, `GreatestValueBelow` at `:208-228` | all items, `0..MaxItem` |
| Weka 3.8 J48 | `C45Split.java:310` | `C45Split.java:407-423`, called from `C45ModelSelection.java:193-195` | `m_allData`, the full training data |

What this means for Zest C4.5:

- **It is not Orange's rule.** Orange stores the largest value on the left side *of the
  node* (Claim 4 in `docs/orange-tree-internals.md`). If a node has 3 and 9 as neighbours
  and another branch holds a 5, the midpoint is 6: C4.5 stores 5, Orange stores 3. The
  two agree when no training value lies between the node's left value and the midpoint.
- **Training rows are a weak test of the rule.** In an unpruned tree, the midpoint, C4.5
  and Orange rules route the training rows identically. After subtree raising (on by
  default in R8 and J48), the midpoint and C4.5 still agree, because no training value
  lies between their thresholds, but Orange's rule can differ, because rows from other
  branches are rerouted. A test must therefore compare the stored thresholds, or use new
  rows that fall between them.
- **Suggested implementation (not decided):** snap after the tree is built and before
  pruning, using the full column. This is the order in R8 and J48. `propose_splits` only
  receives the node's rows, so it cannot apply the rule, and the `build_tree` contract
  would not have to change.
- **J48 as the oracle:** keep its default. The option `-doNotMakeSplitPointActualValue`
  turns the snap off and leaves the midpoint.

Not checked: the text of the 1993 book (§2.4, from p. 25), which describes Release 5, and
a run of R8 or J48. Quinlan's official R8 archive is online but has not been downloaded or
compared; R8 was read from two public copies. The verdict rests on reading the source.

Other findings from the research file that touch the ADR text. They are only recorded
here; the option text is not changed.

- **1b** states that wrapping sklearn provides nothing reusable for multi-label.
  According to section E, `DecisionTreeClassifier` with a 2-D y and
  `criterion="entropy"` gives an impurity equivalent to ML-C4.5 entropy divided by L.
  This means sklearn can still serve as a partial reference for multi-label.
  - The 298/300 test in the research file was run with sklearn 1.9.1, not 1.5.2.
  - That test is also unpublished.
- **Q2 table, Extra Trees, "multiway discrete split: optional".** According to section
  A, the paper uses random subset splits (two branches) for nominal attributes, not
  multiway.
- **Q2 table, Extension DT, all "?".** Section B: a matter-element model, discretization
  with a dependent function, then an ID3 tree (information gain), then an extension
  transform on the rules. No code, public dataset, or accuracy numbers.
- **Rounding of K.** sklearn uses floor, the paper says "rounded" (section A, marked
  [unverified]). This matters for 3b, because `max_features` has to be matched.
- **Multi-target in the adapter.** Section E: `TreeLearner`/`SklTreeLearner` do not set
  `supports_multiclass`, so multi-target data triggers a `TypeError`. A multi-label
  adapter needs `supports_multiclass = True`.

**Next steps (proposed order, schedule set by the PM)**

1. ~~Raditya picks options for Questions 1-5 and changes the status to `accepted`.~~
   Done 3 Dec 2026.
2. ~~Check the still-unverified claims against the PDFs.~~ Done 3 Dec 2026 (see above).
   The remaining item, the C4.5 rule that snaps the threshold to a data value, was
   settled from the R8 and J48 source on 30 Dec 2026 (see "Claim 3 checked against the
   source code").
3. ~~Write the "equivalent" criterion (3b) before the experiment.~~ Done 8 Dec 2026, see
   "Equivalence criterion for 3b" below.
4. Break the pilot into implementation tasks: a small score-function example on iris
   (3a), then a single tree, the ensemble, the adapter, and the widget.

### Decisions made during implementation

Score functions (`zestcore/extra_trees.py`, 7 Dec 2026):

- Source of the `paper` score: Geurts et al. 2006, Appendix A, p. 29, which credits the
  normalization to Wehenkel & Pavella (1991), *Automatica* 27(1):115-134. Checked
  against the PDF. The paper's bibliography lists "Quinlan (1986). C4.5"; the C4.5
  book is from 1993, and Quinlan 1986 is "Induction of decision trees".
- Entropy is in bits (log2). The paper writes "(log) entropy" without a base. The base
  cancels in 2I/(Hs+Hc) and does not change the order of splits in `entropy` mode.
  sklearn's root impurity on iris is log2(3), so sklearn also uses bits.
- A split where one side is empty, or has total weight 0, is rejected with
  `ValueError`. The paper does not cover this case (Hs = 0). The threshold selector
  must guarantee both sides are non-empty.
- `y` must have shape (n, 1). More than one column is rejected until the multi-label
  member adds its own score, since multi-label entropy is a different formula.

Single tree (`build_tree`, `propose_extra_trees`, `stop_extra_trees`, 7 Dec 2026):

- Tree layout: flat arrays `feature`, `threshold`, `left`, `right`, `value` (weighted
  class sums per node), node 0 is the root and a parent always has a smaller index
  than its children. Leaves have `-1` in `feature`, `left`, `right`.
- Candidate attributes follow the paper: K attributes drawn without replacement among
  those that are not constant in the node, with constant meaning max == min exactly.
  sklearn 1.5.2 instead counts drawn constant attributes towards K and uses a 1e-7
  tolerance (`_splitter.pyx:735-777`). This is a known difference for 3b.
- Thresholds follow sklearn 1.5.2: uniform in [min, max), replaced by min if it
  equals max, and `x <= t` goes left (`_splitter.pyx:785-792`, `:1006`). Both sides
  are then never empty. The paper writes [min, max] and does not cover empty sides.
- Stopping rule from the paper's Table 6: fewer than n_min rows, one class only, or
  all attributes constant. n_min counts rows, not weights.
- `is_discrete` is accepted in the signature (option 4c) but any discrete attribute is
  rejected in the pilot, as is NaN in X.
- First timing, not a benchmark: one tree on synthetic data of bank-full's size
  (45211 x 48, K = 7, n_min = 2) took about 9 s in this implementation.

Review fixes (7 Dec 2026):

- Row weights must be > 0. A zero-weight row passed the old check (w >= 0) and then
  made `build_tree` fail mid-tree, because the threshold rule guarantees rows on both
  sides, not weight. With w > 0 the two are the same, so the empty-side check above
  now looks at the mask only. The caller (the adapter) drops zero-weight rows first.
- Class codes in `y` must be whole numbers >= 0, checked by value, not dtype, because
  Orange's `Table.Y` is float64. NaN (a missing class in Orange) is rejected.
- `n_values` (option 4c) is deferred until discrete attributes are supported. Only
  `is_discrete` is in the signature, and it must have shape (p,).
- Known difference for 3b: sklearn keeps rows with `sample_weight = 0`, so they still
  count towards the node's min/max for the threshold and towards |S| for n_min. Zest
  never sees those rows, so trees can differ when the input has zero weights.
- `build_tree` uses an explicit stack instead of recursion, since a tree can be deeper
  than Python's recursion limit (1000). Node order is still pre-order; 200 trees
  (iris and wine, 50 seeds, both scores) were identical to the recursive version.

Ensemble (`build_forest`, `forest_predict_proba`, 9 Dec 2026):

- `build_forest(X, y, w, *, n_trees, K, n_min, score, seed)` builds n_trees trees on
  all rows (no bootstrap). The per-tree seeds were not covered by the 3b criterion;
  Raditya decided: `np.random.SeedSequence(seed).spawn(n_trees)`, and tree i uses
  `np.random.default_rng(child_i)`. Each tree's random stream depends only on the
  model seed and i, so trees could later be built in parallel without changing results.
- `forest_predict_proba(trees, X, n_classes)` returns each class's share of tree
  votes. A tree votes for the class with the largest share in its leaf; a tie goes to
  the lowest class index (`argmax`), as fixed in the 3b criterion.

Orange adapter (`orangecontrib/zest/extra_trees.py`, 11 Dec 2026):

- `ZestExtraTreesLearner` is a plain classification `Learner` (option 5a) and
  `ZestExtraTreesModel` a `Model` whose `predict` returns the vote shares from
  `forest_predict_proba`; Orange's `Model.__call__` takes the argmax as the value.
- Default preprocessors are the same as Orange's `SklLearner`: `HasClass`,
  `Continuize`, `RemoveNaNColumns`, `SklImpute` (option 4b inside 4c). New data
  reaches the model through the model domain, so it is continuized and imputed with
  the training statistics.
- Defaults follow the paper: 100 trees, K = √p rounded to the nearest integer
  (§2.2.2.5, p counted after preprocessing; sklearn's `"sqrt"` takes the floor, so wine
  gets K = 4 here and 3 in sklearn), n_min = 2, `paper` score. `random_state` is the
  `build_forest` seed and defaults to 0, so a refit gives the same model.
- Row weights from the table are passed to zestcore. Rows with weight 0 are dropped
  before fitting; negative, NaN or infinite weights, or all weights 0, are rejected.
- Rejected input raises a dedicated `ValueError` subclass: `NoUsableAttributesError`
  and `SparseDataError` (reused from the PCA adapter), `DiscreteAttributesError`,
  `MissingValuesError`, `MissingClassError`, `InvalidWeightsError`. These can only
  happen when preprocessors from the widget replace the defaults. A continuous class is
  refused through `incompatibility_reason`, which Orange's learner widgets check before
  fitting.
- `predict` on a raw array with NaN raises `MissingValuesError`. Without the check a
  NaN fails every `x <= t` test and silently goes right.
- The tests compare the adapter with calling `build_forest` directly, on rows that were
  not used for training. On training rows every pure-leaf tree predicts the row's own
  class, so a wrong seed, K or score would still pass.

Widget (`orangecontrib/zest/widgets/owzestextratrees.py`, 14 Dec 2026):

- `OWZestExtraTrees` subclasses Orange's `OWBaseLearner`, like the Random Forest
  widget. It gets the Data and Preprocessor inputs, the Learner and Model outputs, the
  name field and auto-apply from the base class. The learner needs
  `__returns__ = ZestExtraTreesModel` for the base class to type the Model output.
- Settings: number of trees, K (unchecked means √p rounded, computed by the learner),
  n_min and the split score (`paper` or `entropy`). Defaults equal the learner's. The
  seed is not shown; it stays at the learner default 0, so the same data and settings
  always give the same model.
- `supports_sparse = False`, so a sparse X is refused by the base class before fitting.
  A table that only becomes sparse in Continuize still reaches the adapter and gets
  `SparseDataError`.
- Each dedicated exception from the adapter has its own error message, mapped in
  `show_fitting_failed`. Any other exception keeps the base class's "Fitting failed"
  message. `OWBaseLearner.update_model` catches every exception, and the widget does not
  override it, so it behaves like Orange's own learner widgets.

### Equivalence criterion for 3b (8 Dec 2026)

Raditya fixed this criterion before any ensemble result existed. Any change to it needs
a recorded revision of this ADR; it is never changed after looking at results.

**Datasets and preprocessing**

- iris (Orange) and wine (`sklearn.datasets.load_wine`, saved once as
  `tests/data/wine.tab` and loaded from there by `tests/datasets.py`, so the same file
  opens in Orange's File widget for 3c). Both are continuous with no missing values and
  get no preprocessing, so any difference comes from the algorithm. wine is added
  because iris is easy enough that both models can score high without being tested much.
- heart_disease (Orange): binary class, with discrete attributes and missing values.
  `Continuize()` then `Impute()`, both with Orange defaults, fitted on the training rows
  of each fold. The same transformed X goes to both models.
- bank-full is left out of 3b: the 10 x 10 design is too slow with the current tree, and
  its 88:12 class balance makes accuracy a weak measure. It was planned for 3c, but is
  left out there too for the same speed reason (14 Dec 2026, see
  `evidence/extra_trees/README.md`); it can be added to either once the tree is faster.

**Design**

- 10 repetitions of stratified 10-fold cross-validation. Repetition r (0-9) splits with
  Orange's `CrossValidation(k=10, stratified=True, random_state=r)`, which is
  `StratifiedKFold(10, shuffle=True, random_state=r)`. Folds are numbered 0-9.
- Paired: in each (repetition, fold) Zest and sklearn train and test on the same rows.
  Both get model seed 100·r + fold (Zest through `np.random.default_rng`, sklearn through
  `random_state`); the generators differ, so the same integer does not make them match.
- Settings for both models: M = 100 trees (Geurts 2006 and the sklearn default),
  `bootstrap=False`, `criterion="entropy"` against Zest's `entropy` score,
  n_min = `min_samples_split` = 2, and K passed explicitly as an integer: iris 2,
  wine 3, heart_disease 5 (floor of √p, p counted after Continuize).
- Zest's ensemble gives each class the share of trees that vote for it, and breaks ties
  towards the lowest class index, as `argmax` does. With n_min = 2 every leaf in these
  datasets is pure (no duplicate rows with different classes), so this share equals
  sklearn's average of tree probabilities.

**Metrics**

- Primary: classification accuracy and AUC, computed with Orange's `CA` and `AUC`
  scorers. Both are computed from all test rows of one repetition, as in Test and Score
  (`Validation.score_by_folds = False`); AUC is one-vs-rest weighted by c·(N−c) for
  more than two classes. A `Results` object built by hand must set
  `score_by_folds=False`, because the constructor's default is `True`, which would
  average AUC over folds.
- Secondary, reported only: log loss and the Brier score, mean over rows of
  Σ_k (p_k − y_k)². The log loss clipping eps cannot be set: Orange 3.40's `LogLoss`
  ignores its `eps` argument, and sklearn 1.5.2's `log_loss` uses
  `np.finfo(y_pred.dtype).eps`. Probabilities are therefore passed as float64. The
  Brier score does not clip.
- The unit of comparison is the per-repetition value, giving 10 paired differences per
  dataset and metric. Folds within a repetition share training rows and are not used as
  independent observations.

**Test and margins**

- TOST as a paired t-test on the 10 differences, α = 0.05: the 90% confidence interval
  of the mean difference (Zest − sklearn) must lie inside [−δ, +δ]. The interval is
  d̄ ± t(0.95; 9)·s/√10, where d̄ and s are the mean and standard deviation (ddof=1) of
  the 10 differences.
- δ = 0.02 for accuracy (about 3 of 150 rows on iris, below a difference that would
  matter in Test and Score) and δ = 0.01 for AUC, which is finer because it uses the
  ranking of probabilities.
- All 6 tests (3 datasets x 2 metrics) must pass. Because all must pass, α is not
  corrected.
- Positive control, run first with the same design and margins: sklearn against sklearn
  with model seed 100·r + fold + 1000. The control passes when all 6 of its intervals
  lie inside [−δ, +δ].

**Outcomes**

- Pass: the control passes and all 6 intervals lie inside [−δ, +δ].
- Fail: the control passes and at least one interval lies entirely outside [−δ, +δ].
- Not informative: the control fails, or some interval crosses ±δ while none lies
  entirely outside.

**Known differences**

Neutralised by the settings above: K rounding (K is given explicitly), aggregation
(pure leaves, same tie rule), and zero weights (all weights are 1). Accepted and part of
what is tested: the RNG and sampling order, constant attributes (sklearn counts drawn
constant attributes towards K, Zest draws K among non-constant ones; Zest gets no
sklearn-compatible mode), and float32 (the ensemble's `fit` in
`sklearn/ensemble/_forest.py` casts X to float32 and then calls each tree with
`check_input=False`; Zest uses float64; expected effect small).

**After a fail**

1. Rerun all 3a tests. If one fails it is a bug, and 3b is not discussed until it is
   fixed.
2. Test the known differences one at a time with a throwaway patch in the experiment
   script, not in zestcore, using the same design and margins. Start with constant
   attributes. A difference is named as the cause only if its patch moves the interval
   inside [−δ, +δ].
3. If no patch explains it, record "fail, cause unknown".

A rerun is allowed only after fixing a proven bug, with the same splits and seeds, and
both runs are reported. Rerunning with new seeds and no code change is not allowed.

A fail with a proven cause does not block the pilot. The claim is written as it is ("3a
identical, 3b equivalent except on [dataset], cause documented"), the work continues to
3c and the widget, and Prof. Irfan is informed. A not-informative result or a fail with
no known cause stops the pilot until Prof. Irfan has been told, and the PM gets a
blocker if the schedule is at risk.
