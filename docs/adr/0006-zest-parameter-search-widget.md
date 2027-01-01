---
status: accepted
---

# Zest Parameter Search widget: grid and random search in one widget

## Summary

**Problem.** In Orange, users who do not write code cannot tune several parameters at once and
judge the result honestly. Parameter Fitter varies one integer parameter and has no output.

**What is built.** One widget with grid search and random search. It sends a learner that
tunes itself each time it is trained, so Test and Score stays honest. It also outputs a model
and a table of all candidates. A run starts only with Start and can be cancelled.

**Models and parameters** (classification only):

| Model | Tuned |
|---|---|
| SVM | C and gamma |
| kNN | number of neighbours |
| Random Forest | minimum rows in a leaf, proportion of columns per split |

Candidates are scored by AUC, averaged over the inner folds (5 by default).

**Validation.** Grid must match scikit-learn's `GridSearchCV`: same inputs, probability
difference 0, scores within 1e-12. Random draws are tested against the distribution they
should have. GUI results must equal a script, except for Orange's own SVM, which has no seed.
All limits are fixed before the first comparison.

**Not claimed:**

- That tuning raises the score. In the KMA spike it beat the default SVM on 1 of 4 datasets.
- That random search is better than grid search.
- That the search score is model performance. It tends to be too high.
- That preprocessing, model training and the basic AUC formula were checked independently. Both
  sides use the same libraries for them.

## Context

Every model has parameters that the user must choose, such as C and gamma of an SVM. Grid
search and random search try many values and keep the best one. Prof. Irfan asked for one
widget with both methods, because they are similar.

**The problem.** Users who do not write code cannot yet tune several parameters at once in
Orange and judge the result honestly. Orange's Parameter Fitter does not fill this gap:

- It varies one parameter, chosen in a combo box (`owparameterfitter.py:375`), and that
  parameter must be an integer (`owparameterfitter.py:566`).
- Only Random Forest and PLS declare parameters for it
  (`Orange/modelling/randomforest.py:33`, `Orange/regression/pls.py:263`).
- It has no output, so its result must be copied by hand.

**Tuning is not proven to raise scores.** The KMA spike tested a learner that tunes an SVM,
with 196 evaluations per tuning. Its verdict was "Not shown to be useful": each method beat
the default SVM on 1 of 4 datasets, and 2 were needed
([note](../research/komodo-mlipir.md), section 12). That result covers one model on four
datasets. This widget is built because of Prof. Irfan's direction and the gap in Orange, not
because tuning has been shown to help.

**Terms.** An *outer fold* is a fold of Test and Score. An *inner fold* is a fold the widget
makes inside the training rows. A *candidate* is one combination of parameter values. An
*evaluation* is one unique candidate, trained and scored on all inner folds.

File references are to Orange 3.40.0 and scikit-learn 1.5.2 in `site-packages`. Orange's
widget files are named without their folder: `owlearnerwidget.py` is in
`Orange/widgets/utils/`, `owparameterfitter.py` and `owtestandscore.py` in
`Orange/widgets/evaluate/`, and `owrandomforest.py`, `owscoringsheet.py` and
`owsvm.py` in `Orange/widgets/model/`. The measurements below were made while this ADR was
written, with Orange's bundled Python. Their scripts are not in the repo. "Which numbers are
tested again" lists what the tests will repeat.

## Options

The chosen option is in the Decision section named in the first column.

| Topic | Rejected option | Why |
|---|---|---|
| Form (1) | A tool that only explores parameters | Its score is easily mistaken for model performance, and users must copy the parameters by hand. |
| Form (1) | A learner and an exploration tool, equally important | Two workflows in one widget are too much for version 1 (v1). |
| Model source (2) | A Learner input for known model types | More cases to handle than a list. It may be added later. |
| Model source (2) | A Learner input for any learner | Parameter names, types and ranges are unknown, so nothing can be claimed or validated. |
| Models (2) | SVM only | The widget would look like an SVM tool, and no integer parameter would be covered. |
| Models (2) | The three models plus regression | It needs a second metric, a second validation and the epsilon of SVR. |
| SVM ranges (2) | The wider ranges of the LIBSVM guide | They go far beyond what Orange's SVM widget accepts. Users can still widen ours. |
| SVM ranges (2) | The same ranges for C and gamma, but not editable | Users could not react when the best value is at the edge. |
| kNN (2) | Tune k, weights and metric | Tuning categories is out of scope, and it does not fit PSO later. |
| kNN (2) | Tune k, with fixed weights and metric | It removes choices that Orange's kNN widget has. |
| kNN scaling (2) | "Normalize features" off by default | Distances would depend on the units of the columns unless the user acts. |
| kNN scaling (2) | No checkbox | Users would have to know that kNN needs scaling. |
| Random Forest (2) | Tune depth and proportion | Depth needs an "unlimited" value, which has no place on a numeric scale. |
| Random Forest (2) | Tune the number of trees too | More trees mainly make the score more stable and the search slower. |
| Budget (3) | 100 random, 10 × 10 grid | About twice the time for little extra coverage. |
| Budget (3) | 30 random, 5 × 5 grid | The chance of a point in the best 5% of the search area drops from 92% to 79%. |
| Ties (3) | Random choice among ties | It differs from `GridSearchCV` and is harder to explain. |
| Ties (3) | The simplest model | "Simplest" needs its own rule per model. |
| Seed (3) | Separate seeds for candidates and folds | One more setting that most users cannot use. |
| Seed (3) | A new random seed each time | Results could not be repeated. |
| Metric (4) | Let the user choose AUC or accuracy | Two metrics need two validations. Accuracy also has fewer distinct values: 14 against 34-36 for AUC, over 36 combinations in the KMA spike. |
| Metric (4) | AUC pooled over the folds | It differs from `GridSearchCV`, and it mixes probability scales of different models. |
| Small classes (4) | Stop with an error | Data that Orange's own learners accept would be rejected. |
| Small classes (4) | Skip folds without an AUC | Means would come from different numbers of folds. |
| Inputs (5) | Data only | Preprocessing before the widget leaks between folds. |
| Inputs (5) | A Preprocessor that replaces the defaults | It differs from Orange's widgets, and a lone Normalize would fail on categorical data. |
| Table (5) | One extra column per fold | The number of columns would change with the folds and invite misreading. |
| Table (5) | No table | Users could not see how the parameters affect the score. |
| Failures (6) | Stop at the first failure | One bad candidate would throw away a long search. |
| Failures (6) | Skip every `Exception`, as scikit-learn does | Bugs in our own code would be hidden. |
| Starting (7) | Orange's Apply, automatic mode off | New data still starts training (`handleNewSignals`). |
| Starting (7) | Orange's Apply, automatic mode on | Three setting changes would start three searches. |
| Cancel in Test and Score (7) | Stop the old learner when a new one is sent | It covers only some cases and adds state that must be tested. |
| Cancel in Test and Score (7) | A time limit per search | Results would depend on the speed of the computer. |
| Layers (8) | The loop over candidates in `zestcore` | Cancelling, progress and failures would have to pass through the core for no benefit here. |
| Layers (8) | Everything in the adapter | It breaks the rule that formulas live in the core. |
| Grid check | Scores only, tolerance 1e-9 | Looser than needed, and it does not show where a difference starts. |
| Grid check | Only the winner | Wrong scores of other candidates would go unnoticed. |
| Random check | Compare with `ParameterSampler` | Both sides are random, so the test is less sensitive. |
| Random check | Look at histograms | There is no clear limit for passing. |
| GUI evidence | One workflow | Model and Search Results from the GUI would stay unproven. |
| GUI evidence | All datasets and models | It takes long, and the scripted check is stricter. |
| Trial | Skip it, with a written reason | The adoption procedure asks for a trial when Python code exists, and it is cheap. |
| Trial | Count the KMA prototype as the trial | It did not cover the results table, and no GUI run is recorded. |

## Decision

### 1. Scope and method

- The widget is named **Zest Parameter Search**. It opens with the SVM and Grid selected.
- It produces a **learner that tunes itself each time it is trained**. In Test and Score it
  tunes again in every outer fold, so the test rows never influence the parameters.
- v1 covers **classification** with SVM, kNN and Random Forest.
- **Order of work:** SVM, then kNN, then Random Forest. If Random Forest is postponed
  because time is short, v1 is complete with two models and this ADR is updated. The reason
  would be its own randomness and the extra tests it needs.

**Sources.** The definitions come from Bergstra and Bengio (2012), "Random Search for
Hyper-Parameter Optimization", JMLR 13, 281-305
([page](https://www.jmlr.org/papers/v13/bergstra12a.html)):

| In the paper | Page | Here |
|---|---|---|
| Grid search tries every combination of the chosen values | 282 | Same |
| Random search draws independently and uniformly from the space the grid would span | 283 | Same, but duplicates are discarded |
| A log scale means drawing uniformly in the log domain | 290 | Same, for C and gamma |
| Failed trials of a random search may be ignored | 283 | Same |

The paper is used for the definitions, **not** for a claim that random search is better here.
It tested neural networks and deep belief networks, not our three models. It also calls grid
search reliable in one or two dimensions (page 283), and this widget tunes one or two
parameters.

No original paper for grid search was found. The example for C and gamma on a log grid is the
LIBSVM guide (Hsu, Chang and Lin, "A Practical Guide to Support Vector Classification",
section 3.2, version of 4 September 2025). The reference code is scikit-learn's
`GridSearchCV`.

### 2. Models and parameters

Each parameter has a From and a To box. From = To keeps the parameter fixed.

| Model | Parameter | Default range | Input limits | Scale | Type |
|---|---|---|---|---|---|
| SVM | C | 0.1-512 | 0.001-32768 | log | decimal |
| SVM | gamma | 0.0001-10 | 0.000001-100 | log | decimal |
| kNN | number of neighbours (k) | 1-30 | 1-100 | linear | integer |
| Random Forest | minimum rows in a leaf | 1-20 | 1-100 | linear | integer |
| Random Forest | proportion of columns per split | 0.05-1.0 | 0.01-1.0 | linear | decimal |

**All models.** Every candidate gets a **new learner**. A learner that was trained before can
ignore new parameters, because Orange's `Fitter` keeps the learner it made first
(`Orange/modelling/base.py:76-80`).

**SVM.** Fixed: C-SVM, RBF kernel, tolerance 0.001, probabilities on, the widget's seed, and
**no iteration limit**. Other settings are the `SVMLearner` defaults, including its
normalization. The widget shows "Fixed: RBF kernel, no iteration limit"; the documentation
lists everything. Orange's SVM **widget** limits training to 100 iterations by default
(`owsvm.py:67-69`), while the `SVMLearner` class has no limit by default
(`Orange/classification/svm.py:17`). The widget's limit stops many models too early:

| Data and setting | Folds not converged at 100 | Predictions changed without the limit |
|---|---|---|
| iris, C = 1, gamma auto | 0 of 5 | 0 of 150 |
| heart_disease, C = 1, gamma auto | 5 of 5 | 1 of 303 |
| heart_disease, C = 0.1, gamma = 10 | 5 of 5 | 136 of 303 |
| titanic, C = 1, gamma auto | 5 of 5 | 669 of 2201 |

**kNN.** It is included because it represents an integer parameter. It is not an example of
tuning several parameters together, since only k is tuned. The user chooses the
weights (uniform or by distance) and the metric (Euclidean, Manhattan or Chebyshev); they are
not tuned. "Normalize features" is on by default and uses
`AdaptiveNormalize`, which also works on sparse data. Distances depend on units: in
heart_disease, cholesterol alone made up 74% of the squared distance. If To is larger than
the training rows of the smallest inner fold, it is lowered to that number, with a warning.

**Random Forest.** 100 trees by default, 10-1000, not tuned. The widget's seed is used for
every candidate. Other settings are the `RandomForestLearner` defaults. The proportion is
always passed as a decimal, because the integer 1 would mean one column and 1.0 means all. Ten trees
give unstable scores (range of the AUC over 8 seeds):

| Data | 10 trees | 100 trees |
|---|---|---|
| heart_disease | 0.0228 | 0.0100 |
| iris | 0.0162 | 0.0053 |
| brown-selected | 0.0047 | 0.0003 |
| titanic | 0.0004 | 0.0001 |

**Near the edge.** The widget says so when the best value lies within 5% of the range from
either end, measured on the parameter's scale. It stays silent when:

- From = To;
- that end is already at the input limit;
- To was lowered because of the number of rows;
- a tied candidate has a value for that parameter that is not near the edge.

### 3. Candidates

- **Random:** 50 candidates by default, 1-500.
- **Grid:** 7 points per parameter by default (7 × 7 = 49), and 30 for kNN. Points are evenly
  spaced on the scale and include both ends. At most 500 candidates in total. The widget
  shows the total before the run.
- **Grid points of an integer parameter** are rounded with `np.rint`, which sends a value
  exactly halfway to the even number. Equal points are then dropped. This matters at the
  defaults: 7 points for rows in a leaf, 1-20, include 10.5, which becomes 10. The points are
  1, 4, 7, 10, 14, 17 and 20.
- **A single candidate is allowed**, for example when every From = To. It counts as 1
  evaluation.
- **What 50 covers:** with 50 random candidates, the chance of at least one in the best 5% of
  the *search area* is 92%. This is about the area searched and the search score. It does not
  promise a better score on new data.
- **Rough time,** estimated, for one tuning with 50 candidates that runs alone:

  | Case | One tuning |
  |---|---|
  | SVM, heart_disease | 12 s |
  | Random Forest, heart_disease | 48 s |
  | SVM, titanic | 85 s |
  | SVM, titanic, slowest setting measured | about 4 minutes |

  Test and Score with 5 folds takes about five times as long.
- **Pipeline:** create, round, clip to From-To, drop duplicates.
- **Rounding:** 9 decimals on the parameter's scale, so log10 for C and gamma. In the KMA
  spike, a difference of 4e-15 in a position changed the SVM's AUC by up to 0.011.
- **Integers are drawn directly**, not as rounded decimals:

  | Chance of a value (should be 3.3%) | k = 1 | k = 15 | k = 30 |
  |---|---|---|---|
  | Drawn as an integer | 3.3% | 3.3% | 3.3% |
  | Decimal, then rounded | 1.7% | 3.4% | 1.8% |

- **Duplicates** in a random search are discarded and the whole candidate is drawn again. The
  search stops when the budget is reached, when every combination has been tried, or after
  10,000 duplicate draws in a row. The reason is reported.
- **Ties:** the first candidate with exactly the best score wins, as in `GridSearchCV`
  (`sklearn/model_selection/_search.py:840`). Grid order is small to large, with the first
  parameter in the outer loop. Random order is the order of drawing. The widget shows how
  many candidates tied.
- **Seed:** one seed, default 0, for the candidates, the inner folds and the model. The
  generator is `numpy.random.default_rng`, made anew at each training.
- **Record** both the requested budget and the evaluations that were run.
- **Official comparisons** between methods, including PSO later, use equal budgets and
  several seeds that are fixed before the results are seen.

### 4. Scoring

The steps, in this order:

1. Drop rows without a class.
2. Decide the number of inner folds.
3. Split the rows, stratified and shuffled with the seed.
4. Preprocess each fold, using its training rows only.
5. For kNN, find the limit for k from the training rows left in the smallest fold.
6. Make the candidates.
7. Score all candidates.
8. Choose the winner.
9. Train the final model on all training rows, with preprocessing computed again from them.

**Metric.** The search score is the AUC, averaged over the inner folds with equal weights, as
`GridSearchCV` does. Orange's `AUC` class computes it in the adapter. With more than two
classes it weights each class by n × (N − n) (`Orange/evaluation/scoring.py:249-259`). The
standard deviation over the folds uses ddof = 0, the same as `std_test_score`. It is only a
rough hint, because the folds share training rows.

Test and Score pools all folds instead, so its AUC differs even on the same folds:

| Data and model | Mean of folds | Pooled |
|---|---|---|
| wine, kNN | 0.8637 | 0.8584 |
| heart_disease, SVM | 0.8873 | 0.8862 |
| zoo, SVM | 0.9961 | 0.9950 |

**The SVM is scored on probabilities**, as in Test and Score, not on `decision_function`.
scikit-learn makes the probabilities with a separate curve (Platt scaling). At extreme values
of C and gamma its slope can turn around, and the ranking turns around with it:

| heart_disease | Slope | AUC of `decision_function` | AUC of probabilities |
|---|---|---|---|
| C = 1, gamma = 0.04, all folds | normal | 0.85-0.91 | the same |
| C = 512, gamma = 10, fold 5 | reversed | 0.7176 | 0.2824 |
| C = 0.1, gamma = 10, all folds | reversed | 0.64-0.72 | 0.29-0.36 |

Such a candidate gets a low score, and should: Test and Score would use the same
probabilities.

**Number of folds.** The user asks for 2-10 folds, default 5. The number used is the smaller
of that and the **row count of the second largest class**. Every fold then has at least two
classes. Below 2 there is an error. Checked on 5,913 random sets of class sizes, no fold had
fewer than two classes. Training also worked with one training row of the second class, for
all three models.

### 5. Inputs and outputs

| Signal | Content |
|---|---|
| Input Data | Optional. Without it only the Learner is sent. |
| Input Preprocessor | Optional. Runs before the model's default preprocessing, as in Orange's kNN, SVM and Random Forest widgets. |
| Output Learner | The learner that tunes itself |
| Output Model | The model from the run in this widget |
| Output Search Results | All candidates of that run |

- **The user's preprocessor is passed to every inner fold and to the final training.** It is
  not given to `Learner.__init__` of the tuning learner. Orange would then apply it to all
  training rows before the inner folds exist (`Orange/base.py:138-143`), and information
  would leak.
- "Normalize features" stays available with a Preprocessor, and the SVM is still normalized.
- Model and Search Results always come from the same run. Both are cleared when a run
  fails or is cancelled, and when the data changes or is removed.

**Search Results** has one row per candidate, best first; ties are in order of evaluation, so
the first row is the winner.

| Column | Content |
|---|---|
| Order | Number of the evaluation |
| One per parameter | The value, also when the parameter is fixed |
| Search AUC | Mean over the inner folds; empty for a failed candidate |
| Search AUC SD | Standard deviation over the inner folds |
| log10(C), log10(gamma) | SVM only, because no log axis was found in Orange's Scatter Plot |

The columns are in this order. If at least one candidate failed, the table also has a text
column **Failure reason**, empty for candidates that succeeded. Without failures the column does
not exist. It is a meta column, and Data Table shows those on the left.

No column is a target. To keep the search score from being read as model performance:

- The column is always "Search AUC", never "AUC".
- The table is named "Search results (not model performance)".
- The widget says: "Best search AUC: 0.901. This score was used to pick the parameters, so it
  tends to be too high. Use Test and Score to evaluate the model."

**`model.search`** holds the record of the run. It contains only plain Python types (dict,
list, number, text), so reading it needs no Zest class:

| Group | Content |
|---|---|
| Winner | Parameters, Search AUC, SD, number of ties; for Random Forest the columns per split in the final training |
| Settings | Model, method, seed, fixed settings, requested and used ranges |
| Counts | Requested budget and evaluations run, requested and used folds, failed candidates, reason for stopping |
| Details | Every candidate with its score in each fold |

The learner **does not change its own attributes while it trains**, because two threads may
train the same object. Everything about a run is stored in the model.

### 6. Failures and messages

**A failed candidate** is one that raises `ValueError` or `ArithmeticError` while it is
trained or scored, or that gets a score that is not finite. It is skipped and recorded:

- One failed fold fails the candidate, and its other folds are not run. It still counts as an
  evaluation.
- It is not counted in the ties or in the near-the-edge check.

**Everything else stops the run:** any other exception, such as `TypeError`, and every
exception class of Zest itself, even though those derive from `ValueError`. If the final
training fails, the widget shows an error. It does not fall back to the second candidate.

If all candidates fail, there is no winner. This differs from `GridSearchCV` on purpose: with
k = 100 and k = 200 on 75 training rows, every score was `nan` and it still returned k = 100
as the best.

| Situation | Kind | Message |
|---|---|---|
| Target is not categorical | error | Orange's own message |
| Second largest class has fewer than 2 rows | error | "Tuning needs at least 2 rows in two classes. Class 'yes' has only 1 row." |
| A fold has one class left after preprocessing | error | "After preprocessing, a tuning fold has only one class left." |
| No columns left | error | "No features are left after preprocessing." |
| The preprocessor fails | error | Names preprocessing as the source |
| From > To | error | "C: From must not be greater than To." |
| From of k is above the row limit | error | "k starts at 60, but the smallest tuning fold has only 48 training rows." |
| Grid too large | error | "The grid has 900 candidates; the maximum is 500." |
| Chebyshev on sparse data | error | "Chebyshev distance does not support sparse data." |
| All candidates fail, or the final training fails | error | The reason |
| Some candidates fail | warning | "2 of 49 candidates failed and were skipped. First reason: ..." |
| Fewer folds than requested | warning | Requested and used number |
| To of k lowered | warning | Requested and used value |
| Settings changed since Start | warning | "Settings changed. Press Start to apply them." |
| Run cancelled | warning | "Cancelled after 12 of 49 candidates." |
| More than 100 candidates, or more than 300 trees | warning | The run may take long; no time is promised |
| A class has fewer rows than folds | info | It is missing from some test folds |
| Ties | info | "20 of 49 candidates share the best search score; the first one is used." |
| 10,000 duplicates in a row | info | "Only 12 distinct candidates were found in these ranges." |
| Best value near the edge | info | Names the parameter |
| New data | info | "Press Start to tune on this data." |

### 7. Running and cancelling

**Start**

- A run starts only with the **Start** button. There is no automatic Apply.
- Start sends a new Learner only if the settings, the learner's name or the Preprocessor
  changed since the last one was sent. If only the data changed, or the user repeats a
  cancelled run, the old Learner stays, so that Test and Score does not repeat all folds.
- A run uses a **copy** of the settings and the Preprocessor from the moment Start was
  pressed. Later changes show "Settings changed" and do not affect it.
- With invalid settings, Start shows the error, sends no Learner and starts no run.

**Opening a workflow**

- One Learner is sent without Start. Orange creates the widget before the Preprocessor
  arrives, so this first Learner can lack it. It is therefore sent again when the
  Preprocessor arrives, as long as the user has not pressed Start or changed a setting.
- If the saved settings are invalid, the widget shows the error and sends no Learner.

**The run**

- It uses one worker thread through `ConcurrentWidgetMixin`, as Orange's Scoring Sheet does
  (`owscoringsheet.py:170-201`). Progress is shown per candidate ("12 of 49 candidates"),
  then "Training the final model".
- While it runs, Start becomes **Cancel**. The adapter checks for cancellation between folds.
  The button then shows "Cancelling..." and cannot be pressed until the current training has
  ended. Cancelling uses its own exception, which is not a `ValueError`.
- A cancelled run leaves no model, not even from the best candidate so far.
- New data cancels the run. A result of a cancelled run is never shown.

**A lock for the SVM.** scikit-learn's SVM uses one random generator for the whole process
(`sklearn/svm/src/newrand/newrand.h:21`) and trains without Python's global lock
(`sklearn/svm/_libsvm.pyx:221`). Two SVMs trained at the same time can change each other's
probabilities:

| Data | One by one | Two threads | Two threads with a lock |
|---|---|---|---|
| iris, 3 classes | 0 of 100 differ | **18 of 800 differ**, by up to 0.032 | 0 of 800 |
| wine, 3 classes | 0 of 100 differ | **1 of 800 differs**, by 0.025 | 0 of 800 |
| heart_disease, 2 classes | 0 of 100 differ | 0 of 3,000 | 0 of 1,000 |

The adapter therefore holds a `threading.Lock` during each SVM training, not during the whole
run. It lives in the module, not in the learner, because a lock cannot be pickled. kNN and
Random Forest showed no differences and need no lock.

**Cancelling in Test and Score.** Orange has no supported way to tell a learner that it was
cancelled. Test and Score checks only after a learner has finished a fold
(`Orange/evaluation/testing.py:464-470`). The search in the current fold is left to finish,
and its result is dropped. The documentation advises:

- Try a small budget first.
- Set up Test and Score before connecting the Learner.
- After a change, expect the old search to keep running until its fold is done.

### 8. Layers

| Layer | Location | Responsibility |
|---|---|---|
| Core | `zestcore/parameter_search.py` | Number of folds; candidates (create, round, clip, drop duplicates); mean, SD, winner, ties, near the edge |
| Adapter | `orangecontrib/zest/parameter_search.py` | Ranges per model, rows and classes, folds, preprocessing, limit for k, the loop over candidates, training, AUC, failures, cancelling, final model, `model.search`, the table |
| Widget | `orangecontrib/zest/widgets/owzestparametersearch.py` | Settings, messages, thread, Start and Cancel |

- The core receives and returns numbers. It does not know the words SVM or AUC.
- A failed candidate reaches the core as `nan` in every fold. The adapter keeps the reason.
- If every score is `nan`, the core raises a clear error.
- The core checks its own input and raises `ValueError`: From > To, a budget outside 1-500, a
  grid above 500. The number 500 is defined only in the core; the adapter passes it on.
- The core also returns why the search stopped.
- The adapter passes the input limits to the core as numbers for the near-the-edge check.
- The widget does not import `zestcore`.

**PSO later.** PSO needs a score before it chooses the next point, so it will have its own
loop. Scoring one candidate is a separate function in the adapter and can be reused, as can
rounding and choosing the winner. Particles may return to an old point, which adds no
evaluation, so PSO will need a limit on iterations. v1 contains no abstraction for PSO.

## Correctness claim and pass criterion

**Claim 1, grid:** with the same candidates, folds and preprocessing, the widget's adapter
gives the same scores as `GridSearchCV` and chooses the same winner, except among candidates
that are equal within the tolerance.

**Claim 2, random:** the candidates are drawn as designed: uniform on each parameter's scale,
and independent of each other.

All limits below are fixed before the first comparison is run. They are committed first and
are not loosened afterwards. A difference is reported with its cause.

### Grid against `GridSearchCV`

The comparison has two stages.

**Stage 1, in task 2/4, without the adapter.** The tests run `GridSearchCV`, take the score of
every fold from `cv_results_`, and pass these scores to the core:

| Compared | Must be |
|---|---|
| Mean and SD from the core against `mean_test_score` and `std_test_score` | difference ≤ 1e-12 |
| Winner from the core against `best_index_` | the same |
| Grid candidates from the core against `ParameterGrid` | the same set; the order is not compared |

The test computes the values for `ParameterGrid` itself, from the definition: `np.linspace` on
the parameter's scale, then the same rounding and clipping rules. It does not take them from
the core.

The settings, the tolerance and the largest difference are recorded. This stage checks the
core's arithmetic only, because the fold scores come from scikit-learn.

**Stage 2, once the adapter exists.** The full comparison, described in the rest of this section:

| Compared | Must be |
|---|---|
| Input arrays and parameters | exactly equal |
| Probabilities of every candidate | difference 0 |
| Score per fold, mean, SD | difference ≤ 1e-12 |
| Failed candidates | the same ones; 0 in the normal cases |
| Winner | the same, or another one equal within 1e-12, which is then reported |

**Why 1e-12.** An AUC is a sum over the test rows, so its rounding error is about the number
of rows × 2.2e-16: about 1e-14 for 61 rows. One pair of rows that changes places in
heart_disease changes the mean by about 1e-4. The tolerance lies between the two and cannot
hide a changed ranking.

**How both sides get the same input**

- Candidates go to `GridSearchCV` as a list with one dict each, already rounded, in our order.
- Folds go in as the same list of indices.
- `GridSearchCV` receives row numbers. A wrapper estimator takes those rows, applies Orange's
  preprocessing to the training rows, and trains the scikit-learn model directly.
- The scoring function uses `roc_auc_score` per class on probabilities, with Orange's weights
  written out again. It does not call Orange's `AUC`. A class that is missing from the test
  fold is skipped, and the weights come from the classes that are present. A class that is
  missing from the training fold gets probability 0.
- `n_jobs=1` and `error_score=nan`. The two sides run one after the other.

**Data:** iris (balanced), heart_disease (categories and missing values), wine from
`tests/data/wine.tab` (three unequal classes), brown-selected (79 columns, many ties), and two
synthetic sets with a fixed seed: classes of 40 and 4, where the folds must drop to 4, and
classes of 40, 40 and 1. All three models, default ranges, seed 0.

**Where:** a small version in pytest (iris and wine, Random Forest with 10 trees), the full
version in a script in `experiments/`. The CSV has the largest difference per layer, both
winners, ties, failures and the library versions. The wrapper is first tried on one small
dataset without looking at the differences.

**Sensitivity.** Deliberate errors must fail in the right layer: scikit-learn's class weights
on wine, and one shifted parameter.

### Random search

**Same candidates on both sides.** The random candidates go through the comparison above, on
heart_disease and wine, with all three models and seed 0.

**Distribution.** 10,000 draws per model, before duplicates are dropped, seed 12345. Each
limit has a 0.1% chance of a false alarm, so about 0.8% for all eight tests together.

| Checked | Test | Fails above |
|---|---|---|
| C, gamma and the proportion, each on its own scale (3 tests) | Kolmogorov-Smirnov | 0.0195 |
| k, 1-30 | chi-square | 58.30 |
| Rows in a leaf, 1-20 | chi-square | 43.82 |
| C and gamma together, 10 × 10 boxes | chi-square | 148.23 |
| Leaf and proportion together, 20 × 10 boxes | chi-square | 266.39 |
| Dropping duplicates, see below | corrected chi-square | 58.30 |

- *Kolmogorov-Smirnov* measures the largest distance between the distribution of the sample
  and the expected one.
- *Chi-square* compares how often each value appears with how often it should appear.

Independence needs its own test. In 400 simulated runs, an error that reuses the draw of C for
gamma was invisible to the separate tests:

| Simulated case | Separate tests fail | Joint test fails |
|---|---|---|
| Correct draws | 0-1 of 400 | 0 of 400 |
| gamma uses the same draw as C | **0 of 400** | 400 of 400 |
| Correlation 0.1 | 0 of 400 | 390 of 400 |
| Correlation 0.05 | 2 of 400 | 34 of 400 |

**Dropping duplicates.** Budget 25 of 30 values of k, for seeds 0-1999. Each k should be chosen
in 25/30 of the runs. Values within one run depend on each other, so the usual statistic is
multiplied by (29/30) / (1 − 25/30) = 5.8. In 400 simulated repeats its mean was 4.99 before
and 29.0 after the correction, as the theory says (5.0 and 29). At budget 30 every value must
appear exactly once.

**Sensitivity.** These errors must fail: C drawn on a linear scale, k drawn as a rounded
decimal, k that never reaches 30, and gamma using the draw of C.

**If a test fails,** the seed is not replaced. The same test is repeated with seeds 1-10 and
all results are reported. If that test fails on 2 or more of them, it is a bug. Otherwise the
first failure still goes into the evidence notes. After a NumPy update the tests are run again
with the same seed and limits.

**Exact checks,** for 100 seeds and all models: the first 50 of 100 candidates equal a budget
of 50 (10 of 20 for kNN), there are no duplicates, all values lie within From-To, and the same
seed gives the same list.

### Behaviour tests

| Area | Test |
|---|---|
| Core | Input checks: From > To, a budget outside 1-500, a grid above 500 |
| Core | Number of folds, including classes of 40 and 4 (4 folds) |
| Core | Grid points, including both ends |
| Core | Integer grid points: rows in a leaf 1-20 with 7 points gives 10 for 10.5, and equal points are dropped |
| Core | Rounding, and clipping to From-To |
| Core | The three reasons for stopping: budget reached, all combinations tried, 10,000 duplicates in a row |
| Core | Ties: the first candidate wins, and the number of ties is right |
| Core | Near the edge, including the cases where it stays silent |
| Core | Every score is `nan`: a clear error |
| Adapter | The parameters of each candidate are read from the trained model, not inferred from scores |
| Adapter | The proportion is always passed as a decimal, including 1.0 |
| Adapter | Limit for k: exactly at the limit, one above it, and From above it |
| Adapter | A preprocessor that records its rows sees only the training rows of each fold, and all training rows in the final training |
| Adapter | The final model equals Orange's own learner with the chosen parameters, seed and preprocessor |
| Adapter | A `TypeError` and a Zest exception are not recorded as failed candidates |
| Adapter | All candidates fail: error, no model |
| Adapter | One learner trained in two threads gives the same result as one by one, including the SVM with its lock |
| Adapter | The learner can be pickled and copied |
| Widget | The first row of Search Results equals the parameters of the model |
| Widget | The Learner sent when a workflow opens contains the connected Preprocessor |
| Widget | A cancelled run never shows its result later, also when data changes just as it ends |
| Widget | Start without a change of settings sends no new Learner |
| Widget | Model and Search Results are cleared when data changes or the run fails |
| Widget | A new learner name waits for Start |
| Widget | From > To: error, no new Learner, no run |
| Widget | No failed candidates: Search Results has no Failure reason column, and the columns are in the order of section 5 |
| Widget | At least one failed candidate: the warning, and Search Results has the Failure reason column with the reason (shown here, not in a screenshot) |

### GUI evidence

Stored in `evidence/parameter_search/`.

**Workflow 1, `heart_compare.ows`:** File → 8 learners → Test and Score (5 folds) → Python
Script → `.pkl`.

| Model | (1) Orange | (2) Zest, fixed | (3) Zest, tuned |
|---|---|---|---|
| kNN | k = 5, not normalized | From = To = 5, normalized | Grid, 30 candidates |
| SVM | C = 1, gamma auto, iteration limit off | C = 1, gamma = 0.04 | Grid, 7 × 7 |
| Random Forest | 100 trees, Replicable training on, "Do not split subsets smaller than" off | not used | Grid, 7 × 7 |

- For kNN and SVM the effect of tuning is read **only from (3) against (2)**. For kNN, (1) to
  (2) is the effect of normalization. All kNN learners use uniform weights and Euclidean
  distance, and all Zest learners use seed 0, as Replicable training does
  (`owrandomforest.py:86-87`).
- Gamma auto is exactly 0.04 in all five outer folds (25 columns each).
- Data is **not** connected to the Zest widgets and no other run is active, because the lock
  does not cover Orange's own SVM. Test and Score is connected last.

**Workflow 2, `wine_search.ows`:** File → Zest SVM, Random, 50 candidates → Data Table, Scatter
Plot and Python Script → `.pkl` with Search Results and `model.search`.

**Screenshots:** both canvases; the Test and Score table; the widget after a run; the Scatter
Plot of log10(C) and log10(gamma) coloured by Search AUC; a cancelled SVM run on titanic; the
warning for 4 instead of 5 folds, on synthetic data of 40 and 4 rows that is stored with its
script. The number of candidates finished before the cancel may differ when it is repeated.

**Pass criterion**

- Test and Score probabilities equal the script, difference 0, for seven learners.
- **Orange's SVM is exempt.** It has no seed: four reruns differed by up to 0.033. Its largest
  difference is still reported.
- In workflow 2 the parameters are exactly equal, and Search AUC and SD differ by ≤ 1e-12.
- A tuned score below the default is not a failure and is reported.

Private paths in the `.ows` files are replaced by placeholders before the commit, and the
screenshots are checked for them. The README records library versions and all settings.

### Limits of the claims

- **Shown independently:** passing the parameters, the class weights of the AUC, the mean over
  folds and the choice of the winner.
- **Not independent:** preprocessing uses Orange on both sides, training uses scikit-learn on
  both sides, and Orange's `AUC` itself calls `roc_auc_score`
  (`Orange/evaluation/scoring.py:265`).
- The distribution tests show that the draws follow the design, not that random search beats
  grid search. A correlation as small as 0.05 usually passes.
- GUI evidence shows that the GUI equals the script, not that tuning raises scores. It is one
  seed, and one dataset per workflow.

### Which numbers are tested again

| When | Numbers |
|---|---|
| Task 2/4, core | The limits of the distribution tests and the deliberate errors, with the real code; the duplicate test (limit 58.30); 4 folds for classes of 40 and 4 |
| Tasks 3/4 and 4/4, adapter, widget and GUI evidence | Two threads with the lock: no differences; all candidates failing; the proportion passed as a decimal; AUC with missing classes; differences between reruns of Orange's SVM (reported, no limit) |
| Not by this widget; scripts and raw results are in `experiments/` | The KMA spike: 1 of 4 datasets, and the scores 0.9551 and 0.9989 |

**Measured once, without a script in the repo, and not tested again:**

- the table of the iteration limit;
- the table of 10 against 100 trees;
- mean of folds against pooled AUC;
- the table of reversed SVM probabilities;
- how often two threads **without** a lock differ;
- the chances of k = 1, 15 and 30, and the simulated runs for independence and duplicates;
- the 5,913 sets of class sizes, and training with one row of the second class;
- the 14 against 34-36 distinct scores and the 0.011 change in AUC, both from section 11 of
  the KMA note;
- the 74% for cholesterol, gamma auto = 0.04 in the outer folds, and the 33 forests on iris;
- all times.

These support the decisions. They are not claims about the widget.

## Before the core is built

A **trial in Orange's Python Script widget** must be finished first. One script runs
`GridSearchCV` for C and gamma on iris. It outputs a table of candidates and a model, made by
training `SVMLearner` with `best_params_`. The table is opened in Data Table and Scatter Plot.

- It answers one question: can the result be an Orange output that is comfortable to use? It
  is not evidence for the widget, and its scores change nothing in this ADR.
- If the result cannot be an Orange output, work stops and the design is discussed again. If
  only the display is awkward, the table in section 5 is revised.
- **This departs from `docs/adding-an-algorithm.md`**, where the trial (step 3) comes before
  the ADR (step 4). The KMA prototype had already shown that a self-tuning learner works in
  Orange, for the SVM. It supports the learner form but does not replace the trial. This ADR
  is revised if the trial finds a problem.

**Result.** The trial was run in the Orange GUI on 1 January 2027. The table of 49 candidates and
the model both worked as Orange outputs, in Data Table, Scatter Plot and Predictions. Two things
in the table of section 5 were changed: Failure reason exists only if a candidate failed, because
an empty column showed as "?" in every row, and Search AUC now comes before the log10 columns,
because it was visible only after scrolling.

## Consequences

**Scores**

- Tuning may not raise the score, and normalization may lower it for kNN.
- The search score usually differs from the AUC in Test and Score, because the two are
  computed differently.
- The candidate with the best AUC need not have the best accuracy.
- A class with one row lowers the score of every candidate slightly.
- If a user compares several of these widgets and keeps the best score, that score tends to
  be too high as well.
- **Ties favour small values in a grid.** In the KMA spike, on brown-selected with seed 3, the
  grid took the first of several tied points, C = 0.1, and scored 0.9551; on all other seeds it
  scored at least 0.9989. This was seen after the results, so it is a hint, not evidence. The
  widget's default, SVM with Grid, can meet the same case.

**Repeatability**

- The same seed gives the same result only with the same library versions. NumPy does not
  promise the same sequence from `default_rng` across versions.
- It does not hold with a preprocessor that is random without a seed, such as Randomize,
  Impute with random values, or Select Random Features. This list may be incomplete. Candidates
  are still compared fairly, because each fold is preprocessed once for all of them.
- The lock does not protect against Orange's own SVM being trained at the same time. This was
  not tested.
- The seed also affects Grid, through the inner folds and the model.
- In Test and Score, Random uses the same draw in every outer fold while the ranges are equal,
  so a lucky draw is not averaged out.

**Test and Score**

- Warnings from the learner are not visible there. The number of folds and the range of k can
  differ between outer folds, and only the model records it.
- The parameters chosen in each outer fold can be read only with code.
- If the outer folds are not stratified, an outer training part may have too few rows of the
  second class. The learner then fails in that fold.
- Opening a workflow can start the search there without Start. With a Preprocessor connected,
  the Learner is sent twice, so one search may be wasted each time.
- After a cancel, up to one full search keeps running, and two or more can run at the same
  time. Only one overlap was tested. The final result always comes from the new Learner.

**Use**

- Colour in Scatter Plot is too coarse to separate close scores: in the trial, all scores from
  0.9 to 1 had one colour. It shows poor regions; the best candidate is read from the table.
- The widget differs from Orange's other learner widgets: users must press Start after
  changing data or settings.
- One SVM training cannot be interrupted. After Cancel, or when the widget is closed during a
  run, the user waits for the current training. The lock can add the time of a training in
  another thread. Rough times for one training, on synthetic data with 20 columns, each
  measured once:

  | Training rows | C = 1 | C = 512 |
  |---|---|---|
  | 1,000 | 0.15 s | not measured |
  | 2,000 | 0.5 s | 2.0 s |
  | 4,000 | 2.3 s | not measured |
  | 8,000 | 8.3 s | not measured |

- Tuned C and gamma cannot always be copied to Orange's SVM widget. Its boxes accept two
  decimals, C up to 512 and gamma up to 10. A gamma below 0.005 becomes 0, which means `auto`.
- Orange's Random Forest widget has no box for the minimum rows in a leaf, and the proportion
  must be converted to a number of columns.
- With few columns, different proportions give the same forest. On iris, 50 random candidates
  are about 33 different models. All columns are used only at exactly 1.0, which Random almost
  never draws. Above 400 columns, the usual square root lies below the default range.
- If the user scales columns to 0-1, the default normalization overrides it. For kNN the
  checkbox can be turned off. For the SVM it cannot, as in Orange's own widget. One-hot columns
  are normalized too, so rare categories can weigh heavily.
- A `ValueError` from a bug of our own can still count as a failed candidate. The reason is
  therefore always shown, and normal test cases must have 0 failures.

**First choices, not measurements:** the default ranges and input limits, budget 50, the
maximum of 500, 7 points per parameter, 5% for the edge, 10,000 duplicate draws, and the
warnings at 100 candidates and 300 trees.

## Out of scope for v1

- Regression: it needs a second metric, a second validation and the epsilon of SVR.
- Logistic Regression: its one parameter on a log scale is a type the SVM already covers.
- Tree: Orange has its own implementation, so it cannot be compared one to one with
  `GridSearchCV`.
- Zest Extra Trees: too slow. One candidate took 3.17 s on heart_disease with only 10 trees.
- Models through a Learner input.
- Metrics other than AUC.
- Tuning categories (weights, metric, kernel) or the number of trees.
- Mahalanobis distance for kNN: it failed on heart_disease, brown-selected and titanic, and
  the learner keeps the matrix of earlier data (`Orange/base.py:646-650`).
- PSO, and any abstraction for it.
- A time limit per search, and stopping a search inside Test and Score.
