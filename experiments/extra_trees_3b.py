"""ADR 0004 claim 3b: the Zest Extra Trees ensemble vs sklearn ExtraTreesClassifier.

Follows the "Equivalence criterion for 3b" section of ADR 0004 as written: 10 repetitions
of CrossValidation(k=10, stratified=True, random_state=r), model seed 100*r + fold,
M = 100, n_min = 2, explicit K per dataset, CA and AUC from all test rows of one
repetition (score_by_folds=False), TOST on the 10 per-repetition differences.

    python experiments/extra_trees_3b.py control   # sklearn vs sklearn
    python experiments/extra_trees_3b.py full      # Zest vs sklearn

Results go to experiments/results/: raw CSV per repetition and the TOST summary."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from Orange.evaluation import AUC, CA, CrossValidation, LogLoss, Results
from Orange.preprocess import Continuize, Impute
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from datasets import load_table  # noqa: E402
from zestcore.extra_trees import build_forest, forest_predict_proba, score_entropy  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"

# K = floor(sqrt(p)), p counted after Continuize (ADR 0004). Checked in prepare().
K_PER_DATASET = {"iris": 2, "wine": 3, "heart_disease": 5}
M, N_MIN, REPS, FOLDS = 100, 2, 10, 10
CTRL_SEED_OFFSET = 1000
DELTA = {"CA": 0.02, "AUC": 0.01}
METRICS = ("CA", "AUC", "LogLoss", "Brier")
# (A, B): difference A - B per repetition.
COMPARISONS = {"control": ("sklearn_ctrl", "sklearn"), "zest_vs_sklearn": ("zest", "sklearn")}
MODELS = {"control": ("sklearn", "sklearn_ctrl"), "full": ("zest", "sklearn", "sklearn_ctrl")}


def prepare(name, train, test):
    """heart_disease: Continuize then Impute (Orange defaults), fitted on this fold's
    training rows only; test rows are transformed to the fitted domain. Other datasets
    as they are. All models use the same X."""
    if name == "heart_disease":
        train = Impute()(Continuize()(train))
        test = test.transform(train.domain)
    assert K_PER_DATASET[name] == int(np.sqrt(train.X.shape[1]))
    assert not np.isnan(train.X).any() and not np.isnan(test.X).any()
    return train, test


def fit_predict(model, X_train, y_train, X_test, seed, K, n_classes):
    """Class probabilities (n_test, n_classes), float64."""
    if model == "zest":
        trees = build_forest(X_train, y_train.reshape(-1, 1), np.ones(len(y_train)),
                             n_trees=M, K=K, n_min=N_MIN, score=score_entropy, seed=seed)
        return forest_predict_proba(trees, X_test, n_classes)
    random_state = seed + CTRL_SEED_OFFSET if model == "sklearn_ctrl" else seed
    skl = ExtraTreesClassifier(n_estimators=M, max_features=K, min_samples_split=N_MIN,
                               bootstrap=False, criterion="entropy",
                               random_state=random_state).fit(X_train, y_train)
    assert np.array_equal(skl.classes_, np.arange(n_classes))
    return skl.predict_proba(X_test).astype(np.float64)


def run_repetition(name, r, models):
    """One repetition: each row is tested exactly once. Returns {model: {metric: value}}."""
    data = load_table(name)
    n_classes = len(data.domain.class_var.values)
    cv = CrossValidation(k=FOLDS, stratified=True, random_state=r)
    splits = cv.get_indices(data)
    assert not cv.warnings, cv.warnings  # does not fall back to non-stratified sampling
    proba = np.full((len(models), len(data), n_classes), np.nan)
    for fold, (train_idx, test_idx) in enumerate(splits):
        train, test = prepare(name, data[train_idx], data[test_idx])
        for m, model in enumerate(models):
            proba[m, test_idx] = fit_predict(model, train.X, train.Y, test.X,
                                             100 * r + fold, K_PER_DATASET[name], n_classes)
    assert not np.isnan(proba).any()
    return scores(data, models, proba)


def scores(data, models, proba):
    """CA, AUC, LogLoss through Orange's scorers on a hand-built Results with
    score_by_folds=False (the constructor default is True). Brier = mean of
    sum_k (p_k - y_k)^2, without clipping."""
    actual = data.Y.astype(int)
    results = Results(data=data, nmethods=len(models), row_indices=np.arange(len(data)),
                      actual=data.Y, predicted=proba.argmax(axis=2).astype(float),
                      probabilities=proba, score_by_folds=False)
    onehot = np.eye(proba.shape[2])[actual]
    values = {"CA": CA(results), "AUC": AUC(results), "LogLoss": LogLoss(results),
              "Brier": ((proba - onehot) ** 2).sum(axis=2).mean(axis=1)}
    return {model: {k: float(v[m]) for k, v in values.items()}
            for m, model in enumerate(models)}


def tost(diffs, delta):
    """90% CI of the mean difference: d_bar +- t(0.95; n-1) * s / sqrt(n), s with ddof=1.
    Status: equivalent if the CI is inside [-delta, delta], different if the CI is
    entirely outside, not informative if the CI crosses +-delta."""
    n = len(diffs)
    mean, sd = float(np.mean(diffs)), float(np.std(diffs, ddof=1))
    half = float(stats.t.ppf(0.95, n - 1)) * sd / np.sqrt(n)
    lo, hi = mean - half, mean + half
    if -delta <= lo and hi <= delta:
        status = "equivalent"
    elif hi < -delta or lo > delta:
        status = "different"
    else:
        status = "not informative"
    return mean, sd, lo, hi, status


def summarize(rows, comparisons):
    out = []
    for comp in comparisons:
        a, b = COMPARISONS[comp]
        for name in K_PER_DATASET:
            for metric in METRICS:
                val = {(row["model"], row["repetition"]): row[metric]
                       for row in rows if row["dataset"] == name}
                diffs = np.array([val[a, r] - val[b, r] for r in range(REPS)])
                mean_a = np.mean([val[a, r] for r in range(REPS)])
                mean_b = np.mean([val[b, r] for r in range(REPS)])
                rec = {"comparison": comp, "dataset": name, "metric": metric,
                       "mean_A": mean_a, "mean_B": mean_b}
                if metric in DELTA:
                    mean, sd, lo, hi, status = tost(diffs, DELTA[metric])
                    rec |= {"mean_diff": mean, "sd_diff": sd, "ci90_low": lo,
                            "ci90_high": hi, "delta": DELTA[metric], "status": status}
                else:  # secondary metric: reported only, not tested
                    rec |= {"mean_diff": float(diffs.mean()),
                            "sd_diff": float(diffs.std(ddof=1)), "status": "reported only"}
                out.append(rec)
    return out


def outcome(summary):
    """ADR 0004 outcome: pass / fail / not informative."""
    tested = [s for s in summary if s["metric"] in DELTA]
    control = [s["status"] for s in tested if s["comparison"] == "control"]
    main = [s["status"] for s in tested if s["comparison"] == "zest_vs_sklearn"]
    if any(st != "equivalent" for st in control):
        return "control failed"
    if not main:
        return "control passed"
    if all(st == "equivalent" for st in main):
        return "pass"
    if "different" in main:
        return "fail"
    return "not informative"


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, summary, result):
    lines = [f"# Claim 3b, ADR 0004: {result}", "",
             f"M = {M}, n_min = {N_MIN}, K = {K_PER_DATASET}, {REPS} x stratified "
             f"{FOLDS}-fold CV (random_state = r), model seed 100*r + fold "
             f"(control: + {CTRL_SEED_OFFSET}). Difference = A - B per repetition; "
             "90% CI = mean +- t(0.95; 9) * s / sqrt(10).", "",
             "| Comparison | Dataset | Metric | Mean A | Mean B | Mean diff | 90% CI "
             "| delta | Status |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        ci = (f"[{s['ci90_low']:+.4f}, {s['ci90_high']:+.4f}]" if "ci90_low" in s else "")
        delta = f"{s['delta']}" if "delta" in s else ""
        lines.append(f"| {s['comparison']} | {s['dataset']} | {s['metric']} "
                     f"| {s['mean_A']:.4f} | {s['mean_B']:.4f} | {s['mean_diff']:+.4f} "
                     f"| {ci} | {delta} | {s['status']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(mode):
    models = MODELS[mode]
    jobs = [(name, r) for name in K_PER_DATASET for r in range(REPS)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        per_job = list(pool.map(run_repetition, *zip(*jobs), [models] * len(jobs)))
    rows = [{"dataset": name, "repetition": r, "model": model} | metrics
            for (name, r), res in zip(jobs, per_job) for model, metrics in res.items()]
    comparisons = ["control"] if mode == "control" else ["control", "zest_vs_sklearn"]
    summary = summarize(rows, comparisons)
    result = outcome(summary)
    RESULTS.mkdir(exist_ok=True)
    prefix = "3b_control" if mode == "control" else "3b"
    write_csv(RESULTS / f"{prefix}_raw.csv", rows)
    write_csv(RESULTS / f"{prefix}_summary.csv", summary)
    write_markdown(RESULTS / f"{prefix}_summary.md", summary, result)
    print((RESULTS / f"{prefix}_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        sys.exit("usage: extra_trees_3b.py control|full")
    main(sys.argv[1])
