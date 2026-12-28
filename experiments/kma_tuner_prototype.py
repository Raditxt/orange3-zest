"""PROTOTYPE, throwaway: is KMA phase 1 better than random search for tuning an SVM?

Run, in this order, with D:\\Orange\\python.exe experiments/kma_tuner_prototype.py <step>

    check     checks before the comparison; prints no scores
    time      runs seed 0 of the comparison, prints only seconds
    run       runs everything that is not in the CSV yet, prints no scores
    summary   tables and verdicts from the finished CSV

Question
    At 196 evaluations, does KMA phase 1 (paper step, radius 0.1) find C and
    gamma that give a better AUC on unseen data than random search does?

    The rules that decide the answer are in section 11 of
    docs/research/komodo-mlipir.md, committed before the main run.

The KMA movements come unchanged from kma_prototype.py. Only the loop is
repeated here, because the original draws its first positions around 0 and the
shift test needs bounds that can lie anywhere.
"""

import csv
import hashlib
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from Orange.base import Learner
from Orange.classification import SVMLearner
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.evaluation import AUC, CrossValidation, TestOnTestData
from scipy import stats
from sklearn.datasets import load_breast_cancer

import kma_prototype as kma

kma.ALPHA = 0.1  # radius from p. 5; update_female reads this constant

BUDGET = 196
GRID_SIDE = 14
FOLDS = 5
SEEDS = range(10)
MARGIN = 0.005
WORKERS = 8

# log10 of C and gamma, in this order
LOWER = np.log10([0.1, 1e-4])
UPPER = np.log10([512, 10])

TUNERS = ("kma", "random", "grid")
METHODS = (*TUNERS, "default")

DATA = Path(__file__).resolve().parents[2] / "kma-tuner-data"  # outside the repo
UCI = {
    "sonar": (
        "sonar/sonar.all-data",
        "e90434cdbf00fcf93ffa911fe447ae25606979658e60f1d32e155c3b5240234d",
    ),
    "ionosphere": (
        "ionosphere/ionosphere.data",
        "46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd",
    ),
}
DATASETS = ("brown-selected", "breast cancer", "sonar", "ionosphere")

RAW = Path(__file__).parent / "results" / "kma_tuner_raw.csv"
COLUMNS = ["dataset", "seed", "method", "auc", "fold_aucs", "C", "gamma",
           "search_scores", "evaluations", "seconds"]


# --- Data -----------------------------------------------------------------------


def make_table(X, labels):
    values, y = np.unique(labels, return_inverse=True)
    domain = Domain(
        [ContinuousVariable(f"x{i + 1}") for i in range(X.shape[1])],
        DiscreteVariable("class", [str(v) for v in values]),
    )
    return Table.from_numpy(domain, X, y)


def load(name):
    if name == "brown-selected":
        return Table("brown-selected")
    if name == "breast cancer":
        bunch = load_breast_cancer()
        return make_table(bunch.data, bunch.target)
    file, expected = UCI[name]
    content = (DATA / file).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{file} is not the file used in this experiment")
    rows = [line.split(",") for line in content.decode("ascii").split()]
    return make_table(np.array([r[:-1] for r in rows], dtype=float), [r[-1] for r in rows])


# --- Search methods -------------------------------------------------------------


class Search:
    """Maximises score(x) inside the bounds, with a fixed number of calls.

    The attribute names are the ones the functions in kma_prototype.py expect.
    """

    def __init__(self, score, lower, upper, budget):
        self.score, self.budget = score, budget
        self.lower, self.upper = np.asarray(lower, float), np.asarray(upper, float)
        self.half_width = (self.upper - self.lower) / 2
        self.m = len(self.lower)
        self.visited, self.scores = [], []

    def __call__(self, x):
        if len(self.scores) >= self.budget:
            raise kma.BudgetUsed
        self.visited.append(np.array(x))
        self.scores.append(self.score(x))
        return -self.scores[-1]  # KMA minimises

    def clip(self, x):
        return np.clip(x, self.lower, self.upper)

    @property
    def best(self):
        # argmax returns the first of equal scores, for every method
        i = int(np.argmax(self.scores))
        return self.visited[i], self.scores[i]


def kma_phase_1(search, rng):
    """The loop of kma_prototype.kma_phase_1 with free bounds, paper step only."""
    q = kma.Q
    x = rng.uniform(search.lower, search.upper, (kma.N, search.m))
    f = np.array([search(k) for k in x])
    while True:
        order = np.argsort(f, kind="stable")
        x, f = x[order], f[order]
        x[:q], f[:q] = kma.move_big_males(search, rng, x[:q], f[:q])
        x[q], f[q] = kma.update_female(search, rng, x[q], f[q], winner=x[0])
        for i in range(q + 1, kma.N):
            x[i] = kma.move_small_male(search, rng, x[i], x[:q], "paper")
            f[i] = search(x[i])


def random_search(search, rng):
    while True:
        search(rng.uniform(search.lower, search.upper))


def grid_search(search, rng):
    # Both bounds are grid points. Order: smallest C first, then smallest gamma.
    for c in np.linspace(search.lower[0], search.upper[0], GRID_SIDE):
        for gamma in np.linspace(search.lower[1], search.upper[1], GRID_SIDE):
            search(np.array([c, gamma]))


def run_search(method, score, seed, lower=LOWER, upper=UPPER, budget=BUDGET):
    search = Search(score, lower, upper, budget)
    function = {"kma": kma_phase_1, "random": random_search, "grid": grid_search}[method]
    try:
        function(search, np.random.default_rng(seed))
    except kma.BudgetUsed:
        pass
    return search


# --- Orange learner -------------------------------------------------------------


def decode(x):
    """C and gamma from a position on the log10 scale.

    The SVM sometimes gives another AUC when C or gamma change by 1e-15, so the
    position is rounded here. The search itself keeps the unrounded position.
    """
    return 10.0 ** np.round(x, 9)


def make_svm(C, gamma, seed, **kwargs):
    svm = SVMLearner(C=C, gamma=gamma, probability=True, **kwargs)
    # SVMLearner has no random_state argument, but params are passed on to SVC.
    svm.params["random_state"] = seed
    return svm


def inner_auc(data, seed):
    """Returns score(x): mean AUC over the inner folds for log10(C), log10(gamma).

    Orange's SVM preprocesses each training fold in the same way whatever C and
    gamma are, so this is done once. `check` compares with CrossValidation.
    """
    folds = []
    for train, test in CrossValidation(k=FOLDS, random_state=seed).get_indices(data):
        prepared = SVMLearner().preprocess(data[train])
        folds.append((prepared, data[test].transform(prepared.domain)))

    def score(x):
        C, gamma = decode(x)
        svm = make_svm(C, gamma, seed, preprocessors=[])
        aucs = []
        for train, test in folds:
            results = TestOnTestData()(train, test, [svm])
            if results.failed[0]:
                raise results.failed[0]
            aucs.append(AUC()(results)[0])
        return float(np.mean(aucs))

    return score


class TunedSVMLearner(Learner):
    """Tunes C and gamma each time it is trained, then fits one SVM on all rows."""

    name = "Tuned SVM"

    def __init__(self, method="kma", random_state=0, preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.params = {"method": method, "random_state": random_state}

    def fit_storage(self, data):
        seed = self.params["random_state"]
        search = run_search(self.params["method"], inner_auc(data, seed), seed)
        x, score = search.best
        C, gamma = (float(v) for v in decode(x))
        model = make_svm(C, gamma, seed)(data)
        model.C, model.gamma = C, gamma
        model.n_evaluations = len(search.scores)
        # The score seen during the search. Too optimistic as model performance.
        model.search_score = score
        return model


# --- Comparison -----------------------------------------------------------------


def run_job(dataset, seed, method):
    """One row of the CSV: one method in the 5 outer folds of one seed."""
    start = time.perf_counter()
    learner = make_svm(1.0, "auto", seed) if method == "default" else TunedSVMLearner(method, seed)
    results = CrossValidation(k=FOLDS, random_state=seed, store_models=True)(
        load(dataset), [learner])
    if results.failed[0]:
        raise results.failed[0]
    aucs = AUC().scores_by_folds(results)[:, 0]
    models = [] if method == "default" else results.models[:, 0]

    def join(values):
        return " ".join(repr(float(v)) for v in values)

    return [dataset, seed, method, repr(float(np.mean(aucs))), join(aucs),
            join(m.C for m in models), join(m.gamma for m in models),
            join(m.search_score for m in models),
            " ".join(str(m.n_evaluations) for m in models),
            f"{time.perf_counter() - start:.1f}"]


def read_rows():
    if not RAW.exists():
        return []
    with open(RAW, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def make_pool():
    # One thread per process; the processes inherit this setting.
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    return ProcessPoolExecutor(WORKERS)


def run_seeds(seeds):
    done = {(r["dataset"], int(r["seed"]), r["method"]) for r in read_rows()}
    # Seed by seed, so that an interrupted run leaves complete seeds.
    jobs = [(d, s, m) for s in seeds for d in DATASETS for m in METHODS if (d, s, m) not in done]
    print(f"{len(jobs)} jobs to do, {len(done)} already in the CSV", flush=True)
    if not RAW.exists():
        RAW.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    start = time.perf_counter()
    with make_pool() as pool, open(RAW, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        futures = [pool.submit(run_job, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            writer.writerow(row)
            file.flush()
            elapsed = time.perf_counter() - start
            print(f"{i}/{len(jobs)} {row[0]} seed {row[1]} {row[2]}: {row[-1]} s"
                  f" (elapsed {elapsed / 60:.1f} min)", flush=True)


def measure_time():
    run_seeds(SEEDS[:1])
    seconds = sum(float(r["seconds"]) for r in read_rows() if int(r["seed"]) == SEEDS[0])
    print(f"Work for one seed: {seconds:.0f} s. All {len(SEEDS)} seeds on {WORKERS} processes:"
          f" about {seconds * len(SEEDS) / WORKERS / 60:.0f} min")


# --- Checks ---------------------------------------------------------------------

POINT = np.array([1.0, -2.0])  # C = 10, gamma = 0.01
OFFSET = np.array([3.7, -11.3])


def auc_at_point(dataset):
    """The same C and gamma, through the shortcut and through CrossValidation."""
    data = load(dataset)
    results = CrossValidation(k=FOLDS, random_state=0)(data, [make_svm(*decode(POINT), 0)])
    # CrossValidation pools the folds in AUC by default; the rules use the mean of folds.
    return inner_auc(data, 0)(POINT), float(np.mean(AUC().scores_by_folds(results)))


def shift_difference(dataset, method):
    """Largest difference between a normal and a shifted search, over all calls."""
    score = inner_auc(load(dataset), 0)
    normal = run_search(method, score, 0)
    shifted = run_search(method, lambda x: score(x - OFFSET), 0, LOWER + OFFSET, UPPER + OFFSET)
    positions = np.abs(np.array(shifted.visited) - OFFSET - np.array(normal.visited)).max()
    scores = np.abs(np.array(shifted.scores) - np.array(normal.scores)).max()
    return float(positions), float(scores)


def count_evaluations(dataset, method):
    """Counts calls independently of the number the model reports."""
    calls = 0
    original = Search.__call__

    def counted(self, x):
        nonlocal calls
        value = original(self, x)
        calls += 1
        return value

    Search.__call__ = counted
    try:
        model = TunedSVMLearner(method, 0)(load(dataset))
    finally:
        Search.__call__ = original
    return calls, model.n_evaluations


def same_as_session_1():
    """The loop above against kma_prototype.kma_phase_1, on its own test problem."""
    kma.BUDGET = BUDGET
    difference = 0.0
    for seed in range(10):
        reference = kma.Problem("Sphere", 2, shifted=True)
        width = reference.half_width
        search = run_search("kma", lambda x: -kma.sphere(x - reference.optimum), seed,
                            [-width, -width], [width, width])
        try:
            kma.kma_phase_1(reference, np.random.default_rng(seed), "paper")
        except kma.BudgetUsed:
            pass
        difference = max(difference, abs(reference.best + search.best[1]))
    return difference


def check():
    ok = True

    def report(label, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {label}: {detail}", flush=True)

    difference = same_as_session_1()
    report("KMA loop equals session 1", difference == 0, f"max difference {difference}")
    with make_pool() as pool:
        points = {d: [pool.submit(auc_at_point, d) for _ in range(4)] for d in DATASETS}
        shifts = {(d, m): pool.submit(shift_difference, d, m) for d in DATASETS for m in TUNERS}
        counts = {(d, m): pool.submit(count_evaluations, d, m) for d in DATASETS for m in TUNERS}
        for d, futures in points.items():
            values = np.array([f.result() for f in futures])
            spread = np.ptp(values[:, 0])
            report(f"seed, {d}", spread == 0, f"spread over 4 runs {spread}")
            difference = np.abs(values[:, 0] - values[:, 1]).max()
            report(f"shortcut equals CrossValidation, {d}", difference <= 1e-12,
                   f"max difference {difference}")
        for (d, m), future in shifts.items():
            positions, scores = future.result()
            report(f"shift, {d}, {m}", positions <= 1e-9 and scores <= 1e-9,
                   f"max difference: positions {positions:.1e}, scores {scores:.1e}")
        for (d, m), future in counts.items():
            calls, reported = future.result()
            report(f"evaluations, {d}, {m}", calls == reported == BUDGET,
                   f"counted {calls}, in model {reported}")
    print("\nAll checks passed" if ok else "\nAT LEAST ONE CHECK FAILED: stop here")
    return ok


# --- Summary --------------------------------------------------------------------


def compare(first, second):
    """Mean difference, 95% interval (paired t) and result as in section 11."""
    d = first - second
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    low, high = d.mean() - half, d.mean() + half
    if low > MARGIN:
        result = "better"
    elif high < -MARGIN:
        result = "worse"
    elif low > -MARGIN and high < MARGIN:
        result = "tie"
    else:
        result = "unclear"
    return d.mean(), low, high, result


def summary():
    rows = {(r["dataset"], int(r["seed"]), r["method"]): r for r in read_rows()}
    expected = {(d, s, m) for d in DATASETS for s in SEEDS for m in METHODS}
    if set(rows) != expected:
        sys.exit(f"The CSV has {len(rows)} of {len(expected)} rows")
    for (_, _, method), row in rows.items():
        if method != "default":
            assert row["evaluations"].split() == [str(BUDGET)] * FOLDS

    auc = {(d, m): np.array([float(rows[d, s, m]["auc"]) for s in SEEDS])
           for d in DATASETS for m in METHODS}

    print("| Dataset | Method | Mean AUC | SD over seeds | Search score minus AUC |")
    print("|---|---|---|---|---|")
    for d in DATASETS:
        for m in METHODS:
            optimism = "-"
            if m != "default":
                searched = [np.mean([float(v) for v in rows[d, s, m]["search_scores"].split()])
                            for s in SEEDS]
                optimism = f"{np.mean(searched - auc[d, m]):+.4f}"
            print(f"| {d} | {m} | {auc[d, m].mean():.4f} | {auc[d, m].std(ddof=1):.4f} | {optimism} |")

    pairs = [("kma", "random"), ("kma", "grid"), ("random", "grid")]
    pairs += [(m, "default") for m in TUNERS]
    outcome = {}
    print("\n| First against second | Dataset | Mean difference | 95% interval | Result |")
    print("|---|---|---|---|---|")
    for first, second in pairs:
        for d in DATASETS:
            mean, low, high, result = compare(auc[d, first], auc[d, second])
            outcome[first, second, d] = result
            print(f"| {first} / {second} | {d} | {mean:+.4f} | {low:+.4f} to {high:+.4f} | {result} |")

    def count(first, second, result):
        return sum(outcome[first, second, d] == result for d in DATASETS)

    if (count("kma", "random", "better") >= 3 and count("kma", "random", "worse") == 0
            and count("kma", "grid", "worse") == 0):
        verdict = "candidate for a widget"
    elif count("kma", "random", "worse") >= 2:
        verdict = "not recommended for SVM tuning"
    else:
        verdict = "no performance reason to use KMA"
    useful = any(count(m, "default", "better") >= 2 for m in TUNERS)
    print(f"\nKMA: {verdict}")
    print(f"Tuner form: {'useful' if useful else 'not shown to be useful'}")


STEPS = {"check": check, "time": measure_time, "run": lambda: run_seeds(SEEDS), "summary": summary}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        sys.exit(f"Usage: kma_tuner_prototype.py {'|'.join(STEPS)}")
    if STEPS[sys.argv[1]]() is False:
        sys.exit(1)
