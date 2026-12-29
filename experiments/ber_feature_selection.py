"""PROTOTYPE, throwaway: is BER useful for feature selection on real data?

Time:      D:\\Orange\\python.exe experiments/ber_feature_selection.py --time
Noise:     D:\\Orange\\python.exe experiments/ber_feature_selection.py --noise
Check:     D:\\Orange\\python.exe experiments/ber_feature_selection.py --check
Main run:  D:\\Orange\\python.exe experiments/ber_feature_selection.py
Tables:    D:\\Orange\\python.exe experiments/ber_feature_selection.py --report

The rules are in section 8 of docs/research/al-biruni-feature-selection.md, committed
before the first run. BER itself is imported from ber_prototype.py, unchanged.
The datasets are not in the repo; DATA is the folder they were downloaded to.
"""

import os

# One thread per process; the processes run in parallel. Must stay above the imports:
# NumPy reads these when it is loaded. Written out, because ruff allows assignments to
# os.environ before imports, but not a loop (E402).
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import sys
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import t
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.preprocess.score import GainRatio

from ber_prototype import Problem, ber, ber_c

DATA = Path(os.environ.get("BER_DATA", Path(__file__).parents[2] / "ber-datasets"))
RAW = Path(__file__).parent / "results" / "ber_fs_raw.csv"
SEEDS = range(30)
BUDGETS = (500, 5000)
MAIN_BUDGET = 5000
HALF_WIDTH = 6.0
WEIGHT_ERROR, WEIGHT_SIZE = 0.99, 0.01
K = 5
FOLDS = 10
PROCESSES = 6
LARGEST = 8e7  # squared distance that still fits in the sort key of predict()

# --- Data -------------------------------------------------------------------------

# Name -> (files, separator, index of the class column, size of the search part)
DATASETS = {
    "Vehicle": ([f"vehicle/files/xa{c}.dat" for c in "abcdefghi"], None, -1, 0.7),
    "SPECT": (["spect/files/SPECT.train", "spect/files/SPECT.test"], ",", 0, 0.7),
    "Ionosphere": (["ionosphere/files/ionosphere.data"], ",", -1, 0.7),
    "Waveform": (["waveform/waveform-+noise.data"], ",", -1, 500),
    "Spambase": (["spambase/files/spambase.data"], ",", -1, 500),
    "Sonar": (["sonar/files/sonar.all-data"], ",", -1, 0.7),
}
SHAPES = {
    "Vehicle": (846, 18), "SPECT": (267, 22), "Ionosphere": (351, 34),
    "Waveform": (5000, 40), "Spambase": (4601, 57), "Sonar": (208, 60),
}


def load(name):
    files, separator, target, _ = DATASETS[name]
    rows = [line.split(separator) for file in files
            for line in (DATA / file).read_text().splitlines() if line.strip()]
    labels = [row.pop(target) for row in rows]
    x = np.array(rows, dtype=float)
    assert x.shape == SHAPES[name], (name, x.shape)
    return x, np.unique(labels, return_inverse=True)[1]


def split(name, y, seed):
    """Row numbers of the search part and the test part."""
    return train_test_split(np.arange(len(y)), train_size=DATASETS[name][3],
                            stratify=y, random_state=seed)


# --- k-nearest neighbours -----------------------------------------------------------


def squared_distances(a, b):
    """Between each row of a and each row of b."""
    d = -2 * (a @ b.T)
    d += np.sum(a**2, axis=1)[:, None]
    d += np.sum(b**2, axis=1)
    return d


def predict(distance, labels, n_classes):
    """Majority class of the K nearest training rows, for each row of distances.

    Equal distances: the training row that comes first. To make "equal" independent
    of rounding errors, distances are rounded to 1e-8, and the row number is packed
    into the last ten bits of the sort key. Equal votes: the lowest class code.
    """
    n = distance.shape[1]
    assert n <= 1024 and distance.max() < LARGEST  # else the key does not fit
    key = np.rint(distance * 1e8).astype(np.int64) * 1024 + np.arange(n)
    nearest = np.partition(key, K - 1, axis=1)[:, :K] % 1024
    votes = labels[nearest]
    return np.stack([np.sum(votes == c, axis=1) for c in range(n_classes)], 1).argmax(1)


def standardise(train, other):
    """Both with the means and standard deviations of the training rows."""
    mean, spread = train.mean(axis=0), train.std(axis=0)
    spread = np.where(np.ptp(train, axis=0) == 0, 1, spread)  # a constant column
    return (train - mean) / spread, (other - mean) / spread


class Selection(Problem):
    """Fitness of column subsets on the search part. Never receives the test part.

    evaluate(), with the clipping and the counting, is inherited from the prototype.
    """

    def __init__(self, x, y, seed, budget):
        self.half_width = HALF_WIDTH
        self.m = x.shape[1]
        self.budget = budget
        self.calls = self.clipped = self.empty = 0
        self.best, self.best_x = np.inf, None
        self.seen = set()
        self.n, self.n_classes = len(y), y.max() + 1
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
        self.folds = [(*standardise(x[train], x[held_out]), y[train], y[held_out])
                      for train, held_out in folds.split(x, y)]

    def error(self, selected):
        """Share of wrong predictions in the cross-validation with these columns."""
        wrong = 0
        for train, held_out, labels, truth in self.folds:
            distance = squared_distances(held_out[:, selected], train[:, selected])
            wrong += np.sum(predict(distance, labels, self.n_classes) != truth)
        return wrong / self.n

    def fitness(self, selected):
        if not selected.any():
            self.empty += 1
            return 1.0
        return WEIGHT_ERROR * self.error(selected) + WEIGHT_SIZE * selected.mean()

    def value(self, x):
        """Replaces the test function of the prototype. One position per row."""
        selected = x >= 0
        self.seen.update(row.tobytes() for row in selected)
        return np.array([self.fitness(row) for row in selected])


# --- Methods: each one sees the search part only -------------------------------------

SEARCHES = ("BER-A", "BER-C", "random", "random size")


def search_columns(method, x, y, seed, budget):
    """Run one search. Returns the problem and the evaluations spent on mutation."""
    p = Selection(x, y, seed, budget)
    rng = np.random.default_rng(seed)
    mutations = 0
    if method == "BER-A":
        *_, mutations = ber(p, method, rng)
    elif method == "BER-C":
        *_, mutations = ber_c(p, rng)
    elif method == "random":  # the first 30 positions are those of BER
        p.evaluate(rng.uniform(-HALF_WIDTH, HALF_WIDTH, (budget, p.m)))
    else:
        sizes = rng.integers(1, p.m + 1, budget)
        order = rng.permuted(np.tile(np.arange(p.m), (budget, 1)), axis=1)
        p.evaluate(np.where(order < sizes[:, None], HALF_WIDTH, -HALF_WIDTH))
    return p, mutations


def rank(x, y):
    """Columns from the highest to the lowest Gain ratio, as Orange's Rank shows them.

    Equal scores: the column that comes first. No score (a constant column): last.
    """
    domain = Domain([ContinuousVariable(f"x{i}") for i in range(x.shape[1])],
                    DiscreteVariable("y", [str(c) for c in range(y.max() + 1)]))
    with np.errstate(all="ignore"):
        scores = GainRatio()(Table.from_numpy(domain, x, y))
    return np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")


def first_columns(order, q):
    selected = np.zeros(len(order), dtype=bool)
    selected[order[:q]] = True
    return selected


def rank_cv(x, y, seed):
    """Best number of columns in the order of Rank. Equal fitness: fewer columns."""
    p = Selection(x, y, seed, x.shape[1])
    order = rank(x, y)
    fitness = [p.fitness(first_columns(order, q)) for q in range(1, p.m + 1)]
    return first_columns(order, int(np.argmin(fitness)) + 1)


# --- One run ------------------------------------------------------------------------

HEADER = (
    "dataset", "split", "budget", "method", "test_rows", "test_wrong", "accuracy_percent",
    "cv_error_percent", "fitness", "columns", "columns_total", "selected",
    "evaluations", "distinct_subsets", "empty_subsets", "clipped", "mutation_evaluations",
    "seconds",
)


def test_wrong(selected, x_search, y_search, x_test, y_test):
    """Train on the whole search part, count the wrong predictions on the test part."""
    train, test = standardise(x_search[:, selected], x_test[:, selected])
    return int(np.sum(predict(squared_distances(test, train), y_search,
                              y_search.max() + 1) != y_test))


def run(case):
    """All rows of the raw data for one case. The test part is used after selecting."""
    name, seed, budget, method = case
    x, y = load(name)
    search, test = split(name, y, seed)
    xs, ys = x[search], y[search]
    found = []
    start = perf_counter()
    if method in SEARCHES:
        p, mutations = search_columns(method, xs, ys, seed, budget)
        selected = p.best_x >= 0
        counts = (p.calls, len(p.seen), p.empty, p.clipped, mutations)
        found.append((method, selected, counts, perf_counter() - start))
        if method == "BER-A":
            start = perf_counter()
            same = first_columns(rank(xs, ys), selected.sum())
            found.append(("Rank, same number", same, (0,) * 5, perf_counter() - start))
    elif method == "Rank-CV":
        selected = rank_cv(xs, ys, seed)
        m = x.shape[1]
        found.append((method, selected, (m, m, 0, 0, 0), perf_counter() - start))
    else:
        found.append((method, np.ones(x.shape[1], dtype=bool), (0,) * 5, 0.0))

    rows = []
    for method, selected, counts, seconds in found:
        p = Selection(xs, ys, seed, 1)
        wrong = test_wrong(selected, xs, ys, x[test], y[test])
        rows.append((
            name, seed, budget, method, len(test), wrong,
            round(100 * (1 - wrong / len(test)), 4), round(100 * p.error(selected), 4),
            round(p.fitness(selected), 8), int(selected.sum()), len(selected),
            "".join("1" if s else "0" for s in selected), *counts, round(seconds, 3),
        ))
    return rows


def all_cases(seeds, budgets=BUDGETS, names=DATASETS):
    # Slow cases first, so that all processes finish at about the same time
    cases = [(name, seed, budget, method) for budget in sorted(budgets, reverse=True)
             for name in names for seed in seeds for method in SEARCHES]
    return cases + [(name, seed, "", method) for name in names for seed in seeds
                    for method in ("Rank-CV", "all columns")]


# --- Timing -------------------------------------------------------------------------


def time_one(name):
    """Seconds per evaluation of random subsets, on a split outside the evidence."""
    x, y = load(name)
    search, _ = split(name, y, 1000)
    p = Selection(x[search], y[search], 1000, 10**9)
    positions = np.random.default_rng(1000).uniform(-1, 1, (600, p.m))
    start = perf_counter()
    p.evaluate(positions)
    return name, len(search), p.m, (perf_counter() - start) / len(positions)


def timing():
    runs = len(SEEDS) * len(SEARCHES) * sum(BUDGETS)
    for processes in (1, PROCESSES):
        with Pool(processes) as pool:
            rows = pool.map(time_one, DATASETS, chunksize=1)
        print(f"\n{processes} process(es)")
        for name, n, m, seconds in rows:
            print(f"  {name:<11}{n:>4} x {m:<3}{1000 * seconds:6.2f} ms per evaluation, "
                  f"{runs * seconds / processes / 60:5.1f} minutes for {runs:,}")
        total = sum(row[-1] for row in rows) * runs / processes / 60
        print(f"  {runs * len(rows):,} evaluations: {total:.0f} minutes")


# --- Before the rules were committed: noise level, without BER -------------------------


def noise_one(case):
    """Two random searches that differ only in their seed, and all columns."""
    name, seed = case
    x, y = load(name)
    search, test = split(name, y, seed)
    parts = x[search], y[search], x[test], y[test]
    wrong = [test_wrong(np.ones(x.shape[1], dtype=bool), *parts)]
    for offset in (0, 500_000):
        p = Selection(x[search], y[search], seed, 500)
        rng = np.random.default_rng(seed + offset)
        p.evaluate(rng.uniform(-HALF_WIDTH, HALF_WIDTH, (500, p.m)))
        wrong.append(test_wrong(p.best_x >= 0, *parts))
    return name, *(100 * w / len(test) for w in wrong)


def noise():
    cases = [(name, seed) for name in DATASETS for seed in range(1000, 1030)]
    with Pool(PROCESSES) as pool:
        rows = pool.map(noise_one, cases, chunksize=1)
    for name in DATASETS:
        everything, a, b = np.array([row[1:] for row in rows if row[0] == name]).T
        d = np.sort(a - b)
        print(f"{name:<11} error with all columns {np.median(everything):5.1f}%, "
              f"random against random: median {np.median(d):+.2f}, interval "
              f"[{d[9]:+.2f}, {d[20]:+.2f}], width {d[20] - d[9]:.2f} points")


# --- Check before the main run --------------------------------------------------------


def check_model(name):
    """Same predictions as scikit-learn, unless equal distances leave a choice."""
    x, y = load(name)
    search, _ = split(name, y, 1000)
    x, y = x[search], y[search]
    p = Selection(x, y, 1000, 1)
    rng = np.random.default_rng(1000)
    differ = ties = total = 0
    for _ in range(15):
        selected = rng.random(p.m) < rng.uniform(0.1, 1)
        selected[rng.integers(p.m)] = True
        wrong = 0
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=1000).split(x, y)
        for (train, held_out, labels, truth), (a, b) in zip(p.folds, folds):
            ours = predict(squared_distances(held_out[:, selected], train[:, selected]),
                           labels, p.n_classes)
            scaler = StandardScaler().fit(x[a][:, selected])
            model = KNeighborsClassifier(K).fit(scaler.transform(x[a][:, selected]), y[a])
            z = scaler.transform(x[b][:, selected])
            theirs = model.predict(z)
            distance = model.kneighbors(z, K + 1)[0]
            tie = np.isclose(distance[:, K - 1], distance[:, K], rtol=1e-7, atol=1e-7)
            assert np.array_equal(ours[~tie], theirs[~tie]), name
            differ += np.sum(ours != theirs)
            ties += tie.sum()
            total += len(b)
            wrong += np.sum(ours != truth)
        assert total % len(y) == 0 and len(y) == len(search)
        assert p.error(selected) == wrong / len(y)
    # All columns give the largest distances of any subset
    largest = 0
    for seed in SEEDS:
        x, y = load(name)
        search, test = split(name, y, seed)
        for train, held_out in (standardise(x[search], x[test]),
                                *(f[:2] for f in Selection(x[search], y[search], seed, 1).folds)):
            largest = max(largest, squared_distances(held_out, train).max())
    assert largest < LARGEST
    return (f"{name:<11} largest squared distance {largest:.2g}; {total} predictions: {ties} with equal distances at the border, "
            f"{differ} differ from scikit-learn, all of them among these")


def check_runs(name):
    """Exact budget for all searches, same seed same result, test part never used."""
    global load, split
    x, y = load(name)
    search, test = split(name, y, 1000)
    evaluated = []
    fitness = Selection.fitness

    def watched(self, selected):
        evaluated.append(len(self.folds[0][2]) + len(self.folds[0][3]))
        return fitness(self, selected)

    Selection.fitness = watched
    cases = all_cases((1000,), (200, 500), (name,))
    first = []
    for case in cases:
        evaluated.clear()
        rows = run(case)
        expected = case[2] or (x.shape[1] if case[3] == "Rank-CV" else 0)
        assert len(evaluated) - len(rows) == expected  # one per row for the report
        assert set(evaluated) == {len(search)}  # rows seen by a fitness evaluation
        assert case[2] == "" or rows[0][HEADER.index("evaluations")] == case[2]
        first.append([row[:-1] for row in rows])  # without the time
    Selection.fitness = fitness
    assert not set(search) & set(test) and len(search) + len(test) == len(y)
    assert first == [[row[:-1] for row in run(case)] for case in cases]

    # Replace the test part by garbage: the selection must not change
    rng = np.random.default_rng(0)
    x2, y2 = x.copy(), y.copy()
    x2[test] = rng.normal(scale=10 * x.std(axis=0), size=x2[test].shape)
    y2[test] = rng.permutation(y2[test])
    load, split = (lambda name: (x2, y2)), (lambda name, y, seed: (search, test))
    keep = [HEADER.index(field) for field in ("cv_error_percent", "fitness", "selected")]
    wrong = HEADER.index("test_wrong")
    changed = 0
    for case, before in zip(cases, first):
        for a, b in zip(before, run(case)):
            assert [a[i] for i in keep] == [b[i] for i in keep], case
            changed += a[wrong] != b[wrong]
    assert changed > 0  # the garbage did reach the final value
    return f"{name:<11} {len(cases)} cases: budget, repeatability, test part unused: ok"


def check_wine(_):
    """No search may beat the best of all 8191 subsets."""
    x, y = load_wine(return_X_y=True)
    p = Selection(x, y, 1000, 1)
    codes = np.arange(1, 2**p.m)[:, None] >> np.arange(p.m) & 1
    best = min(p.fitness(row) for row in codes.astype(bool))
    reached = [search_columns(m, x, y, 1000, 500)[0].best for m in SEARCHES]
    reached.append(p.fitness(rank_cv(x, y, 1000)))
    assert min(reached) >= best
    return "Wine        all 8191 subsets: no method reports less than the true minimum: ok"


def check_shuffled(seed):
    """Shuffled classes: the test error must be that of guessing."""
    x, y = load("Sonar")
    y = np.random.default_rng(seed).permutation(y)
    search, test = split("Sonar", y, seed)
    p, _ = search_columns("random", x[search], y[search], seed, 500)
    wrong = test_wrong(p.best_x >= 0, x[search], y[search], x[test], y[test])
    return p.error(p.best_x >= 0), wrong / len(test)


def call(job):
    return job[0](job[1])


def check():
    # By hand: nearest five of 0 are rows 0-4 (row 5 is as far as row 4 but later)
    d = np.array([[1.0, 2, 3, 4, 5, 5, 9]])
    assert predict(d, np.array([0, 1, 0, 1, 0, 1, 1]), 2) == [0]
    assert predict(d, np.array([0, 1, 0, 1, 1, 0, 0]), 2) == [1]
    assert [verdict(np.repeat([a, b, c], [9, 12, 9]))[-1] for a, b, c in
            ((-9, 3, 9), (-9, 1, 9), (-9, -3, 9), (-9, 0, 9))] == ["win", "tie", "loss", "tie"]
    assert verdict(np.repeat([-1, 3], [15, 15]))[-1] == "unclear"
    jobs = ([(check_runs, name) for name in DATASETS] + [(check_wine, None)]
            + [(check_model, name) for name in DATASETS])
    # A new process for each job, because check_runs replaces load() and split()
    with Pool(PROCESSES, maxtasksperchild=1) as pool:
        for line in pool.imap(call, jobs, chunksize=1):
            print(line, flush=True)
    with Pool(PROCESSES) as pool:
        errors = 100 * np.mean(pool.map(check_shuffled, range(1000, 1040)), axis=0)
    print(f"Sonar with shuffled classes, mean of 40 splits: {errors[0]:.1f}% error in the "
          f"cross-validation of the best subset, {errors[1]:.1f}% on the test part")
    assert errors[1] > 45


# --- Main run and report --------------------------------------------------------------


def main():
    start = perf_counter()
    rows = []
    cases = all_cases(SEEDS)
    with Pool(PROCESSES) as pool:
        for i, found in enumerate(pool.imap_unordered(run, cases, chunksize=1), 1):
            rows += found
            if i % 100 == 0:
                print(f"{i}/{len(cases)} cases, {(perf_counter() - start) / 60:.1f} minutes",
                      flush=True)
    order = {name: i for i, name in enumerate(DATASETS)}
    rows.sort(key=lambda r: (order[r[0]], r[1], r[2] or 0, r[3]))
    RAW.parent.mkdir(exist_ok=True)
    with open(RAW, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    report()


def verdict(d):
    """Median, interval and verdict of 30 differences, in percentage points."""
    d = np.sort(d)
    middle, low, high = np.median(d), d[9], d[20]
    if low > 0 and middle >= 2:
        word = "win"
    elif high < 0 and middle <= -2:
        word = "loss"
    elif low >= -2 and high <= 2:
        word = "tie"
    else:
        word = "unclear"
    return middle, low, high, word


METHODS = (*SEARCHES, "Rank-CV", "Rank, same number", "all columns")
OPPONENTS = ("random", "random size", "Rank-CV", "all columns", "BER-C", "Rank, same number")
MEDIAN_TABLES = (  # title, field of the raw data, digits
    ("Accuracy on the test part, %", "accuracy", 1),
    ("Selected columns", "columns", 1),
    ("Seconds per selection", "seconds", 2),
    ("Error in the cross-validation, %", "cv_error_percent", 1),
    ("Different subsets tried", "distinct_subsets", 0),
    ("Evaluations without any column", "empty_subsets", 0),
)


def read_records():
    """(dataset, budget, method) -> the 30 rows of the raw data, sorted by split."""
    records = {}
    with open(RAW, newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            records.setdefault((r["dataset"], r["budget"], r["method"]), []).append(r)
    for rows in records.values():
        rows.sort(key=lambda r: int(r["split"]))
        assert [int(r["split"]) for r in rows] == list(SEEDS)
    return records


def rows_of(records, name, budget, method):
    """Rank-CV and all columns have no budget: the same rows for both budgets."""
    return records[name, "" if method in ("Rank-CV", "all columns") else str(budget), method]


def column(records, name, budget, method, field):
    """One value per split. "accuracy" is exact, not the rounded one in the file."""
    if field == "accuracy":
        return 100 - 100 * (column(records, name, budget, method, "test_wrong")
                            / column(records, name, budget, method, "test_rows"))
    return np.array([float(r[field]) for r in rows_of(records, name, budget, method)])


def difference(records, name, budget, opponent):
    """Accuracy of BER-A minus that of the opponent, one value per split."""
    return (column(records, name, budget, "BER-A", "accuracy")
            - column(records, name, budget, opponent, "accuracy"))


def print_table(header, cell):
    """One row per dataset; cell(dataset, method) gives the text."""
    print("| Dataset |", " | ".join(header), "|\n" + "|---" * (len(header) + 1) + "|")
    for name in DATASETS:
        print(f"| {name} |", " | ".join(cell(name, m) for m in header), "|")


def print_medians(records, budget, title, field, digits):
    print(f"\n{title} (median of 30 splits)\n")
    print_table(METHODS, lambda name, m:
                f"{np.median(column(records, name, budget, m, field)):.{digits}f}")


def print_verdicts(records, budget):
    """Returns the verdicts: opponent -> one word per dataset."""
    words = {m: [] for m in OPPONENTS}

    def cell(name, m):
        middle, low, high, word = verdict(np.round(difference(records, name, budget, m), 9))
        words[m].append(word)
        return f"{middle:+.1f} [{low:+.1f}, {high:+.1f}] {word}"

    print("\nAccuracy of BER-A minus opponent, points: median [interval] verdict\n")
    print_table(OPPONENTS, cell)
    return words


def corrected_interval(d, n_search, n_test):
    """Nadeau and Bengio 2003: mean, 95% interval for overlapping splits."""
    half = t.ppf(0.975, len(d) - 1) * np.sqrt(
        (1 / len(d) + n_test / n_search) * d.var(ddof=1))
    return d.mean(), d.mean() - half, d.mean() + half


def print_corrected(records, budget):
    def cell(name, m):
        n_test = column(records, name, budget, "BER-A", "test_rows")[0]
        middle, low, high = corrected_interval(difference(records, name, budget, m),
                                               SHAPES[name][0] - n_test, n_test)
        return f"{middle:+.1f} [{low:+.1f}, {high:+.1f}]"

    print("\nMean and corrected 95% interval (decides nothing)\n")
    print_table(OPPONENTS, cell)


def print_counts(words):
    print("\n| Opponent | win | tie | unclear | loss |\n|---|---|---|---|---|")
    for m in OPPONENTS:
        print(f"| {m} |", " | ".join(str(words[m].count(w))
                                      for w in ("win", "tie", "unclear", "loss")), "|")


def print_answer(words):
    """The four conditions of section 8.5."""
    passed = [words[m].count("win") >= 4 and "loss" not in words[m]
              for m in ("random", "random size")]
    passed += [words[m].count("loss") <= 2 for m in ("Rank-CV", "all columns")]
    print("\nConditions (random, random size, Rank-CV, all columns):", passed)
    print("BER-A:", "PASS" if all(passed) else "DOES NOT PASS")


def print_mutation(records, budget):
    share = [np.median(100 * column(records, name, budget, m, "mutation_evaluations") / budget)
             for name in DATASETS for m in ("BER-A", "BER-C")]
    print("\nMutation, % of evaluations (A, C per dataset):", np.round(share, 1).tolist())


def print_noise_columns(records, budget):
    """The last 19 of the 40 columns of Waveform are noise."""
    counts = {}
    for m in METHODS:
        bits = np.array([[c == "1" for c in r["selected"]]
                         for r in rows_of(records, "Waveform", budget, m)])
        counts[m] = f"{bits[:, 21:].sum(1).mean():.1f} of {bits.sum(1).mean():.1f}"
    print("Waveform, mean number of noise columns among the selected:", counts)


def report():
    records = read_records()
    for budget in sorted(BUDGETS, reverse=True):
        print(f"\n#### {budget} evaluations")
        for title, field, digits in MEDIAN_TABLES:
            print_medians(records, budget, title, field, digits)
        words = print_verdicts(records, budget)
        print_corrected(records, budget)
        print_counts(words)
        if budget == MAIN_BUDGET:
            print_answer(words)
        print_mutation(records, budget)
        print_noise_columns(records, budget)


if __name__ == "__main__":
    if "--time" in sys.argv:
        timing()
    elif "--noise" in sys.argv:
        noise()
    elif "--check" in sys.argv:
        check()
    elif "--report" in sys.argv:
        report()
    else:
        main()
