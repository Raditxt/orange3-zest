"""PROTOTYPE, throwaway: is BER better than random search with a shifted optimum?

Check:     D:\\Orange\\python.exe experiments/ber_prototype.py --check
Main run:  D:\\Orange\\python.exe experiments/ber_prototype.py
Post hoc:  D:\\Orange\\python.exe experiments/ber_prototype.py --post-hoc
BER-C:     D:\\Orange\\python.exe experiments/ber_prototype.py --ber-c  (also post hoc)

BER = Al-Biruni Earth Radius (El-kenawy et al. 2023). The paper leaves gaps, so
this is BER as we read it. All choices, the hypotheses and the verdict rules are
in section 8 of docs/research/al-biruni.md, committed before the first run.
Equation and line numbers refer to the paper and its Algorithm 1.

The check prints no errors of any method, only whether the code behaves.
The main run writes results/ber_raw.csv and prints the tables for the note.
"""

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

N_POP = 30
EXPLOIT_FIRST = round(0.3 * N_POP)  # exploitation group in iteration 1 (p. 1920)
EXPLOIT_LAST = round(0.7 * N_POP)  # and in the last iteration
SEEDS = range(30)
BUDGETS = (200, 500, 30_000)
DIMENSIONS = (2, 30)
METHODS = ("BER-A", "BER-B", "random")
STAGNATION = {"BER-A": 2, "BER-B": 3, "BER-C": 3}  # iterations without change before mutation
SOLVED = 1e-8
MARGIN = 1.10
RAW = Path(__file__).parent / "results" / "ber_raw.csv"
RAW_C = RAW.with_name("ber_c_raw.csv")

# Shifted optimum, as a fraction of the half-width of the range.
SHIFT = np.array([
    0.45, -0.65, 0.52, -0.41, 0.61, -0.58, 0.40, -0.49, 0.67, -0.53,
    0.48, -0.68, 0.56, -0.44, 0.43, -0.60, 0.64, -0.51, 0.59, -0.66,
    0.50, -0.42, 0.69, -0.57, 0.46, -0.47, 0.54, -0.63, 0.62, -0.55,
])


# --- Problems ---------------------------------------------------------------------
# Each function takes one position per row.


def sphere(x):
    return np.sum(x**2, axis=1)


def rosenbrock(x):
    a, b = x[:, :-1], x[:, 1:]
    return np.sum(100 * (b - a**2) ** 2 + (a - 1) ** 2, axis=1)


def rastrigin(x):
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10, axis=1)


def ackley(x):
    root = np.sqrt(np.mean(x**2, axis=1))
    waves = np.mean(np.cos(2 * np.pi * x), axis=1)
    return 20 - 20 * np.exp(-0.2 * root) + np.e - np.exp(waves)


# Name -> (function, half-width of the range, coordinate of the original optimum)
FUNCTIONS = {
    "Sphere": (sphere, 100.0, 0.0),
    "Rosenbrock": (rosenbrock, 30.0, 1.0),
    "Rastrigin": (rastrigin, 5.12, 0.0),
    "Ackley": (ackley, 32.0, 0.0),
}


class BudgetUsed(Exception):
    pass


class Problem:
    """Clips and evaluates positions, counts them, and remembers the best one."""

    def __init__(self, name, m, shifted, budget):
        self.function, self.half_width, original = FUNCTIONS[name]
        self.m = m
        self.budget = budget
        self.original = np.full(m, original)
        self.optimum = SHIFT[:m] * self.half_width if shifted else self.original
        self.calls = 0
        self.clipped = 0
        self.best = np.inf
        self.best_x = None

    def value(self, x):
        """The function, moved so that its minimum is at self.optimum."""
        return self.function(x - self.optimum + self.original)

    def evaluate(self, x):
        """Return the clipped positions and their fitness."""
        left = self.budget - self.calls
        inside = np.clip(x, -self.half_width, self.half_width)
        counted = inside[:left]
        self.calls += len(counted)
        self.clipped += int(np.sum(np.any(counted != x[:left], axis=1)))
        f = self.value(counted)
        if len(f) and f.min() < self.best:
            self.best = float(f.min())
            self.best_x = counted[f.argmin()].copy()
        if left < len(x):
            raise BudgetUsed
        return inside, f


# --- BER --------------------------------------------------------------------------


def earth_radius(h, degrees):
    """Eq. (3), line 9:  r = h cos(x) / (1 - cos(x)).

    The paper's x is called angle here; elsewhere in this file x is a position.
    1 - cos(x) is written as 2 sin(x/2)^2, which is the same but does not round
    to 0 (and divide by 0) for a very small x.
    """
    angle = np.radians(degrees)
    return h * np.cos(angle) / (2 * np.sin(angle / 2) ** 2)


def draw_r(rng, shape):
    """Random r: h uniform on [0, 2], angle uniform on (0, 180] degrees."""
    h = 2 * rng.random(shape)
    degrees = 180 * (1 - rng.random(shape))  # random() is in [0, 1), so never 0
    return earth_radius(h, degrees)


def explore(s, r1, r2):
    """Eqs. (4) and (5), lines 10-11."""
    d = r1 * (s - 1)
    return s + d * (2 * r2 - 1)


def move_to_best(s, best, r, r3):
    """Eqs. (6) and (7), lines 15-16. The paper prints r squared."""
    d = r3 * (best - s)
    return r**2 * (s + d)


def search_around_best(best, k, r):
    """Eq. (8), line 19."""
    return r * (best + k)


def mutate(k, z, r):
    """Eq. (10), line 23. Does not use the individual or the best solution."""
    return k * z**2 - r


def mutate_c(k, z2, r):
    """BER-C, chapter p. 5. k is a vector; z2 and r are one number per individual."""
    return k - z2 * r


def exploitation_size(t, n_iter):
    """Grows linearly from EXPLOIT_FIRST in iteration 1 to EXPLOIT_LAST in n_iter."""
    return round(EXPLOIT_FIRST + (EXPLOIT_LAST - EXPLOIT_FIRST) * (t - 1) / (n_iter - 1))


def planned_iterations(budget):
    """Smallest number of iterations that uses up the budget without mutation.

    One iteration costs N_POP + e evaluations: one for each of the N_POP - e
    exploring individuals and two for each of the e exploiting ones.
    """
    n_iter = 2
    while True:
        sizes = [exploitation_size(t, n_iter) for t in range(1, n_iter + 1)]
        if N_POP + sum(N_POP + e for e in sizes) >= budget:
            return n_iter
        n_iter += 1


def ber(problem, version, rng):
    """Run BER until the budget is used up. Returns the counts for the raw data."""
    m = problem.m
    n_iter = planned_iterations(problem.budget)
    wait = STAGNATION[version]
    started = completed = mutations = 0

    s = rng.uniform(-problem.half_width, problem.half_width, (N_POP, m))  # line 1
    s, _ = problem.evaluate(s)  # line 4
    history = [problem.best]  # best fitness after each iteration

    try:
        for t in range(1, n_iter + 1):  # line 6
            started = t
            best = problem.best_x  # S* and L at the start of the iteration
            e = exploitation_size(t, n_iter)
            exploring, exploiting = s[: N_POP - e], s[N_POP - e :]

            # Lines 7-12. The new position always replaces the old one.
            r1, r2 = draw_r(rng, (N_POP - e, m)), draw_r(rng, (N_POP - e, m))
            moved, _ = problem.evaluate(explore(exploring, r1, r2))

            # Lines 14-16
            r, r3 = draw_r(rng, (e, 1)), draw_r(rng, (e, m))
            s1, f1 = problem.evaluate(move_to_best(exploiting, best, r, r3))

            # Lines 17-19. First term of k: 1 in line 18, z in Eq. (9).
            z = rng.random((e, 1))
            k = (1 if version == "BER-A" else z) + 2 * t**2 / n_iter**2
            r = draw_r(rng, (e, 1))
            s2, f2 = problem.evaluate(search_around_best(best, k, r))

            # Line 20, reading the misprint as "compare S1 and S2"
            selected = np.where((f1 <= f2)[:, None], s1, s2)

            # Lines 21-24. One number for all dimensions, as printed.
            if len(history) > wait and history[-1] == history[-1 - wait]:
                mutant = np.repeat(mutate(k, z, draw_r(rng, (e, 1))), m, axis=1)
                before = problem.calls
                try:
                    selected, _ = problem.evaluate(mutant)
                finally:
                    mutations += problem.calls - before

            # Shuffle, so that individuals can change groups (p. 1923)
            s = rng.permutation(np.vstack([moved, selected]))
            history.append(problem.best)
            completed = t
    except BudgetUsed:
        pass
    return n_iter, started, completed, mutations


# --- BER-C, post hoc ---------------------------------------------------------------
# Follows the 2026 encyclopedia chapter. Defined in section 10 of the note. Separate
# from ber(), so that BER-A and BER-B stay exactly as they were.


def ber_c(problem, rng, trace=None):
    """Run BER-C until the budget is used up. Returns the same counts as ber().

    trace: optional list that receives the state of each completed iteration, for
    the check. ids says which individual is in which row.
    """
    m = problem.m
    n_iter = planned_iterations(problem.budget)
    started = completed = mutations = 0

    s = rng.uniform(-problem.half_width, problem.half_width, (N_POP, m))
    s, f = problem.evaluate(s)
    ids = np.arange(N_POP)
    own_best = f.copy()  # best fitness each individual ever had
    stagnant = np.zeros(N_POP, dtype=int)  # completed iterations without a new own best

    try:
        for t in range(1, n_iter + 1):
            started = t
            best = problem.best_x
            e = exploitation_size(t, n_iter)
            n_explore = N_POP - e
            before = {"ids": ids, "s": s, "own_best": own_best, "stagnant": stagnant}

            # Exploration, as in BER-A
            r1, r2 = draw_r(rng, (n_explore, m)), draw_r(rng, (n_explore, m))
            moved, f_moved = problem.evaluate(explore(s[:n_explore], r1, r2))

            # To the best solution: r_2 per dimension instead of r squared (p. 4)
            r2, r3 = draw_r(rng, (e, m)), draw_r(rng, (e, m))
            s1, f1 = problem.evaluate(r2 * (s[n_explore:] + r3 * (best - s[n_explore:])))

            # Around the best solution, as in BER-A but with a random vector k (p. 5)
            k = rng.random((e, m)) + 2 * t**2 / n_iter**2
            s2, f2 = problem.evaluate(search_around_best(best, k, draw_r(rng, (e, 1))))
            selected = np.where((f1 <= f2)[:, None], s1, s2)

            # Mutation of the stagnated individuals in the exploration group (pp. 3-5)
            mutates = np.flatnonzero(stagnant[:n_explore] >= STAGNATION["BER-C"])
            f_seen = np.concatenate([f_moved, np.minimum(f1, f2)])
            if len(mutates):
                k = rng.random((len(mutates), m)) + 2 * t**2 / n_iter**2
                z2, r = rng.random((len(mutates), 1)), draw_r(rng, (len(mutates), 1))
                calls = problem.calls
                try:
                    moved[mutates], f_mutant = problem.evaluate(mutate_c(k, z2, r))
                finally:
                    mutations += problem.calls - calls
                f_seen[mutates] = np.minimum(f_seen[mutates], f_mutant)

            stagnant = np.where(f_seen < own_best, 0, stagnant + 1)
            stagnant[mutates] = 0
            own_best = np.minimum(own_best, f_seen)
            s = np.vstack([moved, selected])
            if trace is not None:
                trace.append({
                    "before": before, "n_explore": n_explore, "mutated_ids": ids[mutates],
                    "after": {"ids": ids, "s": s, "f_seen": f_seen},
                })

            # Shuffle whole individuals: position, own best and counter together
            order = rng.permutation(N_POP)
            s, ids, own_best, stagnant = s[order], ids[order], own_best[order], stagnant[order]
            completed = t
    except BudgetUsed:
        pass
    return n_iter, started, completed, mutations


# --- One run ----------------------------------------------------------------------


def run(case):
    name, m, shifted, budget, method, seed = case
    problem = Problem(name, m, shifted, budget)
    rng = np.random.default_rng(seed)
    if method == "random":
        problem.evaluate(rng.uniform(-problem.half_width, problem.half_width, (budget, m)))
        counts = ("", "", "", "")
    elif method == "BER-C":
        counts = ber_c(problem, rng)
    else:
        counts = ber(problem, method, rng)
    return (
        name, m, "shifted" if shifted else "original", budget, method, seed,
        problem.best, problem.calls, problem.clipped,
        round(100 * problem.clipped / problem.calls, 2), *counts,
    )


HEADER = (
    "function", "dimensions", "optimum", "budget", "method", "seed",
    "error", "evaluations", "clipped_evaluations",
    "clipped_percent", "planned_iterations", "iterations_started",
    "iterations_completed", "mutation_evaluations",
)


def all_cases(seeds, budgets=BUDGETS, methods=METHODS):
    return [
        (name, m, shifted, budget, method, seed)
        for shifted in (False, True)
        for name in FUNCTIONS
        for m in DIMENSIONS
        for budget in budgets
        for method in methods
        for seed in seeds
    ]


# --- Verdicts ---------------------------------------------------------------------


def verdict(error_random, error_ber):
    """Median ratio, its interval and the verdict for one case."""
    ratio = np.sort(np.maximum(error_random, SOLVED) / np.maximum(error_ber, SOLVED))
    low, high = ratio[9], ratio[20]  # 10th smallest and 10th largest of 30
    if low > MARGIN:
        result = "win"
    elif high < 1 / MARGIN:
        result = "loss"
    elif low >= 1 / MARGIN and high <= MARGIN:
        result = "tie"
    else:
        result = "unclear"
    return np.median(ratio), low, high, result


def report(rows):
    errors, clipped, mutated, completed = {}, {}, {}, {}
    for row in rows:
        record = dict(zip(HEADER, row))
        key = (record["function"], record["dimensions"], record["optimum"],
               record["budget"], record["method"])
        errors.setdefault(key, []).append(record["error"])
        clipped.setdefault(key, []).append(record["clipped_percent"])
        if record["method"] != "random":
            share = 100 * record["mutation_evaluations"] / record["evaluations"]
            mutated.setdefault(key, []).append(share)
            completed.setdefault(key, []).append(record["iterations_completed"])

    results, medians = {}, {}
    for optimum in ("shifted", "original"):
        print(f"\n**{optimum.capitalize()} optimum**\n")
        print("| Function | Dim | Budget | Median random | Median A | Median B "
              "| A: ratio [interval] | A | B: ratio [interval] | B |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name in FUNCTIONS:
            for m in DIMENSIONS:
                for budget in BUDGETS:
                    case = name, m, optimum, budget
                    by_method = {method: np.array(errors[*case, method]) for method in METHODS}
                    for method in METHODS:
                        medians[*case, method] = np.median(by_method[method])
                    cells = []
                    for method in METHODS[:2]:
                        mid, low, high, word = verdict(by_method["random"], by_method[method])
                        results[*case, method] = word
                        cells += [f"{mid:.3g} [{low:.3g}, {high:.3g}]", word]
                    values = [f"{medians[*case, method]:.3g}"
                              for method in ("random", *METHODS[:2])]
                    print("|", " | ".join([name, str(m), str(budget), *values, *cells]), "|")

    settings = [(name, m, budget) for name in FUNCTIONS for m in DIMENSIONS for budget in BUDGETS]
    print("\nVerdicts out of 24 cases (win / tie / unclear / loss):")
    count = {}
    for optimum in ("original", "shifted"):
        for method in METHODS[:2]:
            words = [results[name, m, optimum, budget, method] for name, m, budget in settings]
            tally = count[optimum, method] = {
                word: words.count(word) for word in ("win", "tie", "unclear", "loss")
            }
            print(f"  {optimum:<9}{method}  {' / '.join(str(v) for v in tally.values())}")

    worse = sum(
        max(medians[name, m, "shifted", budget, "BER-A"], SOLVED)
        >= 10 * max(medians[name, m, "original", budget, "BER-A"], SOLVED)
        for name, m, budget in settings
    )
    same = sum(
        results[name, m, "shifted", budget, "BER-A"]
        == results[name, m, "shifted", budget, "BER-B"]
        for name, m, budget in settings
    )
    main = count["shifted", "BER-A"]
    h1 = main["win"] >= 18 and main["loss"] == 0
    print(f"H0: {count['original', 'BER-A']['win']}/24 wins:",
          "PASS" if count["original", "BER-A"]["win"] >= 18 else "FAIL")
    print(f"H1: {main['win']}/24 wins, {main['loss']} losses:", "PASS" if h1 else "FAIL")
    print(f"H2: {worse}/24 cases at least 10 times worse:", "PASS" if worse >= 18 else "FAIL")
    print(f"H3: {same}/24 cases with the same verdict:", "PASS" if same >= 18 else "FAIL")
    print("Answer:", "better" if h1 else "worse" if main["loss"] >= 12
          else "no general advantage")

    print("\nMedians over functions and seeds, BER-A and BER-B:")
    print("| Optimum | Dim | Budget | Clipped % (A / B) | Mutation % (A / B) "
          "| Iterations completed (A / B) |")
    print("|---|---|---|---|---|---|")
    for optimum in ("shifted", "original"):
        for m in DIMENSIONS:
            for budget in BUDGETS:
                cells = []
                for table in (clipped, mutated, completed):
                    pair = [
                        np.median([table[name, m, optimum, budget, method] for name in FUNCTIONS])
                        for method in METHODS[:2]
                    ]
                    cells.append(f"{pair[0]:.3g} / {pair[1]:.3g}")
                print("|", " | ".join([optimum, str(m), str(budget), *cells]), "|")


# --- Check before the main run ----------------------------------------------------


def check():
    """Uses seeds outside SEEDS and prints no errors, so it reveals no results."""
    # Formulas against values worked out by hand
    assert np.isclose(earth_radius(1, 60), 1)  # 0.5 / 0.5
    assert np.isclose(earth_radius(2, 180), -1)  # 2 * (-1) / 2
    assert explore(3, 0.5, 0.25) == 2.5  # D = 1, 3 + 1 * (-0.5)
    assert move_to_best(2, 4, 0.5, 0.5) == 0.75  # D = 1, 0.25 * 3
    assert search_around_best(4, 1, 0.5) == 2.5
    assert np.isclose(mutate(2, 0.5, 0.3), 0.2)
    assert np.isclose(mutate_c(2, 0.5, 0.3), 1.85)
    assert [planned_iterations(b) for b in BUDGETS] == [4, 11, 666]
    print("formulas and iteration counts: ok")

    # The shift: inside the bounds, away from 0, from 1 and from the diagonal
    assert len(np.unique(np.abs(SHIFT))) == 30
    assert 0.4 <= np.abs(SHIFT).min() and np.abs(SHIFT).max() < 0.7
    for name, (_, w, _) in FUNCTIONS.items():
        for m in DIMENSIONS:
            o = SHIFT[:m] * w
            to_diagonal = np.linalg.norm(o - o.mean()) / (w * np.sqrt(m))
            print(f"shift {name:<11}{m:>3}D: nearest coordinate to 0 {np.abs(o).min():.3g}, "
                  f"to 1 {np.abs(o - 1).min():.3g}, distance to diagonal {to_diagonal:.2f} "
                  "half-widths per dimension (rms)")

    # Function values at and around the optimum
    rng = np.random.default_rng(12345)
    largest = 0
    for name in FUNCTIONS:
        for m in DIMENSIONS:
            for shifted in (False, True):
                p = Problem(name, m, shifted, 1)
                largest = max(largest, abs(p.value(p.optimum[None])[0]))
                step = rng.normal(size=(1000, m)) * p.half_width / 100
                assert np.all(p.value(p.optimum + step) > 0)
                # Moving the optimum moves the function and changes nothing else
                moved = p.value(p.optimum + step)
                assert np.allclose(moved, p.function(p.original + step), rtol=1e-9)
    assert largest < 1e-12
    print(f"largest value at an optimum: {largest:.1e}, positive around it: ok")

    # Runs: watch what really reaches the function, without trusting the counters
    seen = []
    value = Problem.value

    def watched(self, x):
        assert np.all(np.isfinite(x)) and np.all(np.abs(x) <= self.half_width)
        seen.append(len(x))
        return value(self, x)

    Problem.value = watched
    methods = (*METHODS, "BER-C")
    cases = (all_cases((1000, 1001), (200, 500), methods)
             + all_cases((1000,), (30_000,), methods))
    for case in cases:
        _, _, _, budget, method, _ = case
        seen.clear()
        record = dict(zip(HEADER, run(case)))
        assert sum(seen) == record["evaluations"] == budget, case
        if method != "random":
            assert record["iterations_started"] <= record["planned_iterations"]
        if budget < 30_000:
            assert run(case) == tuple(record.values()), "not reproducible"
    Problem.value = value
    print(f"{len(cases)} runs: exact budget, inside the bounds, same seed same result: ok")
    check_individuals()


def check_individuals():
    """BER-C: do the own best and the counter follow the individual?

    Keeps a separate record per individual, by its id, and compares it with the
    arrays in every iteration.
    """
    changed_group = waited = improved_while_waiting = mutated = 0
    for name, m, shifted, budget, _, seed in all_cases((1000, 1001, 1002), (2000,), ("BER-C",)):
        trace = []
        ber_c(Problem(name, m, shifted, budget), np.random.default_rng(seed), trace)
        own_best, count, position, group = {}, {}, {}, {}
        for step in trace:
            before, after = step["before"], step["after"]
            assert sorted(before["ids"]) == list(range(N_POP))
            due = []
            for row, i in enumerate(before["ids"]):
                if i not in count:  # first iteration
                    own_best[i], count[i] = before["own_best"][row], 0
                else:
                    assert np.array_equal(before["s"][row], position[i])
                assert before["own_best"][row] == own_best[i]
                assert before["stagnant"][row] == count[i]
                explores = row < step["n_explore"]
                if explores and count[i] >= 3:
                    due.append(i)
                changed_group += i in group and group[i] != explores
                waited += not explores and count[i] >= 3
                group[i] = explores
            assert due == list(step["mutated_ids"])
            mutated += len(due)
            for row, i in enumerate(after["ids"]):
                improved = after["f_seen"][row] < own_best[i]
                improved_while_waiting += improved and count[i] >= 3 and i not in due
                count[i] = 0 if improved or i in due else count[i] + 1
                own_best[i] = min(own_best[i], after["f_seen"][row])
                position[i] = after["s"][row]
    assert min(changed_group, waited, improved_while_waiting, mutated) > 0
    print(f"BER-C individuals: {changed_group} group changes, {mutated} mutations, "
          f"{waited} times waiting in the exploitation group, "
          f"{improved_while_waiting} improved while waiting: own best and counter follow: ok")


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, "
          f"seeds {SEEDS.start}-{SEEDS.stop - 1}")
    with Pool(8) as pool:
        rows = pool.map(run, all_cases(SEEDS), chunksize=8)
    write_raw(RAW, rows)
    report(rows)


# --- Post hoc, added after the results of the main run were known -----------------


def post_hoc(path=RAW, method="BER-A"):
    """Do BER's wins need a search, or only points near the centre of the range?

    Shifted optimum only. Compares one version (from its raw data) with two baselines
    that know nothing about the objective: the centre of the range, which is one
    evaluation, and random search in the inner half of the range, with the same
    seeds and budgets.
    """
    with open(path, newline="", encoding="utf-8") as file:
        raw = [record for record in csv.DictReader(file) if record["optimum"] == "shifted"]
    letter = method[-1]
    print("| Function | Dim | Budget | Centre, 1 evaluation | Median inner half "
          f"| Median {letter} | Centre / {letter} [interval] | {letter} "
          f"| Inner half / {letter} [interval] | {letter} |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in FUNCTIONS:
        for m in DIMENSIONS:
            for budget in BUDGETS:
                key = name, str(m), str(budget), method
                a = np.array([
                    float(record["error"]) for record in raw
                    if (record["function"], record["dimensions"],
                        record["budget"], record["method"]) == key
                ])
                centre = Problem(name, m, True, 1)
                centre.evaluate(np.zeros((1, m)))
                inner = []
                for seed in SEEDS:
                    p = Problem(name, m, True, budget)
                    w = p.half_width / 2
                    p.evaluate(np.random.default_rng(seed).uniform(-w, w, (budget, m)))
                    inner.append(p.best)
                cells = []
                for baseline in (np.full(len(SEEDS), centre.best), np.array(inner)):
                    mid, low, high, word = verdict(baseline, a)
                    cells += [f"{mid:.3g} [{low:.3g}, {high:.3g}]", word]
                values = [f"{v:.3g}" for v in (centre.best, np.median(inner), np.median(a))]
                print("|", " | ".join([name, str(m), str(budget), *values, *cells]), "|")


def write_raw(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)


def main_c():
    """Runs BER-C on the cases of the main run and compares it with the stored raw data."""
    with Pool(8) as pool:
        write_raw(RAW_C, pool.map(run, all_cases(SEEDS, methods=("BER-C",)), chunksize=8))

    versions = ("BER-A", "BER-B", "BER-C")
    records = {}
    for path in (RAW, RAW_C):
        with open(path, newline="", encoding="utf-8") as file:
            for record in csv.DictReader(file):
                key = (record["function"], int(record["dimensions"]), record["optimum"],
                       int(record["budget"]), record["method"])
                records.setdefault(key, []).append(record)

    def column(case, method, name):
        return np.array([float(record[name]) for record in records[*case, method]])

    for optimum in ("shifted", "original"):
        print(f"\n**{optimum.capitalize()} optimum**\n")
        print("| Function | Dim | Budget | Median random | Median A | Median B | Median C "
              "| C: ratio [interval] | A | B | C |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        words = {method: [] for method in versions}
        for name in FUNCTIONS:
            for m in DIMENSIONS:
                for budget in BUDGETS:
                    case = name, m, optimum, budget
                    error = {method: column(case, method, "error")
                             for method in ("random", *versions)}
                    for method in versions:
                        mid, low, high, word = verdict(error["random"], error[method])
                        words[method].append(word)
                    print("|", " | ".join([
                        name, str(m), str(budget),
                        *(f"{np.median(values):.3g}" for values in error.values()),
                        f"{mid:.3g} [{low:.3g}, {high:.3g}]",  # of the last version, C
                        *(words[method][-1] for method in versions),
                    ]), "|")
        print("\nWin / tie / unclear / loss:")
        for method in versions:
            tally = [words[method].count(word) for word in ("win", "tie", "unclear", "loss")]
            print(f"  {method}  {' / '.join(map(str, tally))}")

    print("\n| Optimum | Dim | Budget | Clipped % | Mutation % | Runs with mutation "
          "| Iterations completed |")
    print("|---|---|---|---|---|---|---|")
    for optimum in ("shifted", "original"):
        for m in DIMENSIONS:
            for budget in BUDGETS:
                clipped, mutated, completed = (
                    np.concatenate([
                        column((name, m, optimum, budget), "BER-C", field) for name in FUNCTIONS
                    ])
                    for field in ("clipped_percent", "mutation_evaluations",
                                  "iterations_completed")
                )
                print(f"| {optimum} | {m} | {budget} | {np.median(clipped):.3g} "
                      f"| {np.median(100 * mutated / budget):.3g} "
                      f"| {np.sum(mutated > 0)} of {len(mutated)} | {np.median(completed):.4g} |")
    print()
    post_hoc(RAW_C, "BER-C")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--ber-c" in sys.argv:
        main_c()
    elif "--post-hoc" in sys.argv:
        post_hoc()
    else:
        main()
