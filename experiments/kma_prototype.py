"""PROTOTYPE, throwaway: how much does the author's mlipir step change KMA?

Run:  python experiments/kma_prototype.py

Question
    The paper moves a small male i towards a big male j with  r * (k_j - k_i).
    The author's code uses                                    r * k_j - k_i.
    The second form gives the new coordinate r * k_j, which lies between the
    origin and the big male. How much does that matter when the optimum is at
    the origin, and when it is shifted away from it?

    Background and equation numbers: docs/research/komodo-mlipir.md

SOURCE AND LICENCE OF THE AUTHOR'S CODE
    Written from the paper. Where the paper is unclear, the behaviour of the
    author's MATLAB code is usually followed; each choice is marked ASSUMPTION.
    No code was copied. That code is KMA 1.0.0, three-clause BSD licence,
    Copyright (c) 2021, Suyanto Suyanto:
    https://www.mathworks.com/matlabcentral/fileexchange/102514-komodo-mlipir-algorithm

HYPOTHESES AND PASS CRITERIA (written before the first run, not changed after)
    Error = best objective value found; the minimum of every problem is 0.
    L     = log10(max(median error over 10 seeds, 1e-8)).
            Errors below 1e-8 count as solved and as equal.
    There are 4 cases: {Sphere, Rastrigin} x {2, 10 dimensions}. Each exists
    with the optimum at the origin and with a shifted optimum.

    H0  Sanity: both variants search better than chance.
        PASS if each variant has a lower L than random search in at least 6 of
        its 8 problems. If H0 fails, the prototype is suspect and H1-H3 say
        little.
    H1  With the optimum at the origin, the author step is better.
        PASS if L(paper) - L(author) >= 1 (ten times smaller error) in at least
        3 of 4 cases.
    H2  The author step loses that performance when the optimum is shifted, and
        the paper step does not.
        PASS if L(shifted) - L(origin) >= 1 for "author" in at least 3 of 4
        cases, and < 1 for "paper" in at least 3 of 4 cases.
    H3  With a shifted optimum, the author step is no better than the paper step.
        PASS if L(paper) - L(author) <= 0 in at least 3 of 4 cases.

    Reported without a criterion: best and worst error, solved runs, median
    number of evaluations until the error drops to 1e-8, wins per seed.

SCOPE
    Phase 1 only, with a fixed population of 5. Phase 2 (20 to 200 individuals,
    population adaptation, Levy steps) is skipped. Phase 1 normally ends after
    at most 1000 generations; here it runs until the budget is used up, so that
    all methods get the same number of evaluations. The run does not stop at the
    known optimum either.
"""

import sys

import numpy as np

BUDGET = 10_000
SEEDS = range(10)
SOLVED = 1e-8
METHODS = ("paper", "author", "random")

N = 5  # population size in phase 1 (paper, Table 1)

# ASSUMPTION: q = floor(n / 2) and s = n - q - 1. Eq. (1) as printed gives a
# negative q and Eq. (2) leaves no room for the female. The author's code uses
# these sizes, and p. 14 of the paper gives the same 2 / 1 / 2 split.
Q = N // 2

# ASSUMPTION: parthenogenesis radius 0.5. The paper says 0.1 on p. 5 and 0.5 on
# p. 12; the author's code uses 0.5.
ALPHA = 0.5

# Shifted optimum, as a fraction of the half-width of the search range. Every
# coordinate is non-zero and inside the bounds. For Rastrigin none of the
# resulting values is close to an integer, which keeps the origin from being
# near one of its regularly spaced local minima.
SHIFT = np.array([0.30, -0.45, 0.65, -0.35, 0.50, -0.70, 0.25, -0.55, 0.45, -0.30])


# --- Problems -------------------------------------------------------------------


def sphere(z):
    return float(np.sum(z**2))


def rastrigin(z):
    return float(np.sum(z**2 - 10 * np.cos(2 * np.pi * z) + 10))


FUNCTIONS = {"Sphere": (sphere, 100.0), "Rastrigin": (rastrigin, 5.12)}


class BudgetUsed(Exception):
    pass


class Problem:
    """Objective that counts every call and remembers the best value."""

    def __init__(self, name, m, shifted):
        self.function, self.half_width = FUNCTIONS[name]
        self.m = m
        self.optimum = SHIFT[:m] * self.half_width if shifted else np.zeros(m)
        self.calls = 0
        self.best = np.inf
        self.solved_at = None

    def __call__(self, x):
        if self.calls >= BUDGET:
            raise BudgetUsed
        self.calls += 1
        value = self.function(x - self.optimum)
        if value < self.best:
            self.best = value
            if self.solved_at is None and value <= SOLVED:
                self.solved_at = self.calls
        return value

    def clip(self, x):
        # ASSUMPTION: values outside the range move to the nearest bound. The
        # paper does not mention bounds; the author's code clips.
        return np.clip(x, -self.half_width, self.half_width)


# --- KMA, phase 1 ---------------------------------------------------------------

# ASSUMPTION: all random numbers are uniform on [0, 1). The paper says "normal
# distribution" in [0, 1] without mean or variance; the author's code uses
# uniform numbers, which also give the stated probabilities of 0.5.


def move_big_males(problem, rng, x, f):
    """Eqs. (3) and (4), then keep the q best positions."""
    # ASSUMPTION: all big males move from the old positions, not one after the
    # other. The paper gives no order; the author's code does it this way.
    moved = np.empty_like(x)
    for i in range(Q):
        step = np.zeros(problem.m)
        for j in range(Q):
            if j == i:
                continue
            # ASSUMPTION: r1 is one number per pair, not one per dimension. The
            # paper does not say; the author's code uses one number.
            r1, r2 = rng.random(2)
            attracted = f[j] < f[i] or r2 < 0.5
            step += r1 * (x[j] - x[i]) if attracted else r1 * (x[i] - x[j])
        moved[i] = problem.clip(x[i] + step)
    f_moved = np.array([problem(k) for k in moved])

    # ASSUMPTION: old and new positions compete for the q places. The paper only
    # says that the q best are kept; the author's code merges both sets.
    everyone, f_everyone = np.vstack([x, moved]), np.concatenate([f, f_moved])
    best = np.argsort(f_everyone, kind="stable")[:Q]
    return everyone[best], f_everyone[best]


def update_female(problem, rng, female, f_female, winner):
    """Eq. (5) or Eq. (7), each with probability 0.5, as in the paper."""
    mates = rng.random() < 0.5
    r = rng.random(problem.m)
    if mates:
        offspring = [r * winner + (1 - r) * female, r * female + (1 - r) * winner]
    else:
        # Every dimension changes, as in Eqs. (6) and (7).
        offspring = [female + (2 * r - 1) * ALPHA * 2 * problem.half_width]
    # She is replaced only by something better (captions of Figs. 4 and 5).
    for child in offspring:
        child = problem.clip(child)
        f_child = problem(child)
        if f_child < f_female:
            female, f_female = child, f_child
    return female, f_female


def move_small_male(problem, rng, small, big_males, variant):
    """Eqs. (8) and (9). The only place where the two variants differ."""
    # ASSUMPTION: a small male follows one randomly chosen big male. Eq. (9) sums
    # over all of them, pp. 6 and 12 say one to three; the author's code uses one
    # in phase 1.
    big = big_males[rng.integers(Q)]
    # ASSUMPTION: exactly m - 1 random dimensions are followed. Eq. (8) as printed
    # sums over the dimensions; the text describes a choice per dimension with
    # rate d = (m - 1) / m. The author's code picks a fixed number of them.
    followed = rng.permutation(problem.m)[: max(1, problem.m - 1)]
    # ASSUMPTION: r is one number per dimension. The paper does not say; the
    # author's code draws one per dimension.
    r = rng.random(problem.m)

    step = r * (big - small) if variant == "paper" else r * big - small
    moved = small.copy()
    moved[followed] += step[followed]
    return problem.clip(moved)


def kma_phase_1(problem, rng, variant):
    # ASSUMPTION: uniform initial positions. The paper says random without naming
    # a distribution. The author's code starts near four corners, which would
    # contradict the paper, so it is not followed here.
    x = rng.uniform(-problem.half_width, problem.half_width, (N, problem.m))
    f = np.array([problem(k) for k in x])
    while True:
        order = np.argsort(f, kind="stable")
        x, f = x[order], f[order]
        x[:Q], f[:Q] = move_big_males(problem, rng, x[:Q], f[:Q])
        x[Q], f[Q] = update_female(problem, rng, x[Q], f[Q], winner=x[0])
        # ASSUMPTION: small males follow the big males' new positions. Algorithm 1
        # lists the steps in this order; the author's code does the same.
        for i in range(Q + 1, N):
            # The new position is always kept, even if it is worse (p. 3).
            x[i] = move_small_male(problem, rng, x[i], x[:Q], variant)
            f[i] = problem(x[i])


def random_search(problem, rng):
    while True:
        problem(rng.uniform(-problem.half_width, problem.half_width, problem.m))


# --- Experiment -----------------------------------------------------------------


def run(name, m, shifted, method, seed):
    problem = Problem(name, m, shifted)
    rng = np.random.default_rng(seed)
    try:
        if method == "random":
            random_search(problem, rng)
        else:
            kma_phase_1(problem, rng, method)
    except BudgetUsed:
        pass
    assert problem.calls == BUDGET
    return problem.best, problem.solved_at


def main():
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
    print(f"Budget {BUDGET} evaluations, seeds {SEEDS.start}-{SEEDS.stop - 1}\n")
    cases = [(name, m) for name in FUNCTIONS for m in (2, 10)]
    level = {}  # L from the docstring

    header = f"{'problem':<14}{'optimum':<9}{'method':<8}{'median':>11}{'best':>11}{'worst':>11}"
    print(f"{header}{'solved':>8}{'evals to 1e-8':>15}")
    wins = []
    for name, m in cases:
        for shifted in (False, True):
            place = "shifted" if shifted else "origin"
            errors = {}
            for method in METHODS:
                results = [run(name, m, shifted, method, seed) for seed in SEEDS]
                assert results[0] == run(name, m, shifted, method, SEEDS[0]), "not reproducible"
                e = errors[method] = np.array([error for error, _ in results])
                level[name, m, shifted, method] = np.log10(max(np.median(e), SOLVED))
                solved = [at for _, at in results if at is not None]
                # Only shown when all runs are solved; a median over some would mislead.
                evals = f"{np.median(solved):.0f}" if len(solved) == len(results) else "-"
                print(
                    f"{name + ' ' + str(m) + 'D':<14}{place:<9}{method:<8}"
                    f"{np.median(e):>11.3e}{e.min():>11.3e}{e.max():>11.3e}"
                    f"{len(solved):>5}/{len(results)}{evals:>15}"
                )
            wins.append((name, m, place, errors["author"], errors["paper"]))

    print("\nPer seed, raw errors: author better / equal / paper better")
    for name, m, place, author, paper in wins:
        counts = np.sum(author < paper), np.sum(author == paper), np.sum(author > paper)
        print(f"  {name} {m}D {place:<8} {counts[0]:>2} / {counts[1]:>2} / {counts[2]:>2}")

    def gain(shifted):  # > 0: author better
        return np.array([level[*c, shifted, "paper"] - level[*c, shifted, "author"] for c in cases])

    def penalty(method):  # > 0: worse when shifted
        return np.array([level[*c, True, method] - level[*c, False, method] for c in cases])

    def beats_random(method):
        return sum(level[*c, s, method] < level[*c, s, "random"] for c in cases for s in (False, True))

    print("\nDifferences in L (powers of ten), cases:", ", ".join(f"{n} {m}D" for n, m in cases))
    rows = {
        "L(paper) - L(author), origin": gain(False),
        "L(paper) - L(author), shifted": gain(True),
        "L(shifted) - L(origin), author": penalty("author"),
        "L(shifted) - L(origin), paper": penalty("paper"),
    }
    for label, values in rows.items():
        print(f"  {label:<32}" + "".join(f"{v:>8.2f}" for v in values))

    verdicts = {
        "H0": beats_random("paper") >= 6 and beats_random("author") >= 6,
        "H1": np.sum(gain(False) >= 1) >= 3,
        "H2": np.sum(penalty("author") >= 1) >= 3 and np.sum(penalty("paper") < 1) >= 3,
        "H3": np.sum(gain(True) <= 0) >= 3,
    }
    print(f"\nProblems (of 8) with lower L than random: paper {beats_random('paper')}, author {beats_random('author')}")
    for label, passed in verdicts.items():
        print(f"{label}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
