"""Check the published example of the Transformation Tree (Li et al. 2025).

Source: https://doi.org/10.1007/s40745-025-00605-z, Tables 1-3, Algorithm 1, Fig. 4.
Run: python docs/proofs/transformation_tree_check.py

1. Recompute the information gains of Table 2 from the 24 rows of Table 1.
2. Look for coefficients T_r that give the tree of Fig. 4. The paper does not
   print T_r, only its order, so random values in that order are tried, plus
   one hand-picked set that does work with the recomputed gain ratios.
"""

import numpy as np

NAMES = ["gender", "age", "exercise", "bmi", "drinking", "vegetable"]
# Table 1, one row per person. gender M/F; age = start of the interval;
# exercise Y/N; bmi Normal/Elevated/High; drinking Never/Occasionally/
# Frequently/oftEn; vegetable Occasionally/Frequently/oftEn; hypertension y/n.
ROWS = """
M50NHFEn M30YNNFn M20NNOFn M40NEOEy M20NNEOy M20NNNFn M30NNOFn F40NEFOy
M30NENFn M30NNOFn M50YHEFy M20YNNFn F50NEFFy F30NHEFy F50NHEOy F30YHOOn
F20NEOEn F20YNNEn F30NNOFn F30NNEFy M30NNOFn M20NEOEn M40NHEFy F30NNOEn
""".split()
X = np.array([[r[0], r[1:3], *r[3:7]] for r in ROWS])
Y = np.array([r[7] == "y" for r in ROWS])

PAPER_GAIN = [0.0343, 0.3458, 0.1771, 0.1498, 0.7590, 0.1082]
PAPER_RATIO = [0.0350, 0.1869, 0.2398, 0.0999, 0.4053, 0.0782]
GENDER, AGE, EXERCISE, BMI, DRINKING, VEGETABLE = range(6)


def entropy(labels):
    p = np.unique(labels, return_counts=True)[1] / len(labels)
    return float(-(p * np.log2(p)).sum())


def branch_entropies(j):
    """Weighted entropy of every branch when all 24 rows are split on column j."""
    return {
        str(v): (X[:, j] == v).mean() * entropy(Y[X[:, j] == v])
        for v in np.unique(X[:, j])
    }


def grow(rows, order):
    """Split on the columns in `order` until a node is pure; skip constant columns."""
    if len(set(Y[rows])) == 1:
        return ("yes" if Y[rows][0] else "no", len(rows))
    j = next(j for j in order if len(set(X[rows, j])) > 1)
    children = {str(v): grow(rows[X[rows, j] == v], order) for v in np.unique(X[rows, j])}
    return (NAMES[j], children)


def splits(tree):
    """The columns used in a tree, by path."""
    name, rest = tree
    return name if isinstance(rest, int) else (name, *((v, splits(t)) for v, t in rest.items()))


# Fig. 4 uses age, then exercise, then drinking, then BMI.
FIG4 = splits(grow(np.arange(24), [AGE, EXERCISE, DRINKING, BMI]))


# Found by a random search over 20 million T_r. It shows that the recomputed
# gain ratios can give Fig. 4, although 20,000 random T_r do not find it.
RARE_T_R = [0.2156, 0, 0.2241, 0.7422, 0.9447, 0.9653]


def tree_for(t_r, ratios):
    """The transformation tree: age first, the rest by comprehensive gain ratio."""
    n = 6
    score = ((1 / n - n) * np.array(t_r) + n) * np.array(ratios)
    rest = [j for j in np.argsort(-score) if j != AGE]
    return splits(grow(np.arange(24), [AGE, *rest]))


def count_matches(ratios, trials=20_000):
    """How many random T_r give Fig. 4, and how many different trees appear."""
    rng = np.random.default_rng(0)
    matches, trees = 0, set()
    for _ in range(trials):
        t_r = np.zeros(6)  # age: T_r = 0; the text gives this order for the others
        t_r[[GENDER, EXERCISE, BMI, DRINKING, VEGETABLE]] = np.sort(rng.random(5))
        tree = tree_for(t_r, ratios)
        matches += tree == FIG4
        trees.add(tree)
    return matches, len(trees)


if __name__ == "__main__":
    ratios = []
    print("Table 2, information gain: recomputed / paper")
    for j, name in enumerate(NAMES):
        parts = branch_entropies(j)
        gain = entropy(Y) - sum(parts.values())
        ratios.append(gain / entropy(X[:, j]))
        note = "" if abs(gain - PAPER_GAIN[j]) < 1e-4 else "  <- differs"
        print(f"  {name:10} {gain:.4f} / {PAPER_GAIN[j]:.4f}{note}")
        for value, part in parts.items():
            if note and part > 0 and abs(gain + part - PAPER_GAIN[j]) < 1e-4:
                print(f"             equal if the entropy of branch {value!r} is left out")

    for label, r in (("paper", PAPER_RATIO), ("recomputed", ratios)):
        found, trees = count_matches(r)
        print(f"{label} gain ratios: Fig. 4 in {found} of 20000 random T_r, {trees} trees")

    print(f"recomputed, T_r = {RARE_T_R}: Fig. 4 is {tree_for(RARE_T_R, ratios) == FIG4}")

    node = (X[:, AGE] == "50") & (X[:, EXERCISE] == "N") & (X[:, DRINKING] == "F")
    print("BMI node of Fig. 4, from Table 1:")
    for bmi, sick in zip(X[node, BMI], Y[node], strict=True):
        print(f"  {bmi} -> {'yes' if sick else 'no'}")
