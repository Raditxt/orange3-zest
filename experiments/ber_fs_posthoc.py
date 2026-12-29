"""POST HOC, decides nothing: more numbers from the feature selection runs.

D:\\Orange\\python.exe experiments/ber_fs_posthoc.py

1. Equal distances. The subsets in ber_fs_raw.csv are scored again on the test part
   with scikit-learn's k-NN, which picks other neighbours when distances are equal.
   The searches are not repeated: they still used our own rule for equal distances.
2. Fitness reached and clipped positions, which ber_feature_selection.py --report
   does not print.

Needs the datasets, like ber_feature_selection.py. Writes no files.
"""

# First, because it sets one thread per process before NumPy is loaded
from ber_feature_selection import (
    BUDGETS, DATASETS, K, MAIN_BUDGET, OPPONENTS, PROCESSES, SEARCHES,
    column, load, print_answer, print_counts, print_table, print_verdicts,
    read_records, split, test_wrong,
)

from multiprocessing import Pool

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def score_again(row):
    """Wrong predictions on the test part, with our k-NN and with scikit-learn's."""
    x, y = load(row["dataset"])
    search, test = split(row["dataset"], y, int(row["split"]))
    selected = np.array([c == "1" for c in row["selected"]])
    ours = test_wrong(selected, x[search], y[search], x[test], y[test])
    scaler = StandardScaler().fit(x[search][:, selected])
    model = KNeighborsClassifier(K).fit(scaler.transform(x[search][:, selected]), y[search])
    theirs = np.sum(model.predict(scaler.transform(x[test][:, selected])) != y[test])
    return ours, int(theirs)


def with_scikit_learn(records):
    """The same records, with test_wrong from scikit-learn."""
    rows = [row for found in records.values() for row in found]
    with Pool(PROCESSES) as pool:
        scores = pool.map(score_again, rows, chunksize=20)
    assert [ours for ours, _ in scores] == [int(row["test_wrong"]) for row in rows]
    scores = iter(scores)
    return {key: [{**row, "test_wrong": next(scores)[1]} for row in found]
            for key, found in records.items()}


def print_ties(records):
    again = with_scikit_learn(records)
    for budget in sorted(BUDGETS, reverse=True):
        print(f"\n#### {budget} evaluations, our rule for equal distances")
        before = print_verdicts(records, budget)
        print(f"\n#### {budget} evaluations, test part scored with scikit-learn")
        after = print_verdicts(again, budget)
        print_counts(after)
        if budget == MAIN_BUDGET:
            print_answer(after)
        print("\nChanged verdicts:")
        for i, name in enumerate(DATASETS):
            changed = [f"{m}: {before[m][i]} -> {after[m][i]}" for m in OPPONENTS
                       if before[m][i] != after[m][i]]
            print(f"  {name}: {len(changed)} of {len(OPPONENTS)}", changed)


def print_search(records):
    """How well each method searched. Lower fitness is better."""
    methods = (*SEARCHES, "Rank-CV", "all columns")
    for budget in sorted(BUDGETS, reverse=True):
        print(f"\n#### {budget} evaluations")
        print("\nFitness of the chosen subset (median of 30 splits)\n")
        print_table(methods, lambda name, m:
                    f"{np.median(column(records, name, budget, m, 'fitness')):.4f}")
        for field in ("fitness", "cv_error_percent"):
            print(f"\nBER-A against each opponent, {field}: splits lower / equal / higher\n")

            def cell(name, m):
                d = (column(records, name, budget, "BER-A", field)
                     - column(records, name, budget, m, field))
                return f"{np.sum(d < 0)} / {np.sum(d == 0)} / {np.sum(d > 0)}"

            print_table(("random", "random size", "BER-C"), cell)
        print("\nClipped positions, % of evaluations (median of 30 splits)\n")
        print_table(SEARCHES, lambda name, m:
                    f"{np.median(100 * column(records, name, budget, m, 'clipped') / budget):.1f}")


if __name__ == "__main__":
    found = read_records()
    print_search(found)
    print_ties(found)
