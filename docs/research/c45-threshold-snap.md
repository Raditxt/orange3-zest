# C4.5 stores a data value, not the midpoint, as its threshold

Question (ADR 0004, claim 3): does C4.5 replace the midpoint with the largest training
value ≤ midpoint? **Yes, in C4.5 Release 8 and in Weka J48.** Both search the whole
training set, not only the rows in the node. Checked 30 Dec 2026 by reading the source;
neither program was run.

## C4.5 Release 8

| Step | Where | What the code does |
|---|---|---|
| Choose the cut | `contin.c:139-146` | Takes the cut with the highest gain. The same cost, log2(number of cuts tried) / cases, is subtracted from every cut, so it does not change which cut wins |
| Midpoint | `contin.c:160` | Mean of the two neighbouring values in the node |
| Snap | `contin.c:189` | Replaces the midpoint with the result of `GreatestValueBelow`, then stores it as the node's `Cut` |
| Rows searched | `contin.c:208-228` | Loops over items 0 to `MaxItem` (every training case) and keeps the largest known value ≤ the midpoint |
| Branch rule | `classify.c:133` | A value ≤ `Cut` goes to branch 1, otherwise branch 2 |

`header.c:9` identifies the release as 8. Quinlan's own download is
[c4.5r8.tar.gz](https://www.rulequest.com/Personal/c4.5r8.tar.gz). The link is live
(checked 30 Dec 2026), but the archive has not been downloaded or compared. The code was
read from two public copies instead, and their `contin.c` files are identical apart from
whitespace:

- [Bladefidz/machine-learning-tutorials @a79908a](https://github.com/Bladefidz/machine-learning-tutorials/blob/a79908a17be342ad08666d7908ab80154ac315cf/decision-tree/R8/Src/contin.c)
- [TNO/custom_FERUM @cb900b0](https://github.com/TNO/custom_FERUM/blob/cb900b0c69d46b318969f88f0d652f257b239272/SVM/spider/Optimization/c45_src/contin.c)

**Licence:** the R8 `LEGAL` file forbids distribution without the copyright holder's
permission. Do not copy R8 code into this GPL-3.0 repo; implement the rule from this
description.

## Weka J48

Read from the official 3.8 repository,
[Waikato/weka-3.8 @04804cc](https://github.com/Waikato/weka-3.8/tree/04804ccd6dff03534cbf3f2a71a35c73eef24fe8/weka/src/main/java/weka/classifiers/trees).

| Step | Where | What the code does |
|---|---|---|
| Midpoint | `j48/C45Split.java:310` | Mean of the two neighbouring values in the node |
| Snap | `j48/C45Split.java:407-423` | `setSplitPoint` keeps the largest non-missing value ≤ the midpoint. Its comment says that C4.5 does this |
| Rows searched | `j48/C45ModelSelection.java:193-195` | Passes `m_allData`, which `J48.java` sets to the full training data |
| Branch rule | `j48/C45Split.java:500` | A value ≤ the split point goes to subset 0 |
| Switch | `J48.java`, `-doNotMakeSplitPointActualValue` | Off by default. When on, the midpoint is kept |

`BinC45Split.java:421-437` (used with binary splits) applies the same rule.

## Three rules that look alike

Example: a node holds the values 1, 2, 3, 9, 10, 11 and the best cut is between 3 and 9.
Another branch of the tree holds a 5.

| Rule | Used by | Stored threshold |
|---|---|---|
| Midpoint | sklearn, J48 with the switch on | 6 |
| Largest value ≤ midpoint, whole training set | C4.5 R8, J48 default | 5 |
| Largest value on the left side of the node | Orange `TreeLearner` | 3 |

The midpoint (6) and Orange (3) rows were confirmed by running sklearn 1.5.2 and Orange
3.40.0 on this example; the C4.5 row (5) is worked out from the code. The example can
serve as a test for Zest C4.5, because the stored threshold separates all three rules.
New rows separate them too: 4 goes right only under Orange's rule, and 5.5 goes left only
under the midpoint.

Whether training rows can separate the rules depends on pruning:

- **Unpruned tree: no.** All three rules route the training rows identically. The 5 sits
  in another branch and never reaches this node.
- **After subtree raising: only Orange's rule can differ.** Raising replaces a node with
  its largest branch and routes all the node's rows through that branch, so the 5 can now
  reach this test. The midpoint (6) and C4.5 (5) both send it left, Orange (3) sends it
  right. The midpoint and C4.5 always agree here, because no training value lies between
  their thresholds.

Both programs consider raising by default, and both reroute the rows twice: once to
estimate the errors of the largest branch, and again if that branch is kept.

| Program | Estimate | Reroute after raising |
|---|---|---|
| C4.5 R8 | `prune.c:199` | `prune.c:236` |
| Weka J48 | `j48/C45PruneableClassifierTree.java:160` | `j48/C45PruneableClassifierTree.java:192` |

The estimate also feeds the pruning decision, so Orange's rule could change the shape of
the pruned tree, not only the routing.

## Not checked

- The text of Quinlan's 1993 book. Section 2.4, "Tests on continuous attributes", starts
  on p. 25, and the publisher's preview stops before it. The preview also states that the
  book describes Release 5, while the downloadable software is Release 8
  ([preview](https://api.pageplace.de/preview/DT0400.9780080500584_A23596694/preview-9780080500584_A23596694.pdf)).
  Cite the source code, not the book, for this rule until the page has been read.
- Quinlan's official R8 archive (see above).
- The soft-threshold option of R8 (`-p`), which is off by default.
