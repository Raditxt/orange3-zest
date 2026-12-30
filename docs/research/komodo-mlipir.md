# Komodo Mlipir Algorithm: the paper and the author's code describe different algorithms

The paper describes the structure of the Komodo Mlipir Algorithm (KMA) clearly: three groups, three movements, two phases. It cannot be implemented from its equations alone, because some are misprinted and several steps are missing. The author's MATLAB code fills nearly all of these gaps, but it also departs from the paper in ways that change the algorithm:

- The small males' movement pulls them towards the origin, which is where the optimum of many test functions lies (4.2).
- The female almost never reproduces alone, although the paper says half of the time (4.7).
- Phase 2 runs up to 40 small swarms instead of one large population (4.1).
- Individuals start near the corners of the search space, not at random (4.6).

An implementation has to choose which of the two to follow, and say so. Section 4 compares them point by point.

**Source.** S. Suyanto, A. A. Ariyanto, A. F. Ariyanto, "Komodo Mlipir Algorithm", *Applied Soft Computing* 114 (2022) 108043, [doi:10.1016/j.asoc.2021.108043](https://doi.org/10.1016/j.asoc.2021.108043). Published open access under CC BY-NC-ND 4.0 (p. 1). All 17 pages were read. Equations, pseudocode and Tables 1-6 were checked against page images, not only extracted text. Page numbers below are the article's own (1-17). The author's MATLAB code, version 1.0.0, was first only read (section 5). `KMA2D.m` was run in session 2 (section 10).

**Markers.** *Inference* marks a conclusion drawn here that the paper does not state. *Unresolved* marks something neither the paper nor the code settles.

## 1. Algorithm flow in the paper

KMA minimises an objective `f` over real vectors with `m` dimensions. An individual has a position and no velocity (Sec. 2.5, p. 4).

One generation (Algorithm 1, p. 4; Sec. 2.4, p. 3):

1. Evaluate all `n` individuals and rank them.
2. Split them by rank into `q` big males (best), one female (middle) and `s` small males (worst).
3. Move every big male relative to the other big males. Keep the `q` best positions.
4. Update the female, with probability 0.5 each way: mate with the best big male, or reproduce alone (parthenogenesis).
5. Move every small male towards big males in only some dimensions (*mlipir*). The new positions are always kept, even if worse.
6. Adapt the population size `n`.
7. Record the best individual so far.

The paper names the three movements after their intended balance (p. 3): HILE for big males (high exploitation, low exploration), MIME for the female (medium, medium) and LIHE for small males (low exploitation, high exploration).

**Two phases** (Sec. 2.4, p. 3; Sec. 3.1, p. 7). Phase 1 uses a population of 5 and aims to solve simple functions quickly. If the global optimum is not reached, phase 2 runs with a population of 20 to 200 until the evaluation budget is used up or the optimum is reached. Population adaptation is described for phase 2 only (p. 3, p. 7), although Algorithm 1 shows it in every generation.

## 2. Equations in the paper

Written as printed. Notation: `k_i` is the current position, `k_i'` the new one, `l` a dimension index.

| Eq. | Page | Formula as printed | Purpose |
|---|---|---|---|
| (1) | 4 | `q = floor((p - 1) n)` | Number of big males. See 4.1 |
| (2) | 4 | `s = n - q` | Number of small males. See 4.1 |
| (3) | 4 | `w_ij = r1 (k_j - k_i)` if `f(k_j) < f(k_i)` or `r2 < 0.5`; otherwise `r1 (k_i - k_j)` | Big male `i` is attracted to or pushed away from big male `j` |
| (4) | 4 | `k_i' = k_i + sum_{j=1..q} w_ij`, `j != i` | New big male position |
| (5) | 5 | `k_il' = r_l k_il + (1 - r_l) k_jl` and `k_jl' = r_l k_jl + (1 - r_l) k_il` | Mating: two offspring from the best big male `i` and the female `j` |
| (6) | 5 | `(k_i1, ..., k_im) -> (k_i1', ..., k_im')` | Parthenogenesis changes every dimension |
| (7) | 5 | `k_ij' = k_ij + (2r - 1) alpha abs(ub_j - lb_j)` | Parthenogenesis step in dimension `j` |
| (8) | 5 | `w_ij = sum_{l=1..m} r1 (k_jl - k_il)` if `r2 < d`; otherwise `0` | Mlipir of small male `i` towards big male `j`. See 4.2 |
| (9) | 5 | `k_i' = k_i + sum_{j=1..q} w_ij`, `j != i` | New small male position |
| (10) | 6 | `n' = n - a` if `df1 > 0` and `df2 > 0`; `n' = n + a` if `df1 = 0` and `df2 = 0` | Population size |

For Eq. (10), `df1 = abs(f1 - f2) / f1` and `df2 = abs(f2 - f3) / f2`, the relative changes over two successive generations (p. 6).

Reading notes:

- Eq. (3): a worse big male always moves towards a better one. A better big male moves towards or away from a worse one with equal probability (p. 4).
- Eq. (5): the text below the equation mixes the indices `k` and `l` and writes `r_k` for `r_l`. The equation itself is per dimension, with a separate random number for each (p. 5).
- Eqs. (5), (7): the best offspring replaces the female only if it is better than her. This condition appears in the captions of Figs. 4 and 5 (p. 7), not in Algorithm 1.
- Eq. (10): two improvements in a row shrink the population, two stagnations in a row grow it. New individuals are made by randomly moving the best-so-far big male (p. 6).

## 3. Parameters

| Parameter | Phase 1 | Phase 2 | Page |
|---|---|---|---|
| Population `n` | 5 | starts at 200, range 20-200 | 7, Table 1 (p. 8) |
| Big male portion `p` | 0.5 | 0.5 | 7, Table 1 |
| Mlipir rate `d` | `(m - 1) / m` | 0.5 | 7, Table 1 |
| Adaptation step `a` | - | 5 | 6 |
| Parthenogenesis radius `alpha` | 0.1 | 0.1 | 5 (0.5 on p. 12 and in the code, see 4.3) |
| Mating probability | 0.5 | 0.5 | 5 (not in the code, see 4.7) |
| Length | up to 1000 generations, counted as 5000 evaluations | rest of the budget | 7 (with a check at generation 100, see 4.4) |

The values come from the authors' preliminary experiments, which are not shown (p. 6, p. 7).

Group sizes are forced to at least two big males and two small males (p. 4). Phase 1 therefore has 2 big males, 1 female and 2 small males (p. 14).

`Main2D.m` (lines 34-39) and `KMA2D.m` (lines 47-51, 127) use the same population sizes, mlipir rates and budget of 25 000.

## 4. Problems in the paper, and what the author's code does

All formulas in the paper are legible. The points below are contradictions or gaps in the paper itself, each followed by what the MATLAB code does. This section comes from reading the code, not running it; section 10 has the first runs. Line numbers refer to `KMA2D.m` version 1.0.0 unless another file is named; section 5.1 explains why that file is the reference.

| Point | Answered by the code? | Does the code match the paper? |
|---|---|---|
| 4.1 Group sizes | Yes | Phase 1 yes. Phase 2 no: many swarms of 5, not one population split in half |
| 4.2 Mlipir: dimensions | Yes | Matches the text, not Eq. (8) as printed |
| 4.2 Mlipir: step formula | Yes | **No.** The random factor applies to only one of the two terms |
| 4.2 How many big males are followed | Yes | Matches the "one to three" text in phase 2, not Eqs. (4) and (9) |
| 4.3 Random distribution | Yes | No: uniform, not normal |
| 4.3 Scalar or per dimension | Yes | The paper does not say |
| 4.3 Parthenogenesis radius | Yes | Matches p. 12 (0.5), not p. 5 (0.1) |
| 4.4 Phase switching | Yes | Matches p. 13 |
| 4.5 Population adaptation | Yes | Partly: three generations in a row, not two, plus an extra step |
| 4.6 Bounds, selection, initialisation, stopping | Yes | Mostly not described in the paper. Initialisation is not plain random |
| 4.6 Evaluation count | Yes | The code counts fewer evaluations than it performs |
| 4.7 Mating probability | Yes | **No.** The female almost always mates |

No point is left "unresolved" as to what this code does. What remains **unresolved** is whether this released version is the one that produced the paper's tables (section 5.3).

### 4.1 Group sizes, Eqs. (1) and (2)

**Paper.** With `p = 0.5`, Eq. (1) gives a negative `q`: -3 for `n = 5`. Eq. (2) leaves no room for the female: with 2 big males out of 5 it gives `s = 3`, while p. 14 says 2.

**Code.** `q = floor(n / 2)` (line 48), one female (line 74), and the rest are small males, so `s = n - q - 1` (line 76). There is no parameter `p`; one half is hard-coded. The forced minimum of two big and two small males (p. 4) is not in the code either. The fixed group size of 5 gives 2 and 2 anyway.

**Phase 2 has a structure the paper does not mention.** The 200 individuals are not split into 100 big males and 100 others. They are divided into 40 "micro-swarms" of 5, each with 2 big males, 1 female and 2 small males (lines 121-122, 149-169). All individuals are shuffled between swarms every generation (lines 191-193, 258-260). The swarms are linked through a shared list of every swarm's big males, `AllHQ` (lines 146-157).

### 4.2 Movements, Eqs. (3), (4), (8) and (9)

**Which dimensions.** As printed, Eq. (8) adds up all dimensions into one number, while the text (p. 5) and Figs. 1 and 6 describe a choice per dimension. The code works per dimension: it picks exactly `round(d m)` random dimensions, limited to 1 to `m - 1` (lines 473-483, 523-533). A new set is drawn for each big male followed. `d` is therefore a fixed share of the dimensions, not a probability per dimension.

**Step formula: the code differs from the paper.** For the selected dimensions, with `r` a random vector:

| | Change added to small male `k_i` | New position after following one big male |
|---|---|---|
| Paper, Eq. (8) | `r (k_j - k_i)` | `(1 - r) k_i + r k_j`, between the two |
| Code, lines 484 and 534 | `r k_j - k_i` | `r k_j`, between the origin and the big male |

In the code the random factor multiplies only the big male's position. The small male's own coordinate cancels out, and what remains is the big male's coordinate scaled by a number between 0 and 1. *Inference:* this pulls small males towards the origin of the coordinate system whatever the objective is. In phase 1 it affects `m - 1` of the `m` dimensions in every step. Whether it is intended or a misplaced bracket is not stated. Section 7 explains why it matters for the reported results.

**How many big males are followed.** Eqs. (4) and (9) sum over all `q`. The code draws a number:

| | Phase 1 | Phase 2 |
|---|---|---|
| Big male follows | 1 or 2 (line 317) | 1 to 3 (line 398) |
| Small male follows | 1 (line 465) | 1 to 3 (line 517) |
| Chosen from | the 2 big males | the swarm's own 2 plus `AllHQ` (lines 384-390, 507-511) |

A big male that draws itself uses up one of its draws without moving (lines 323, 331). *Inference:* in phase 1 it therefore stays in place in 1 of 4 cases.

The attraction or distraction rule itself matches Eq. (3) (lines 325-329, 404-408).

**Indexing error in `AllHQ`.** The list holds 2 rows per swarm, but updated big males are written back at the row number of the swarm's first *individual*, which advances by 5 (lines 174-175). *Inference from MATLAB's indexing rules, not run:*

- Updates land on rows that belong to other swarms.
- With 200 individuals, writing passes the end of the 80-row list from the 17th swarm on. MATLAB fills the skipped rows with zeros: position at the origin, fitness 0.
- Later swarms can follow these rows as if they were big males. For the last of the 40 swarms they are 66 of 194 candidates, about 34%.
- The list is rebuilt every generation, so the effect does not build up, but it returns each time.

This is a second pull towards the origin, in phase 2 only.

### 4.3 Random numbers and the parthenogenesis radius

- **Distribution.** The paper says "normal distribution" in [0, 1]. The code uses MATLAB's `rand`, uniform on (0, 1), for all of these numbers (for example lines 325-328, 484, 556, 575-576). A normal distribution appears only inside `levy.m`.
- **Scalar or per dimension.** One number per pair for big males, `r1` in Eq. (3) (lines 326, 328). One per dimension for small males (lines 484, 534) and for mating (line 556).
- **Radius.** 0.5 (line 51), which matches p. 12 and not the 0.1 on p. 5.
- **Mutated dimensions.** Each dimension changes with probability 0.5 (lines 50, 575). Eqs. (6) and (7) change every dimension.

### 4.4 Phase switching

- The code matches p. 13. Phase 1 runs up to 1000 generations, with one check at generation 100 (lines 60-61, 68, 106-111). It moves to phase 2 there if the improvement rate is below 0.5. A rate of exactly 0.5 stays in phase 1.
- The improvement rate is the number of generations that improved the best fitness, divided by the generation number (lines 95-99). It is updated only when there is an improvement. *Inference:* a run that improves in its first 10 generations and then stalls keeps a rate of 1 and stays in phase 1 for all 1000 generations.
- Phase 2 keeps the 5 individuals of phase 1 and adds 195 new ones (lines 119, 134, 140).

### 4.5 Population adaptation, Eq. (10)

- The code does not compute `df1` and `df2`. It counts generations in a row in which the best fitness did or did not improve (lines 209-216). The division by zero and the sign problem for negative fitness, both present in Eq. (10) as printed, do not occur.
- It acts after **three** in a row, because it tests "more than 2" (lines 128-129, 219, 232). The paper says two. The counter then returns to 0.
- One improvement plus one stagnation resets the other counter, and `n` stays the same.
- **Shrinking** removes the 5 worst individuals, down to 20 (lines 220-227).
- **Growing** adds 5 individuals, each a copy of the best one moved by a Lévy step (lines 234-248, 583-589). See section 5.2.
- **At the maximum of 200**, growing is replaced by a step the paper does not mention: every individual tries one random move and keeps it if it is better (lines 249-254, 593-615). The radius 0.5 is multiplied in twice here (lines 599, 602), so the largest move is 0.25 of the range. Phase 2 starts at 200, so this is what the first stagnation triggers.
- Adaptation runs only in phase 2, as the text says and unlike Algorithm 1.

### 4.6 Other gaps

- **Bounds:** values outside the range are set to the nearest bound after every move (lines 637-645).
- **Big male selection:** old and new positions compete, and the best `q` survive (lines 343, 619-633).
- **Female:** replaced only by a better offspring (lines 353-364, 369-373), as in the captions of Figs. 4 and 5.
- **Initialisation:** the paper says random. The code places individuals near four fixed corners (lines 271-300). The first half of the dimensions takes one value and the second half another, each near 1% or 99% of the range, with random noise of 1% of the range. No individual starts in the middle.
- **Evaluation count:** the code adds 5 per swarm and generation (lines 70, 181). A generation with mating performs 6: two big males, two offspring, two small males. The 5 initial evaluations (lines 35-38) and the 195 at the start of phase 2 (lines 136-138) are not counted. *Inference:* since mating is the normal case (4.7), a run reported as 25 000 evaluations can perform up to about 30 000.
- **Budget:** in phase 2 it is checked once per generation (line 145), so a run can end slightly above 25 000. That agrees with the MFE values in section 7.
- **Stopping:** the run stops when the best fitness is at or below the known minimum in `GetFunction.m` (lines 101-104, 185-187, 202-204). For a real problem this value is unknown and has to be replaced.
- **Seed:** none is set in any file.

### 4.7 Mating probability (found in the code)

The paper gives mating and parthenogenesis equal probability (pp. 3, 5). The code mates if the best big male is better than the female, *or* with probability 0.5 (lines 348, 425). Groups are formed by rank, and big males are never replaced by worse ones, so the best big male is never worse than the female. *Inference:* parthenogenesis can happen only when the two have equal fitness, and then in half of the cases.

## 5. The author's MATLAB code

Source: KMA version 1.0.0, dated 23 November 2021 (`Readme.txt`), developed in MATLAB R2017a. [MathWorks File Exchange 102514](https://www.mathworks.com/matlabcentral/fileexchange/102514-komodo-mlipir-algorithm) lists it as 1.0.1, with a release note saying the source is unchanged. It is also linked from the [author's page](https://suyanto.staff.telkomuniversity.ac.id/komodo-mlipir-algorithm/). The files were read outside this repository, and no code from them is included here.

### 5.1 `KMA2D.m` and `KMA3D.m`

A line-by-line comparison shows **the same algorithm**. `KMA3D.m` adds only visualisation:

- a surface plot of the first two dimensions, computed on a 101 x 101 grid (`KMA3D.m` lines 53-94);
- a pause until a key is pressed before the evolution starts (line 93);
- the moving population, redrawn in each generation of both phases.

"2D" and "3D" refer to the plots, not to the number of variables. Both default to F1 with 50 dimensions. `Main2D.m` and `Main3D.m` set the same parameters, call the matching function and plot the convergence curves.

**Reference for this project: `KMA2D.m` with `Main2D.m`.** It has no plotting inside the algorithm. In `KMA3D.m` the grid is evaluated with the objective function without being counted, which also uses up random numbers for the noisy F7, and the reported time includes the pause and the drawing.

### 5.2 `levy.m`

It generates Lévy-distributed random steps: many small ones and occasionally a very large one. It divides one normal random number by a power of another. It is used in one place only, for adding individuals in phase 2 (`KMA2D.m` line 587): new individual = best individual + 0.05 x Lévy step (exponent 1.5) x range, separately per dimension.

The paper does **not** mention Lévy steps as part of KMA. It says that the new individual is the best one "moved randomly" (p. 6). Lévy appears in the paper only as a general type of random walk (pp. 1-2) and in the description of MPA (p. 2). The file's header credits code for multi-objective cuckoo search (Yang and Deb), coded by Hemanth Manjunatha, and the source code of the Marine Predators Algorithm.

### 5.3 Does this version reproduce the paper?

**Unresolved**, and at least two functions cannot work as released. In `Evaluation.m` the Foxholes function (F14) is labelled as case 16 instead of 14 (line 101). *Inference from MATLAB's `switch` rules, not run:*

- F14 has no matching case, so it ends in an error.
- F16 evaluates Foxholes, because the first matching case wins. The Six Hump Camel function (line 120) is never reached.

The paper reports sensible values for both, so its results must come from a different version of at least this file.

`GetFunction.m` also differs from Table 6 in two places:

- F2 has the range [-10, 10] (lines 33-34) instead of [-100, 100].
- F19 stops at -3.86 (line 109) instead of -3.86278.

### 5.4 Licence

`license.txt` is the three-clause BSD licence, "Copyright (c) 2021, Suyanto Suyanto". It allows use, modification and redistribution, also commercially, under these conditions:

1. Source redistributions keep the copyright notice, the conditions and the disclaimer.
2. Binary redistributions reproduce them in the documentation or accompanying materials.
3. The names of Telkom University and its contributors may not be used to endorse or promote derived products without written permission.

The software comes without warranty. The Free Software Foundation lists this licence as compatible with the GPL ([licence list](https://www.gnu.org/licenses/license-list.html#ModifiedBSD)), so it does not conflict with this project's GPL-3.0. A translation of the code into Python would be a derived work and would have to carry the notice.

Two files contain work by others:

- `levy.m`: see 5.2.
- `Evaluation.m`: its header says it is adopted from W. Zhao et al. (atom search optimization).

Neither file states the terms of its original, so do not assume that `license.txt` settles them. Both can be written independently from published formulas.

## 6. Benchmark protocol

- **Functions:** 23 classic functions (Table 6, p. 16). F1-F7 are unimodal and F8-F13 multimodal, each at 50, 100, 500 and 1000 dimensions. F14-F23 are multimodal with a fixed low dimension.
- **Budget:** 25 000 function evaluations per run, 30 independent runs (p. 8).
- **Statistics:** average (Avg), standard deviation (Std), mean function evaluations (MFE, from 100 dimensions up), Friedman mean rank, Wilcoxon rank-sum test at 0.05.
- **"Guaranty" (Gua):** share of functions where the optimum is always reached, meaning Std is zero or smaller than the decimal digits of the optimum (p. 8).
- **Competitors:** GA, SHADE, LSHADE-cnEpSin, EO, MPA, SMA. Settings are in Table 1 (p. 8).
- **Not reported:** random seeds and results of individual runs.

| Func | Name | Dim | Range | Minimum |
|---|---|---|---|---|
| F1 | Sphere | 50-1000 | [-100, 100] | 0 |
| F2 | Schwefel 2.22 | 50-1000 | [-100, 100] (code: [-10, 10]) | 0 |
| F3 | Schwefel 1.2 | 50-1000 | [-100, 100] | 0 |
| F4 | Schwefel 2.21 | 50-1000 | [-100, 100] | 0 |
| F5 | Rosenbrock | 50-1000 | [-30, 30] | 0 |
| F6 | Step | 50-1000 | [-100, 100] | 0 |
| F7 | Quartic (noisy) | 50-1000 | [-1.28, 1.28] | 0 |
| F8 | Schwefel | 50-1000 | [-500, 500] | -418.9829 x Dim |
| F9 | Rastrigin | 50-1000 | [-5.12, 5.12] | 0 |
| F10 | Ackley | 50-1000 | [-32, 32] | 0 |
| F11 | Griewank | 50-1000 | [-600, 600] | 0 |
| F12 | Penalized | 50-1000 | [-50, 50] | 0 |
| F13 | Penalized 2 | 50-1000 | [-50, 50] | 0 |
| F14 | Foxholes | 2 | [-65, 65] | 0.998 |
| F15 | Kowalik | 4 | [-5, 5] | 0.0003 |
| F16 | Six Hump Camel | 2 | [-5, 5] | -1.0316 |
| F17 | Branin | 2 | [-5, 5] | 0.398 |
| F18 | Goldstein-Price | 2 | [-2, 2] | 3 |
| F19 | Hartman 3 | 3 | [0, 1] | -3.86278 (code: -3.86) |
| F20 | Hartman 6 | 6 | [0, 1] | -3.32 |
| F21 | Shekel 5 | 4 | [0, 10] | -10.1532 |
| F22 | Shekel 7 | 4 | [0, 10] | -10.4029 |
| F23 | Shekel 10 | 4 | [0, 10] | -10.5364 |

For F17, Table 6 gives the range [-5, 5] but lists two optima outside it, (-pi, 12.275) and (9.425, 2.275). Only (pi, 2.275) lies inside.

### Function formulas

The paper does not print the formulas. Table 6 has names, ranges and optima, and Fig. 8 has plots. It points to its reference [34] (Rao algorithms) on p. 7 and to [36] (Equilibrium Optimizer) later on the same page.

The formulas below are what `Evaluation.m` computes (line numbers in the last column), rewritten in mathematical notation. `D` is the dimension and sums run over `i = 1..D` unless stated.

| Func | Formula | Lines |
|---|---|---|
| F1 | `sum x_i^2` | 34 |
| F2 | `sum abs(x_i) + prod abs(x_i)` | 38 |
| F3 | `sum_i (x_1 + ... + x_i)^2` | 42-45 |
| F4 | `max abs(x_i)` | 49 |
| F5 | `sum_{i=1..D-1} [100 (x_{i+1} - x_i^2)^2 + (x_i - 1)^2]` | 53 |
| F6 | `sum floor(x_i + 0.5)^2` | 57 |
| F7 | `sum i x_i^4 + U`, `U` uniform on (0, 1), new for every evaluation | 61 |
| F8 | `sum -x_i sin(sqrt(abs(x_i)))` | 68 |
| F9 | `sum [x_i^2 - 10 cos(2 pi x_i)] + 10 D` | 72 |
| F10 | `-20 exp(-0.2 sqrt(sum x_i^2 / D)) - exp(sum cos(2 pi x_i) / D) + 20 + e` | 76 |
| F11 | `sum x_i^2 / 4000 - prod cos(x_i / sqrt(i)) + 1` | 80 |
| F12 | `(pi / D) {10 sin^2(pi y_1) + sum_{i=1..D-1} (y_i - 1)^2 [1 + 10 sin^2(pi y_{i+1})] + (y_D - 1)^2} + sum u(x_i, 10)`, with `y_i = 1 + (x_i + 1) / 4` | 84-88 |
| F13 | `0.1 {sin^2(3 pi x_1) + sum_{i=1..D-1} (x_i - 1)^2 [1 + sin^2(3 pi x_{i+1})] + (x_D - 1)^2 [1 + sin^2(2 pi x_D)]} + sum u(x_i, 5)` | 92-96 |
| F14 | `1 / (1/500 + sum_{j=1..25} 1 / (j + (x_1 - A_1j)^6 + (x_2 - A_2j)^6))` | 102-107, labelled case 16 |
| F15 | `sum_{i=1..11} [a_i - x_1 (b_i^2 + b_i x_2) / (b_i^2 + b_i x_3 + x_4)]^2` | 111-116 |
| F16 | `4 x_1^2 - 2.1 x_1^4 + x_1^6 / 3 + x_1 x_2 - 4 x_2^2 + 4 x_2^4` | 121, never reached |
| F17 | `(x_2 - 5.1 x_1^2 / (4 pi^2) + 5 x_1 / pi - 6)^2 + 10 (1 - 1 / (8 pi)) cos(x_1) + 10` | 125 |
| F18 | `[1 + (x_1 + x_2 + 1)^2 (19 - 14 x_1 + 3 x_1^2 - 14 x_2 + 6 x_1 x_2 + 3 x_2^2)] [30 + (2 x_1 - 3 x_2)^2 (18 - 32 x_1 + 12 x_1^2 + 48 x_2 - 36 x_1 x_2 + 27 x_2^2)]` | 129-130 |
| F19, F20 | `-sum_{i=1..4} c_i exp(-sum_j A_ij (x_j - P_ij)^2)` | 134-145, 149-163 |
| F21, F22, F23 | `-sum_{i=1..M} 1 / (sum_j (x_j - S_ij)^2 + c_i)`, with `M` = 5, 7, 10 | 167-209 |

The penalty in F12 and F13 is `u(x, a) = 100 (abs(x) - a)^4` if `abs(x) > a`, otherwise 0.

Constants:

- **F14:** the 25 columns of `A` are all pairs of values from {-32, -16, 0, 16, 32}, with the first coordinate changing fastest.
- **F15:** `a` = 0.1957, 0.1947, 0.1735, 0.16, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246. `1 / b` = 0.25, 0.5, 1, 2, 4, 6, 8, 10, 12, 14, 16.
- **F19, F20:** `c` = 1, 1.2, 3, 3.2.

| `i` | F19 `A` | F19 `P` | F20 `A` | F20 `P` |
|---|---|---|---|---|
| 1 | 3, 10, 30 | 0.3689, 0.117, 0.2673 | 10, 3, 17, 3.5, 1.7, 8 | 0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886 |
| 2 | 0.1, 10, 35 | 0.4699, 0.4387, 0.747 | 0.05, 10, 17, 0.1, 8, 14 | 0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991 |
| 3 | 3, 10, 30 | 0.1091, 0.8732, 0.5547 | 3, 3.5, 1.7, 10, 17, 8 | 0.2348, **0.1415**, 0.3522, 0.2883, 0.3047, 0.6650 |
| 4 | 0.1, 10, 35 | 0.03815, 0.5743, 0.8828 | 17, 8, 0.05, 10, 0.1, 14 | 0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381 |

- **F21-F23:** the rows of `S` are (4, 4, 4, 4), (1, 1, 1, 1), (8, 8, 8, 8), (6, 6, 6, 6), (3, 7, 3, 7), (2, 9, 2, 9), (5, 5, 3, 3), (8, 1, 8, 1), (6, 2, 6, 2), (7, 3.6, 7, 3.6). `c` = 0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5.

Notes:

- **F20** has 0.1415 in the third row of `P`. The [Simon Fraser University function library](https://www.sfu.ca/~ssurjano/hart6.html) has 0.1451, so the code probably swaps two digits. At Table 6's optimum the values are -3.3219 (code) and -3.3224 (library).
- **F7** is random, so its best value depends on the noise drawn as well as on the position.
- For F15 and F19-F23, `Evaluation.m` has a separate branch for two variables. It exists only for the plots (header, lines 2-4) and is not the benchmark function.

Check: F8 and F12-F23 as written above were implemented independently in NumPy and evaluated at the optima in Table 6. All match the listed minimum to the precision given there. For F17 this includes the point (-pi, 12.275), outside the range.

## 7. Reported results for KMA

High-dimensional functions, Avg / Std over 30 runs (Tables 2-5, pp. 9, 12, 13, 14):

| Func | 50 dim | 100 dim | 500 dim | 1000 dim |
|---|---|---|---|---|
| F1-F4 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| F5 | 4.831E+01 / 1.820E-01 | 9.530E+01 / 1.467E+01 | 4.715E+02 / 7.375E+01 | 9.617E+02 / 8.468E+01 |
| F6 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| F7 | 1.715E-04 / 1.188E-04 | 2.122E-04 / 1.393E-04 | 2.643E-04 / 1.781E-04 | 2.731E-04 / 1.411E-04 |
| F8 | -1.701E+04 / 2.453E+03 | -3.259E+04 / 4.765E+03 | -1.664E+05 / 2.339E+04 | -3.279E+05 / 4.762E+04 |
| F9 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| F10 | 8.882E-16 / 0 | 8.882E-16 / 0 | 8.882E-16 / 0 | 8.882E-16 / 0 |
| F11 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| F12 | 2.799E-03 / 1.815E-03 | 2.407E-03 / 2.832E-03 | 1.197E-02 / 9.172E-03 | 1.333E-02 / 1.293E-02 |
| F13 | 5.270E-02 / 4.689E-02 | 1.741E-01 / 3.133E-01 | 2.263E+00 / 9.714E-01 | 4.218E+00 / 2.215E+00 |

Mean function evaluations where KMA stopped early at the optimum (Tables 3-5):

| Func | 100 dim | 500 dim | 1000 dim |
|---|---|---|---|
| F1 | 2087.17 | 2139 | 2171.17 |
| F2 | 3922.5 | 3982.83 | 4021 |
| F3 | 2464.33 | 2539.83 | 2650.5 |
| F4 | 4144.17 | 4191.67 | 4221.67 |
| F6 | 55.83 | 62.33 | 65.17 |
| F9 | 150.5 | 157.67 | 157.83 |
| F11 | 169.83 | 179.5 | 183 |

F5, F7, F8, F10, F12 and F13 used the whole budget, with MFE slightly above 25 000 (for example 25 149.67 for F7 at 100 dimensions).

Low-dimensional functions (Table 2, p. 9):

| Func | Avg | Std |
|---|---|---|
| F14 | 9.980E-01 | 4.382E-16 |
| F15 | 3.075E-04 | 5.878E-15 |
| F16 | -1.032E+00 | 9.779E-06 |
| F17 | 3.979E-01 | 3.514E-05 |
| F18 | 3.000E+00 | 4.103E-10 |
| F19 | -3.861E+00 | 8.201E-04 |
| F20 | -3.320E+00 | 3.165E-04 |
| F21 | -10.1532 | 6.452E-15 |
| F22 | -10.4029 | 1.014E-05 |
| F23 | -10.5364 | 2.538E-06 |

Overall comparison. SMA is the closest competitor by Friedman mean rank (lower is better):

| Setting | KMA rank value | SMA rank value | KMA Gua | SMA Gua | Table |
|---|---|---|---|---|---|
| 23 functions (F1-F13 at 50 dim) | 1.52 | 2.13 | 73.91% (17/23) | 43.48% | 2 |
| 13 functions, 100 dim | 1.38 | **1.15** | 53.85% (7/13) | 38.46% | 3 |
| 13 functions, 500 dim | 1.31 | 1.46 | 53.85% | 30.77% | 4 |
| 13 functions, 1000 dim | 1.31 | 1.46 | 53.85% | 23.08% | 5 |

### Reading these numbers with care

- **SMA ranks first at 100 dimensions**, not KMA (Table 3). The text on p. 10 says KMA's rank is "lower" there, which has to mean worse.
- **F8 is not close to the optimum**, although p. 8 says KMA almost reaches it. Against -418.9829 x Dim, the averages reach about 81%, 78%, 79% and 78% of the optimum at 50, 100, 500 and 1000 dimensions (computed here).
- **F19 counts as "guaranteed"** although its average, -3.861, differs from Table 6's -3.86278 in the third decimal. *Inference:* the code explains this, since it stops as soon as it reaches -3.86 (`GetFunction.m` line 109).
- **F5 is a known weakness.** The authors attribute it to wide flat areas and the fixed `p` and `d` (p. 13).
- **Exact zeros at the origin.** F1-F4, F6, F9 and F11, where KMA reports exactly 0, all have their optimum at the origin (Table 6). The code's small males are pulled towards the origin whatever the function is (4.2). *Inference:* these results may reflect that pull more than search ability. A first measurement of the effect, in phase 1 only, is in [section 9](#9-session-1-findings).
- **The evaluation budget is probably undercounted** by up to about a sixth of the evaluations performed, if the published runs used the same counting as this code (4.6). The comparison with other algorithms at "25 000 evaluations" would then not be equal.
- The authors list the small, simple benchmark set as a limitation (p. 15).

## 8. Questions to settle before writing code

1. **Paper or code?** Where they differ (4.1, 4.2, 4.3, 4.6, 4.7), which one does the Zest version follow? Each choice belongs in the ADR as a decision. The mlipir step formula matters most.
2. **What happens to the `AllHQ` indexing error?** Reproducing it matches the author's code. Fixing it gives a different algorithm in phase 2.
3. **What counts as a match?** Seeds are not published, so agreement with the tables can only be statistical, over 30 runs. This code may also not be the version behind the tables (5.3). The criterion has to be fixed in advance ([guide, section 7](../adding-an-algorithm.md#7-proving-correctness)).
4. **How are evaluations counted?** Counting every evaluation is honest but does not match the author's budget.
5. **What replaces the "optimum reached" stopping rule** when the optimum is unknown?

## 9. Session 1 findings

28 Dec 2026. Script: `experiments/kma_prototype.py`, a throwaway prototype. The hypotheses and pass criteria were committed (4a93ac3) before the first run and have not been changed.

**Question.** How much does the author's mlipir step, `r k_j - k_i`, change the result compared with the paper's `r (k_j - k_i)`, when the optimum is at the origin and when it is shifted?

**Short answer, for phase 1 on these two functions.** With the optimum at the origin, the author step decides the outcome: every run reaches an error of exactly 0, while the paper step solves none. With a shifted optimum that advantage is gone: the author step solves no run, and the two steps give errors of similar size. A sanity check failed as well: apart from the author step at the origin, neither variant is clearly better than random search.

### Results

Error of the best value found (the minimum is 0), over 10 seeds with 10 000 counted evaluations each. "Solved" means an error of at most 1e-8. Python 3.12.12, NumPy 2.1.3.

| Problem | Optimum | Method | Median | Best | Worst | Solved |
|---|---|---|---|---|---|---|
| Sphere 2D | origin | paper | 1.678e+00 | 4.413e-02 | 6.350e+00 | 0/10 |
| | | author | 0 | 0 | 0 | 10/10 |
| | | random | 1.446e+00 | 9.100e-02 | 8.252e+00 | 0/10 |
| Sphere 2D | shifted | paper | 1.958e+00 | 4.261e-03 | 1.280e+01 | 0/10 |
| | | author | 2.217e+00 | 1.121e-03 | 1.349e+01 | 0/10 |
| | | random | 4.380e-01 | 3.860e-03 | 1.918e+00 | 0/10 |
| Sphere 10D | origin | paper | 3.966e+03 | 2.279e+03 | 7.611e+03 | 0/10 |
| | | author | 0 | 0 | 0 | 10/10 |
| | | random | 4.955e+03 | 1.781e+03 | 6.225e+03 | 0/10 |
| Sphere 10D | shifted | paper | 3.857e+03 | 1.488e+03 | 6.603e+03 | 0/10 |
| | | author | 5.387e+03 | 6.280e+02 | 8.217e+03 | 0/10 |
| | | random | 4.623e+03 | 3.788e+03 | 6.218e+03 | 0/10 |
| Rastrigin 2D | origin | paper | 1.033e+00 | 4.783e-06 | 1.991e+00 | 0/10 |
| | | author | 0 | 0 | 0 | 10/10 |
| | | random | 7.444e-01 | 4.730e-02 | 1.120e+00 | 0/10 |
| Rastrigin 2D | shifted | paper | 1.097e+00 | 3.061e-01 | 2.693e+00 | 0/10 |
| | | author | 3.419e-01 | 9.398e-03 | 1.942e+00 | 0/10 |
| | | random | 2.272e-01 | 2.007e-03 | 9.823e-01 | 0/10 |
| Rastrigin 10D | origin | paper | 6.623e+01 | 3.838e+01 | 8.550e+01 | 0/10 |
| | | author | 0 | 0 | 0 | 10/10 |
| | | random | 7.214e+01 | 5.771e+01 | 8.300e+01 | 0/10 |
| Rastrigin 10D | shifted | paper | 8.513e+01 | 6.808e+01 | 9.625e+01 | 0/10 |
| | | author | 6.588e+01 | 5.186e+01 | 8.199e+01 | 0/10 |
| | | random | 7.156e+01 | 5.199e+01 | 9.158e+01 | 0/10 |

With the optimum at the origin, the author step reaches 1e-8 after a median of 124 to 206 evaluations.

Seeds on which each step had the lower error:

| Problem | Origin: author / equal / paper | Shifted: author / equal / paper |
|---|---|---|
| Sphere 2D | 10 / 0 / 0 | 5 / 0 / 5 |
| Sphere 10D | 10 / 0 / 0 | 4 / 0 / 6 |
| Rastrigin 2D | 10 / 0 / 0 | 8 / 1 / 1 |
| Rastrigin 10D | 10 / 0 / 0 | 8 / 0 / 2 |

With a shifted optimum, the author step wins 5, 4, 8 and 8 of the 10 seeds and the paper step 5, 6, 1 and 2, in the order of the table (one seed is equal). The paper step has the lower median on Sphere, the author step on Rastrigin. Ten seeds are not enough to pick a winner.

Two complete runs of the script printed identical output.

### Hypotheses

The full criteria are at the top of the script. `L` is the base-10 logarithm of the median error, with errors below 1e-8 set to 1e-8. Values are in the order Sphere 2D, Sphere 10D, Rastrigin 2D, Rastrigin 10D.

| | Hypothesis | Measured | Result |
|---|---|---|---|
| H0 | Both variants beat random search in at least 6 of 8 problems | paper 3, author 5 | **FAIL** |
| H1 | At the origin, the author step is at least 10 times better in 3 of 4 cases | difference in `L`: 8.22, 11.60, 8.01, 9.82 | PASS |
| H2 | Shifting costs the author step at least a factor of 10 in 3 of 4 cases, and the paper step less than that | author: 8.35, 11.73, 7.53, 9.82; paper: 0.07, -0.01, 0.03, 0.11 | PASS |
| H3 | With a shifted optimum, the author step is no better in 3 of 4 cases | difference in `L`: -0.05, -0.15, 0.51, 0.11 | **FAIL** (2 of 4) |

- The sizes in H1 and H2 are lower limits, because the author step's errors are cut off at 1e-8.
- H3 failed because the author step had the lower median on both shifted Rastrigin problems, by a factor of 3.2 in 2D and 1.3 in 10D. The cause was not examined. Ten seeds are too few to call it a general advantage. *Untested guess:* the author step's small males stay spread out when the optimum is shifted (see below), and this may help on a function with many local minima such as Rastrigin.

### Why the sanity check failed (looked at after the results)

These checks were made after seeing the results, so they explain but do not test anything. The script itself was not changed.

- **The population collapses early, but not in the same way for both variants.** Measured with a shifted optimum, as distance to the best individual in percent of the half-width of the range:
  - *Both variants:* the two big males collapse. After about 100 evaluations their median distance is below 0.1%, and after 500 it is practically 0. The female follows more slowly.
  - *Paper step:* the small males collapse too, so all five individuals end up together. Their median distance is about 0.4% to 3% after 100 evaluations and practically 0 after 500.
  - *Author step:* the small males **stay spread out**, at a median distance of about 24% to 45% after 100, 200 and 500 evaluations.
- **What still explores after the collapse.**
  - *Paper step:* only parthenogenesis. All other movements scale with distances that are now almost 0. A radius of 0.5 allows a move of up to half the full range in every dimension at once, which is close to random search.
  - *Author step:* parthenogenesis, and also the small males. In the dimensions they follow, however, they only land between the origin and the big male.
- **The radius matters.** Setting `ALPHA = 0.1` in the script (the value on p. 5) gives these medians:

| Problem | Origin: paper / author | Shifted: paper / author |
|---|---|---|
| Sphere 2D | 4.703e-02 / 0 | 1.548e-02 / 8.450e-02 |
| Sphere 10D | 2.290e+02 / 0 | 1.601e+02 / 2.111e+02 |
| Rastrigin 2D | 1.249e-01 / 0 | 8.453e-02 / 1.721e-02 |
| Rastrigin 10D | 5.467e+01 / 0 | 7.605e+01 / 5.453e+01 |

With 0.1, the paper step has a lower median than random search in 7 of 8 problems and the author step in all 8. The effect of the origin stays the same: the author step reaches 0 in every run there and in none of the shifted ones.

**Correction (28 Dec 2026).** An earlier version of this section said that the collapse, and parthenogenesis as the only remaining exploration, applied to both variants. That was wrong for the author step's small males. The earlier measurement covered only the distance between the two big males. The results table and the outcomes of H0-H3 do not depend on it.

The new measurement can be repeated as follows, without changing the script:

1. Wrap `move_small_male` so that it records the state just before each small male moves. All five positions are available there as `big_males.base`, in the order big males, female, small males.
2. For each individual, take the largest absolute coordinate difference to the first big male (the best one) and divide it by `half_width`. For the small males, use the larger of the two values.
3. Run both variants on the four shifted problems with seeds 0-9. In each run, take the first record at or after 100, 200 and 500 evaluations.
4. Report the median over the 10 seeds.

The five individuals were not measured with the optimum at the origin.

An undetected mistake in the prototype cannot be ruled out. What was checked: both step formulas against their closed form, the evaluation count, and that both variants use the same random numbers.

### Assumptions

Each is marked `ASSUMPTION:` in the script. Unless noted, the paper is unclear or contradicts itself, and the author's code is followed.

1. Group sizes `q = floor(n / 2)` and `s = n - q - 1` (4.1).
2. Parthenogenesis radius 0.5, not 0.1 (4.3).
3. Values outside the range are set to the nearest bound (4.6).
4. All random numbers are uniform on [0, 1) (4.3).
5. All big males move from the old positions, not one after the other.
6. `r1` in Eq. (3) is one number per pair of big males (4.3).
7. Old and new big male positions compete for the `q` places (4.6).
8. A small male follows one randomly chosen big male (4.2).
9. Exactly `m - 1` random dimensions are followed (4.2).
10. `r` in the mlipir step is one number per dimension (4.3).
11. Uniform initial positions. The paper says random; the author's corner start is **not** followed.
12. Small males follow the big males' new positions.

The paper is followed where it is clear and the code differs: mating and parthenogenesis have equal probability (4.7), parthenogenesis changes every dimension, and a big male always follows the other one.

### Limits

- Phase 1 only. Phase 2, population adaptation, Lévy steps and the `AllHQ` indexing error are not tested. The paper relies on phase 2 for multimodal functions, so these numbers do not show how full KMA performs.
- Phase 1 runs until the budget is used up, beyond the paper's 1000 generations and without the check at generation 100.
- The "author" variant is the paper's algorithm with one formula exchanged. It is not a reproduction of the author's code.
- Two functions, two dimensions, 10 seeds and one fixed shift per dimension. No significance test was made.
- The results are not comparable with the paper's tables, which use 50 or more dimensions for these functions and 25 000 evaluations.

### Material for the two spike questions

Not decisions.

**1. Shape of the Orange adapter (feature selection, learner tuning, or general optimiser)**

- The core needs only a function to minimise, bounds, a budget and a seed. None of this depends on Orange.
- KMA works on real-valued vectors. Feature selection needs a rule that turns them into a yes or no per feature, which this paper does not provide. Learner tuning needs rounding for whole-number parameters and a mapping for categories.
- In both of those uses the origin has a meaning. With the author step, solutions are pulled towards 0: possibly "no features", or a parameter value of 0. The result would then depend on how the problem is encoded.
- Evaluations are the cost. If one evaluation is a cross-validation of 0.1 s, 10 000 evaluations take about 17 minutes. Progress display, cancelling and a small default budget would matter.
- Stopping at a known optimum is not possible in any of these uses, so a budget or a stagnation rule is needed.

**2. How to measure a correctness claim**

- Results on functions with their optimum at the origin cannot separate good search from the pull towards 0. Shifted versions can.
- A random search with the same budget is a cheap check, and it was the one that failed here.
- Exact agreement can be tested for single steps, by comparing with the closed form for given random numbers. Whole runs can only be compared statistically, because the paper publishes no seeds.
- A comparison with the paper's tables needs phase 2, the same way of counting evaluations (4.6), and a choice between paper and code. The released code may not be the version behind the tables (5.3).
- Fixing the criteria beforehand was useful: two of the four hypotheses failed, and both would have been easy to explain away afterwards.
- The parthenogenesis radius alone changed the Sphere 10D median by a factor of about 17 for the paper step. Any claim has to name the choice made for each assumption.

## 10. Session 2 findings

28 Dec 2026. Two follow-ups to session 1. The hypotheses and pass criteria below were committed before anything was run and have not been changed. One comparison, marked *post hoc*, was added after the results were known.

- **A.** Does the author's own MATLAB code also get worse when the optimum is shifted? Session 1 only tested a prototype with the author's step formula.
- **B.** Is the parthenogenesis radius 0.1 (p. 5) better than 0.5 (p. 12 and the code)? Session 1 saw this after its results were known, on 10 seeds, so it still needs a test on new seeds.

### Hypotheses and pass criteria

Error is the best objective value found; the minimum of every problem is 0. "Solved" means an error of at most 1e-8. `L` is the base-10 logarithm of the median error, with errors below 1e-8 set to 1e-8. The shift is the one from session 1 (`SHIFT` in `experiments/kma_prototype.py`).

**A. The author's code.** `KMA2D.m` runs in GNU Octave on a copy outside this repository, with the settings of `Main2D.m` (population 5, budget 25 000 as the code counts it). Allowed changes: the test function (shift and an evaluation counter), plots and seeds. F1 Sphere and F9 Rastrigin, 10 dimensions, optimum at the origin and shifted, seeds 1-10. Time limit: 20 minutes from the start of the Octave installation. If the code does not run by then, A is "unresolved".

| | Hypothesis | PASS if |
|---|---|---|
| A0 | Sanity: at the origin the code solves both functions, as the paper reports | at least 9 of 10 seeds solved on each function. If A0 fails, the setup is suspect and A1-A2 say little |
| A1 | The code gets worse when the optimum is shifted | `L(shifted) - L(origin) >= 1` on both functions |
| A2 | With a shifted optimum the code usually does not solve the problem | at most 5 of 10 seeds solved on each function |

**B. The radius.** `experiments/kma_radius.py`, phase 1 only, shifted optimum only. Sphere and Rastrigin in 2 and 10 dimensions, so 4 problems. Paper step and author step, each with radius 0.1 and 0.5, plus random search. Seeds 100-129, 10 000 evaluations.

"Better" means a lower median and p < 0.05 in a two-sided rank-sum (Mann-Whitney) test, Holm-adjusted over all 28 tests: 4 problems times 7 comparisons (0.1 against 0.5 for each step, each step and radius against random search, and author against paper step at 0.1).

| | Hypothesis | PASS if |
|---|---|---|
| B1 | Radius 0.1 is better than 0.5 | better in at least 3 of 4 problems, for both steps |
| B2 | With 0.1, KMA phase 1 is better than random search | better in at least 3 of 4 problems, for both steps |
| B3 | With 0.5, it is not (repeats the failed H0 of session 1) | better in fewer than 3 of 4 problems, for both steps |
| B4 | With 0.1, the author step is better than the paper step on Rastrigin but not on Sphere | better on both Rastrigin problems and on neither Sphere problem |

B1, B2 and B4 were suggested by session 1's numbers, so only the new seeds count as a test of them.

### Short answers

- **A: yes.** The author's code gets much worse when the optimum is shifted. At the origin all 20 runs reach an error of exactly 0. Shifted, none of the 20 runs solves the problem, although each used the whole budget. It still searches: a comparison added afterwards shows that it clearly beats random search on both shifted problems.
- **B: in the phase 1 prototype, which does not represent full KMA, the radius matters, but not everywhere.** With 0.1, it beats random search in 3 of 4 problems (paper step) and 4 of 4 (author step). With 0.5 it beats random search in none. On Rastrigin 10D the two radii do not differ measurably.
- **Two hypotheses failed:** B1 (0.1 is better for *both* steps) and B4 (the author step is better on Rastrigin).

### A. Results of the author's code

GNU Octave 11.3.0 with its bundled statistics package 1.8.3 (`levy.m` needs `random`). 10 dimensions, 10 seeds per row. "Performed" is the number of calls to the objective, measured with a counter; "counted" is what the code reports.

| Function | Optimum | Median | Best | Worst | Solved | Counted (median) | Performed (median) |
|---|---|---|---|---|---|---|---|
| F1 Sphere | origin | 0 | 0 | 0 | 10/10 | 2515 | 3023 |
| | shifted | 1.186e-03 | 1.841e-04 | 2.628e-02 | 0/10 | 25 005 | 30 183 |
| F9 Rastrigin | origin | 0 | 0 | 0 | 10/10 | 172.5 | 212 |
| | shifted | 1.443e+01 | 9.962e+00 | 2.189e+01 | 0/10 | 25 055 | 29 945.5 |

| | Measured | Result |
|---|---|---|
| A0 | 10 of 10 solved on both functions | PASS |
| A1 | difference in `L`: 5.07 (Sphere), 9.16 (Rastrigin) | PASS |
| A2 | 0 of 10 solved on both functions | PASS |

The differences in A1 are lower limits, because errors at the origin are cut off at 1e-8.

- All runs at the origin ended in phase 1, and all shifted runs went on to phase 2. So phase 2 does not repair the loss within this budget.
- **The undercounting inferred in 4.6 is confirmed:** the code performs about 20% more evaluations than it counts, up to 30 304 in a run with a budget of 25 000.

What A does **not** show is *why* the code depends on the position of the optimum. The mlipir step is one candidate. Two others also favour the origin or the centre of the range: the start near corners that lie symmetrically around the origin (4.6) and, in phase 2, the zero rows in `AllHQ` (4.2). Session 1 isolated the mlipir step, but only in the prototype.

### A, post hoc: the author's code against random search

**This analysis was added after the results of A and B were known.** It has no hypothesis and no pass criterion, and the p-values are descriptive only. Script: `experiments/kma_random_baseline.py`.

Random search ran on the same shifted 10-dimensional problems, with 30 new seeds (200-229). Its budget is the number of evaluations `KMA2D.m` really performed, not the smaller number it counts: each of the 10 KMA runs gave its number to three random search runs (29 520 to 30 304 evaluations).

| Problem, shifted | Method | Runs | Median | Best | Worst |
|---|---|---|---|---|---|
| Sphere 10D | `KMA2D.m` | 10 | 1.186e-03 | 1.841e-04 | 2.628e-02 |
| | random | 30 | 3.923e+03 | 2.344e+03 | 5.675e+03 |
| Rastrigin 10D | `KMA2D.m` | 10 | 1.443e+01 | 9.962e+00 | 2.189e+01 |
| | random | 30 | 7.082e+01 | 5.075e+01 | 7.797e+01 |

**Full KMA clearly beats random search on both shifted problems.** Its median error is about 3.3 million times lower on Sphere and 4.9 times lower on Rastrigin. On both, the worst KMA run is better than the best random search run (two-sided rank-sum p = 3e-06 each, unadjusted). So the code loses its exact zeros when the optimum is shifted, but it does not lose its ability to search.

**The phase 1 prototype does not represent full KMA.** With the author's step and radius (0.5), the prototype was not measurably better than random search at its own budget on these two problems: median ratios 1.13 and 1.15 in the table of part B, against 3.3 million and 4.9 here. The failed sanity check H0 of session 1, and B3, are therefore findings about the prototype and not about KMA as released.

Possible causes, all **untested**:

- **Phase 2:** up to 200 individuals in small swarms, population adaptation and a lower mlipir rate. The prototype has none of this.
- **Starting positions:** near the corners in the code, uniform in the prototype.
- **Mating probability:** the female almost always mates in the code (4.7), and half of the time in the prototype.

There are more differences, such as which dimensions parthenogenesis changes, how many big males are followed, and a budget about three times larger. Nothing here separates their effects.

### B. Results for the radius

Error over 30 seeds (100-129), shifted optimum, 10 000 evaluations. No run solved its problem.

| Problem | Method | Median | Best | Worst |
|---|---|---|---|---|
| Sphere 2D | paper 0.1 | 8.552e-02 | 5.104e-07 | 1.257e+00 |
| | paper 0.5 | 2.171e+00 | 5.316e-05 | 3.148e+01 |
| | author 0.1 | 1.428e-01 | 9.455e-04 | 1.024e+00 |
| | author 0.5 | 1.479e+00 | 1.703e-04 | 4.387e+01 |
| | random | 8.514e-01 | 3.640e-02 | 3.384e+00 |
| Sphere 10D | paper 0.1 | 1.783e+02 | 3.175e+01 | 4.131e+02 |
| | paper 0.5 | 3.582e+03 | 1.263e+03 | 9.297e+03 |
| | author 0.1 | 2.110e+02 | 8.079e+01 | 4.763e+02 |
| | author 0.5 | 4.226e+03 | 9.850e+02 | 9.287e+03 |
| | random | 4.794e+03 | 2.220e+03 | 7.047e+03 |
| Rastrigin 2D | paper 0.1 | 5.180e-02 | 3.973e-05 | 1.183e+00 |
| | paper 0.5 | 1.005e+00 | 9.715e-03 | 2.267e+00 |
| | author 0.1 | 1.054e-01 | 3.674e-04 | 1.018e+00 |
| | author 0.5 | 1.005e+00 | 1.880e-03 | 2.049e+00 |
| | random | 4.401e-01 | 1.893e-02 | 1.304e+00 |
| Rastrigin 10D | paper 0.1 | 6.529e+01 | 3.581e+01 | 1.202e+02 |
| | paper 0.5 | 7.018e+01 | 4.090e+01 | 9.578e+01 |
| | author 0.1 | 6.203e+01 | 4.126e+01 | 8.707e+01 |
| | author 0.5 | 6.638e+01 | 3.888e+01 | 9.763e+01 |
| | random | 7.601e+01 | 5.340e+01 | 9.187e+01 |

Each cell gives the median of the second method divided by the median of the first, so above 1 favours the first, and the Holm-adjusted p-value. Bold: the first method is "better" as defined above. No comparison was significant in the other direction.

| First against second | Sphere 2D | Sphere 10D | Rastrigin 2D | Rastrigin 10D |
|---|---|---|---|---|
| paper 0.1 / paper 0.5 | **25.4** (7.5e-06) | **20.1** (8.5e-10) | **19.4** (4.4e-05) | 1.07 (1) |
| author 0.1 / author 0.5 | 10.4 (0.11) | **20.0** (8.5e-10) | **9.5** (0.00095) | 1.07 (1) |
| paper 0.1 / random | **9.9** (4.5e-06) | **26.9** (8.5e-10) | **8.5** (0.00014) | 1.16 (1) |
| author 0.1 / random | **6.0** (7.5e-05) | **22.7** (8.5e-10) | **4.2** (0.015) | **1.23** (0.00064) |
| paper 0.5 / random | 0.39 (0.24) | 1.34 (0.88) | 0.44 (0.24) | 1.08 (1) |
| author 0.5 / random | 0.58 (1) | 1.13 (1) | 0.44 (0.26) | 1.15 (0.24) |
| author 0.1 / paper 0.1 | 0.60 (1) | 0.84 (1) | 0.49 (1) | 1.05 (1) |

| | Measured | Result |
|---|---|---|
| B1 | better in 3 of 4 problems (paper step) and 2 of 4 (author step) | **FAIL** |
| B2 | better than random search in 3 of 4 (paper) and 4 of 4 (author) | PASS |
| B3 | with 0.5, better than random search in 0 of 4 for both steps | PASS |
| B4 | author step better in 0 of 4 problems | **FAIL** |

- **B1** failed on the author step. Rastrigin 10D shows no radius effect for either step. On Sphere 2D the median is 10 times lower with 0.1, but the errors spread so widely that the difference does not pass the adjusted test (p = 0.11; 0.007 without the adjustment). By the criterion fixed in advance this counts as not shown.
- **B4** failed completely. Session 1's lower Rastrigin medians for the author step did not repeat as a significant difference, and on Rastrigin 2D the order of the medians even reversed. The *untested guess* in section 9, that the spread-out small males help on Rastrigin, has no support here. "Not significant" does not prove that the two steps are equal either.

### Limits

- **Time limit of A.** The committed text counts 20 minutes from the start of the installation. Raditya changed this, after the commit and before the installation, to 20 minutes from its end. It made no difference: installation and all runs took about 7 minutes together.
- **A runs in Octave, not MATLAB.** Random numbers differ from MATLAB for the same seed. One technical check (F1, seed 999, both optima) ran first and is not in the results.
- A covers two functions, 10 dimensions, one shift and 10 seeds. Its random search baseline was added afterwards. The paper uses 50 dimensions or more, so its tables were not reproduced.
- A and B must not be compared by error size: they differ in budget, phase 2, starting positions and mating rule.
- B covers phase 1 only, two radii, one shift, and the prototype with all assumptions of section 9. In that prototype parthenogenesis happens half of the time. In the author's code it almost never does (4.7), so B says little about the best radius *there*.
- Runs with the same seed share their first five points across all methods in B. The rank-sum test treats them as independent.

### Reproducing

- **B:** `python experiments/kma_radius.py` with Orange's bundled Python, about 3 minutes. Python 3.12.12, NumPy 2.1.3, SciPy 1.13.1. All 600 errors were recomputed in a second run: maximum difference 0. Raw data: `experiments/results/kma_radius_raw.csv`.
- **A:** the code stays outside this repository. `KMA2D.m`, `GetFunction.m` and `levy.m` were unchanged. In `Evaluation.m`, two statements were added before the `switch`: subtract the shift from `x`, and add 1 to a counter. A small runner replaced `Main2D.m`: same settings, no plots, and `rand('twister', seed)` and `randn('twister', seed)` before each run. Seed 1 was repeated for all four cases with identical results. Raw data: `experiments/results/kma_octave_raw.csv`.
- **Post hoc baseline:** `python experiments/kma_random_baseline.py`, about 20 seconds. It reads the raw data of A. Raw data: `experiments/results/kma_random_baseline_raw.csv`.

### What this adds to the spike questions

Not decisions.

- The dependence on the origin is a property of the released code, not only of the prototype. A correctness claim for KMA therefore needs shifted functions, and matching the paper's zeros at the origin would show little about search ability.
- For phase 1 as described in the paper, 0.1 is the better supported radius of the two: it was never significantly worse than 0.5, and only 0.1 beat random search.
- The data give no reason, with a shifted optimum, to prefer the author's mlipir step over the paper's.
- The Orange adapter question was not part of this session.

## 11. Adapter decision and evidence rules

28 Dec 2026. Decided by Raditya before any tuner code was written and before any method was compared. The rules below must not change once results are visible.

### Decision

The Orange adapter for KMA is a **tuner for the SVM parameters C and gamma**, for classification only.

| Part | Choice |
|---|---|
| Form | An Orange `Learner` that tunes every time it is trained |
| Algorithm | "KMA phase 1", with the paper's mlipir step `r (k_j - k_i)` and radius 0.1 (p. 5) |
| Coordinates | C and gamma on a logarithmic scale |
| Budget | 200 evaluations by default, at most 500 |
| Objective | AUC from an inner 5-fold cross-validation, probabilities on, seed fixed |
| Stored in the model | C, gamma, number of evaluations and the tuning score, labelled as the score during the search and not as model performance |

Every choice not listed here follows the assumptions in section 9, for example a mating probability of 0.5.

### Reasons

- **The need.** Without code, Orange users cannot tune two parameters together. Parameter Fitter (Orange 3.40.0) varies one parameter, supports only the number of trees in Random Forest and of components in PLS among the built-in learners, and has no output. A tuner returns a learner that goes straight into Test and Score.
- **The fit.** C and gamma are real numbers, so KMA needs no extra rule to turn positions into choices.
- **The paper's step has no preferred point.** It uses only differences between positions. With the author's step, small males are pulled towards 0, which on a logarithmic scale means C = 1, Orange's default. KMA could then look good because of the default.
- **Phase 1 is all that runs at this budget.** The switch is checked at generation 100. With 5 to 6 evaluations per generation that is after 505 evaluations at the earliest and about 555 on average, and phase 2 needs another 195 to fill its population.
- **AUC is fine enough.** Over 36 combinations of C and gamma, accuracy took 14 different values on both iris and heart_disease, AUC 34 and 36. Without probabilities, Orange computes AUC from predicted labels, which is coarse as well (14 and 18 values).
- **The seed has to be fixed.** Without one, AUC for the same C and gamma varied from 0.8678 to 0.8705 over 4 runs on heart_disease. `SVMLearner` does not accept `random_state`, but `learner.params["random_state"]` set after construction reaches `SVC` (`Orange/base.py`, `_initialize_wrapped`). With it, 4 runs gave identical values.
- **Tuning inside training keeps the score honest.** In Test and Score, the test data of a fold never helps to choose C and gamma.

The measurements above were made with short scripts that were not saved. The seed check has to be repeated in the prototype.

### Rejected options

| Option | Why not |
|---|---|
| Feature selection | Needs a rule from real numbers to yes or no, which the paper does not give. 79 features have 2^79 subsets for at most 500 evaluations. If 0 means "drop", the author's step favours small subsets. Orange does lack such a search, so the need itself is real. |
| General optimiser | Users would have to write their own objective, and those who can already have Python Script. The meaning of 0 depends on their function. |
| Author's mlipir step | Pulls towards 0 in any encoding; changing the coordinates only moves the point. Placing 0 on Orange's defaults on purpose would spoil the comparison. |
| Full KMA, about 25 000 evaluations | About 11 to 92 minutes per tuning at the measured 0.03 to 0.22 s per evaluation, for two parameters. |
| A smaller phase 2 | The rules would be ours, not the paper's. |
| Accuracy or log loss | Accuracy is coarse. Log loss is hard to explain to the intended users and needs a seed too. |
| Tuning once in the widget | Sending the same data to Test and Score would usually give a score that is too good, without the user noticing. |

### What the prototype must prove

**At the same budget, KMA phase 1 finds C and gamma that give a better AUC on unseen data than random search does.** The expected result is a tie: with 200 random points, the chance that at least one falls in the best 2% of the search area is about 98%.

### Evidence rules

**Checks before the comparison, in this order**

1. *Seed:* on each evidence dataset, the same C and gamma give the same AUC in 4 runs. If this fails, AUC is computed from `decision_function` instead, after deciding how to treat more than two classes.
2. *Shift test, required:* shifting the coordinates and the bounds, with the same seed, gives the same result within rounding.
3. *Time:* one seed is run to measure the time, without looking at scores.

**Setup**

| Item | Value |
|---|---|
| Datasets | brown-selected, breast cancer (scikit-learn), sonar, ionosphere |
| Range | C 0.1 to 512, gamma 0.0001 to 10, logarithmic, the same for all methods |
| Methods | KMA phase 1, random search, 14 x 14 grid |
| Budget | exactly 196 evaluations for each method |
| Baseline | Orange's default SVM: C = 1, gamma `auto` |
| Folds | 5 outer folds for the score, 5 inner folds for tuning, identical for all methods within a seed |
| Seeds | 10. **No seeds are added after results are visible.** |
| Measure | AUC on the outer folds, as a difference paired by seed. AUC per seed = mean of the AUCs of the 5 outer folds |

Iris and heart_disease are excluded because their scores were seen while choosing the objective. Zoo has a class with only 4 rows, too few for 5 folds. Titanic has only 3 features and took about 1.8 s per evaluation.

**Result per dataset.** For any two methods, take the 95% confidence interval (paired t) of the mean difference over the 10 seeds:

| Result | Condition |
|---|---|
| Better | the whole interval is above +0.005 |
| Worse | the whole interval is below -0.005 |
| Tie | the whole interval lies between -0.005 and +0.005 |
| Unclear | anything else |

The margin of 0.005 is larger than the shift of about 0.003 that the seed alone caused.

**Verdict on KMA**

| Verdict | Condition |
|---|---|
| Candidate for a widget | better than random search on at least 3 of 4 datasets, worse on none, and not worse than the grid on any |
| Not recommended for SVM tuning | worse than random search on at least 2 datasets |
| No performance reason to use KMA | everything else, including unclear results |

**Verdict on the tuner form.** It counts as useful if at least one tuning method is better than the default SVM on at least 2 datasets, by the same interval rule. This is judged separately from KMA.

Every outcome is reported as it is, including a tie or a loss.

### Additions before the main run

28 Dec 2026. Written **before any score of a method was seen**. The checks print only differences and counts. Approved by Raditya: 1 and 2. The rest records choices in the script that the rules above leave open.

1. **Rounding.** log10 of C and gamma is rounded to 9 decimals before it goes into the SVM, for all methods. Positions inside KMA are not rounded.
   - *Reason:* the first shift test failed in 11 of 12 combinations of dataset and method. The positions agreed to 4e-15, but the SVM's AUC sometimes changes when C or gamma change by that little, by up to 0.011. Computing AUC from `decision_function` did not remove this on brown-selected.
   - *Effect:* C and gamma change by about one part in a billion. The tolerance of the shift test (1e-9) is unchanged.
2. **AUC.** Both the AUC during tuning and the AUC per seed are the mean of the AUCs of 5 folds. Orange's `CrossValidation` pools the predictions of all folds before computing AUC, so the numbers can differ from those in Test and Score. At one setting of C and gamma the difference was up to 0.003.
3. **Seeds** are 0 to 9. One seed is used for the outer folds, the inner folds, the search and `SVC`. KMA and random search therefore share their first 5 points, and a method starts from the same random numbers in all 5 outer folds.
4. **Equal scores:** the first one found wins, for every method. The grid goes from small to large C and, within that, from small to large gamma. Both ends of the range are grid points.
5. **Preprocessing** in the inner folds is done once per training fold instead of once per evaluation. It does not depend on C or gamma, and the check compares the result with `CrossValidation`.
6. **Time measurement** uses seed 0, and its rows are kept for the comparison.
7. **Data.** Neither file is stored in this repository. No replacement was needed: both have the expected number of rows and columns and no missing values.

| Dataset | Rows x features | Source | SHA-256 of the data file |
|---|---|---|---|
| sonar | 208 x 60 | [UCI 151](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks), `sonar.all-data` | `e90434cdbf00fcf93ffa911fe447ae25606979658e60f1d32e155c3b5240234d` |
| ionosphere | 351 x 34 | [UCI 52](https://archive.ics.uci.edu/dataset/52/ionosphere), `ionosphere.data` | `46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd` |

### Limits

- **The seeds only reshuffle the same data.** The results hold for these 4 datasets, not for data in general.
- The full KMA results in section 10 come from the author's code and are **not evidence** for this version. The widget documentation must say that the mlipir step follows the paper and differs from the author's code.
- Easy datasets with an AUC close to 1 leave little room for a difference, so ties are likely.
- Sonar and ionosphere still have to be downloaded and checked. If one is unusable, its replacement is chosen and written here before any score is computed.
- The whole comparison is estimated at about 1.5 hours with 8 parallel processes, from 0.30 to 0.41 s per evaluation on the two datasets already available.

### Postponed until KMA passes

The widget itself, with its worker thread, progress display and cancelling. Orange's `OWBaseLearner` trains in the GUI thread, and Test and Score calls learners without a progress callback, so both need work at that point.

## 12. Tuner prototype results

28 Dec 2026. Script: `experiments/kma_tuner_prototype.py`, a throwaway prototype. The script and the rules of section 11 were committed (2b7038a) before the comparison and have not been changed since, except for the run command in the script's docstring (30 Dec 2026).

**Question.** With 196 evaluations, is KMA phase 1 better than random search at choosing C and gamma for Orange's SVM?

**Answer: no, not in this test.** KMA was better on none of the 4 datasets: three ties and one unclear result that leans towards random search.

| | Verdict by the rules of section 11 | Why |
|---|---|---|
| KMA | **No performance reason to use KMA** | better than random search on 0 of 4 datasets (3 needed), worse on 0 |
| Tuner form | **Not shown to be useful** | each tuning method beats the default SVM on 1 dataset, sonar (2 needed) |

So the widget described in section 11 is not justified by these results.

### Checks

| Check | Result |
|---|---|
| Same C and gamma, 4 runs, 4 datasets | spread 0 |
| Shift test, 3 methods x 4 datasets, compared up to the SVM score | largest difference: positions 4.0e-15, scores 0 (tolerance 1e-9) |
| Evaluations per tuning | 196 for every method, counted separately from the number in the model |
| KMA loop against `kma_prototype.py`, 10 seeds on the shifted 2D Sphere | difference 0 |
| Preprocessing once per fold against `CrossValidation`, one setting | difference 0 |

The shift test failed at first and passed after the rounding described in section 11.

### AUC

Mean over 10 seeds, with the standard deviation in brackets. Each seed gives the mean of 5 outer folds.

| Dataset | KMA | Random search | Grid | Default SVM |
|---|---|---|---|---|
| brown-selected | 0.9997 (0.0005) | 0.9996 (0.0007) | 0.9952 (0.0141) | 0.9998 (0.0003) |
| breast cancer | 0.9954 (0.0011) | 0.9953 (0.0013) | 0.9952 (0.0010) | 0.9952 (0.0006) |
| sonar | 0.9517 (0.0051) | 0.9510 (0.0045) | 0.9499 (0.0069) | 0.9315 (0.0070) |
| ionosphere | 0.9798 (0.0040) | 0.9825 (0.0040) | 0.9816 (0.0060) | 0.9808 (0.0016) |

### Results per dataset

Mean difference in AUC, first minus second, with the 95% interval (paired t, 10 seeds) and the result by the rules.

| First / second | brown-selected | breast cancer | sonar | ionosphere |
|---|---|---|---|---|
| KMA / random | +0.0001 (-0.0001 to +0.0004), tie | +0.0001 (-0.0004 to +0.0007), tie | +0.0007 (-0.0019 to +0.0033), tie | -0.0027 (-0.0050 to -0.0004), unclear |
| KMA / grid | +0.0045 (-0.0055 to +0.0145), unclear | +0.0002 (-0.0003 to +0.0006), tie | +0.0018 (-0.0026 to +0.0062), unclear | -0.0018 (-0.0057 to +0.0021), unclear |
| random / grid | +0.0044 (-0.0054 to +0.0142), unclear | +0.0000 (-0.0006 to +0.0006), tie | +0.0010 (-0.0025 to +0.0046), tie | +0.0009 (-0.0021 to +0.0038), tie |
| KMA / default | -0.0001 (-0.0006 to +0.0004), tie | +0.0002 (-0.0003 to +0.0007), tie | **+0.0202 (+0.0149 to +0.0255), better** | -0.0010 (-0.0044 to +0.0024), tie |
| random / default | -0.0002 (-0.0008 to +0.0004), tie | +0.0000 (-0.0008 to +0.0008), tie | **+0.0195 (+0.0146 to +0.0243), better** | +0.0017 (-0.0012 to +0.0047), tie |
| grid / default | -0.0046 (-0.0147 to +0.0055), unclear | +0.0000 (-0.0005 to +0.0005), tie | **+0.0184 (+0.0124 to +0.0244), better** | +0.0009 (-0.0038 to +0.0055), unclear |

- **Ionosphere, KMA against random search, is a borderline case.** The interval starts at -0.00502, just outside the margin, so the result is "unclear" and not "tie". KMA had the lower AUC on 9 of 10 seeds. The whole interval is below 0, but the difference is not shown to be larger than the margin. The verdict would be the same with a tie.
- **Tuning helped on sonar only**, by about 0.02, and equally well with random search.

### Looked at after the results

These points explain but do not test anything.

- **KMA hardly found better scores during the search either.** Its mean search score differs from that of random search by at most 0.0004 on any dataset. This fits the expectation in section 11: with two parameters, 196 random points already cover the good region.
- **The low grid mean on brown-selected comes from one seed.** On seed 3 the grid scored 0.9551, on all others at least 0.9989. There, 4 of 5 folds had a search score of exactly 1, and the grid took the first such point, C = 0.1. The rule for equal scores (section 11) probably matters here, so this is not good evidence against grid search as such.
- **The search score is optimistic**, by 0.0002 to 0.0058 on average compared with the AUC on the outer folds. It must not be shown as model performance.

### Limits

- Four datasets, and the seeds only reshuffle the same rows. The outer folds overlap in their training data, so the intervals describe this procedure on these datasets, not data in general.
- On brown-selected and breast cancer the default SVM already has an AUC above 0.995. Hardly any method could be better by 0.005 there. In practice only sonar and ionosphere could show an advantage.
- 24 intervals were computed without adjusting for their number.
- One budget (196), two parameters, one kernel. Nothing here says how KMA does with more parameters, where random search covers the space less well. That is *untested*.
- KMA phase 1 only, with the paper's step, radius 0.1 and the assumptions of section 9. The results do not apply to full KMA or to the author's code (section 10).
- The numbers can differ from Test and Score, which pools the folds (section 11).

### Reproducing

`python experiments/kma_tuner_prototype.py` with `check`, `run` and `summary`, on Orange's bundled Python. Sonar and ionosphere must be in `kma-tuner-data/`, next to the repository folder. The 160 jobs took about 25 minutes with 8 processes. Python 3.12.12, Orange 3.40.0, scikit-learn 1.5.2, NumPy 2.1.3.

Eight of the 160 rows, covering all datasets and methods, were run again with identical results. The KMA intervals against random search and grid were recomputed with `scipy.stats.ttest_rel` and agree. Raw data: `experiments/results/kma_tuner_raw.csv`.

## 13. Input for golden rule v2

28 Dec 2026. Input for `docs/adding-an-algorithm.md`, which is updated separately. Raditya approved the script choices recorded in section 11 (additions 3 to 7) after the results were known; they were not changed.

### Question 1: shape of the adapter

**An Orange `Learner` that tunes each time it is trained.** The test rows of a fold then never influence the chosen parameters (11). The form works, but was not shown to be useful: tuning beat the default SVM on 1 of 4 datasets, and 2 were needed (12).

**KMA phase 1 is not used for tuning the SVM.** It was better than random search on 0 of 4 datasets: three ties, one unclear (12). Random search is simpler, so no widget is built on this basis.

### Question 2: required evidence for a metaheuristic

| Required | Based on |
|---|---|
| Random search with the same budget as a baseline | It exposed the prototype's weakness (9, H0) and decided the tuner question (12) |
| Test problems with the optimum away from the origin, and a shift test of the search | The author's code solved 20 of 20 runs at the origin and 0 of 20 shifted (10, A) |
| Evaluations counted by our own counter, equal for all methods | The author's code performs about 20% more than it reports (10, A) |
| Hypotheses and verdict rules committed before the run; later analyses marked *post hoc* | Two of four hypotheses failed in session 1 (9) and again in part B (10) |
| Seeds fixed in advance, an interval or test, and "tie" and "unclear" as results | An order seen in 10 seeds was not confirmed by 30 new ones (10, B4) |
| Every deviation from the paper listed, and claims limited to the version tested | The radius alone changed a median about 20 times (10, B); phase 1 does not represent full KMA (10, post hoc) |
| For a tuner: the default model as a second baseline, scored on rows not used for tuning | Tuning helped on one dataset only, and search scores were too optimistic by up to 0.0058 on average (12) |

### Technical lessons

- **SVM seed.** `SVMLearner` has no `random_state` argument. Set `learner.params["random_state"]` after construction; 4 runs then gave identical AUC (11, 12).
- **Rounding.** Differences of at most 4e-15 in the position changed the AUC by up to 0.011. Round the parameters just before the SVM (here log10 to 9 decimals), not inside the search (11).
- **AUC.** The mean over folds and the AUC of pooled folds differ, by up to 0.003 at one setting. `CrossValidation` pools by default. State which one is used (11).
- **Time.** One evaluation (inner 5-fold cross-validation with probabilities) took 0.06 to 0.16 s on average per dataset, with 8 processes running. One tuning of 196 evaluations takes about 12 to 32 s, and Test and Score with 5 folds five times that.

### Not answered: untested

- **Full KMA in Orange.** Phase 2 was never implemented here. The author's code beat random search on two shifted test functions (10, post hoc), which says nothing about an Orange version.
- **Many dimensions with cheap evaluations**, for example clustering with the cluster centres as the position. *Guess:* KMA has more room there, because random search covers such a space poorly. This needs its own rules, with random search and k-means as baselines.
  - *Update, 30 Dec 2026:* clustering with the k-means objective was rejected after reading the literature, without an experiment ([note on other uses](metaheuristic-use-cases.md#3-clustering-rejected)).
