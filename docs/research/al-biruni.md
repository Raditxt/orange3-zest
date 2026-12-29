# Al-Biruni Earth Radius (BER): the paper leaves the algorithm open, and its formulas single out the points where most of its test functions are optimal

The paper by El-kenawy et al. gives the idea of BER clearly: two groups, three moves, one mutation. It cannot be implemented without making choices of our own, and its results are weak evidence. The main findings:

- **The formulas depend on where zero is (section 3).** The exploitation moves multiply the whole position by a random factor, so they shrink or stretch it around the origin. The exploration move does the same around the point (1, ..., 1). The mutation ignores the current position altogether.
- **The test functions sit on those special points (section 5).** Five of the seven have their optimum at the origin. A sixth, Rosenbrock, has it at (1, ..., 1). No shifted function was tested.
- **Text and pseudocode disagree (section 2)** on `k`, on the random factor in the move to the best solution, and on when to mutate. Missing altogether: bounds, how `x` is drawn, scalar or vector random numbers, and the use of the mutation probability.
- **One iteration costs more than one evaluation per individual (section 4).** With the paper's 30 individuals and 500 iterations, BER needs 22 530 to 30 030 evaluations, not 15 000.
- **With 200 evaluations only 2 to 4 iterations run (section 4).** Whether mutation runs depends on the version and the case (section 9): with a shifted optimum, BER-A mutates in 75 of 120 runs in 2 dimensions, but in only 1 of 120 in 30 dimensions. BER-B never mutates at this budget.
- **The numbers of three of the four competitors equal those in two earlier papers (section 5).** The PSO, WOA and GWO columns of Table 3 (pp. 1924-1925) match Table 5 of the 2014 GWO paper (PSO and GWO; page 14 of the accepted manuscript) and Table 6 of the 2016 WOA paper (PSO and WOA; p. 57). For PSO and WOA they contradict the paper's own box plots (Fig. 4, p. 1927).
- **In our prototype, BER as we read it is not generally better than random search once the optimum is shifted.** Three versions were tested on 24 cases. BER-A and BER-B follow the 2023 paper (section 9), BER-C follows a 2026 encyclopedia chapter (section 10, *post hoc*). Each wins the same 5 cases, and they lose 10, 6 and 8. Against random points in the inner half of the range, 2 of the 5 wins of BER-A and 1 of the 5 of BER-C remain (*post hoc*). With the original optimum, all three win all 24.
- **That 2026 chapter, by some of the same authors, contradicts five of our choices (section 10)**, among them the squared `r` in Eq. (6) and the mutation trigger. It leaves out other parts, such as the bounds and the formula for `k`.
- **None of the three versions reproduces the paper's exact zeros (section 11, *post hoc*).** Only Sphere and Rosenbrock can be compared. BER-A and BER-B come closest, with means of about 3.6e-12 and 3.0e-04. BER-C is further away, with 4.0e-08 and 28.7. Being close would not show that BER is good, because both optima lie where its formulas favour them.
- **No code by the authors was found (section 6)**, so the gaps cannot be filled from an official implementation. BER was not found on MathWorks File Exchange either (its own search, term "biruni", 29 Dec 2026).

**Source.** E.-S. M. El-kenawy, A. A. Abdelhamid, A. Ibrahim, S. Mirjalili, N. Khodadad, M. A. Al duailij, A. A. Alhussan, D. S. Khafaga, "Al-Biruni Earth Radius (BER) Metaheuristic Search Optimization Algorithm", *Computer Systems Science & Engineering* 45(2) (2023) 1917-1934, [doi:10.32604/csse.2023.032497](https://doi.org/10.32604/csse.2023.032497). Open access under CC BY 4.0 (p. 1917). All 18 pages were read. Equations, Algorithm 1 and Tables 1-8 were read from page images; extracted text served only as a cross-check. Page numbers are the journal's.

**Markers.** *Inference* marks a conclusion drawn here that the paper does not state. *Computed here* marks a number calculated for this note. *Unresolved* marks something the paper does not settle.

## 1. Algorithm flow, equations and parameters

An individual `S` is a position vector with `d` dimensions (Sec. 3.2, p. 1920). There is no velocity.

### Flow

From Algorithm 1 (p. 1922) and Secs. 3.3-3.7 (pp. 1920-1923):

1. Create a random population, evaluate it and find the best solution `S*`.
2. Split the population into an exploration group (70% at first) and an exploitation group (30%). Over the run the shares move to 30% and 70% (p. 1920).
3. Each exploration individual makes one move, Eqs. (3)-(5).
4. Each exploitation individual makes two candidates: a move to the best solution, Eqs. (6)-(7), and a point around the best solution, Eqs. (8)-(9). The better one is selected.
5. If the best fitness has stagnated, mutate the solution, Eq. (10). In Algorithm 1 this happens inside the exploitation loop.
6. Evaluate the population. The best solution is never lost (elitism, pp. 1920, 1923).
7. Shuffle the individuals, so that they can change groups (p. 1923), and repeat.

### Equations as printed

| Eq. | Page | Formula as printed | Purpose |
|---|---|---|---|
| (1) | 1919 | `h = d tan(theta1) tan(theta2) / (tan(theta2) - tan(theta1))` | Height of a hill. Background only |
| (2) | 1919 | `R = h cos(alpha) / (1 - cos(alpha))` | Radius of the Earth. Background; its shape returns in Eq. (3) |
| (3) | 1921 | `r = h cos(x) / (1 - cos(x))` | Random factor, `0 < x <= 180`, `h` random in [0, 2] |
| (4) | 1921 | `D = r1 . (S(t) - 1)` | Exploration: size of the search circle |
| (5) | 1921 | `S(t+1) = S(t) + D . (2 r2 - 1)` | Exploration: new position |
| (6) | 1921 | `S(t+1) = r^2 (S(t) + D)` | Exploitation: move to the best solution |
| (7) | 1921 | `D = r3 (L(t) - S(t))` | Distance to the best solution `L` |
| (8) | 1921 | `S(t+1) = r (S*(t) + k)` | Exploitation: around the best solution |
| (9) | 1921 | `k = z + 2 t^2 / N^2` | `z` random in [0, 1], `t` iteration, `N` number of iterations |
| (10) | 1921 | `S(t+1) = k * z^2 - h cos(x) / (1 - cos(x))` | Mutation |

`r1`, `r2` and `r3` are described as vectors whose values come from Eq. (3) (p. 1921). `L` and `S*` are both described as the best solution.

### Parameters

Table 1 (p. 1924), except where noted:

| Parameter | Value |
|---|---|
| Population | 30 |
| Iterations | 500 |
| Runs | 30 |
| Exploration share | 70% at the start, falling to 30% (p. 1920) |
| Mutation probability | 0.5 (not used anywhere in the equations or Algorithm 1) |
| `K` | "decreases from 2 to 0", initial value 1 (contradicts Eq. (9), see 2.1) |
| `h` | random in [0, 2] (p. 1921) |
| `z` | random in [0, 1] (p. 1921) |
| Stagnation before mutation | 3 iterations (pp. 1920, 1931) or 2 (Algorithm 1) |

### What the random factor of Eq. (3) looks like

The paper gives a range for `x`, but no distribution and no unit. *Computed here* with 4 million draws, assuming `h` uniform on [0, 2] and `x` uniform on (0, 180] degrees:

| Property of `r` | Value |
|---|---|
| Smallest possible value | -1 (at `h = 2`, `x = 180`) |
| Largest possible value | none; `r` grows without limit as `x` approaches 0 |
| Share of negative values | 50% |
| Median of `abs(r)` | 0.53 |
| Share with `abs(r) < 1` | 69% |
| 99th percentile of `abs(r)` | about 1800 |

Reading `x` in radians gives nearly the same figures. So `r` is usually a small number that shrinks things, and now and then an enormous one.

## 2. Misprints, contradictions and gaps

All formulas are legible. None of the points below can be settled from the paper, so all are **Unresolved** unless marked otherwise. Later papers by the same group help with some of them (section 6).

### 2.1 Text and Algorithm 1 disagree

| Point | Text | Algorithm 1 (p. 1922) |
|---|---|---|
| First term of `k` | random `z` in [0, 1], Eq. (9) | the constant 1 (line 18) |
| Factor in the move to the best solution | `r3`, Eq. (7) | `r2` (line 15) |
| When to mutate | no improvement for three iterations (pp. 1920, 1931) | best fitness unchanged from the previous 2 iterations (line 21) |
| What has to stagnate | the fitness of *a solution* (p. 1920), or the algorithm's performance (also p. 1920) | the best fitness |
| Meaning of `d` | number of dimensions (p. 1920) | size of the population (line 1) |
| Group sizes, shuffling | change over time (p. 1920), shuffle after each iteration (p. 1923) | neither is shown |

Two more contradictions about `k` and mutation:

- **Direction of `k`.** Table 1 says `K` decreases from 2 to 0. Eq. (9) and line 18 make it *increase* by 2 over the run: from about `z` to `z + 2`, or from about 1 to 3.
- **Who mutates.** Algorithm 1 mutates in the exploitation loop. The text calls the result another *exploration* individual (p. 1920), and Fig. 3 (p. 1922) draws mutation on individuals that its legend calls exploration individuals.

### 2.2 Misprints

- **Line 20** compares `S2(t+1)` with `S2(t+1)`. *Inference:* the first should be `S1(t+1)` from line 16, since nothing else uses `S1`.
- **Fig. 3** has its panel titles swapped relative to its own legend and to the text. Panel (a), "Exploitation Group", contains exploration individuals; panel (b), "Exploration Group", shows the moves to and around the leader.
- **Sec. 3.2** says the best solution *maximises* the fitness function (p. 1920). Every experiment minimises.
- **Table 7** (p. 1930) gives 0.127022 as GSA's best cost. Table 6 has 0.0127022, so a zero is missing.
- **Sec. 4** (p. 1923) announces five competitors, then speaks of "these three algorithms". Table 3 has four; GSA is missing from it.

### 2.3 Formulas that do not do what the text says

- **Exploration does not use the best solution.** Sec. 3.4.1 and line 8 are titled as heading towards the best solution, but `S*` and `L` do not appear in Eqs. (3)-(5).
- **The `- 1` in Eq. (4) is not explained.** It is printed the same way in line 10. Section 3 shows what it causes.
- **`r^2` in Eq. (6) is not explained.** If an individual has already reached the best solution, then `D = 0` and Eq. (6) still moves it, to `r^2 L`.
- **Exploration has one move.** Sec. 3.7 (p. 1923) says each group has two strategies. For exploration only one is given, unless mutation counts as the second.

### 2.4 Not described at all

- What happens to a position outside the bounds. It matters because `r` has no upper limit.
- How `x` is drawn, and whether it is in degrees or radians. "180" suggests degrees.
- Whether `r`, `h`, `x` and `z` are one number per individual or one per dimension. The arrows over `r1`, `r2`, `r3` and `k` suggest vectors; `r`, `h` and `z` have none.
- Whether `r` in Eqs. (6), (8) and (10) is a new draw each time. In Algorithm 1 it is computed only in the exploration loop (line 9).
- How the group sizes change between 70/30 and 30/70, and how they are rounded.
- Whether a new position replaces a better old one. Elitism protects only the best solution.
- What the mutation probability of 0.5 applies to.
- Whether the mutated position replaces the selected candidate even if it is worse.
- The penalty coefficient for the constrained problem, Eq. (12), p. 1927.

## 3. Formulas that depend on where zero is

**Yes: all four position updates do.** A search that does not depend on the origin behaves the same if the whole problem is moved. The test: move every position by a vector `c`, so `S = U + c`, and see whether `c` disappears from the formula for `U(t+1)`. All products are per dimension.

| Move | In terms of the shifted position `U` | Left over |
|---|---|---|
| Exploration, Eqs. (4)-(5) | `U(t+1) = U + r1 (2 r2 - 1) (U + c - 1)` | `r1 (2 r2 - 1) c` |
| To the best solution, Eqs. (6)-(7) | `U(t+1) = r^2 (U + r3 (U_L - U)) + (r^2 - 1) c` | `(r^2 - 1) c` |
| Around the best solution, Eqs. (8)-(9) | `U(t+1) = r (U* + k) + (r - 1) c` | `(r - 1) c` |
| Mutation, Eq. (10) | `U(t+1) = k z^2 - r - c` | `-c` |

The only part that passes the test is `D = r3 (L - S)` in Eq. (7), a difference between two positions.

**What each one means:**

- **Exploration is centred on the point (1, ..., 1).** Rewriting Eqs. (4)-(5) gives

  `S(t+1) - 1 = (S(t) - 1) (1 + r1 (2 r2 - 1))`

  The distance to 1 is multiplied by a random number, separately per dimension if `r1` and `r2` are vectors. An individual at 1 never moves; one far from 1 makes large steps.
- **The move to the best solution scales around the origin.** Eq. (6) equals `r^2 ((1 - r3) S + r3 L)`: a mix of the individual and the best solution, then multiplied by `r^2`. `r^2` is below 1 in 69% of draws and its median is 0.28 (*computed here*, assumptions as in section 1). *Inference:* this helps when the optimum is at the origin. When it is elsewhere, the same factor pushes individuals away from it, even after all of them have found it.
- **The search around the best solution scales around the origin too.** It is close to `S*` only when `r` is close to 1. For `S*` far from zero, the new point is spread along the line through the origin and `S* + k`.
- **Mutation ignores the individual, the best solution and the bounds.** It returns a number built from `k`, `z` and `r`. Its typical size is around 1, whether the range is [-1.28, 1.28] or [-100, 100].

**The size of the range matters too.** The constant 1 in Eq. (4), and `k` in Eqs. (8) and (10), are never multiplied by the width of the search range. The same problem in other units gives a different search.

**A second special place: the diagonal.** *Inference:* if `z`, `h` and `x` are single numbers, as their notation suggests, Eq. (10) gives every dimension the same value. Mutation then searches only the line where all coordinates are equal, which is one-dimensional however many dimensions there are. All seven test functions have their optimum on that line (section 5).

**Consequence for our own tests.** Shifting the optimum by the same amount in every dimension is not enough: it stays on the diagonal. The shift should differ per dimension, and should avoid 0 and 1.

## 4. Evaluations per iteration, and what 200, 500 and 30 000 evaluations buy

### Per iteration

Let `n` be the population and `e` the current size of the exploitation group. Algorithm 1 evaluates in two places: both candidates of each exploitation individual (line 20), and the whole population (line 26).

| Reading | Evaluations per iteration | With `n = 30`, first to last iteration |
|---|---|---|
| **Literal**: line 26 evaluates everyone again | `n + 2e` | 48 to 72 |
| **No repeats**: line 26 reuses known values | `n + e`, plus one per mutated solution (at most `n + 2e`) | 39 to 51 without mutation |

In both cases add `n` once for the first population. The paper does not say how it counts.

Assumptions for everything below: `n = 30`; `e` grows linearly from 9 to 21 and is rounded to a whole number; no iteration is started that does not fit in the budget; the "no repeats" rows contain no mutation, so they are the best case.

**The paper's own setting**, 500 iterations: 22 530 evaluations (no repeats) or 30 030 (literal). *Inference:* an algorithm that evaluates each of 30 individuals once per iteration uses about 15 000, so at equal iterations BER gets 1.5 to 2 times as many.

### If the number of iterations is chosen to fit the budget

`N` in Eq. (9) and the group schedule are then stretched over the iterations that really run.

| Budget | Reading | Iterations | Used | First population | Exploration | To the best | Around the best | Repeats |
|---|---|---|---|---|---|---|---|---|
| 200 | no repeats | 3 | 165 | 30 | 45 | 45 | 45 | 0 |
| 200 | literal | 2 | 150 | 30 | 30 | 30 | 30 | 30 |
| 500 | no repeats | 10 | 480 | 30 | 150 | 150 | 150 | 0 |
| 500 | literal | 7 | 450 | 30 | 105 | 105 | 105 | 105 |
| 30 000 | no repeats | 666 | 30 000 | 30 | 9990 | 9990 | 9990 | 0 |
| 30 000 | literal | 499 | 29 970 | 30 | 7485 | 7485 | 7485 | 7485 |

- **200 evaluations: BER barely starts.** The exploitation group jumps from 9 to 15 to 21 (or 9 to 21). If stagnation is judged on completed iterations, mutation can first happen in iteration 3 under the "2 iterations" rule and in iteration 4 under the "three iterations" rule. So it runs in the last iteration at most, or not at all.
- **500 evaluations: every part runs**, but each only for a few steps. Mutation has 4 to 8 iterations in which it is possible.
- **30 000 evaluations: about the paper's own setting** under the literal reading, one iteration short of 500.

### If `N` stays at 500 and the run is cut off

| Budget | Iterations (no repeats / literal) | Exploitation group | Change in `k` from the `2 t^2 / N^2` term |
|---|---|---|---|
| 200 | 4 / 3 | stays at 9 | at most 0.00013 |
| 500 | 12 / 9 | stays at 9 | at most 0.0012 |
| 30 000 | 500 / 499 | 9 to 21 | 2 |

The group first grows, to 10, in iteration 22. With a small budget and the default `N`, neither schedule therefore does anything. With 30 000 evaluations and no repeats, the 500 iterations end at 22 530.

## 5. Test functions, budget and reported numbers

### Protocol

- **Budget:** 30 individuals, 500 iterations, 30 runs, "in all scenarios" (p. 1923). No evaluation count is given for the benchmark functions.
- **Functions:** seven unimodal ones at 30 dimensions (Table 2, p. 1924), and one constrained design problem (pp. 1926-1930). No multimodal and no shifted functions.
- **Competitors:** PSO, WOA, GWO and GA on the functions; PSO, GSA and WOA or GWO on the design problem.
- **Not reported:** settings of the competitors, seeds, results of single runs.

### Functions and results

BER's mean and standard deviation are 0 for all seven (Table 3, pp. 1924-1925).

| Func | Name | Range | Optimum at | At the origin? | Mean: PSO | WOA | GWO | GA |
|---|---|---|---|---|---|---|---|---|
| F1 | Sphere | [-100, 100] | (0, ..., 0) | **Yes** | 0.000136 | 1.41E-30 | 6.59E-28 | 4.6E-172 |
| F2 | Schwefel 2.22 | [-10, 10] | (0, ..., 0) | **Yes** | 0.042144 | 1.06E-21 | 7.18E-17 | 3.44E-90 |
| F3 | Schwefel 1.2 | [-100, 100] | (0, ..., 0) | **Yes** | 70.12562 | 5.39E-07 | 3.29E-06 | 1.7E-127 |
| F4 | Schwefel 2.21 | [-100, 100] | (0, ..., 0) | **Yes** | 1.086481 | 0.072581 | 5.61E-07 | 1.15E-75 |
| F5 | Rosenbrock | [-30, 30] | (1, ..., 1) | No, but at the centre of BER's exploration | 96.71832 | 27.86558 | 26.81258 | 28.37287 |
| F6 | Step | [-100, 100] | (-0.5, ..., -0.5) | No, see below | 0.000102 | 3.116266 | 0.816579 | 3.932626 |
| F7 | Quartic with noise | [-1.28, 1.28] | (0, ..., 0), apart from the noise | **Yes** | 0.122854 | 0.001425 | 0.002213 | 0.022992 |

The function names are the usual ones; the paper prints only formulas. The formulas were evaluated at these points and give 0 (F7 without its noise).

**F6 depends on what the brackets mean.** Table 2 prints `([x_i + 0.5])^2`. With rounding down, every point with all coordinates in [-0.5, 0.5) is optimal, including the origin, and only whole numbers can occur. PSO's mean of 0.000102 is not possible then: the mean of 30 whole numbers is 0 or at least 1/30. Fig. 5(f) (p. 1928) also shows a gradual descent. *Inference:* the function used was `sum (x_i + 0.5)^2`, whose only optimum is at -0.5.

*Inference:* the zeros on F1-F4 and F7 may come from the pull to the origin more than from search ability, and the zero on F5 from the pull to 1. The same warning applied to Komodo Mlipir ([note on the branch `spike/komodo-mlipir`](https://github.com/Raditxt/orange3-zest/blob/spike/komodo-mlipir/docs/research/komodo-mlipir.md#reading-these-numbers-with-care)). The prototype in section 9 supports this for BER as we read it. It did not include F2-F4, F6 and F7.

### The zero on F7 does not fit the function as printed

F7 adds a random number between 0 and 1 to every evaluation. A result of exactly 0, 30 times out of 30, would need that number to be 0 each time. *Computed here:* over 30 030 evaluations the smallest of these random numbers is about 0.00003 on average, even at the exact optimum. Fig. 5(g) shows BER falling below 1E-23. **Unresolved:** either the noise was left out for BER, or it was not drawn as printed.

In Figs. 5(e)-(g), BER is nearly flat until about iteration 390-400 and then drops by 20 or more orders of magnitude, on three different functions. The paper does not comment on this, and nothing in the equations changes at that point.

### The competitors' numbers

**Three of the four columns repeat earlier papers.** The means *and* standard deviations of all seven functions match, digit for digit:

- PSO and WOA: Table 6 (p. 57) of [Mirjalili and Lewis 2016](https://doi.org/10.1016/j.advengsoft.2016.01.008), checked in [this copy](https://math.ucdavis.edu/~saito/data/PSO-ACO/mirjalili-lewis_whale-opt-alg.pdf).
- GWO, and the same PSO numbers: Table 5 of [Mirjalili et al. 2014](https://doi.org/10.1016/j.advengsoft.2013.12.007), checked in the [Griffith University copy](http://hdl.handle.net/10072/66188). That copy is the accepted manuscript; the table is on page 14 of the PDF. The page number in the journal was not checked.

Both papers are in the reference list ([27] and [25], p. 1933). Sec. 4.1 (p. 1923) says that the optimization algorithms were run 30 times for both scenarios. Sec. 4.2.1 (also p. 1923) introduces Table 3 as results achieved by BER and the other algorithms, and names no earlier source. *Inference:* read together, the two passages present the columns as results of the paper's own runs. The source of the GA column was not found.

**Table 3 contradicts the paper's own Fig. 4 and Table 5.** *Inference:* the figure and the ANOVA table come from different runs than Table 3.

| Func | Table 3 | Fig. 4 (p. 1927), read from the plot |
|---|---|---|
| F2, PSO | mean 0.042 | values up to about 20 |
| F3, WOA | mean 5.39E-07 | median about 43 000 |
| F4, WOA | mean 0.073 | median about 57 |
| F6, WOA | mean 3.12 | median about 0.4 |
| F7, PSO | mean 0.12 | median about 3, values up to 19 |

For F3, the between-group sum of squares that follows from Table 3's means is about 1.2E+05 (*computed here*). Table 5 (p. 1926) has 4.25E+10.

**Some standard deviations are impossible.** For 30 values that cannot be negative, the standard deviation is at most 5.48 times the mean. GWO exceeds this on F1, F2, F3, F4 and F7; on F3 the mean is 0.0000033 and the standard deviation 79. The same numbers are in the 2014 paper.

### The significance tests

- **All 28 p-values in Table 4 (p. 1925) are 1.07E-06.** Four algorithms and seven functions with very different means and spreads cannot give the same value in a t-test. From Table 3, WOA on F4 would give `t = 1.0`, a one-tailed p of about 0.16 (*computed here*).
- **The text contradicts the tables.** It says no significant difference was found (p. 1925), while Table 4 has p = 1.07E-06 and Table 5 has P < 0.0001 for all seven functions.
- The significance level is given as 50% (p. 1925). *Inference:* 5% was meant.

### Tension/compression spring design

Minimise the weight `(L + 2) w^2 d` under four constraints, Eq. (13), p. 1929. `L` is the number of coils in [2, 15], `d` the coil diameter in [0.25, 1.3], `w` the wire diameter in [0.05, 2]. The optimum is not at the origin, which lies outside the range. The names differ from Fig. 6, where `d` is the wire and `D` the coil.

Best solutions (Table 6, p. 1929), with the cost recalculated from the printed variables:

| Algorithm | `L` | `d` | `w` | Cost, printed | Cost, *computed here* |
|---|---|---|---|---|---|
| PSO | 11.244543 | 0.357644 | 0.051728 | 0.0126747 | 0.0126748 |
| GSA | 13.525410 | 0.323680 | 0.050276 | 0.0127022 | 0.0127022 |
| WOA | 12.004032 | 0.345215 | 0.051207 | 0.0126763 | 0.0126766 |
| **BER** | 11.959019 | 0.345804 | 0.051231 | 0.0126695 | 0.0126692 |

- **The costs are correct** to within rounding of the printed variables. BER's point breaks constraint `c2` by 0.000015, which rounding can also explain.
- **The best known cost here is 0.0126652**, at `L = 11.2890`, `d = 0.35672`, `w = 0.051689` (*computed here*: SLSQP from 60 starting points, constraints met to 1E-9). BER is 0.03% above it, PSO 0.07%.

Statistics (Tables 7 and 8, p. 1930) do not agree with each other:

| | Table 7 | Table 8 |
|---|---|---|
| BER average | 0.0134 | 0.01267 |
| BER standard deviation | 0.0013 | 0.0000394 |
| Number of runs | not stated (30 on p. 1923) | 20 |
| Third competitor | WOA | GWO |

- **Table 7 does not show BER as the best.** WOA has the same average (0.0134), a smaller standard deviation (0.0006 against 0.0013) and a lower best cost (0.012668 against 0.012669). That best cost also differs from WOA's 0.0126763 in Table 6.
- **BER's 2460 evaluations do not fit the stated setup.** 30 individuals and 500 iterations need at least 15 000. **Unresolved:** a shorter run, or a count up to the best solution.
- PSO, GSA and WOA in Table 6 match Table 8 (p. 59) of the 2016 WOA paper. In Table 7, PSO and GSA match its Table 9, but WOA does not: that table has an average of 0.0127, a deviation of 0.0003 and 4410 evaluations, against 0.0134, 0.0006 and 3600 here.
- **The t-test in Table 8 says nothing about which algorithm is better.** It tests whether each algorithm's mean cost differs from 0. A spring's weight always does.

## 6. Paper versus the authors' code

**No comparison is possible: no public code by the authors was found.** There is therefore also no code licence to check. The paper itself is CC BY 4.0 (p. 1917), which covers its text, formulas and pseudocode. It does not mention code anywhere.

Searched on 29 Dec 2026:

| Place | Result |
|---|---|
| The paper, all 18 pages | No link, repository or code statement |
| [Code page of co-author N. Khodadadi](https://nimakhodadadi.com/algorithms-%2B-codes) | **Lists BER, but links only to the paper.** Many other algorithms on the page have a "Download code" link |
| [Project page of co-author S. Mirjalili](https://seyedalimirjalili.com/projects) | BER is not listed |
| GitHub, repository and code search | Only citations of the paper, no implementation |
| Zenodo | No code by these authors. A [record](https://zenodo.org/records/10427622) with BER in its title is by someone else, about scene image classification; its files were not opened |
| MathWorks File Exchange, through a web search | BER not found, although other algorithms co-authored by El-kenawy are there |
| MathWorks File Exchange, [its own search](https://www.mathworks.com/matlabcentral/fileexchange/?q=biruni) | **BER not found**, search term "biruni", 29 Dec 2026. The one result is an unrelated calendar converter |

So "not found" is not proof that no code exists. The remaining option is asking the corresponding author (address on p. 1917).

### Do later papers by the same group settle the gaps?

Partly. Two later papers with overlapping authors restate the algorithm: Ibrahim et al., [Energies 16 (2023) 1185](https://doi.org/10.3390/en16031185), and Khafaga et al., [Diagnostics 12 (2022) 2892](https://doi.org/10.3390/diagnostics12112892). Their web versions were read for these points only. A third source, an encyclopedia chapter from December 2026, is compared in section 10.

| Point | Later papers |
|---|---|
| First term of `k` | 1, as in Algorithm 1 and not Eq. (9) (Energies Eq. (4), Diagnostics Eq. (3)) |
| When to mutate | best fitness unchanged for two iterations, as in Algorithm 1 |
| What line 20 compares | the results of the two exploitation moves, as inferred in 2.2 |
| Factor in the move to the best solution | `r3`, as in Eq. (7) and not Algorithm 1 |
| `- 1` in Eq. (4) | printed again, so it is not a one-off misprint; still not explained |
| `K` "decreases from 2 to 0" | repeated in Diagnostics, next to a formula that increases |

*Inference:* these are the best available guide to what the authors meant, but they are restatements, not code. The gaps in 2.4 were not checked in them one by one.

A binary version, bABER ([Scientific Reports, 2025](https://doi.org/10.1038/s41598-025-92187-2)), offers its data on request and has no code statement. It is described in [al-biruni-feature-selection.md](al-biruni-feature-selection.md).

### A retracted application, not used as a source

A 2023 article that applied BER to electric vehicle data ([doi:10.3389/fenrg.2023.1221032](https://doi.org/10.3389/fenrg.2023.1221032)) was retracted by the publisher on 19 Dec 2025 ([notice](https://doi.org/10.3389/fenrg.2025.1764778)). Reasons given in the notice: concerns about the peer review process and the content of the article, after which the publisher no longer has confidence in the findings. The notice names no specific error, and says that the investigation could not determine whether authors, editors or reviewers knew of or took part in misconduct. **This note does not use the article as a source, and draws no conclusion about BER from the retraction.**

## 7. Questions to settle before writing code

For the prototype, these are settled in section 8.

1. **Which variant?** Each row of 2.1 and each gap in 2.4 needs a decision, listed as a deviation or a choice. There is no official code to fall back on (section 6). Most important: `k` with `z` or with 1 (later papers use 1), scalar or per-dimension random numbers, and how bounds are handled.
2. **Keep the dependence on the origin?** Following the paper keeps it. Removing it gives a different algorithm, which should not be called BER without saying so.
3. **How are evaluations counted?** With our own counter, equal for all methods. The choice between "literal" and "no repeats" changes the number of iterations by up to half.
4. **What counts as a match?** Table 3's zeros are reachable through the pull to 0 and 1, so matching them proves little. A shifted optimum, with a different shift per dimension, and random search with the same budget are the informative tests.

## 8. Prototype: choices, hypotheses and verdict rules

29 Dec 2026. Written and committed before any run. The choices were approved by Raditya.

**Question.** Is BER better than random search when the optimum is shifted?

**Scope of the answer.** The paper does not define one algorithm (section 2). The results describe **BER as we read it**, under the choices below, and not BER in general.

### Two versions

| | BER-A (main) | BER-B (comparison) |
|---|---|---|
| Follows, where the two disagree | Algorithm 1 | the text |
| First term of `k` | 1 | `z`, random in [0, 1], Eq. (9) |
| Mutation | when the best fitness did not change in the last 2 iterations | the same, 3 iterations |

Everything else is the same in both.

### Choices approved at the start

| Point | Choice |
|---|---|
| `x` in Eq. (3) | uniform on (0, 180] degrees |
| `h` in Eq. (3) | uniform on [0, 2] |
| `r1`, `r2`, `r3` | drawn separately for each dimension |
| Mutation, Eq. (10) | one number for all dimensions, as printed |
| Positions outside the bounds | moved to the nearest bound (clipped) |
| Population | 30 |
| Number of iterations `N` | calculated from the evaluation budget |

### Five ambiguities, settled before writing code

| | Ambiguity | Choice | Rejected alternative |
|---|---|---|---|
| 1 | Line 26 evaluates everyone, including positions whose fitness is already known | **Not evaluated again.** A mutated position costs one extra evaluation | Literal reading: about a quarter of the budget would go to repeats when nothing mutates |
| 2 | Does a new position replace a better old one? | **Always**, as printed in Algorithm 1. The best solution is stored separately | Replace only if better. Probably stronger, but the paper does not state it |
| 3 | The mutation probability of 0.5 (Table 1) is not used in any formula | **Not used**, in either version. While the search stagnates, every member of the exploitation group is mutated in every iteration | Mutate each member with probability 0.5 |
| 4 | What has to stagnate for 3 iterations in BER-B? The text names "a solution" twice and the algorithm's performance once | **The best fitness**, as in BER-A, so that A and B differ in two points only | A counter per individual. Closer to most of the text, but a third difference |
| 5 | `r` in Eqs. (6) and (8): one number or one per dimension, shared or new? | **One number per individual, drawn again for each formula** | One per dimension, or one `r` shared by all formulas |

**What Eq. (6) prints.** Checked on an enlarged page image before writing code: `r` **squared**, without a vector arrow, not `r` with index 2 (Eq. (6), p. 1921). Algorithm 1 prints the same in line 16 (p. 1922). The factors that are vectors, such as `r3` in Eq. (7), do have an arrow. Choice 5 therefore applies, with `r` squared.

### Smaller assumptions

- The exploitation group grows linearly from 9 to 21 individuals, rounded to a whole number, and the individuals are shuffled after each iteration. Algorithm 1 shows neither, so the text is followed in both versions.
- `S*` and `L` are the same point: the best one found up to the end of the previous iteration.
- Line 20 compares `S1` with `S2` and keeps the better one.
- `r2` in line 15 and `r3` in Eq. (7) are the same thing here: a new random vector from Eq. (3).
- In BER-B, the `z` in `k` is the same number as the `z` in Eq. (10), one per individual and iteration.
- "Did not change" means exactly equal.
- `N` is the smallest number of iterations that uses up the budget without mutation: 4, 11 and 666 for 200, 500 and 30 000 evaluations. The last iteration stops at the exact budget. With mutation, a run stops before it reaches `N`; at worst in iteration 523 of 666.
- Within an iteration, the exploration group is evaluated first, then all `S1`, all `S2` and the mutated positions. This only matters where the budget cuts an iteration off.

### Setup

| Item | Value |
|---|---|
| Functions and ranges | Sphere [-100, 100], Rosenbrock [-30, 30] (both as in Table 2), Rastrigin [-5.12, 5.12], Ackley [-32, 32] (usual ranges, not in the paper) |
| Optimum | original, and shifted |
| Dimensions | 2 and 30 |
| Budgets | 200, 500 and 30 000 evaluations |
| Seeds | 0 to 29. No seeds are added after results are visible |
| Baseline | random search: uniform points in the range, exactly the same number of evaluations |
| Error | best objective value found; the minimum is 0 everywhere. Errors below 1e-8 count as 1e-8 (solved) |

This gives 24 cases with the original optimum and 24 with a shifted one. With the same seed, all methods start from the same 30 points.

**Shift.** Each coordinate of the shifted optimum is a fixed fraction of the half-width of the range, `SHIFT` in the script: the 30 values 0.40, 0.41, ..., 0.69 in a mixed order with alternating signs, starting 0.45, -0.65. All coordinates differ. Each is at least 0.40 half-widths away from 0 and at least 0.31 away from the bounds. The alternating signs keep the point away from the diagonal.

**Recorded per run:** error, evaluations, evaluations whose position had to be clipped, iterations started and completed, and evaluations spent on mutation.

### Verdict per case

For each seed, take the ratio of the errors, random search divided by BER. Above 1 means that BER is better. The interval is the 95.7% confidence interval of the median ratio over 30 seeds: the 10th smallest and 10th largest ratio, which needs no assumption about the distribution.

| Verdict for BER | Condition |
|---|---|
| Win | the whole interval is above 1.10 |
| Loss | the whole interval is below 1 / 1.10 |
| Tie | the whole interval lies between 1 / 1.10 and 1.10 |
| Unclear | anything else |

A difference of less than 10% in the error is treated as no difference that matters.

### Hypotheses

| | Hypothesis | PASS if |
|---|---|---|
| H0 | Sanity: with the original optimum, BER-A is better than random search, as the paper suggests | at least 18 of 24 wins. If H0 fails, the prototype is suspect |
| **H1** | **With a shifted optimum, BER-A is better than random search** | at least 18 of 24 wins and no loss |
| H2 | BER-A gets worse when the optimum is shifted | its median error is at least 10 times larger in at least 18 of 24 cases |
| H3 | The conclusion does not depend on the version | BER-A and BER-B have the same verdict in at least 18 of the 24 shifted cases |

**Answer to the question**, from the 24 shifted cases of BER-A:

| Answer | Condition |
|---|---|
| Better | H1 passes |
| Worse | at least 12 losses |
| No general advantage | everything else, with the cases where it wins or loses listed |

Any outcome is reported as it is. Analyses added after the results are marked *post hoc*.

## 9. Prototype results

29 Dec 2026. Script: `experiments/ber_prototype.py`, Python 3.12.12, NumPy 2.1.3. Raw data: `experiments/results/ber_raw.csv` (4320 runs). The rules of section 8 were not changed. A second run gave an identical file.

**Answer: no general advantage.** With a shifted optimum, BER as we read it does not beat random search in general:

- **2 dimensions:** it never wins. 10 losses and 2 unclear out of 12. More budget does not help: at 30 000 evaluations it loses on all four functions, with errors about 3 to 10 times larger.
- **30 dimensions:** it never loses. 5 wins, 4 ties and 3 unclear out of 12. The wins are on Sphere (200 and 500) and Rosenbrock (all budgets).
- **With the original optimum it wins all 24 cases**, usually by many orders of magnitude. The paper's setting shows only this side.

This says nothing about the authors' own implementation, which is not available.

| | Measured | Result |
|---|---|---|
| H0, sanity | 24 of 24 wins with the original optimum | PASS |
| **H1, better with a shifted optimum** | **5 of 24 wins, 10 losses** | **FAIL** |
| H2, worse when shifted | median error at least 10 times larger in 24 of 24 cases | PASS |
| H3, same conclusion for A and B | same verdict in 18 of 24 cases, just enough | PASS |

| Verdicts (24 cases each) | Win | Tie | Unclear | Loss |
|---|---|---|---|---|
| Original, BER-A | 24 | 0 | 0 | 0 |
| Original, BER-B | 24 | 0 | 0 | 0 |
| **Shifted, BER-A** | **5** | **4** | **5** | **10** |
| Shifted, BER-B | 5 | 4 | 9 | 6 |

BER-B wins the same 5 cases, so the answer would not change. The six differences are all in 2 dimensions: five losses of BER-A are unclear for BER-B, and one unclear case is a loss.

**Checks before the run**, on seeds outside the evidence: formulas against values worked out by hand, a value below 1e-12 at every optimum, all evaluated positions inside the bounds, exactly the budget used (counted separately from the script's own counter), and the same seed giving the same result.

### Shifted optimum

Ratio = error of random search divided by error of BER, so above 1 is good for BER. Medians are errors.

| Function | Dim | Budget | Median random | Median A | Median B | A: ratio [interval] | A | B: ratio [interval] | B |
|---|---|---|---|---|---|---|---|---|---|
| Sphere | 2 | 200 | 42.4 | 124 | 120 | 0.507 [0.295, 0.83] | loss | 0.612 [0.34, 1] | unclear |
| Sphere | 2 | 500 | 14.2 | 62.1 | 97.4 | 0.281 [0.0914, 0.692] | loss | 0.213 [0.11, 0.383] | loss |
| Sphere | 2 | 30000 | 0.301 | 2.54 | 0.868 | 0.196 [0.0702, 0.276] | loss | 0.349 [0.135, 1.18] | unclear |
| Sphere | 30 | 200 | 9.74e+04 | 8.06e+04 | 8.02e+04 | 1.21 [1.12, 1.35] | win | 1.21 [1.13, 1.36] | win |
| Sphere | 30 | 500 | 9.15e+04 | 7.65e+04 | 7.52e+04 | 1.2 [1.16, 1.29] | win | 1.23 [1.18, 1.31] | win |
| Sphere | 30 | 30000 | 5.88e+04 | 6.43e+04 | 6.15e+04 | 0.928 [0.861, 1.03] | unclear | 0.917 [0.873, 1] | unclear |
| Rosenbrock | 2 | 200 | 36.2 | 242 | 183 | 0.235 [0.0944, 0.558] | loss | 0.278 [0.116, 1] | unclear |
| Rosenbrock | 2 | 500 | 18 | 55.2 | 55.3 | 0.387 [0.259, 0.551] | loss | 0.438 [0.152, 1] | unclear |
| Rosenbrock | 2 | 30000 | 0.333 | 2.89 | 2.42 | 0.0958 [0.0529, 0.17] | loss | 0.126 [0.0507, 0.202] | loss |
| Rosenbrock | 30 | 200 | 6.86e+08 | 2.14e+08 | 2.12e+08 | 3.11 [2.66, 3.64] | win | 3.13 [2.68, 3.67] | win |
| Rosenbrock | 30 | 500 | 5.48e+08 | 2.05e+08 | 1.99e+08 | 2.63 [2.35, 2.99] | win | 2.72 [2.53, 3.06] | win |
| Rosenbrock | 30 | 30000 | 2.38e+08 | 1.5e+08 | 1.43e+08 | 1.66 [1.4, 1.86] | win | 1.68 [1.41, 1.91] | win |
| Rastrigin | 2 | 200 | 3.68 | 6.9 | 6.05 | 0.599 [0.478, 1] | unclear | 0.674 [0.478, 1] | unclear |
| Rastrigin | 2 | 500 | 2.11 | 5.83 | 4.2 | 0.419 [0.331, 0.629] | loss | 0.565 [0.428, 0.778] | loss |
| Rastrigin | 2 | 30000 | 0.156 | 1.12 | 1.13 | 0.106 [0.0679, 0.326] | loss | 0.128 [0.0722, 0.356] | loss |
| Rastrigin | 30 | 200 | 529 | 472 | 473 | 1.12 [1.05, 1.14] | unclear | 1.12 [1.06, 1.14] | unclear |
| Rastrigin | 30 | 500 | 512 | 475 | 463 | 1.07 [1.04, 1.11] | unclear | 1.09 [1.04, 1.12] | unclear |
| Rastrigin | 30 | 30000 | 418 | 410 | 411 | 1.02 [0.987, 1.05] | tie | 1.02 [0.982, 1.05] | tie |
| Ackley | 2 | 200 | 6.39 | 9.86 | 9.7 | 0.744 [0.641, 0.905] | loss | 0.731 [0.645, 0.95] | unclear |
| Ackley | 2 | 500 | 4.52 | 7.08 | 7.49 | 0.62 [0.477, 0.954] | unclear | 0.629 [0.546, 0.886] | loss |
| Ackley | 2 | 30000 | 1.15 | 3.76 | 2.83 | 0.302 [0.198, 0.431] | loss | 0.367 [0.245, 0.475] | loss |
| Ackley | 30 | 200 | 21.1 | 20.8 | 20.8 | 1.01 [1.01, 1.01] | tie | 1.01 [1.01, 1.01] | tie |
| Ackley | 30 | 500 | 21 | 20.8 | 20.8 | 1.01 [1.01, 1.01] | tie | 1.01 [1.01, 1.01] | tie |
| Ackley | 30 | 30000 | 20.4 | 20.5 | 20.5 | 1 [0.994, 1] | tie | 1 [0.996, 1] | tie |

### Original optimum

| Function | Dim | Budget | Median random | Median A | Median B | A: ratio [interval] | A | B: ratio [interval] | B |
|---|---|---|---|---|---|---|---|---|---|
| Sphere | 2 | 200 | 47 | 2.1e-10 | 6.99e-11 | 3.94e+09 [1.99e+09, 5.71e+09] | win | 3.59e+09 [1.99e+09, 6.12e+09] | win |
| Sphere | 2 | 500 | 27.5 | 4.58e-13 | 1.71e-14 | 2.47e+09 [1.11e+09, 4e+09] | win | 2.47e+09 [1.11e+09, 4e+09] | win |
| Sphere | 2 | 30000 | 0.234 | 2.65e-18 | 1.21e-18 | 2.34e+07 [1.36e+07, 3.78e+07] | win | 2.34e+07 [1.36e+07, 3.78e+07] | win |
| Sphere | 30 | 200 | 5.72e+04 | 3.86e-07 | 4.69e-07 | 1.31e+11 [2.27e+09, 4.01e+12] | win | 1.32e+11 [2.48e+09, 4.3e+12] | win |
| Sphere | 30 | 500 | 5.4e+04 | 3.97e-08 | 1.35e-08 | 1.49e+12 [1.44e+11, 4.51e+12] | win | 3.6e+12 [4.07e+11, 4.94e+12] | win |
| Sphere | 30 | 30000 | 4.18e+04 | 2.29e-14 | 9.5e-15 | 4.18e+12 [3.98e+12, 4.34e+12] | win | 4.18e+12 [3.98e+12, 4.34e+12] | win |
| Rosenbrock | 2 | 200 | 83.3 | 0.567 | 0.472 | 158 [56.8, 530] | win | 136 [65.1, 530] | win |
| Rosenbrock | 2 | 500 | 14 | 0.0476 | 0.0497 | 253 [85.1, 3.9e+03] | win | 311 [171, 1.29e+03] | win |
| Rosenbrock | 2 | 30000 | 0.295 | 2.4e-07 | 6.19e-07 | 1.5e+06 [2.37e+05, 5.76e+06] | win | 2.89e+05 [1.13e+05, 1.19e+06] | win |
| Rosenbrock | 30 | 200 | 1.76e+08 | 26.5 | 28.9 | 8.65e+06 [6.78e+06, 1.84e+07] | win | 6.72e+06 [5.58e+06, 7.57e+06] | win |
| Rosenbrock | 30 | 500 | 1.56e+08 | 1.81 | 1.78 | 8.44e+07 [6.29e+07, 2.24e+08] | win | 8.22e+07 [3.07e+07, 1.64e+08] | win |
| Rosenbrock | 30 | 30000 | 1.01e+08 | 6.77e-05 | 1.7e-05 | 1.52e+12 [6.28e+11, 4.5e+12] | win | 6.26e+12 [6.71e+11, 1.25e+13] | win |
| Rastrigin | 2 | 200 | 4.66 | 1.11e-08 | 8.47e-09 | 1.88e+08 [2.51e+07, 4.51e+08] | win | 1.54e+08 [2.51e+07, 4.08e+08] | win |
| Rastrigin | 2 | 500 | 2.43 | 6.64e-10 | 1.68e-12 | 1.72e+08 [9.29e+07, 2.48e+08] | win | 2.4e+08 [1.55e+08, 2.84e+08] | win |
| Rastrigin | 2 | 30000 | 0.122 | 1.78e-15 | 8.88e-16 | 1.22e+07 [7.08e+06, 1.96e+07] | win | 1.22e+07 [7.08e+06, 1.96e+07] | win |
| Rastrigin | 30 | 200 | 405 | 7.24e-06 | 7.84e-06 | 5.77e+07 [1.25e+06, 4.81e+08] | win | 5.2e+07 [1.25e+06, 5.69e+08] | win |
| Rastrigin | 30 | 500 | 395 | 5.04e-06 | 5.58e-07 | 7.9e+07 [2.38e+07, 2.43e+09] | win | 8.18e+08 [1.8e+07, 7.94e+09] | win |
| Rastrigin | 30 | 30000 | 339 | 1.42e-12 | 2.67e-13 | 3.39e+10 [3.32e+10, 3.43e+10] | win | 3.39e+10 [3.32e+10, 3.43e+10] | win |
| Ackley | 2 | 200 | 6.9 | 2.82e-05 | 1.8e-05 | 2.23e+05 [5.67e+04, 8.85e+05] | win | 3.92e+05 [7.95e+04, 1.11e+06] | win |
| Ackley | 2 | 500 | 5.96 | 1.95e-06 | 3.86e-07 | 2.61e+06 [2.13e+05, 8.13e+06] | win | 1.8e+07 [5.08e+06, 4.55e+07] | win |
| Ackley | 2 | 30000 | 0.968 | 3.5e-09 | 3.98e-09 | 7.25e+07 [4.89e+07, 1.17e+08] | win | 5.88e+07 [3.57e+07, 9.16e+07] | win |
| Ackley | 30 | 200 | 20.4 | 0.000377 | 0.000332 | 5.33e+04 [6.22e+03, 1.8e+05] | win | 6.09e+04 [7.15e+03, 2.21e+05] | win |
| Ackley | 30 | 500 | 20.3 | 9.21e-05 | 8.79e-05 | 2.22e+05 [5.77e+04, 8.66e+05] | win | 2.32e+05 [7.01e+04, 9.64e+05] | win |
| Ackley | 30 | 30000 | 19.7 | 1.17e-07 | 6.73e-08 | 1.69e+08 [1e+08, 6.97e+08] | win | 3.24e+08 [9.16e+07, 8.18e+08] | win |

Ratios use errors cut off at 1e-8, the medians do not. For Rosenbrock the original optimum is at (1, ..., 1).

### Clipping, mutation and iterations

Each number is the median over the four functions and 30 seeds, BER-A / BER-B. "Clipped" is the share of evaluations where at least one coordinate had to be moved to a bound.

| Optimum | Dim | Budget | Clipped % (A / B) | Mutation % (A / B) | Iterations completed (A / B) |
|---|---|---|---|---|---|
| shifted | 2 | 200 | 39.2 / 40 | 8.5 / 0 | 3 / 3 |
| shifted | 2 | 500 | 38.1 / 39.4 | 14.8 / 10.4 | 9 / 9 |
| shifted | 2 | 30000 | 32.7 / 33 | 23.6 / 23.4 | 523 / 524 |
| shifted | 30 | 200 | 61.2 / 60.8 | 0 / 0 | 3 / 3 |
| shifted | 30 | 500 | 59.9 / 61.4 | 10.4 / 5.8 | 9 / 9 |
| shifted | 30 | 30000 | 55.9 / 56 | 23.4 / 23.2 | 524 / 525 |
| original | 2 | 200 | 33 / 32.2 | 0 / 0 | 3 / 3 |
| original | 2 | 500 | 30.7 / 31 | 6.2 / 3.1 | 9 / 10 |
| original | 2 | 30000 | 26.6 / 26.4 | 23.4 / 23.3 | 524 / 525 |
| original | 30 | 200 | 57.5 / 56.5 | 0 / 0 | 3 / 3 |
| original | 30 | 500 | 55.7 / 55.6 | 7.2 / 5.2 | 9 / 9 |
| original | 30 | 30000 | 49.7 / 49.4 | 23.4 / 23.2 | 524 / 525 |

- **Clipping is common:** 20% to 71% of the evaluations in a run. The large values of `r` throw positions out of the range. Another way of handling bounds could therefore give other results. This was not tested.
- **At 30 000 evaluations the search stagnates almost all the time.** Mutation is active in nearly every iteration and takes 22% to 24% of the budget. Runs complete 522 to 531 of the 666 planned iterations and stop during the next one, so the group sizes and `k` never reach their final values.
- **At 200 evaluations mutation depends on the version and the case.** All runs complete 3 iterations and stop during the 4th. BER-A mutates in 75 of 120 runs with the shifted optimum in 2 dimensions, in 1 of 120 in 30 dimensions, and in none with the original optimum. Where it happens, it is in iteration 3 only and takes 17 evaluations (8.5%). BER-B never mutates.
- **Stagnation is counted over completed iterations.** The mutation rule of section 8 is checked during iteration `t`. It compares the best fitness after iteration `t - 1` with the one after iteration `t - 3` (BER-A) or `t - 4` (BER-B), where iteration 0 is the first population. An improvement found earlier in iteration `t` itself does not count yet.

### Post hoc: do the wins in 30 dimensions come from searching?

**Added after the results were known.** No hypothesis; the verdict words use the same rule but are only descriptive. Run with `--post-hoc`.

In 30 dimensions, a point near the centre of the range can have a smaller error than a typical random point, even if the optimum is far from both. On Sphere this holds for any optimum inside the range. An algorithm can gain from that without finding anything. Two baselines that ignore the objective test this: the centre itself (one evaluation), and random search in the inner half of the range with the same budget. In both 2 and 30 dimensions, random points in that inner half cannot reach the shifted optimum: 1 of its 2 and 19 of its 30 coordinates lie outside.

| Function | Dim | Budget | Centre, 1 evaluation | Median inner half | Median A | Centre / A [interval] | A | Inner half / A [interval] | A |
|---|---|---|---|---|---|---|---|---|---|
| Sphere | 30 | 200 | 9.14e+04 | 7.1e+04 | 8.06e+04 | 1.13 [1.08, 1.23] | unclear | 0.907 [0.849, 0.983] | unclear |
| Sphere | 30 | 500 | 9.14e+04 | 6.76e+04 | 7.65e+04 | 1.19 [1.16, 1.27] | win | 0.906 [0.837, 0.977] | unclear |
| Sphere | 30 | 30000 | 9.14e+04 | 5.11e+04 | 6.43e+04 | 1.42 [1.39, 1.5] | win | 0.807 [0.764, 0.859] | loss |
| Rosenbrock | 30 | 200 | 2.44e+08 | 2.68e+08 | 2.14e+08 | 1.14 [1.09, 1.19] | unclear | 1.23 [1.15, 1.34] | win |
| Rosenbrock | 30 | 500 | 2.44e+08 | 2.35e+08 | 2.05e+08 | 1.19 [1.17, 1.22] | win | 1.16 [1.12, 1.25] | win |
| Rosenbrock | 30 | 30000 | 2.44e+08 | 1.39e+08 | 1.5e+08 | 1.63 [1.57, 1.72] | win | 0.936 [0.912, 1.02] | tie |
| Rastrigin | 30 | 200 | 555 | 450 | 472 | 1.18 [1.15, 1.2] | win | 0.949 [0.909, 0.971] | tie |
| Rastrigin | 30 | 500 | 555 | 429 | 475 | 1.17 [1.15, 1.19] | win | 0.903 [0.879, 0.927] | unclear |
| Rastrigin | 30 | 30000 | 555 | 370 | 410 | 1.35 [1.33, 1.37] | win | 0.907 [0.876, 0.915] | unclear |
| Ackley | 30 | 200 | 21.1 | 20.7 | 20.8 | 1.01 [1.01, 1.02] | tie | 0.995 [0.994, 0.998] | tie |
| Ackley | 30 | 500 | 21.1 | 20.7 | 20.8 | 1.02 [1.01, 1.02] | tie | 0.995 [0.992, 0.997] | tie |
| Ackley | 30 | 30000 | 21.1 | 20.2 | 20.5 | 1.03 [1.03, 1.03] | tie | 0.984 [0.983, 0.99] | tie |

- **On Sphere, the wins are no better than random points in the inner half.** Those have the lower median error at every budget, and at 30 000 evaluations BER-A clearly loses to them. BER-A does beat the centre itself at 500 and 30 000 evaluations, by a factor of 1.19 and 1.42; at 200 the verdict is unclear.
- **On Rosenbrock, part of the win remains.** BER-A beats the inner half at 200 and 500 evaluations by a factor of about 1.2, and ties at 30 000.
- *Inference:* most of BER-A's advantage in 30 dimensions comes from where its points lie, not from learning where the optimum is. The errors support this: on shifted Sphere, 30 000 evaluations lower its median only from 8.06e+04 to 6.43e+04.

**The same comparison in 2 dimensions:**

| Function | Dim | Budget | Centre, 1 evaluation | Median inner half | Median A | Centre / A [interval] | A | Inner half / A [interval] | A |
|---|---|---|---|---|---|---|---|---|---|
| Sphere | 2 | 200 | 6.25e+03 | 325 | 124 | 51 [39.7, 89.4] | win | 2.46 [1.81, 5.14] | win |
| Sphere | 2 | 500 | 6.25e+03 | 271 | 62.1 | 101 [43.5, 203] | win | 4.96 [2.14, 8.95] | win |
| Sphere | 2 | 30000 | 6.25e+03 | 227 | 2.54 | 2.48e+03 [1.5e+03, 7.32e+03] | win | 89.5 [54.1, 268] | win |
| Rosenbrock | 2 | 200 | 1.84e+06 | 33.9 | 242 | 7.66e+03 [2.14e+03, 3.58e+04] | win | 0.331 [0.0414, 0.78] | loss |
| Rosenbrock | 2 | 500 | 1.84e+06 | 20.6 | 55.2 | 3.37e+04 [2.52e+04, 5.82e+04] | win | 0.531 [0.257, 0.802] | loss |
| Rosenbrock | 2 | 30000 | 1.84e+06 | 3.08 | 2.89 | 6.39e+05 [3.32e+05, 8.91e+05] | win | 1.54 [0.799, 1.87] | unclear |
| Rastrigin | 2 | 200 | 44.4 | 4.15 | 6.9 | 6.44 [5.07, 16.5] | win | 0.597 [0.432, 1.02] | unclear |
| Rastrigin | 2 | 500 | 44.4 | 2.56 | 5.83 | 7.64 [6.12, 11.4] | win | 0.544 [0.364, 0.756] | loss |
| Rastrigin | 2 | 30000 | 44.4 | 1.02 | 1.12 | 39.5 [33.1, 42.4] | win | 0.94 [0.797, 0.982] | unclear |
| Ackley | 2 | 200 | 21.4 | 12.6 | 9.86 | 2.17 [2.02, 2.73] | win | 1.31 [1.11, 1.54] | win |
| Ackley | 2 | 500 | 21.4 | 11.8 | 7.08 | 3.03 [2.17, 3.84] | win | 1.58 [1.21, 2.18] | win |
| Ackley | 2 | 30000 | 21.4 | 10.3 | 3.76 | 5.69 [5.06, 6.23] | win | 2.76 [2.44, 2.97] | win |

- **Against the inner half, BER-A wins 6, loses 3 and is unclear in 3 cases.** The wins are on Sphere and Ackley at all budgets, the losses on Rosenbrock (200 and 500) and Rastrigin (500). It beats the centre in all 12.
- **These wins do not make BER-A better than random search.** Over the full range, which does contain the optimum, random search is never beaten in 2 dimensions (10 losses, 2 unclear).
- **The inner half has a lowest possible error.** On Sphere in 2 dimensions it is 225 (*computed here*), and at 30 000 evaluations its median is already 227. More budget cannot help it there, while BER-A can go lower.

### Limits

- **It tests our reading.** Five ambiguities were settled by choice (section 8). In particular, keeping a new position only if it is better was rejected because the paper does not state it, and might do better.
- **One shift.** All seeds use the same shifted optimum. Other shifts were not tried.
- **Four functions**, two of them not in the paper, and 24 verdicts per version without a correction for multiple comparisons. With this many cases, one or two could be off by chance; 5 wins against the required 18 is not such a case.
- **Random search is a low bar.** Beating it would not have shown that BER is competitive with other optimizers.

## 10. The 2026 encyclopedia chapter

**Source.** N. Khodadadi, E.-S. M. El-kenawy, M. M. Eid, D. S. Khafaga, E. Khodadadi, "Al-Biruni Earth Radius (BER) Algorithm", in A. J. Kulkarni et al. (eds.), *Encyclopedia of Engineering Optimization and Heuristics*, Springer, 2026, [doi:10.1007/978-981-96-8165-5_160-1](https://doi.org/10.1007/978-981-96-8165-5_160-1). Khodadadi, El-kenawy and Khafaga are also authors of the 2023 paper. All 9 pages were read as page images. Page numbers below are the chapter's own (p. 1-9) or the paper's (p. 1917-1934).

Read after the results of section 9 were known. Everything in this section is **post hoc**.

The chapter describes BER in words and five unnumbered formulas (pp. 3-5). It has no pseudocode, no parameter table and no code link. It does not list the 2023 paper among its references (p. 9), and does not say that it corrects anything. Where the two differ, it is therefore **Unresolved** which one the authors use.

### Formulas

| Step | Paper 2023 | Chapter 2026 |
|---|---|---|
| Random factor | `r = h cos(x) / (1 - cos(x))`, Eq. (3), p. 1921 | the same (p. 3) |
| Exploration, distance | `D = r1 . (S(t) - 1)`, Eq. (4), p. 1921 | no formula; `D` determines the diameter (p. 4) |
| Exploration, move | `S(t+1) = S(t) + D . (2 r2 - 1)`, Eq. (5), p. 1921 | the same (p. 4) |
| **Move to the best solution** | `S(t+1) = r^2 (S(t) + D)`, `r` **squared**, Eq. (6), p. 1921 | `S(t+1) = r_2 . (S(t) + D)`, `r` with **index 2** (p. 4) |
| Distance to the best solution | `D = r3 (L(t) - S(t))`, Eq. (7), p. 1921 | the same (p. 4) |
| Around the best solution | `S(t+1) = r (S*(t) + k)`, Eq. (8), p. 1921 | no formula in the text. Fig. 1 (p. 4) has `X(t+1) = X_i + r (X_best)` in a box with a garbled label, which may be meant for this step |
| **`k`** | `z + 2 t^2 / N^2`, Eq. (9), p. 1921; `1 + 2 t^2 / N^2`, line 18, p. 1922 | no formula; called a random vector term (p. 5) |
| **Mutation** | `S(t+1) = k * z^2 - h cos(x) / (1 - cos(x))`, Eq. (10), p. 1921 | `S(t+1) = k - z_2 . h . cos(x) / (1 - cos(x))`, `z_2` a random number (p. 5) |

**Fig. 1 (p. 4) prints other formulas than the text of the chapter**, and garbled labels. One of them, `X(t+1) = X_i + (X_best - X_i)`, is simply `X_best`. The flowchart has no loop back. The figure is used below only where it agrees with the text or shows a contradiction.

*Inference:* `r^2` against `r_2` and `z^2` against `z_2` look like the same typesetting confusion between a power and an index, in one source or the other. The paper has the power in both its text and Algorithm 1 (lines 16 and 23, p. 1922).

**What our versions use in Eq. (6).** BER-A and BER-B both use `r` squared, one number per individual, as the 2023 paper prints it (p. 1921). BER-C uses `r_2`, one number per dimension, as in the chapter (p. 4).

### Our choices against the chapter

| Choice (section 8) | Chapter | Verdict |
|---|---|---|
| Eq. (6): `r` squared, one number per individual | `r_2`, the symbol that the chapter describes as made of random vector terms (p. 4) | **Contradicted** |
| Eq. (10): `k z^2 - r` | `k - z_2 r` (p. 5) | **Contradicted** |
| `k` in BER-A: `1 + 2 t^2 / N^2`, not random | `k` is random (p. 5) | **Contradicted**. The random `z` of BER-B fits better, but is not confirmed |
| Mutation: one number for all dimensions | `k` is a random *vector* (p. 5); `z_2`, `h` and `x` are numbers | **Contradicted**, if the components of `k` differ |
| Trigger: the best fitness did not change in 2 iterations (BER-A) or 3 (BER-B) | a *solution* that does not improve in three successive iterations (pp. 2, 4; also Fig. 1) | **Contradicted**: for both in what has to stagnate, for BER-A also in the number |
| Mutation acts on the exploitation group | exploration group (p. 3, and the upper part of Fig. 1); after the exploitation step (flowchart in Fig. 1) | **Not explained**: the chapter contradicts itself |
| Mutation probability of 0.5 not used | never mentioned; a stagnating solution is mutated (p. 2) | Not explained. The wording fits our choice |
| Positions outside the bounds are clipped | nothing | Not explained |
| Group sizes from 70/30 to 30/70 | 70/30 at the start, exploitation 70% in the end (p. 2) | **Supported** |
| Linear growth of the exploitation group | a gradual shift (p. 3) | Not explained |
| Shuffling after each iteration | nothing | Not explained |
| A new position always replaces the old one, even if worse | only that the best solution is kept (pp. 2-3, 5, 6) | Not explained |
| The best solution is stored separately | elitism (pp. 2-3, 5, 6) | **Supported** |
| `h` in [0, 2] | the same (p. 3) | **Supported**; that it is uniform is not stated |
| `x` uniform on (0, 180] degrees | an angle, without range or distribution (p. 3) | Not explained |
| `r2`, `r3` drawn per dimension | random vectors (p. 4) | **Supported** |
| `r1` and the `- 1` in Eq. (4) | the formula is missing | Not explained |
| Eq. (8): one `r` per individual | the formula is missing | Not explained |
| No repeated evaluations, population of 30, `N` from the budget | nothing | Not explained |

**What stays the same:** the formulas still depend on where zero is. With `r_2` instead of `r^2`, the move to the best solution leaves over `(r_2 - 1) c` in the test of section 3, and the mutation still ignores the individual and the bounds.

### BER-C: definition

29 Dec 2026. Written and committed before any run of BER-C, but **post hoc**: the results of BER-A and BER-B were known. The choices were made by Raditya.

BER-C follows the text of the chapter. Whatever the text does not explain stays as in BER-A (section 8). Its differences from BER-A:

| Part | BER-A | BER-C | Source for BER-C |
|---|---|---|---|
| Move to the best solution | `r^2 (S + D)`, one `r` per individual | `r_2 (S + D)`, `r_2` from Eq. (3), drawn per dimension, a new draw | formula and random vector terms, p. 4 |
| `k` | `1 + 2 t^2 / N^2` | `z + 2 t^2 / N^2`, `z` random in [0, 1], drawn per dimension | random vector, p. 5; the formula is the paper's Eq. (9) |
| Mutation formula | `k z^2 - r` | `k - z_2 r`, with `r = h cos(x) / (1 - cos(x))` | p. 5 |
| Numbers in the mutation | one `z` and one `r` per individual | `k` per dimension; one `z_2` and one `r` per individual | p. 5 |
| Who has stagnated | everyone in the exploitation group, if the best fitness did not change in 2 iterations | an individual that completed 3 iterations without getting below its own best fitness | pp. 2, 4 |
| Who mutates | the exploitation group | stagnated individuals in the exploration group | p. 3 |

The exploration move is the same: its formula agrees (p. 4), and the missing formula for `D` stays Eq. (4). So is the search around the best solution, `r (S* + k)`, apart from the new `k`.

**Details:**

- **Own best and counter.** They start with the first fitness and 0. After each completed iteration the counter goes back to 0 if the individual got below its own best, and up by 1 otherwise. An equal value is not an improvement.
- **They belong to the individual**, not to a place in the list. They move with it when the individuals are shuffled and when it changes groups.
- **Waiting.** An individual whose counter reaches 3 while it is in the exploitation group mutates when it next enters the exploration group, unless it improved before that.
- **Timing, as in BER-A.** The counter is read from completed iterations. An improvement by the exploration move of the same iteration does not stop the mutation.
- **After a mutation** the counter is 0 at the end of that iteration. The own best is kept, and includes the exploration move and the mutated position.
- **Cost, as in BER-A.** The exploration move is evaluated first; the mutated position costs one extra evaluation and always replaces it. Mutated positions are evaluated last in the iteration.
- **`z_2` is drawn separately** from the `z` in `k`. *Assumption:* uniform on [0, 1]; the chapter gives no range.

**Rejected alternatives:**

| Point | Rejected | Reason |
|---|---|---|
| Reference for stagnation | the individual's fitness one iteration earlier | a position can get worse and recover without ever improving |
| Who mutates | the exploitation group (flowchart in Fig. 1, BER-A), or both groups | the text (p. 3) and the upper part of Fig. 1 name the exploration group |
| `k` | one `z` for all dimensions (as in BER-B), or `k` as in BER-A | the chapter calls `k` a random vector |
| `z_2` | the same vector as the `z` in `k` | the chapter calls `z_2` a number, and it matters, see below |
| Around the best solution | `X_i + r X_best` from Fig. 1 | unclear which step the box means, and other formulas in the figure contradict the text |

*Computed here*, from the mutation formula alone (200 000 draws, `t = N / 2`, range of Sphere): with one `z_2` per individual, a mutated position is never further than 0.005 half-widths from the diagonal (rms per dimension). With the vector, 1% of them are more than 0.24 (2 dimensions) or 0.31 (30 dimensions) away, and up to 0.50. The shifted optimum is 0.55 away. The vector would give the mutation a reach that the printed formula does not have.

**Setup and rules:** the functions, shift, seeds, budgets, clipping, error and verdict rules of section 8, unchanged. No new hypotheses. Raw data go to `experiments/results/ber_c_raw.csv`; `ber_raw.csv` is not changed.

**What it cannot show.** BER-C differs from BER-A in several things at once. If the results differ, the cause cannot be assigned to one of them. A loss is as valid a result as a win.

### BER-C: results

29 Dec 2026, **post hoc**. Run with `--ber-c`, same Python and NumPy as section 9. Raw data: `experiments/results/ber_c_raw.csv` (1440 runs); a second run gave an identical file. BER-A, BER-B and random search were also run again with the extended script: all 4320 rows equal `ber_raw.csv`.

**Answer: no general advantage**, by the rule of section 8. With a shifted optimum, BER-C wins 5 of 24 cases and loses 8.

| Shifted optimum, 24 cases | Win | Tie | Unclear | Loss |
|---|---|---|---|---|
| BER-A | 5 | 4 | 5 | 10 |
| BER-B | 5 | 4 | 9 | 6 |
| **BER-C** | **5** | **4** | **7** | **8** |

- **30 dimensions:** the same verdict as BER-A and BER-B in all 12 cases, with the wins on Sphere (200 and 500) and Rosenbrock (all budgets).
- **2 dimensions:** BER-C never wins either, with 8 losses and 4 unclear cases. Its verdict differs from BER-A in 4 cases: three losses become unclear, and one unclear case becomes a loss.
- **Original optimum:** BER-C wins all 24 cases, like the other two, but its median error is larger than that of BER-A in every one of them. On Rosenbrock in 30 dimensions it stays at 28.7 with 30 000 evaluations, where BER-A reaches 6.77e-05.

| Function | Dim | Budget | Median random | Median A | Median B | Median C | C: ratio [interval] | A | B | C |
|---|---|---|---|---|---|---|---|---|---|---|
| Sphere | 2 | 200 | 42.4 | 124 | 120 | 136 | 0.479 [0.26, 1] | loss | unclear | unclear |
| Sphere | 2 | 500 | 14.2 | 62.1 | 97.4 | 72.5 | 0.263 [0.1, 0.343] | loss | loss | loss |
| Sphere | 2 | 30000 | 0.301 | 2.54 | 0.868 | 0.601 | 0.6 [0.299, 1.3] | loss | unclear | unclear |
| Sphere | 30 | 200 | 9.74e+04 | 8.06e+04 | 8.02e+04 | 7.86e+04 | 1.22 [1.16, 1.28] | win | win | win |
| Sphere | 30 | 500 | 9.15e+04 | 7.65e+04 | 7.52e+04 | 7.58e+04 | 1.22 [1.13, 1.32] | win | win | win |
| Sphere | 30 | 30000 | 5.88e+04 | 6.43e+04 | 6.15e+04 | 6.25e+04 | 0.94 [0.871, 1] | unclear | unclear | unclear |
| Rosenbrock | 2 | 200 | 36.2 | 242 | 183 | 108 | 0.237 [0.125, 0.57] | loss | unclear | loss |
| Rosenbrock | 2 | 500 | 18 | 55.2 | 55.3 | 58.3 | 0.389 [0.106, 0.674] | loss | unclear | loss |
| Rosenbrock | 2 | 30000 | 0.333 | 2.89 | 2.42 | 1.71 | 0.254 [0.103, 0.441] | loss | loss | loss |
| Rosenbrock | 30 | 200 | 6.86e+08 | 2.14e+08 | 2.12e+08 | 2.21e+08 | 3.07 [2.65, 3.47] | win | win | win |
| Rosenbrock | 30 | 500 | 5.48e+08 | 2.05e+08 | 1.99e+08 | 2.1e+08 | 2.6 [2.42, 2.9] | win | win | win |
| Rosenbrock | 30 | 30000 | 2.38e+08 | 1.5e+08 | 1.43e+08 | 1.44e+08 | 1.63 [1.41, 1.89] | win | win | win |
| Rastrigin | 2 | 200 | 3.68 | 6.9 | 6.05 | 6.92 | 0.582 [0.516, 1] | unclear | unclear | unclear |
| Rastrigin | 2 | 500 | 2.11 | 5.83 | 4.2 | 4.35 | 0.61 [0.361, 0.773] | loss | loss | loss |
| Rastrigin | 2 | 30000 | 0.156 | 1.12 | 1.13 | 1.14 | 0.128 [0.0814, 0.268] | loss | loss | loss |
| Rastrigin | 30 | 200 | 529 | 472 | 473 | 485 | 1.08 [1.06, 1.13] | unclear | unclear | unclear |
| Rastrigin | 30 | 500 | 512 | 475 | 463 | 459 | 1.11 [1.08, 1.15] | unclear | unclear | unclear |
| Rastrigin | 30 | 30000 | 418 | 410 | 411 | 413 | 1.01 [0.987, 1.04] | tie | tie | tie |
| Ackley | 2 | 200 | 6.39 | 9.86 | 9.7 | 9.44 | 0.725 [0.641, 0.955] | loss | unclear | unclear |
| Ackley | 2 | 500 | 4.52 | 7.08 | 7.49 | 7.98 | 0.612 [0.503, 0.738] | unclear | loss | loss |
| Ackley | 2 | 30000 | 1.15 | 3.76 | 2.83 | 2.6 | 0.405 [0.305, 0.652] | loss | loss | loss |
| Ackley | 30 | 200 | 21.1 | 20.8 | 20.8 | 20.8 | 1.01 [1.01, 1.01] | tie | tie | tie |
| Ackley | 30 | 500 | 21 | 20.8 | 20.8 | 20.8 | 1.01 [1.01, 1.01] | tie | tie | tie |
| Ackley | 30 | 30000 | 20.4 | 20.5 | 20.5 | 20.5 | 1 [0.998, 1] | tie | tie | tie |

The ratio is random search divided by BER-C, as in section 9.

**Do the wins hold against the inner half?** In 1 of 5 cases. BER-C still wins on Rosenbrock in 30 dimensions with 200 evaluations, by a factor of about 1.2. The other four wins become unclear: Sphere (200 and 500) and Rosenbrock (500 and 30 000). For BER-A, 2 of the same 5 remained.

| Function | Dim | Budget | Centre, 1 evaluation | Median inner half | Median C | Centre / C [interval] | C | Inner half / C [interval] | C |
|---|---|---|---|---|---|---|---|---|---|
| Sphere | 2 | 200 | 6.25e+03 | 325 | 136 | 45.9 [24.6, 82.6] | win | 1.96 [1.59, 5.72] | win |
| Sphere | 2 | 500 | 6.25e+03 | 271 | 72.5 | 86.2 [50.4, 158] | win | 4.48 [2.02, 6.03] | win |
| Sphere | 2 | 30000 | 6.25e+03 | 227 | 0.601 | 1.2e+04 [4.45e+03, 2.15e+04] | win | 441 [162, 779] | win |
| Sphere | 30 | 200 | 9.14e+04 | 7.1e+04 | 7.86e+04 | 1.16 [1.09, 1.2] | unclear | 0.874 [0.864, 0.956] | unclear |
| Sphere | 30 | 500 | 9.14e+04 | 6.76e+04 | 7.58e+04 | 1.21 [1.15, 1.26] | win | 0.922 [0.853, 0.972] | unclear |
| Sphere | 30 | 30000 | 9.14e+04 | 5.11e+04 | 6.25e+04 | 1.46 [1.43, 1.57] | win | 0.823 [0.778, 0.864] | loss |
| Rosenbrock | 2 | 200 | 1.84e+06 | 33.9 | 108 | 1.97e+04 [6.36e+03, 3.13e+04] | win | 0.479 [0.174, 1.18] | unclear |
| Rosenbrock | 2 | 500 | 1.84e+06 | 20.6 | 58.3 | 3.16e+04 [2.06e+04, 4.37e+04] | win | 0.379 [0.191, 0.631] | loss |
| Rosenbrock | 2 | 30000 | 1.84e+06 | 3.08 | 1.71 | 1.08e+06 [6.74e+05, 2.43e+06] | win | 1.67 [1.36, 5.5] | win |
| Rosenbrock | 30 | 200 | 2.44e+08 | 2.68e+08 | 2.21e+08 | 1.11 [1.04, 1.15] | unclear | 1.2 [1.12, 1.24] | win |
| Rosenbrock | 30 | 500 | 2.44e+08 | 2.35e+08 | 2.1e+08 | 1.16 [1.1, 1.21] | win | 1.16 [1.07, 1.23] | unclear |
| Rosenbrock | 30 | 30000 | 2.44e+08 | 1.39e+08 | 1.44e+08 | 1.69 [1.58, 1.82] | win | 0.976 [0.865, 1.09] | unclear |
| Rastrigin | 2 | 200 | 44.4 | 4.15 | 6.92 | 6.42 [4.92, 11.4] | win | 0.632 [0.448, 1.02] | unclear |
| Rastrigin | 2 | 500 | 44.4 | 2.56 | 4.35 | 10.2 [7.29, 16.5] | win | 0.633 [0.463, 0.803] | loss |
| Rastrigin | 2 | 30000 | 44.4 | 1.02 | 1.14 | 39 [35.5, 44] | win | 0.909 [0.797, 1.03] | unclear |
| Rastrigin | 30 | 200 | 555 | 450 | 485 | 1.14 [1.12, 1.21] | win | 0.945 [0.901, 0.97] | unclear |
| Rastrigin | 30 | 500 | 555 | 429 | 459 | 1.21 [1.18, 1.24] | win | 0.941 [0.918, 0.967] | tie |
| Rastrigin | 30 | 30000 | 555 | 370 | 413 | 1.34 [1.32, 1.36] | win | 0.891 [0.866, 0.91] | unclear |
| Ackley | 2 | 200 | 21.4 | 12.6 | 9.44 | 2.27 [1.91, 2.73] | win | 1.33 [1.11, 1.67] | win |
| Ackley | 2 | 500 | 21.4 | 11.8 | 7.98 | 2.68 [2.28, 2.94] | win | 1.45 [1.27, 1.62] | win |
| Ackley | 2 | 30000 | 21.4 | 10.3 | 2.6 | 8.22 [6.81, 10] | win | 3.93 [3.29, 4.88] | win |
| Ackley | 30 | 200 | 21.1 | 20.7 | 20.8 | 1.01 [1.01, 1.02] | tie | 0.997 [0.991, 0.999] | tie |
| Ackley | 30 | 500 | 21.1 | 20.7 | 20.8 | 1.02 [1.01, 1.02] | tie | 0.994 [0.992, 0.998] | tie |
| Ackley | 30 | 30000 | 21.1 | 20.2 | 20.5 | 1.03 [1.03, 1.04] | tie | 0.987 [0.983, 0.991] | tie |

As in section 9, random points in the inner half cannot reach the shifted optimum. The wins against it in 2 dimensions therefore do not make BER-C better than random search over the full range.

**Clipping and mutation**, medians over the four functions and 30 seeds:

| Optimum | Dim | Budget | Clipped % | Mutation % | Runs with mutation | Iterations completed |
|---|---|---|---|---|---|---|
| shifted | 2 | 200 | 47 | 0 | 0 of 120 | 3 |
| shifted | 2 | 500 | 46 | 5.2 | 120 of 120 | 9 |
| shifted | 2 | 30000 | 41.6 | 11.7 | 120 of 120 | 596 |
| shifted | 30 | 200 | 65.5 | 0 | 0 of 120 | 3 |
| shifted | 30 | 500 | 66.8 | 4.8 | 120 of 120 | 10 |
| shifted | 30 | 30000 | 67.4 | 11.7 | 120 of 120 | 596 |
| original | 2 | 200 | 37 | 0 | 0 of 120 | 3 |
| original | 2 | 500 | 31.5 | 4.4 | 120 of 120 | 10 |
| original | 2 | 30000 | 25.1 | 11.6 | 120 of 120 | 596 |
| original | 30 | 200 | 63.5 | 0 | 0 of 120 | 3 |
| original | 30 | 500 | 63 | 4.6 | 120 of 120 | 10 |
| original | 30 | 30000 | 61.3 | 11.7 | 120 of 120 | 596 |

At 200 evaluations BER-C never mutates. The counter reaches 3 at the earliest after iteration 3, and the budget ends in iteration 4 before the mutated positions are evaluated.

**Checks before the run**, on other seeds: those of section 9, and one for the individuals. A separate record per individual agreed with its own best, its counter and its position in every iteration, over 26 800 group changes and 8837 mutations. The check fails when the counter, or the counter and the own best, are left in place during the shuffle.

## 11. Our versions against the paper's numbers

29 Dec 2026, **post hoc**. No new runs, and nothing in the code or in our reading was changed for this comparison. Original optimum, 30 dimensions, 30 000 evaluations, from `ber_raw.csv` and `ber_c_raw.csv`. The paper's numbers were read from the page images of Tables 2 and 3 (pp. 1924-1925).

### Which functions can be compared

| Function | Paper, Table 2 | Prototype | Compared? |
|---|---|---|---|
| Sphere | F1, [-100, 100], 30 dimensions | the same formula, range and dimensions | **Yes** |
| Rosenbrock | F5, [-30, 30], 30 dimensions | the same formula, range and dimensions | **Yes** |
| Rastrigin | not in the paper | [-5.12, 5.12] | No |
| Ackley | not in the paper | [-32, 32] | No |
| F2, F3, F4, F6, F7 | 30 dimensions | not in the prototype | No |

### Numbers

Best value found, 30 runs each. The minimum is 0.

| Function | | Paper, BER | BER-A | BER-B | BER-C |
|---|---|---|---|---|---|
| F1, Sphere | Mean | 0 | 3.58e-12 | 3.6e-12 | 4.03e-08 |
| F1, Sphere | Standard deviation | 0 | 1.52e-11 | 1.13e-11 | 7.58e-08 |
| F1, Sphere | Median | not given | 2.29e-14 | 9.5e-15 | 1.04e-08 |
| F5, Rosenbrock | Mean | 0 | 0.000304 | 0.000302 | 28.7 |
| F5, Rosenbrock | Standard deviation | 0 | 0.000554 | 0.000719 | 0.00435 |
| F5, Rosenbrock | Median | not given | 6.77e-05 | 1.7e-05 | 28.7 |

Our standard deviations divide by 29. The paper does not say which form it uses; the choice changes ours by less than 2%. The means are driven by a few large values, so the medians are added.

**The budgets are not known to be equal.** Ours is exactly 30 000 evaluations. The paper gives 30 individuals and 500 iterations but no evaluation count. By section 4 that is between 22 530 and 30 030 evaluations. In these cases BER-A and BER-B completed 523 to 529 iterations, and BER-C 595 to 597.

### Which version is closest

- **BER-A and BER-B, about equally.** Their means differ by less than 1%, in favour of BER-A on Sphere and of BER-B on Rosenbrock. That does not separate them.
- **BER-C is furthest away.** Its mean is about 11 000 times larger than that of BER-A on Sphere and about 94 000 times larger on Rosenbrock. There, all its runs end between 28.70 and 28.72; the value at the origin is 29.
- **The distance to the paper is the mean itself**, since the paper has 0. A ratio is not possible. For the closest versions it is about 3.6e-12 on Sphere and 3.0e-04 on Rosenbrock.
- **No run of any version reaches exactly 0.** The smallest values are 5.35e-21 on Sphere and 8.88e-08 on Rosenbrock, both from BER-B. *Inference:* the paper's zeros are not just a matter of printing few digits, because the same table prints values down to 4.6E-172.

**What this does not show.** Being close to the paper would not be evidence that BER is good. The optimum of Sphere is at the origin and that of Rosenbrock at (1, ..., 1), the two points that the formulas favour (section 3). Nor does the gap show what the authors did differently: their code is not available, and our versions rest on choices the paper leaves open.
