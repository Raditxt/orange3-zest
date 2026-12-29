# Binary Al-Biruni Earth Radius (bABER) for feature selection: the paper leaves out the threshold and the weights, and several of its results are inconsistent

Sections 1-6 describe the paper. Section 7 proposes a test of our own, which has not been run. The main findings:

- **Selecting columns (section 1).** The paper names a sigmoid but prints no formula and no threshold. Algorithm 1 applies it once, after the loop, to the best solution (p. 6). What happens when no column is selected is not mentioned.
- **Fitness (section 2).** `eta CE + lambda N_sf / N_tf`, Eq. (6), p. 7. The values of `eta` and `lambda` are not given. The classifier is k-NN, probably with `k = 5`.
- **Test data (section 2).** Fig. 2 (p. 5) keeps a test fold out of the selection. The text (pp. 7-8) describes 10-fold cross-validation and no separate test set. **Unresolved** which one was used.
- **Movement (section 3).** The formulas are those of BER-A: `r` squared, `k` starting at 1, and mutation after two iterations without improvement. BER-C differs in all three.
- **Setup (section 4).** Five small datasets with 9 to 22 columns (the abstract says seven, but only five are listed and reported), eight other metaheuristics, no random search and no "all features" baseline.
- **Results (section 4).** All 45 standard deviations are inconsistent with the best and worst values printed for the same runs. Three average fitness values are lower than the best one of the same runs. The average error on the two-class datasets is 0.63 to 0.79, worse than always guessing the larger class.
- **Code (section 5).** No code by the authors was found. Someone else has published an implementation under the MIT licence; its code was not opened.
- **Licence (section 5).** The article says CC BY-NC-ND 4.0, the eScholarship cover says CC BY 4.0.
- **Our own choice of range decides whether BER can search at all (section 7.2).** In a narrow range, nearly every step around the best solution keeps all columns or none. The mutation of BER-A does so in any range.
- **Proposed test (section 7).** BER-A and BER-C against random search, Rank and all columns, on six UCI datasets, four of them with 34 to 60 columns. The final error comes from rows that no method has seen. It should take about 35 minutes on this laptop. Ten decisions are open (7.9).

**Source.** E.-S. M. El-Kenawy, N. Khodadadi, M. M. Eid, E. Khodadadi, E. Khodadadi, D. S. Khafaga, A. A. Alhussan, A. Ibrahim, M. Saber, "Improved cancer detection through feature selection using the binary Al Biruni Earth radius algorithm", *Scientific Reports* 15 (2025) 9483, [doi:10.1038/s41598-025-92187-2](https://doi.org/10.1038/s41598-025-92187-2). Read in the [eScholarship copy](https://escholarship.org/uc/item/86k2r6mk), which adds a cover page. All 19 article pages and the cover were read as page images. Equations, Algorithm 1 and Tables 1-11 were read from enlarged images; extracted text served only as a cross-check. Page numbers are the article's own (p. 1-19).

**Markers.** *Inference* marks a conclusion drawn here that the paper does not state. *Computed here* marks a number calculated for this note. **Unresolved** marks something the paper does not settle. BER-A, BER-B and BER-C are our own versions, defined in [al-biruni.md](al-biruni.md), sections 8 and 10. "The 2023 paper" is the original BER paper described there.

## 1. From position to selected columns

### What the paper says

| Point | Paper | Page |
|---|---|---|
| Meaning of the binary vector | one entry per column: 1 keeps the column, 0 drops it | 7 |
| Transfer function | a transformation that estimates the probability that a column is kept | 7 |
| Its shape | "sigmoid", named only in the second-to-last line of Algorithm 1 | 6 |
| Formula of the sigmoid | **not printed** | |
| Threshold | **not given**, neither a fixed value nor a random number | |
| Where it is applied | once, after the loop has ended, to the best solution | 6 |
| No column selected | **not mentioned** | |

The literature review lists S-, V- and U-shaped transfer functions (p. 3), but does not say which one bABER uses. The sigmoid is an S-shaped one.

### What this leaves open

- **The threshold.** Two rules are common: keep a column if the sigmoid is above 0.5, or keep it if the sigmoid is above a new random number. The word "probability" on p. 7 would fit the second, but the paper describes neither. **Unresolved.**
- **How fitness is calculated inside the loop.** Eq. (6) needs the number of selected columns, and Algorithm 1 evaluates it in every iteration. The conversion to 0 and 1 comes only after the loop. Read literally, there is no subset to evaluate during the search. *Inference:* each position has to be converted before each evaluation. The paper does not say so.
- **An empty selection.** k-NN cannot be trained without columns. A penalty, a repair or a new draw are all possible; the paper names none. **Unresolved.**
- **The range of the positions.** No bounds are given. They matter here, see below.

### Why the empty selection cannot be ignored

*Inference*, assuming the usual sigmoid `1 / (1 + exp(-S))` and a fixed threshold of 0.5. A column is then kept exactly when its position is above 0, so only the sign counts:

- **Mutation can only select everything or nothing** if `k`, `z`, `h` and `x` are single numbers, as in BER-A. Eq. (5) then gives every column the same value. *Computed here* with 4 million draws and the assumptions of BER-A: all columns are dropped in 41% of mutations at the start of a run (`k = 1`) and in 34% at the end (`k = 3`). In the rest, all are kept.
- **The search around the best solution can flip the selection.** In Eq. (4) the best position is shifted up by `k`, which is at least 1, and multiplied by `r`. With one `r` for all columns, a negative `r` (half of the draws) drops every column that the best solution keeps.
- **A range of [0, 1] would switch the selection off.** No position would be below 0, so the sigmoid would never be below 0.5.

With a random threshold these effects are weaker, but an empty selection remains possible.

## 2. Fitness, classifier and data split

### Fitness

Eq. (6), p. 7, as printed: `Fitness = eta CE + lambda N_sf / N_tf`

| Symbol | Meaning | Stated? |
|---|---|---|
| `CE` | classification error | yes (p. 7) |
| `N_sf`, `N_tf` | two numbers that describe the complexity of the data | only this. *Inference:* the number of selected columns and the total number of columns |
| `eta`, `lambda` | weights | **neither the values nor the names are explained** |

Lower is better: Table 2 (p. 8) defines the best fitness as the minimum. The text on p. 11 also speaks of the highest fitness as the best.

**The weights cannot be recovered from the tables.** If they were not negative and added up to 1, as is usual, the average fitness would lie between the average error and the average share of selected columns. *Computed here:* in 28 of the 45 cells of Table 5 it is below both, by more than rounding explains. **Unresolved:** other weights, other data for the two tables, or a mistake.

### Classifier

- **k-NN** (p. 7). The setting is described as "distance metric set as 5". *Inference:* five neighbours; 5 is not a distance metric. The metric itself is not given.
- The same sentence calls the classifier a fitness function and lists it among the competitors. The table of results has no k-NN column.
- Fig. 2 (p. 5) has steps for training a classifier and for choosing hyperparameters. Which classifier and which hyperparameters is not stated.

### Data split

| | Fig. 2 (p. 5) | Text (pp. 7-8) |
|---|---|---|
| Method | 5 folds | 10-fold cross-validation |
| Roles | folds 1-3 training, fold 4 validation, fold 5 test | train on `k - 1` folds, validate on the remaining one; the folds are also called test data |
| Feature selection uses | the training set | not stated |
| Final measurement uses | the test fold | not stated |

The drawing of the training set also overlaps the upper part of fold 4. Not stated anywhere: whether the folds are rotated, whether they are stratified, seeds, and whether all algorithms share the same folds.

### Do test data take part in the selection?

- **By Fig. 2: no.** An arrow leads from the training set to the feature selection. The test fold is connected only to the final measurement.
- **By the text: not settled.** Cross-validation is described together with the classifier that computes the fitness, and no data are said to be kept apart. If the reported errors come from the same folds that guided the search, they are too optimistic.
- **Preprocessing comes before the split** in Fig. 2, and includes standardising (p. 5). *Inference:* if it was done as drawn, the mean and spread of the test rows went into the scaling. That is a smaller leak.
- **The tables do not say which data they describe.** Four of the seven metrics in Table 2 are calculated from the fitness of the best solution, which belongs to the search.

**Unresolved.** The paper contradicts itself, and there is no code to check.

## 3. Movement formulas compared with BER-A and BER-C

### As printed

| Eq. | Page | Formula as printed | Purpose |
|---|---|---|---|
| (1) | 6 | `r = h coscos(x) / (1 - coscos(x))` | Random factor |
| (2) | 6 | `D = r1 (S(t) - 1)`, `S(t+1) = S(t) + D (2 r2 - 1)` | Exploration |
| (3) | 7 | `D = r3 (L(t) - S(t))`, `S(t+1) = r^2 (S(t) + D)` | Move to the best solution |
| (4) | 7 | `S'(t+1) = r (S*(t) + k)`, `k = 1 + (2 x t^2) / (T_max^2)` | Around the best solution; the `x` is a multiplication sign |
| (5) | 7 | `S(t+1) = k * z^2 - h.cosx / (1 - cosx)` | Mutation |

On the enlarged image, the 2 in Eq. (3) is clearly a power, printed higher than the index of `r3` in the same line. No symbol has a vector arrow.

### Comparison

| Step | bABER paper | BER-A | BER-C | bABER equals |
|---|---|---|---|---|
| `r` | Eq. (1), with `coscos` | `h cos(x) / (1 - cos(x))` | as BER-A | both, if `coscos` is a misprint for `cos` |
| `x` and `h` | `x` from 0 to 180 degrees; [0, 2] is given for a `y` that no formula contains (p. 7) | `x` in (0, 180] degrees, `h` in [0, 2], uniform | as BER-A | both, if `y` means `h`; no distribution is given |
| Exploration | Eq. (2) | the same | the same | both |
| **Move to the best** | `r^2 (S + D)`, `r` **squared** | the same, one `r` per individual | `r_2 (S + D)`, one `r_2` per dimension | **BER-A** |
| Around the best | `r (S* + k)` | the same | the same | both, apart from `k` |
| **`k`** | `1 + 2 t^2 / T_max^2` | the same | `z + 2 t^2 / N^2`, `z` random per dimension | **BER-A** |
| **Mutation formula** | `k z^2 - h cos(x) / (1 - cos(x))` | the same, one number for all dimensions | `k - z_2 r`, `k` per dimension | **BER-A** |
| **Trigger** | the best fitness did not improve in the last two iterations (Algorithm 1, p. 6) | the best fitness did not change in 2 iterations | an individual did not improve in 3 iterations | **BER-A** |
| Who mutates | the search agents, inside the exploitation loop (Algorithm 1). The text (p. 7) links mutation to the exploration group | exploitation group | exploration group | BER-A by Algorithm 1; the text fits BER-C |
| Choice between the two exploitation moves | **none printed** | the better of the two is kept | as BER-A | **neither** |
| When random numbers are drawn | `r`, `r1`, `r2`, `r3` once per iteration, before both loops (Algorithm 1) | new for each individual; `r1`-`r3` also per dimension | new for each individual, also per dimension | **neither**, read literally |
| Group sizes | about 67% exploration (p. 5), adapted during the run without a rule (p. 7) | 70% to 30%, linear | as BER-A | **neither** at the start; the rest is not explained |
| Shuffling | yes (p. 7), not in Algorithm 1 | after each iteration | as BER-A | both |
| Bounds | nothing | clipped | clipped | not explained |
| Best solution kept | not stated | stored separately | stored separately | not explained |
| Replace a better old position? | not stated | always replaced | always replaced | not explained |

**In short: where BER-A and BER-C differ in a formula, bABER prints the BER-A form each time.** That includes the point that was open between the 2023 paper and the 2026 chapter, `r^2` against `r_2`. *Inference:* this makes a misprint in the 2023 paper less likely, but it is no proof, because the formulas may have been copied from there.

**What "advanced" means is not explained.** The paper calls its algorithm Advanced BER, but no step is presented as new, and all five formulas are in the 2023 paper.

**Read literally, the move to the best solution has no effect.** Algorithm 1 applies Eq. (3) and then Eq. (4) to the same individuals. Eq. (4) does not use the individual's own position, so it overwrites the result of Eq. (3). Between them, a best agent is looked up, but nothing is evaluated. *Inference:* the comparison of the two candidates, line 20 in the 2023 paper, was left out by mistake.

**The dependence on zero stays.** Section 3 of [al-biruni.md](al-biruni.md) applies unchanged, and with a sigmoid zero is also the border between keeping and dropping a column.

## 4. Datasets, budget, competitors and results

### Datasets

Table 1 (p. 7). **The paper contradicts itself on the number:** the abstract (p. 1) and the first sentence of the dataset section (p. 7) say seven, p. 4 says five, and Table 1 and all result tables have five. Checked again on the page images; the other two are not named anywhere. The paper cites no source per dataset; it only says that UCI medical datasets are used (p. 4). The last three columns were checked on the UCI pages on 29 Dec 2026.

| Dataset | Classes | Rows | Columns | On UCI | UCI: rows, columns | Match? |
|---|---|---|---|---|---|---|
| Breast cancer tissue | 6 | 106 | 9 | [Breast Tissue](https://archive.ics.uci.edu/dataset/192/breast+tissue) | 106, 9 | Yes |
| Breast cancer Coimbra | 2 | 116 | 9 | [Breast Cancer Coimbra](https://archive.ics.uci.edu/dataset/451/breast+cancer+coimbra) | 116, 9 | Yes |
| Lymphography | 4 | 148 | 18 | [Lymphography](https://archive.ics.uci.edu/dataset/63/lymphography) | 148, 18 | Yes. The page header says 19; the attribute list has the class and 18 columns |
| Lung cancer | 2 | 226 | 21 | [Lung Cancer](https://archive.ics.uci.edu/dataset/62/lung+cancer) | 32, 56 | **No**. No other source was found. **Unresolved** |
| SpacetEW | 2 | 267 | 22 | [SPECT Heart](https://archive.ics.uci.edu/dataset/95/spect+heart) | 267, 22 | Same size and classes. *Inference:* the same data under a misspelled name |

- **Few columns.** The largest has 22, so none reaches 30. With 9 columns there are only 511 possible non-empty subsets (*computed here*), and all of them could simply be tried.
- **SPECT Heart is not about cancer.** It classifies heart images as normal or abnormal.

### Budget

- 30 runs per algorithm; population and iterations are both set to 100, as we read the sentence on p. 7. Page 13 also mentions a population of 100.
- No number of evaluations is given, for any algorithm.

*Computed here* for 100 individuals and 100 iterations, including the first population:

| Reading | Evaluations per run |
|---|---|
| One evaluation per individual and iteration, as in many metaheuristics | 10 100 |
| Counted as in BER-A, no repeats and no mutation, groups fixed at 67 and 33 | 13 400 |
| The same, with groups from 70/30 to 30/70 | 15 100 |
| Algorithm 1 literally, exploitation loop over 33 individuals, everyone evaluated in each pass | 340 100 |

*Inference:* if all algorithms had the same iterations, bABER probably had more evaluations than most of them. The paper does not mention this.

### Competitors

Eight binary metaheuristics: bSC, bPSO, bWAO, bGWO, bMVO, bSBO, bFA and bGA (p. 1). bSC, bMVO, bSBO and bFA are never spelled out, and no settings or transfer functions are given for any of the eight.

**There is no random search and no "all features" baseline.** There is also no filter method such as a ranking. The tables therefore cannot show that selecting columns helped at all.

### Reported results

Averages over the five datasets, *computed here* from the tables. Lower is better in all of them.

| Table | Page | Quantity | bABER | Best competitor | Where bABER is lowest |
|---|---|---|---|---|---|
| 3 | 9 | Average error | 0.686 | 0.694 (bGWO) | alone on 2 of 5, tied on 3 |
| 4 | 10 | Average selected size | 0.744 | 0.822 (bGWO) | alone on 5 |
| 5 | 11 | Average fitness | 0.686 | **0.672 (bGWO)**, 0.678 (bSC) | alone on 1, tied on 2 |
| 6 | 12 | Best fitness | 0.562 | 0.598 (bWAO, bGA) | alone on 4, tied on 1 |
| 7 | 12 | Worst fitness | 0.800 | **0.782 (bSC)** | alone on 1, tied on 1 |
| 8 | 13 | Standard deviation of the fitness | 0.466 | 0.472 (bSC, bMVO) | tied on 5 |
| 9 | 13 | Run time in seconds | 7.07 | 7.42 (bGWO) | alone on 4; one value is unreadable |

- **The gain in error is small.** Where bABER is alone in front, the nearest competitor is 0.01 behind (Table 3).
- **Accuracy is announced as a metric (p. 8), but no table reports it.**

### Inconsistent values

All *computed here* from the printed tables. They show that printed numbers do not fit each other, not why.

- **Standard deviations, Table 8 (p. 13).** All 45 are between 0.45 and 0.53. **All 45 are inconsistent with Tables 6 and 7**, which give the best value `a` and the worst value `b` of the same fitness.
  - *Limit used* (Popoviciu's inequality): values between `a` and `b` have a variance of at most `(b - a)^2 / 4`. With the sample formula, which divides by `n - 1`, the standard deviation of `n` runs is therefore at most `(b - a) / 2 * sqrt(n / (n - 1))`. It is reached when half of the runs give `a` and the other half `b`.
  - *Number of runs:* `n = 30`, as stated on p. 7. For rounding to two decimals, `b - a` was increased by 0.01 and each standard deviation lowered by 0.005.
  - *Result:* the limit is at most 0.254 in any cell, and 0.10 to 0.18 for bABER. The smallest gap between a printed value and its limit is 0.27.
  - *Other numbers of runs:* with `n = 10`, as in the ANOVA, the limit is at most 0.264. Even with `n = 2`, where it is loosest, it is at most 0.354, and all 45 values still exceed theirs.
  - *Assumption:* the three tables describe the same runs. The printed formula, whose root covers only the fraction, does not explain the gap. The text on p. 13 gives 0.05, which would fit the limits.
- **Averages below the best value, Tables 5 and 6.** On Lymphography, the average fitness is lower than the lowest one for three algorithms: bSC (0.65 against 0.80), bGWO (0.66 against 0.74) and bSBO (0.77 against 0.80). Two of these are the competitors that beat bABER in Table 5.
- **Error above 0.5 with two classes, Table 3 (p. 9).** On the three two-class datasets, all algorithms have average errors of 0.63 to 0.79. Always guessing the larger class cannot be wrong in more than half of the rows. *Inference:* either the numbers are not error rates, or something went wrong. Table 2 defines the average error as a mean squared error, but for two classes with neighbouring codes, such as 0 and 1, this equals the error rate.
- **Accuracy of 80%** (p. 12) does not fit an average error of 0.63 to 0.75 for bABER either.
- **Selected size, Table 4 (p. 10).** The values run from 0.55 to 1.11. As a number of columns, an average below 1 would mean that some runs selected nothing. As a share of all columns, the four values above 1 do not fit. **Unresolved** what was measured.
- **Fitness above 1, Table 7 (p. 12).** Five values are between 1.02 and 1.09. With weights that add up to 1, the maximum is 1.
- **Run time, Table 9 (p. 13).** bMVO on Lung cancer is printed as `3.0.2`. Fig. 10 (p. 14) shows an average of about 7.7 for bMVO, which would need about 7.7 in this cell. With 3.02, bMVO would be the fastest algorithm on average, at 6.78 against 7.07 for bABER.

### The significance tests

- **The ANOVA (Table 10, p. 14) uses 10 values per algorithm, not 30.** Its 89 degrees of freedom mean 90 values for nine algorithms. The histogram (Fig. 12, p. 15) also shows 10 per algorithm, and so does the heatmap (Fig. 13, p. 16). Reading the values from Figs. 11 and 12 reproduces the table: residual sum of squares 0.00279 (printed 0.002794) and F = 28.9 (printed 28.74).
- **It therefore covers one dataset, SpacetEW.** The caption of Table 10 does not say so.
- **The Wilcoxon p-values (Table 11, p. 14) do not fit 10 values.** The smallest exact two-sided p-value with 10 pairs is 0.00195, and 38 of the 40 printed values are below that. With 30 pairs they would be possible. **Unresolved** how many runs were used.
- **The p-values repeat.** The 40 cells hold only six different numbers, and six of the eight columns have one value for all five datasets. Table 3 has very different gaps between the algorithms, including ties. Real test results would hardly agree like this.
- **The text (p. 14) says that every p-value is below 0.005.** Two are not: bMVO on Coimbra (0.0376) and on Lymphography (0.0478).

### Text against tables

- **Average fitness.** The text first claims the lowest values for bABER, and in the next paragraph gives the minimum to bGWO (p. 11). Table 5 and Fig. 6 support the second.
- **Worst fitness.** The text calls bABER the best in Table 7 (p. 12). bSC has the lowest average, as Fig. 8 on the same page shows.
- **Significance of the ANOVA.** The conclusion on p. 14 names ANOVA itself as better than the other techniques. *Inference:* bABER was meant.

## 5. Code, data and licence

### Availability

- **Data:** on request from the corresponding author (p. 17).
- **Code:** the article has no code statement and no link. One author is credited with software (p. 19).

### Licence of the article

| Place | Licence |
|---|---|
| The article itself, p. 19 | **CC BY-NC-ND 4.0**: no commercial use, no sharing of adapted material |
| Crossref record and PubMed Central copy | CC BY-NC-ND 4.0 |
| eScholarship cover page | CC BY 4.0 |

*Inference:* the article and the publisher's record count, and the cover is wrong. For this repo it means: describe the paper in our own words, and do not copy its text, tables or figures. The 2023 paper is CC BY 4.0, so the two should not be treated alike.

**Licence of the data.** The article states none. The five UCI pages above show CC BY 4.0. The Lymphography page also carries the words "Restricted access" in its description.

### Search for code

Searched on 29 Dec 2026. "bABER" is also a surname, so that term alone finds much that is unrelated.

| Place | Result |
|---|---|
| The article, all 19 pages | No link, repository or code statement |
| [Code page of co-author N. Khodadadi](https://nimakhodadadi.com/algorithms-%2B-codes) | BER is listed with a link to the paper only. bABER is not listed |
| [GitHub account in the name of the same co-author](https://github.com/inimakhan) | 21 public repositories, by title none for BER or bABER |
| GitHub, repository and code search | Citations only, no implementation by the authors |
| MathWorks File Exchange, [its own search](https://www.mathworks.com/matlabcentral/fileexchange/?q=biruni) | One result for "biruni", an unrelated calendar converter |
| Zenodo | None by these authors. **One by others**, see below |
| Figshare | Papers about BER, no code |
| Kaggle | No dataset found. The search for notebooks needs a login: **not checked** |
| General web search | No code by the authors |

**An implementation by others.** Lazrak, Bouayad and Talha published code that contains a bABER, on [Zenodo](https://doi.org/10.5281/zenodo.21744495) and [GitHub](https://github.com/chaimae-lazrak/sequential-hybrid-feature-selection), under the MIT licence (Aug 2026). Only its README was read; the code was not opened. It is **not evidence of what El-Kenawy et al. did**. By its README it uses exploration shares from 0.7 to 0.3, a stagnation limit of 3, Random Forest, and a test part that is kept out of the search. The first three differ from the bABER paper.

### Corrections or retraction

| Place | Result |
|---|---|
| Publisher's page (nature.com, link.springer.com) | **Could not be checked.** The site answered with error 503 on every attempt |
| Crossref | No correction or retraction is linked to the DOI |
| [PubMed](https://pubmed.ncbi.nlm.nih.gov/40108181/) and the PubMed Central copy | No notice |
| OpenAlex | Not marked as retracted |
| General web search | Nothing found |

**Status on 29 Dec 2026:** no correction or retraction was found through Crossref, PubMed and web search, but the publisher's page could not be checked. These records can lag behind the publisher, so the page itself should be opened by hand once.

## 6. Misprints, contradictions and gaps

All formulas are legible. Points are **Unresolved** unless marked otherwise.

### 6.1 Contradictions inside the paper

| Point | One place | Another place |
|---|---|---|
| Number of datasets | seven (pp. 1, 7) | 18 (p. 3); five (p. 4, Table 1 on p. 7, all result tables) |
| Cross-validation | 5 folds (Fig. 2, p. 5) | 10 folds (p. 7) |
| Number of runs | 30 (p. 7) | 10 values per algorithm in the ANOVA (Table 10, p. 14; Figs. 12 and 13) |
| Who mutates | exploitation loop (Algorithm 1, p. 6) | exploration group (p. 7) |
| Transformation to 0 and 1 | after the loop (Algorithm 1, p. 6) | needed for every fitness value (Eq. (6), p. 7) |
| Standard deviation of the fitness | 0.05 (p. 13) | 0.45 to 0.53 (Table 8, p. 13) |
| Best fitness is | the minimum (Table 2, p. 8) | the highest value (p. 11) |
| Group sizes | fixed division before the loop (Algorithm 1, p. 6) | adapted in every iteration (p. 7) |
| Kind of method | unsupervised (p. 3) | the fitness uses the classification error (p. 7) |

### 6.2 Misprints

- **Eq. (1)** prints `coscos(x)`, above and below the line. *Inference:* a doubled `cos`. Eq. (5) has the same fraction with a single `cos`, and so does the 2023 paper. The other reading, `cos(cos(x))`, would be a different function.
- **`y`** in [0, 2] (p. 7) does not occur in any formula. *Inference:* `h`, which has this range in the 2023 paper and is not explained here.
- **Exploitation loop** of Algorithm 1 (p. 6): `i in 2`. *Inference:* `i <= n2`, matching the first loop. Read literally, it would make two passes.
- **Wrong equation numbers** (p. 7): `r3` is said to come from Eq. (3), and the best solution to be exploited by Eq. (2). *Inference:* Eqs. (1) and (4) were meant.
- **`z`** is described as around 0 and 1 (p. 7). *Inference:* between 0 and 1.
- **Standard deviation in Table 2** (p. 8): the root covers only the fraction, not the sum.
- **Average error in Table 2** (p. 8): the outer sum runs over `j`, but `j` does not occur in the term.
- **Table 9** (p. 13): `3.0.2`, see section 4.
- **Caption of Table 8** (p. 13) speaks of feature selection results; the text and Fig. 9 show that it holds standard deviations.
- **"SpacetEW"**, throughout. *Inference:* SPECT, see section 4.

### 6.3 Text that does not belong to the study

- **Housing prices.** Pages 15-16 explain the plots of Fig. 13 with a regression on a housing price dataset, and mention gross domestic product. No such data are in the study.
- **Citations do not match the reference list.** Example: the authors behind a grey wolf transfer function are cited as reference 41 (p. 3), but reference 41 (p. 18) is the 2023 BER paper. The section that presents the algorithm (pp. 5-7) cites no source for it.

*Inference:* this lowers the trust in the other details, but does not show which of them are wrong.

### 6.4 Not described at all

- The sigmoid formula, the threshold and the handling of an empty selection (section 1).
- The values of `eta` and `lambda`, and the distance metric of k-NN (section 2).
- The range of the positions, and what happens outside it.
- How `x`, `h` and `z` are drawn, and whether random numbers are drawn per individual or per column.
- How the group sizes change.
- Whether the best solution is protected, and whether a new position replaces a better old one.
- The settings of the eight competitors, and whether all had the same number of evaluations.
- Seeds, software, computer, and results of single runs apart from Figs. 11-13.
- How missing values are handled, although p. 4 mentions them as a difficulty.
- The source of the Lung cancer dataset.

**Consequence.** The paper cannot be reproduced as it stands. A test of our own needs its own choices for the threshold, the empty selection, the weights, the range and the split, and these must be listed as ours.

## 7. Proposed test (not run)

Written on 29 Dec 2026 as a proposal. Nothing below has been run, apart from the timing, the properties of the formulas in 7.2 and the all-columns error of two datasets in 7.4. Raditya decides; the open points are collected in 7.9.

**Question.** Does BER-A find better column subsets than random search with the same budget, than Orange's Rank with the same number of columns, and than keeping every column?

**Scope of the answer.** As in [al-biruni.md](al-biruni.md), this tests BER *as we read it*. It is not a reproduction of bABER, because the points in section 6 leave too much open for one.

### 7.1 Methods

| Method | What it does | Evaluations |
|---|---|---|
| **BER-A** (main) | the version of `al-biruni.md`, section 8, unchanged | the budget |
| **BER-C** (comparison) | the version of `al-biruni.md`, section 10, unchanged | the budget |
| **Random search** (main opponent) | uniform positions in the same range, turned into columns by the same rule. The first 30 positions are the same as BER's | the budget |
| Random search, random size (control) | draws the number of columns uniformly from 1 to all, then the columns | the budget |
| **Rank** | the `q` best columns by Orange's score, where `q` is what BER-A selected in the same split and budget | 0 |
| **All columns** | no selection | 0 |

- **Why the control.** Random search selects each column with a chance of one half, so with 40 columns nearly all its subsets have about 20. BER also tries very small and very large ones (7.2). Without the control, a win could come from the sizes tried and not from the search. For the test functions this kind of check came only after the results (`al-biruni.md`, section 9); here it is fixed beforehand.
- **Which score Rank uses.** Gain ratio. With Orange 3.40.0's default settings the widget shows Gain ratio and Gini, and sorts by the first of them (`Orange/widgets/data/owrank.py`, lines 59-73 and 234). It is what a user gets without changing anything. The script would call the same scorer, `Orange.preprocess.score.GainRatio`, on the search part only.
- **Rank gets help.** It is told `q`, which BER-A needed its whole budget to find. That makes this opponent stronger than Rank alone, where the user has to choose the number.

### 7.2 From position to columns

The range and the cut are our choice, and they matter more than they seem to. *Computed here*: 100 000 draws of each move, 30 columns, individual and best solution uniform in the range. The table gives the share of new positions that select **no column or all columns**.

| Move | [0, 1], cut at 0.5 | [-1, 1], cut at 0 | [-6, 6], cut at 0 |
|---|---|---|---|
| Random position | 0% | 0% | 0% |
| Exploration (A and C) | 0% | 0% | 0% |
| To the best solution, BER-A | 22% | 0% | 0% |
| To the best solution, BER-C | 0% | 0% | 0% |
| **Around the best solution, BER-A** | **97%** | **100%** | **0%** |
| Around the best solution, BER-C | 91% | 42% | 0% |
| **Mutation, BER-A** | **100%** | **100%** | **100%** |
| Mutation, BER-C | 66% | 90% | 90% |

- **A narrow range breaks the search around the best solution.** `k` is at least 1 in BER-A. In [-1, 1], `S* + k` is therefore never negative, and the sign of the single number `r` decides for all columns at once.
- **The mutation of BER-A can only select everything or nothing**, whatever the range, because it gives every dimension the same value. This follows from the formula, not from the draws.
- **In the wide range, a negative `r` still turns the best solution roughly into its opposite.** That happens in half of the draws.

**Proposal:** range [-6, 6]; a column is selected if `1 / (1 + exp(-S)) >= 0.5`, which is the same as `S >= 0`. Reasons:

- Of the three ranges, it is the one in which BER's moves end in all or no columns least often. If BER-A does not win here, the mapping is a less likely reason. How well BER searches in each range was not tested.
- The sigmoid at -6 and 6 is 0.002 and 0.998, so it covers practically its whole scale.
- No extra random number is needed, so the same position always means the same columns.

**No column selected:** fitness 1, the worst possible error. It costs one evaluation, and the position is not repaired. All methods follow the same rule. *Alternative:* switch on the column with the highest position. That changes the algorithm and hides how often it happens.

**Repeated subsets** count as evaluations, for every method. The number of different subsets is recorded.

### 7.3 Fitness, model and data split

`Fitness = 0.99 * CE + 0.01 * (selected columns / all columns)`, the form of the paper's Eq. (6).

- **The weights are ours**, since the paper gives none (section 2). 0.99 and 0.01 are also used in, for example, [Hua et al. 2025](https://doi.org/10.3390/electronics14163312) with the same form of fitness. With 30 columns, one column more costs 0.0003, so the size only decides between subsets with nearly the same error.
- **Model:** k-nearest neighbours with `k = 5`, Euclidean distance and equal votes, on standardised columns. `k = 5` follows the paper. Standardising is ours: without it, the column with the largest numbers decides the distance.

For each of 30 splits (seeds 0 to 29):

1. Split the rows at random, stratified by class: 70% **search part**, 30% **test part**. For the two large datasets, 500 rows go to the search part and all others to the test part.
2. Each method sees only the search part. `CE` is the error of a stratified 10-fold cross-validation inside it, with the same folds for every subset and every method. Means and standard deviations for standardising come from the nine training folds.
3. Rank's scores are also calculated on the search part only.
4. Train the model once on the whole search part with the selected columns, and count the errors on the test part. **This is the final value. The test part is not used anywhere before this step.**

The cross-validation error of the winning subset is not a fair final value: it is the smallest of thousands of tries. The difference between it and the test error is recorded, because it shows how much each method fitted to chance.

### 7.4 Datasets

All six are from the UCI repository, under CC BY 4.0 according to their pages. The download links answered on 29 Dec 2026; the files were not downloaded.

| Dataset | Rows | Columns | Classes | Search / test rows | Why |
|---|---|---|---|---|---|
| [Statlog Vehicle](https://doi.org/10.24432/C5HG6N) | 946 (page), see below | 18 | 4 | 70 / 30% | few columns, four classes |
| [SPECT Heart](https://doi.org/10.24432/C5P304) | 267 | 22 | 2 | 70 / 30% | *Inference:* the paper's "SpacetEW", which has the same number of rows, columns and classes |
| [Ionosphere](https://doi.org/10.24432/C5W01B) | 351 | **34** | 2 | 70 / 30% | |
| [Waveform, version 2](https://doi.org/10.24432/C56014) | 5000 | **40** | 3 | 500 / 4500 | **19 of the 40 columns are pure noise**, so it can be checked which columns were chosen. Large test part |
| [Spambase](https://doi.org/10.24432/C53G6X) | 4601 | **57** | 2 | 500 / 4101 | large test part |
| [Sonar](https://doi.org/10.24432/C5T01Q) | 208 | **60** | 2 | 70 / 30% | many columns, few rows |

- **To check when downloading:** row and column counts, constant columns, duplicated rows. For Vehicle in particular, the number of rows in the files should be counted, not taken from the page.
- **Not used: the paper's two datasets with 9 columns.** They have only 511 non-empty subsets. Trying them all is cheaper than either budget below, so there is nothing to search.
- **Not used: Wine and Breast Cancer Wisconsin (30 columns).** With all columns the error is already 3.7% and 3.5% (*computed here*, median of 30 splits, seeds 1000 to 1029). There is too little room for a difference of 2 percentage points. Wine is still useful for a check (7.8).
- **Not used: Parkinsons and Musk**, where several rows belong to the same person or molecule. A random split would put them on both sides.
- **Replacement rule.** Before the main run, the error with all columns is measured on seeds outside the evidence. A dataset below 5% is replaced, before any search has been run on it.

### 7.5 Budget

500 and 5000 evaluations per run, counted as in `al-biruni.md`: 30 individuals, known values are not evaluated again, and the run stops at the exact budget. BER-A then plans 11 and 111 iterations.

- **5000** is close to the 100 iterations of the paper, but with 30 individuals.
- **500** is what a user would wait for in a widget: about 7 to 20 seconds with scikit-learn (7.6).

### 7.6 Time on this laptop

*Computed here*, 29 Dec 2026: AMD Ryzen 5 5600H (6 cores), Python 3.12.12, NumPy 2.1.3, scikit-learn 1.5.2, one thread per process. One evaluation is the whole 10-fold cross-validation of one subset with about half of the columns. Medians in milliseconds.

| Search part | NumPy | scikit-learn |
|---|---|---|
| **Breast Cancer Wisconsin, real data**, 398 x 30 | **1.8** | **29** |
| Shape of SPECT, 186 x 22 | 0.9 | 22 |
| Shape of Vehicle, 592 x 18 | 2.8 | 39 |
| Shape of Ionosphere, 245 x 34 | 1.1 | 22 |
| Shape of Sonar, 145 x 60 | 1.4 | 15 |
| Shape of Waveform, 500 x 40 | 2.4 | 27 |
| Shape of Spambase, 500 x 57 | 2.5 | 28 |

The first row is a real evaluation. The others use random numbers in the shape of the proposed datasets, because those were not downloaded. Vehicle was timed with 70% of 846 rows; with the 946 rows of its page it would be a little slower. With 6 processes at once, one NumPy evaluation takes 1.1 to 1.9 times as long.

**Whole test:** 6 datasets x 30 splits x 4 searching methods x (500 + 5000) = 3.96 million evaluations.

| | One process | Six processes |
|---|---|---|
| NumPy | about 2 hours | **about 35 minutes** |
| scikit-learn | about 28 hours | about 6.5 hours |

BER's own arithmetic adds 0.04 seconds per run of 5000 evaluations. The real time may differ by a factor of about 1.5, since subset sizes vary. **Proposal:** a small NumPy version of the model, compared with scikit-learn before the run.

### 7.7 Verdict rules

For each split, take the difference in test error, opponent minus BER-A, in percentage points. Above 0 means that BER-A is better. A **case** is one dataset with one budget, so there are 12. The interval runs from the 10th smallest to the 10th largest of the 30 differences, as in `al-biruni.md`, section 8.

| Verdict for BER-A | Condition |
|---|---|
| Win | the whole interval is above 2 points |
| Loss | the whole interval is below -2 points |
| Tie | the whole interval lies between -2 and 2 points |
| Unclear | anything else |

| | Hypothesis | PASS if |
|---|---|---|
| **H1** | **BER-A is better than random search** | at least 9 of 12 wins and no loss |
| H2 | BER-A is better than Rank with the same number of columns | at least 9 of 12 wins and no loss |
| H3 | BER-A is not worse than all columns | a win or a tie in at least 9 of 12 cases and no loss |
| H4 | The conclusion does not depend on the version | BER-A and BER-C have the same verdict against random search in at least 9 of 12 cases |

| Result | Answer |
|---|---|
| H1, H2 and H3 pass | BER-A is worth a widget for feature selection |
| H1 passes, H2 or H3 fails | BER searches better than chance, but the user gains nothing over a simpler choice. No widget on this evidence |
| H1 fails | No reason to prefer BER over random search. No widget on this evidence |
| At least 6 losses against random search | the same, reported as "worse" |

If H1 passes but BER-A has fewer than 9 wins against the *random size* control, the answer has to say that the advantage may come from the subset sizes.

**Reasons for these rules:**

- **2 percentage points.** Sonar's test part has 63 rows, so one row is 1.6 points, and 2 points are little more than one row. At an error of 20%, 2 points are also the 10% margin used for the test functions.
- **9 of 12, and no loss.** The same 75% as before. One dataset gives at most 2 wins, so 9 wins need at least 5 of the 6 datasets. If each dataset had a 20% chance of a false win, 5 or more would happen in 0.16% of tests (*computed here*, independent datasets).
- **Losses count for all of H1 to H3.** A user has no way to know beforehand on which data BER would do harm.
- **Test error and not fitness.** Fitness is what the search optimises. A better fitness with the same test error means only that chance was fitted better. The fitness reached is reported too, as an answer to whether BER searches better.

**Known weakness.** The 30 splits reuse the same rows, so the differences are not independent and the interval is too narrow ([Nadeau and Bengio 2003](https://doi.org/10.1023/A:1024068626366)). It describes other splits of the same data, not other data. That is why a single win counts for little and the rule asks for 9 cases. Their corrected interval would be reported next to ours, without deciding anything.

**Also recorded, without a hypothesis:** number of selected columns, different subsets tried, share of evaluations without any column, clipped positions, evaluations spent on mutation, share of noise columns chosen in Waveform, and random search against Rank. If random search beats Rank, a search-based widget could be useful even without BER.

### 7.8 Checks before the run

On seeds from 1000, outside the evidence:

1. The NumPy model gives the same predictions as scikit-learn. In a first try, all 60 subsets agreed on Breast Cancer Wisconsin, but only 97% to 98% on Wine. *Inference:* equal distances, where each implementation may pick another neighbour. SPECT has only 0/1 columns, so equal distances will be common there. A fixed rule is needed, for example the row that comes first.
2. On Wine, all 8191 subsets are evaluated. No method may report a better fitness than the true best one.
3. With shuffled class labels, the test error must be at the level of guessing. If it is lower, test data leak into the selection.
4. The test rows are given to the script only at step 4 of 7.3, and a check fails if they are touched earlier.
5. Exactly the budget is used, and the same seed gives the same result.
6. Random search against itself with other seeds shows how wide the interval is when there is no difference. If it is wider than 4 points on a dataset, that dataset cannot give a tie, and more splits are needed. This is decided before the main run.

### 7.9 Decisions needed

| | Decision | Proposal | Alternative |
|---|---|---|---|
| 1 | Range and cut | [-6, 6], `S >= 0` | [0, 1] with 0.5: BER-A then mostly tries all or no columns around the best solution |
| 2 | No column selected | fitness 1, no repair | switch on the highest column |
| 3 | Weights | 0.99 and 0.01 | error only |
| 4 | Model | kNN, `k = 5`, standardised, 10 folds | another Orange learner. Slower, and further from the paper |
| 5 | Rank's score | Gain ratio | the best of several scores. Stronger, but not what the default gives |
| 6 | Datasets | the six in 7.4 | fewer; the minimum of four would need a new rule in 7.7 |
| 7 | Budgets | 500 and 5000 | one of them, which halves the number of cases |
| 8 | Margin and rule | 2 points, 9 of 12, no loss | 1 point. Finer than one row of Sonar and SPECT |
| 9 | Extra random search with random sizes | yes | leave it out, saving a quarter of the time |
| 10 | Downloading the six datasets | to a folder outside the repo | |
