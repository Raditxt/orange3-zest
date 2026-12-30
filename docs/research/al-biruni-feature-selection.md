# Binary Al-Biruni Earth Radius (bABER) for feature selection: the paper leaves out the threshold and the weights, and several of its results are inconsistent

Sections 1-6 describe the paper. Section 7 is the proposal for a test of our own, section 8 holds the rules as decided, and section 9 the results. The main findings:

- **Selecting columns (section 1).** The paper names a sigmoid but prints no formula and no threshold. Algorithm 1 applies it once, after the loop, to the best solution (p. 6). What happens when no column is selected is not mentioned.
- **Fitness (section 2).** `eta CE + lambda N_sf / N_tf`, Eq. (6), p. 7. The values of `eta` and `lambda` are not given. The classifier is k-NN, probably with `k = 5`.
- **Test data (section 2).** Fig. 2 (p. 5) keeps a test fold out of the selection. The text (pp. 7-8) describes 10-fold cross-validation and no separate test set. **Unresolved** which one was used.
- **Movement (section 3).** The formulas are those of BER-A: `r` squared, `k` starting at 1, and mutation after two iterations without improvement. BER-C differs in all three.
- **Setup (section 4).** Five small datasets with 9 to 22 columns (the abstract says seven, but only five are listed and reported), eight other metaheuristics, no random search and no "all features" baseline.
- **Results (section 4).** All 45 standard deviations are inconsistent with the printed best and worst values, and three average fitness values are lower than the printed best one. Both assume that the tables describe the same runs, which the paper does not say. The average error on the two-class datasets is 0.63 to 0.79, worse than always guessing the larger class.
- **Code (section 5).** No code by the authors was found. Someone else has published an implementation under the MIT licence; its code was not opened.
- **Licence (section 5).** The article says CC BY-NC-ND 4.0, the eScholarship cover says CC BY 4.0.
- **Our own choice of range decides whether BER can search at all (section 7.2).** In a narrow range, nearly every step around the best solution keeps all columns or none. The mutation of BER-A does so in any range.
- **Our own test (sections 8 and 9): BER-A does not pass.** On six UCI datasets, with 5000 evaluations and k-NN, it never beats random search: 0 wins, 5 ties and 1 unclear against plain random search, 0 wins, 3 ties and 3 unclear against random search with random sizes. A pass needed 4 wins against each. The rules were committed before the run. The verdicts on SPECT depend on how equal distances are resolved; the answer does not (9.6).
- **Orange's Rank with cross-validation is the simpler choice (section 9).** Under the committed rules BER-A does not beat it on any dataset, and it loses by 5 points on Waveform. With scikit-learn's handling of equal distances it wins on SPECT (*post hoc*, 9.6). Rank-CV needs less than 0.4 seconds, BER-A 8 to 22.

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
- **The p-values repeat.** The 40 cells hold only six different numbers, and six of the eight columns have one value for all five datasets. Repeated p-values are possible in a Wilcoxon test: it uses only the ranks and signs of the differences, so different data can give the same value.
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

## 7. Proposed test

**Superseded where section 8 differs.** This section is kept as it was proposed, except for the changed rule in 7.8, point 6.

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
6. Random search against itself with other seeds shows how wide the interval is when there is no difference. **Rule changed on 29 Dec 2026, before the main run.** The proposal asked for more splits on any dataset where this interval is wider than 4 points. That happened on SPECT and Sonar (8.6), but **all datasets keep 30 splits**. Reason: more splits would reuse the same rows, so the interval would become narrower without any new data. The consequence is in 8.6.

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

## 8. Rules of the test, as decided

Committed on 29 Dec 2026, before any run of BER on these data. **Nothing here changes after the results are known**; anything added later is marked *post hoc*. Raditya made the decisions. The script is `experiments/ber_feature_selection.py`.

**Question.** Is BER useful for feature selection on real data?

### 8.1 Decisions

| 7.9 | Decision |
|---|---|
| 1, 2, 3 | As proposed: range [-6, 6]; a column is selected if its position is `>= 0`; no column selected means fitness 1, without repair; fitness = 0.99 x error + 0.01 x share of selected columns |
| 4 | k-NN with `k = 5` and 10 folds; means and standard deviations come from the training folds only |
| 5, 6 | As proposed: Gain ratio for Rank, and the six datasets of 7.4 |
| 7 | **5000 evaluations is the main budget.** 500 is a supplement and does not count for the answer |
| 8 | Replaced by 8.4 and 8.5 |
| 9, 10 | As proposed: random search with random sizes is included; the data are outside the repo |

### 8.2 Methods

| Method | How it chooses | Evaluations | Counts for the answer? |
|---|---|---|---|
| **BER-A** | `ber()` of `ber_prototype.py`, imported unchanged | budget | it is what is tested |
| **random** | uniform positions in the same range, same rule for columns; the first 30 are those of BER-A and BER-C | budget | yes |
| **random size** | the number of columns uniform from 1 to all, then the columns | budget | yes |
| **Rank-CV** | every number of columns from 1 to all, in the order of Rank; the one with the best fitness in the same cross-validation. Equal fitness: fewer columns | number of columns | yes |
| **all columns** | no selection | 0 | yes |
| BER-C | `ber_c()` of `ber_prototype.py`, imported unchanged | budget | reported only |
| Rank, same number | the first `q` columns of Rank, `q` = the number BER-A selected in the same split and budget | 0 | reported only |

- **Rank** is `Orange.preprocess.score.GainRatio` of Orange 3.40.0, on continuous columns, calculated on the search part only. Equal scores: the column that comes first. A constant column has no score and comes last.
- **Repeated subsets** count as evaluations. Nothing is cached, so the times are comparable.
- The best subset is the first one that reached the lowest fitness.

### 8.3 Data split and seeds

For each dataset, 30 splits, with seeds 0 to 29. In split `s`:

1. `train_test_split(..., stratify=classes, random_state=s)` gives the search part and the test part: 70% and 30%, or 500 rows and all others for Waveform and Spambase.
2. `StratifiedKFold(10, shuffle=True, random_state=s)` divides the search part. All methods and all subsets share these folds.
3. Every search uses its own `numpy.random.default_rng(s)`.
4. Rank and every selection receive the search part only. The functions that select do not get the test part as an argument.
5. The final value: train once on the whole search part with the selected columns, standardised with its own means and standard deviations, and count the wrong predictions on the test part.

**The k-NN model** is a small NumPy version: Euclidean distance, equal votes. Equal distances (after rounding the squared distance to 1e-8): the training row that comes first. Equal votes: the lowest class code. A column that is constant in the training rows is only centred.

**Seeds 1000 and above** are for checks, and never enter the evidence.

### 8.4 Verdict per dataset

For each split: accuracy of BER-A minus accuracy of the opponent on the test part, in percentage points. The interval runs from the 10th smallest to the 10th largest of the 30 differences. Main budget only. The rows are checked from top to bottom.

| Verdict for BER-A | Condition |
|---|---|
| Win | the whole interval is above 0, and the median is at least 2 |
| Loss | the whole interval is below 0, and the median is at most -2 |
| Tie | the whole interval is from -2 to 2, both ends included |
| Unclear | anything else |

### 8.5 PASS

BER-A passes if **all** of these hold at 5000 evaluations:

- against **random**: at least 4 wins out of 6 datasets, and no loss;
- against **random size**: at least 4 wins out of 6, and no loss;
- against **Rank-CV**: not a loss on at least 4 of 6;
- against **all columns**: not a loss on at least 4 of 6.

"Not a loss" is a win, a tie or unclear. Otherwise BER-A does not pass, which is a valid result. These rules replace H1 to H4 in 7.7.

### 8.6 Data and measurements before the run

Downloaded on 29 Dec 2026 to a folder outside the repo. All six UCI pages give the licence as CC BY 4.0.

| Dataset | Source | Rows x columns | Rows per class | Search / test rows | Zip, bytes | SHA-256 of the zip |
|---|---|---|---|---|---|---|
| Vehicle | [UCI 149](https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes) | 846 x 18 | 218, 217, 212, 199 | 592 / 254 | 26 406 | `66ca807d5be5e3403cf035a579e85113880c3019d6cde825670deff05a4a71e0` |
| SPECT | [UCI 95](https://archive.ics.uci.edu/dataset/95/spect+heart) | 267 x 22 | 212, 55 | 186 / 81 | 3 669 | `0df4ab4903ce89626df28e9f8436d84399a68bc45d6d16a4c1f0dd53028449fa` |
| Ionosphere | [UCI 52](https://archive.ics.uci.edu/dataset/52/ionosphere) | 351 x 34 | 225, 126 | 245 / 106 | 29 983 | `4d218ece62756c99659011a13052d06464f13cb2b3d0410ce2aef16de1403860` |
| Waveform | [UCI 108](https://archive.ics.uci.edu/dataset/108/waveform+database+generator+version+2), see below | 5000 x 40 | 1692, 1655, 1653 | 500 / 4500 | 508 826 | `c4a923f66c4e060c9da63a5394b4d65fa2383b078bd3b435437037550b3080d4` |
| Spambase | [UCI 94](https://archive.ics.uci.edu/dataset/94/spambase) | 4601 x 57 | 2788, 1813 | 500 / 4101 | 125 537 | `813ac1df8effac70463c09c9c4b11e8803eefcab54771af66150852bcdcd1636` |
| Sonar | [UCI 151](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) | 208 x 60 | 111, 97 | 145 / 63 | 65 413 | `088b0b6813fb5ab84736bc2a1e3d6bb886e317520d2f2c04152e2ed65af7a18d` |

- **Waveform.** The zip on the page of version 2 holds only an empty folder. The file `waveform-+noise.data.Z` (327 288 bytes, SHA-256 `f14c8771232dd926e747964c32739f4243c4ef58a960bfd6ea13de0cc236e1e4`) comes from the zip of [version 1](https://archive.ics.uci.edu/dataset/107/waveform+database+generator+version+1), listed above. It is byte for byte the same as the one in UCI's old directory. Its last 19 columns are the noise.
- **Vehicle.** The files hold 846 rows. The 946 on the UCI page include 100 rows that the donor kept back (`vehicle.doc`).
- **SPECT.** The training and test files supplied by UCI are joined and split again.
- **Kept as published:** repeated rows (394 in Spambase, 48 in SPECT, 1 in Ionosphere) and one constant column (the second of Ionosphere). A repeated row can fall into both parts. This is the same for all methods. There are no missing values.

**Time of one evaluation** (whole 10-fold cross-validation, random subsets, split 1000), in milliseconds:

| | Vehicle | SPECT | Ionosphere | Waveform | Spambase | Sonar | All 3.96 million evaluations |
|---|---|---|---|---|---|---|---|
| One process | 2.64 | 0.91 | 1.05 | 2.22 | 2.27 | 0.89 | 110 minutes |
| Six at once | 3.87 | 1.50 | 1.81 | 3.49 | 3.53 | 1.49 | **29 minutes** |

**Noise level, measured without BER** on splits 1000 to 1029. Two random searches with 500 evaluations each, which differ only in their seed. Test error, in percentage points:

| | Vehicle | SPECT | Ionosphere | Waveform | Spambase | Sonar |
|---|---|---|---|---|---|---|
| Median error with all columns, % | 29.1 | 21.0 | 16.0 | 25.2 | 13.4 | 19.0 |
| Interval of the difference | [-1.18, 1.18] | [-2.47, 2.47] | [-1.89, 0.00] | [-0.22, 1.33] | [-0.22, 0.73] | [-3.17, 3.17] |
| Width | 2.36 | **4.94** | 1.89 | 1.56 | 0.95 | **6.35** |

- No dataset is below 5% error with all columns, so the replacement rule of 7.4 does not apply.
- **On SPECT and Sonar the interval is wider than 4 points.** They keep 30 splits (7.8, point 6). A tie is therefore hardly possible there, "unclear" is more likely than elsewhere, and BER has a harder time winning on these two.

### 8.7 Limits known beforehand

- **The splits overlap.** The 30 splits of a dataset reuse the same rows, so the differences are not independent and the interval is too narrow. It describes other splits of the same data, not other data (7.7).
- **Small training data on Waveform and Spambase.** Columns are chosen and the model is trained on 500 rows. The results there hold for small training data, and not necessarily for thousands of rows.
- **One model.** k-NN reacts strongly to useless columns. Other models may gain less from a selection.
- **BER as we read it.** This is not a reproduction of bABER (section 6).

## 9. Results

Run once on 29 Dec 2026, after the rules (commit `536e942`) and the code (commit `9d8f485`). 1800 cases, 3.96 million evaluations, 34.4 minutes with 6 processes. Python 3.12.12, Orange 3.40.0, NumPy 2.1.3, scikit-learn 1.5.2. Raw data: `experiments/results/ber_fs_raw.csv`, 2160 rows. From it, `ber_feature_selection.py --report` prints the tables of 9.2 to 9.4 except the fitness and clipping tables in 9.3, and also the different subsets, empty selections, mutation share and noise columns quoted in 9.3 and the corrected intervals of 9.7. `ber_fs_posthoc.py` prints the fitness and clipping tables and 9.6. Neither script prints the tables of 9.1 and 9.5. The verdicts at the main budget were calculated a second time from the raw data with separate code, with the same result.

**Answer: BER-A does not pass.** On these data there is no reason to prefer it to random search for selecting columns.

### 9.1 Checks before the run

| Check | Result |
|---|---|
| NumPy k-NN against scikit-learn, 15 random subsets per dataset, 10 folds | 32 520 predictions, 37 differ (18 Vehicle, 17 SPECT, 2 Spambase). All 37 have equal distances at the border between the fifth and the sixth neighbour (relative and absolute tolerance 1e-7). Without such a tie, all are equal |
| Budget | BER-A, BER-C and both random searches evaluate exactly the budget. In the raw data as well, in all 1440 searches |
| Same seed | same result, apart from the time |
| Test part not used for selecting | replacing the test rows and shuffling their classes changes no selection, only the final value |
| Wine, all 8191 subsets | no method reports a fitness below the true minimum |
| Sonar with shuffled classes, 40 splits, random search | 50.2% error on the test part, the level of guessing, against 40.8% in the cross-validation that guided the search. **Only plain random search with 500 evaluations, and only on Sonar.** BER was not run with shuffled classes |

A first version of these checks was invalid: replaced data stayed in the worker processes and reached later checks. It was corrected before the commit. The main run never replaces data.

### 9.2 Verdicts at 5000 evaluations

Accuracy of BER-A minus accuracy of the opponent on the test part, in percentage points: median [interval] and verdict, by the rules in 8.4. The last two columns do not count.

| Dataset | random | random size | Rank-CV | all columns | BER-C | Rank, same number |
|---|---|---|---|---|---|---|
| Vehicle | -0.4 [-1.2, +1.2] tie | -1.0 [-1.6, +0.8] tie | -0.8 [-2.0, +0.4] tie | -0.8 [-2.0, +0.4] tie | -0.2 [-1.2, +0.8] tie | +0.6 [-1.6, +2.0] tie |
| SPECT | +0.0 [-1.2, +1.2] tie | +1.2 [-1.2, +3.7] unclear | +3.1 [+0.0, +6.2] unclear | +1.2 [+0.0, +3.7] unclear | +1.2 [-1.2, +2.5] unclear | +4.9 [+1.2, +6.2] win |
| Ionosphere | +0.5 [-0.9, +1.9] tie | -0.5 [-2.8, +0.9] unclear | +0.5 [-0.9, +0.9] tie | +3.8 [+2.8, +5.7] win | +0.9 [+0.0, +1.9] tie | -0.9 [-1.9, +0.9] tie |
| Waveform | -0.3 [-0.9, +0.4] tie | -0.1 [-0.8, +1.1] tie | -5.0 [-5.4, -4.4] loss | +1.7 [+1.0, +2.2] unclear | -0.1 [-0.6, +0.5] tie | -3.6 [-4.2, -2.4] loss |
| Spambase | -0.3 [-1.2, +0.1] tie | +0.3 [-0.5, +0.8] tie | -1.5 [-2.0, -0.6] unclear | +0.4 [+0.0, +1.3] tie | -0.0 [-0.4, +0.6] tie | -0.7 [-1.3, +0.2] tie |
| Sonar | +1.6 [+0.0, +3.2] unclear | +1.6 [-1.6, +3.2] unclear | +0.0 [-1.6, +4.8] unclear | +1.6 [-1.6, +3.2] unclear | +1.6 [+0.0, +3.2] unclear | +3.2 [-1.6, +6.3] unclear |

The interval of Spambase against Rank-CV starts slightly below -2, so it is not a tie.

**The SPECT row depends on how equal distances are resolved.** With scikit-learn's k-NN on the test part, 4 of its 6 verdicts change, and Rank-CV goes from unclear to a win for BER-A. No verdict changes on the other datasets, and BER-A still does not pass (*post hoc*, both versions in 9.6).

| Condition (8.5) | Win / tie / unclear / loss | Met? |
|---|---|---|
| random: at least 4 wins, no loss | 0 / 5 / 1 / 0 | **no** |
| random size: at least 4 wins, no loss | 0 / 3 / 3 / 0 | **no** |
| Rank-CV: not a loss on at least 4 | 0 / 2 / 3 / 1 | yes |
| all columns: not a loss on at least 4 | 1 / 2 / 3 / 0 | yes |

- **Not a matter of the noisy datasets.** A win needs a median of at least 2 points. Against both random searches, the median is between -1.0 and +0.3 on Vehicle, Waveform and Spambase, and at most 1.6 on any dataset. This does not depend on the width of the intervals, while the word "tie" does (9.7). Even wins on SPECT and Sonar would not have been enough.
- **BER-C** gives the same picture: no win for either version, 4 ties and 2 unclear.

### 9.3 Accuracy, number of columns and time

Medians of 30 splits, 5000 evaluations. "Rank, same number" uses the number that BER-A selected.

**Accuracy on the test part, %**

| Dataset | BER-A | BER-C | random | random size | Rank-CV | Rank, same number | all columns |
|---|---|---|---|---|---|---|---|
| Vehicle | 69.7 | 71.1 | 70.3 | 70.5 | 71.3 | 70.1 | 70.5 |
| SPECT | 82.7 | 83.3 | 84.0 | 81.5 | 79.0 | 79.0 | 80.2 |
| Ionosphere | 86.8 | 86.8 | 86.8 | 87.7 | 86.8 | 87.3 | 83.0 |
| Waveform | 76.9 | 76.8 | 77.0 | 76.7 | 81.5 | 79.7 | 75.0 |
| Spambase | 87.1 | 87.0 | 87.7 | 87.0 | 88.5 | 87.7 | 86.5 |
| Sonar | 82.5 | 80.2 | 80.2 | 81.0 | 79.4 | 81.0 | 81.0 |

**Selected columns**

| Dataset | BER-A | BER-C | random | random size | Rank-CV | Rank, same number | all columns |
|---|---|---|---|---|---|---|---|
| Vehicle | 11.0 | 11.0 | 10.0 | 10.5 | 14.0 | 11.0 | 18.0 |
| SPECT | 9.5 | 10.0 | 9.0 | 9.0 | 12.5 | 9.5 | 22.0 |
| Ionosphere | 6.0 | 11.0 | 12.0 | 3.0 | 3.0 | 6.0 | 34.0 |
| Waveform | 22.5 | 24.0 | 23.0 | 22.5 | 14.0 | 22.5 | 40.0 |
| Spambase | 29.0 | 30.0 | 28.5 | 23.0 | 16.5 | 29.0 | 57.0 |
| Sonar | 29.0 | 30.5 | 29.0 | 21.5 | 26.0 | 29.0 | 60.0 |

**Seconds per selection**, with 6 processes at once

| Dataset | BER-A | BER-C | random | random size | Rank-CV | Rank, same number | all columns |
|---|---|---|---|---|---|---|---|
| Vehicle | 21.75 | 23.21 | 23.46 | 23.58 | 0.10 | 0.02 | 0.00 |
| SPECT | 7.55 | 8.06 | 8.14 | 8.14 | 0.06 | 0.02 | 0.00 |
| Ionosphere | 9.09 | 9.71 | 9.85 | 9.85 | 0.10 | 0.03 | 0.00 |
| Waveform | 19.80 | 21.01 | 21.16 | 21.02 | 0.22 | 0.04 | 0.00 |
| Spambase | 21.28 | 22.59 | 22.62 | 22.39 | 0.33 | 0.05 | 0.00 |
| Sonar | 7.60 | 8.11 | 8.07 | 8.11 | 0.15 | 0.05 | 0.00 |

**Error in the cross-validation that guided the search, %**

| Dataset | BER-A | BER-C | random | random size | Rank-CV | Rank, same number | all columns |
|---|---|---|---|---|---|---|---|
| Vehicle | 25.0 | 25.1 | 25.3 | 25.2 | 27.3 | 29.6 | 30.2 |
| SPECT | 13.4 | 13.4 | 13.4 | 13.4 | 16.4 | 20.2 | 19.9 |
| Ionosphere | 9.0 | 10.2 | 10.2 | 8.2 | 10.2 | 11.4 | 15.9 |
| Waveform | 19.2 | 19.1 | 19.4 | 19.6 | 16.8 | 20.5 | 25.4 |
| Spambase | 9.9 | 9.9 | 9.5 | 9.9 | 9.6 | 11.6 | 13.6 |
| Sonar | 12.8 | 12.4 | 12.4 | 12.8 | 15.9 | 17.9 | 21.4 |

**Fitness of the chosen subset** (7.3; lower is better)

| Dataset | BER-A | BER-C | random | random size | Rank-CV | all columns |
|---|---|---|---|---|---|---|
| Vehicle | 0.2536 | 0.2547 | 0.2561 | 0.2564 | 0.2790 | 0.3093 |
| SPECT | 0.1365 | 0.1372 | 0.1365 | 0.1378 | 0.1685 | 0.2069 |
| Ionosphere | 0.0902 | 0.1044 | 0.1041 | 0.0816 | 0.1018 | 0.1676 |
| Waveform | 0.1943 | 0.1968 | 0.1977 | 0.1984 | 0.1689 | 0.2615 |
| Spambase | 0.1028 | 0.1035 | 0.0990 | 0.1037 | 0.0975 | 0.1446 |
| Sonar | 0.1308 | 0.1266 | 0.1276 | 0.1296 | 0.1605 | 0.2217 |

**Splits in which the fitness of BER-A is better / equal / worse**

| Dataset | random | random size | BER-C |
|---|---|---|---|
| Vehicle | 12 / 0 / 18 | 18 / 1 / 11 | 9 / 2 / 19 |
| SPECT | 12 / 2 / 16 | 18 / 5 / 7 | 15 / 3 / 12 |
| Ionosphere | 29 / 1 / 0 | 3 / 1 / 26 | 28 / 0 / 2 |
| Waveform | 17 / 0 / 13 | 20 / 0 / 10 | 10 / 0 / 20 |
| Spambase | 16 / 0 / 14 | 19 / 0 / 11 | 15 / 0 / 15 |
| Sonar | 7 / 0 / 23 | 10 / 1 / 19 | 11 / 0 / 19 |

**Clipped positions, % of evaluations.** A position counts if at least one of its coordinates lay outside [-6, 6]. How many coordinates were clipped was not stored.

| Dataset | BER-A | BER-C | random | random size |
|---|---|---|---|---|
| Vehicle | 59.8 | 71.2 | 0.0 | 0.0 |
| SPECT | 60.6 | 71.5 | 0.0 | 0.0 |
| Ionosphere | 61.8 | 71.3 | 0.0 | 0.0 |
| Waveform | 62.3 | 71.6 | 0.0 | 0.0 |
| Spambase | 63.0 | 71.3 | 0.0 | 0.0 |
| Sonar | 62.8 | 71.5 | 0.0 | 0.0 |

- **BER shows no consistent advantage as a search.** Against plain random search, BER-A reaches a better fitness on Ionosphere in 29 of 30 splits (one is equal), but a worse one on Sonar in 23 of 30. The other four datasets are mixed. On Ionosphere, random search with random sizes is in turn better than BER-A in 26 of 30. The median cross-validation error of BER-A is within about 1.2 points of plain random search on every dataset.
- **Part of the budget is wasted.** About 9% of the evaluations of BER-A select no column at all (about 2% for BER-C), and only about 2600 to 2700 of its 5000 subsets are different. Mutation, which can only select all or nothing in BER-A (7.2), takes 22% of the budget. BER-A is slightly faster than random search. *Inference:* mainly because an empty selection needs no k-NN; this was not tested.
- **All searches fit to chance.** For BER-A, the error on the test part is 3 to 5 points higher than in the cross-validation. For all columns, where nothing is chosen, the difference is between -2.3 and 1.1.
- **Waveform shows what was chosen.** BER-A keeps 7.3 of the 19 pure noise columns on average (21.8 columns in total), random search 7.0 of 22.1, and Rank-CV 0.2 of 14.5.

### 9.4 The supplement with 500 evaluations

Does not count for the answer.

| Dataset | random | random size | Rank-CV | all columns | BER-C | Rank, same number |
|---|---|---|---|---|---|---|
| Vehicle | +0.8 [-0.8, +2.0] tie | +0.2 [-1.2, +0.8] tie | -0.2 [-1.6, +0.4] tie | -0.4 [-1.2, +0.8] tie | +0.0 [-1.6, +0.4] tie | -0.4 [-2.4, +0.0] unclear |
| SPECT | -0.6 [-2.5, +1.2] unclear | +0.0 [-1.2, +1.2] tie | +1.2 [+0.0, +3.7] unclear | +0.0 [-1.2, +2.5] unclear | -1.2 [-1.2, +0.0] tie | +3.7 [+1.2, +6.2] win |
| Ionosphere | +1.4 [+0.0, +2.8] unclear | -0.9 [-2.8, +0.0] unclear | +0.0 [-2.8, +0.9] unclear | +2.8 [+2.8, +4.7] win | +0.5 [+0.0, +3.8] unclear | -0.9 [-1.9, +1.9] tie |
| Waveform | +0.1 [-0.9, +1.0] tie | +0.5 [-0.3, +0.9] tie | -5.7 [-6.4, -4.8] loss | +0.8 [+0.2, +1.5] tie | +0.1 [-0.4, +0.7] tie | -2.9 [-4.0, -2.0] loss |
| Spambase | +0.7 [-0.1, +2.0] tie | +0.3 [-0.5, +0.9] tie | -1.3 [-1.9, -0.6] tie | +1.0 [+0.3, +1.4] tie | +0.1 [-0.3, +0.8] tie | -0.5 [-1.5, -0.2] tie |
| Sonar | +0.8 [+0.0, +3.2] unclear | +0.0 [-1.6, +3.2] unclear | +0.0 [-1.6, +3.2] unclear | +0.0 [-3.2, +3.2] unclear | +0.0 [-1.6, +1.6] tie | +0.0 [-3.2, +3.2] unclear |

No win against either random search here (3 ties and 3 unclear, 4 ties and 2 unclear), and the same loss against Rank-CV on Waveform.

### 9.5 Post hoc: the opponents against each other

*Post hoc*: calculated after the results were known, with the same verdict rule and the main budget. The first method minus the second.

| Dataset | Rank-CV - all columns | random - all columns | Rank-CV - random |
|---|---|---|---|
| Vehicle | +0.0 [-0.4, +1.2] tie | +0.0 [-1.6, +1.2] tie | +1.2 [-0.4, +2.0] tie |
| SPECT | -1.2 [-2.5, +0.0] unclear | +1.2 [+0.0, +3.7] unclear | -3.7 [-4.9, -1.2] loss |
| Ionosphere | +4.7 [+2.8, +5.7] win | +3.3 [+1.9, +3.8] win | +1.4 [-1.9, +1.9] tie |
| Waveform | +6.4 [+5.9, +7.1] win | +2.2 [+1.8, +2.8] win | +4.8 [+3.9, +5.1] win |
| Spambase | +2.1 [+1.3, +2.5] win | +1.2 [+0.6, +1.8] tie | +0.8 [+0.2, +1.6] tie |
| Sonar | +0.0 [-3.2, +1.6] unclear | -1.6 [-3.2, +0.0] unclear | +0.0 [-1.6, +3.2] unclear |

- Selecting columns can help k-NN here: Rank-CV wins on three datasets against all columns and loses on none.
- Rank-CV is not better everywhere. On SPECT it loses to random search, also with scikit-learn's handling of equal distances (-3.1 [-6.2, -2.5]). Rank scores each column on its own, so it cannot see columns that are useful only together; whether that is the reason here was not tested.

### 9.6 Post hoc: equal distances on SPECT

*Post hoc*: calculated after the results were known. It does not replace the verdicts in 9.2.

SPECT has only 0/1 columns, so many training rows are equally far from a test row. Our rule takes the row that comes first (8.3); scikit-learn may take another one. Here the subsets already chosen were scored again on the test part with scikit-learn's k-NN. **The searches were not repeated**: they still used our rule inside the cross-validation, so this shows the effect on the final value only.

SPECT, BER-A minus opponent, 5000 evaluations:

| Opponent | Our rule (counts) | scikit-learn (*post hoc*) | Changed? |
|---|---|---|---|
| random | +0.0 [-1.2, +1.2] tie | -0.6 [-2.5, +0.0] unclear | yes |
| random size | +1.2 [-1.2, +3.7] unclear | +0.6 [-1.2, +1.2] tie | yes |
| Rank-CV | +3.1 [+0.0, +6.2] unclear | +2.5 [+1.2, +6.2] **win** | yes |
| all columns | +1.2 [+0.0, +3.7] unclear | +1.2 [+0.0, +3.7] unclear | no |
| BER-C | +1.2 [-1.2, +2.5] unclear | +0.0 [-1.2, +1.2] tie | yes |
| Rank, same number | +4.9 [+1.2, +6.2] win | +4.3 [+1.2, +6.2] win | no |

- **The other five datasets keep all their verdicts**, at both budgets.
- **BER-A still does not pass.** Win / tie / unclear / loss with scikit-learn: random 0 / 4 / 2 / 0, random size 0 / 4 / 2 / 0, Rank-CV 1 / 2 / 2 / 1, all columns 1 / 2 / 3 / 0. The same two conditions fail.
- With 500 evaluations, 4 of the 6 SPECT verdicts change as well: random from unclear to tie, random size from tie to unclear, Rank-CV from unclear to win, and Rank with the same number from win to unclear.

Script: `experiments/ber_fs_posthoc.py`. It first checks that our own k-NN gives every `test_wrong` in the raw data again.

### 9.7 Limits

- **The splits overlap.** The 30 splits of a dataset reuse the same rows, so the differences are not independent and the intervals are too narrow. They describe other splits of the same data, not new data. With the correction of Nadeau and Bengio (7.7), every 95% interval of BER-A against every opponent contains 0, including its win and its losses. That correction is very cautious on Waveform and Spambase, where the test part is eight to nine times the training part. `--report` prints these intervals. Too narrow intervals make wins easier, so they do not explain the *absence* of wins, on which the conclusion rests. They also make the verdict "tie" easier, because the whole interval has to fit between -2 and 2. The ties are therefore weaker evidence of equality than they look: no corrected interval against either random search lies between -2 and 2.
- **SPECT and Sonar are too small for a precise verdict** (8.6). "Unclear" means that the test could not decide; it does not mean "equal".
- **The verdicts on SPECT depend on the rule for equal distances.** With scikit-learn's choice, 4 of 6 change, including Rank-CV from unclear to win (*post hoc*, 9.6). A single verdict on SPECT should not be quoted without this. The answer is the same in both versions.
- **Shuffled classes were tried only with random search on Sonar** (9.1). That BER does not receive the test part was checked in another way, by replacing the test rows on all six datasets.
- **Small training data on Waveform and Spambase.** The results there hold for 500 training rows, and not necessarily for thousands.
- **Repeated rows** in Spambase and SPECT can lie in both parts, which can make the accuracies there a little too high, for all methods.
- **One model, six datasets, at most 60 columns.** Another model, or data with hundreds of columns, may give another result.
- **Our own choices.** The range [-6, 6], the fixed cut at 0, the weights and the empty selection are ours (section 7.2), because the paper gives none of them. Another mapping could suit BER better. This is a statement about BER as we read it, not about the authors' bABER.
- **Times** were measured with six processes at once and without a cache for repeated subsets.

### 9.8 Folder layout of the datasets

The scripts read the unpacked files from the folder in the environment variable `BER_DATA`. Without it, they use `ber-datasets` next to the folder of this repo. Sources and checksums are in 8.6.

```text
ber-datasets/
  vehicle/files/xaa.dat ... xai.dat      (9 files)
  spect/files/SPECT.train, SPECT.test
  ionosphere/files/ionosphere.data
  waveform/waveform-+noise.data          (unpacked from the .Z file; no files/ folder)
  spambase/files/spambase.data
  sonar/files/sonar.all-data
```
