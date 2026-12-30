# Two uses are worth a spike for KMA or BER; clustering is not one of them

Question: beyond SVM tuning (KMA) and feature selection (BER), is there a use in Orange
where the Komodo Mlipir Algorithm (KMA) or Al-Biruni Earth Radius (BER) has a fair chance
against strong baselines? Checked 30 Dec 2026 by reading; no code was written and no
experiment was run.

- **Clustering is rejected.** k-means++ with 5,000 restarts ends within about 1% of the best
  known solutions, and the metaheuristic that beats it runs k-means inside every individual.
- **Candidate 1: projection pursuit.** Find a 1-D or 2-D view of the data that shows
  structure. A swarm method has beaten a random search here, though not at equal budgets.
- **Candidate 2: oblique splits for a decision tree.** The search is hard and high-dimensional,
  but a good heuristic already exists. Weaker than candidate 1.
- There is no third candidate.
- **No paper found tests KMA or BER on either candidate.** The support comes from other swarm
  and evolutionary methods. No random search baseline was found in any KMA or BER paper read.

**Markers.** *Inference* marks a conclusion drawn here that no source states. **Not found**
means the value was looked for and not found in the part that was read.

**Read level.** *Full*: the whole article. *Main text*: without the supplement. *Partly*: the
sections that hold the numbers cited. *Abstract only*: nothing else was read. Rows marked † were
read by a research subagent; their numbers were not checked a second time.

## 1. What the use must look like

| Requirement | Reason |
|---|---|
| Many dimensions | With 2 parameters (SVM tuning), random search already covers the space |
| Cheap evaluation | The Phase 1 version of KMA, with 196 evaluations, beat random search on 0 of 4 datasets. The full KMA only looked good with about 30,000 |
| No good formula or standard method | Otherwise the standard method is the better widget |
| Fits a widget | Data in; projected data, a model or a learner out |

What the two spikes already showed
([KMA note](https://github.com/Raditxt/orange3-zest/blob/b85cdf90333f003ff35417823dd41475bc57b6b6/docs/research/komodo-mlipir.md),
[BER note](https://github.com/Raditxt/orange3-zest/blob/bd5251c9871e11781ef6b0b59c423da9f81790e0/docs/research/al-biruni.md),
[BER feature selection note](https://github.com/Raditxt/orange3-zest/blob/bd5251c9871e11781ef6b0b59c423da9f81790e0/docs/research/al-biruni-feature-selection.md)):

- **KMA**: the author's code solved 20 of 20 runs with the optimum at the origin and 0 of 20 once
  it was shifted. It still beat random search on the shifted 10-D functions: median 1.186e-03
  against 3.923e+03 on Sphere, 14.43 against 70.82 on Rastrigin. That comparison was made after
  the fact, with 10 KMA runs against 30 random runs.
- **BER**: on 24 shifted cases it had 5 wins and 10 losses against random search. With the
  original optimum it won 24 of 24.

So KMA in its full form, with many cheap evaluations, is the stronger of the two.

## 2. Evidence per paper

### 2.1 The original papers

| Paper | Problem | Dimensions | Budget | Data | Compared with | Random search or standard method? | Read |
|---|---|---|---|---|---|---|---|
| KMA: Suyanto et al. 2022, [10.1016/j.asoc.2021.108043](https://doi.org/10.1016/j.asoc.2021.108043) | Test functions | F1–F13 at 50, 100, 500, 1000 | 25,000 evaluations, 30 runs. The code performs about 20% more than it counts | 23 classic functions | GA, SHADE, LSHADE-cnEpSin, EO, MPA, SMA | No random search | Full |
| BER: El-kenawy et al. 2023, [10.32604/csse.2023.032497](https://doi.org/10.32604/csse.2023.032497) | Test functions, spring design | 30; spring 3 | 30 individuals × 500 iterations, 30 runs | 7 unimodal functions | PSO, WOA, GWO, GA | No random search | Full |

**Zero-optimum flag.** Neither paper tests a shifted function.

- **KMA ⚠**: every function it solves exactly (F1–F4, F6, F9, F11) has its optimum at the origin.
- **BER ⚠**: 5 of its 7 functions have their optimum at the origin. The others sit close to the
  centre: (1, …, 1) for Rosenbrock and −0.5 for F6.
- **Independent check on KMA**: Kudela 2023, [arXiv:2301.01984](https://arxiv.org/abs/2301.01984)
  (preprint, read partly), shifts 13 functions by 10% of the range (30 dimensions, at most 50,000
  evaluations, 20 runs). KMA's shifted error is 1.84E+05 times its unshifted error (geometric
  mean, Table 3). Above 10 counts as centre-biased; ABC and DE are near 1. BER is not in the
  study. The paper was not checked for which KMA implementation it ran.

### 2.2 Papers that apply KMA

| Paper | Problem | Dimensions | Budget | Data | Compared with | Random search or standard method? | Read |
|---|---|---|---|---|---|---|---|
| Avista & Kurniawan 2026, [10.12785/ijcds/1571183277](https://doi.org/10.12785/ijcds/1571183277) | Undersampling | Not found | Not found | 100 imbalanced datasets | RUS, Tomek links, NearMiss, ENN, GA, DE, ABC, PSO | Standard: yes. Random search: none in the abstract | Abstract only † |
| Li & Zhao 2022, [10.3390/atmos13122051](https://doi.org/10.3390/atmos13122051) | Neural network weights, PM2.5 | About 121 (*inference* from a 5-10-5-1 network) | Not found for the network | 912 rows, Chengdu | Backpropagation, PSO, random forest | Standard: yes. Random forest beats plain KMA on 3 of 4 metrics; KMA wins only RMSE (8.02 against 8.17) | Partly † |
| KomoTrip 2025, [10.7717/peerj-cs.3350](https://doi.org/10.7717/peerj-cs.3350) | Tourist itinerary | Order of 30 places, 3 days | 5 komodos; total not found; 50 runs | 87 places in Yogyakarta; Solomon | Ant colony, simulated annealing, GA | No random search. Original KMA not significantly different from the others | Partly † |
| Jati et al. 2023, [10.1016/j.asoc.2023.110219](https://doi.org/10.1016/j.asoc.2023.110219) | Travelling salesman | Not found | Not found | 45 TSPLIB instances | Not found | Not found | Abstract only † |
| Hybrid Pelican Komodo 2022, [10.14569/ijacsa.2022.0130607](https://doi.org/10.14569/ijacsa.2022.0130607) | Portfolio | 10 | 20 × 200 | Not recorded | Other metaheuristics | No exact solver. KMA 273.3M against 398.5M for Pelican | Partly † |
| Liu & Zhang 2022, [10.1109/ACCESS.2022.3186308](https://doi.org/10.1109/ACCESS.2022.3186308) | Engineering design | 4 | Not found | Design formulas | Other metaheuristics | Not found | Partly † |
| Symmetry 2025, [10.3390/sym17091512](https://doi.org/10.3390/sym17091512) | Tuning a predictor | 2 | Not found | Not recorded | PSO, SSA | Not found. RMSE 16.96 (KMA), 17.09 (SSA), 19.12 (PSO) | Partly † |

Left out because they repeat an excluded use: binary KMA for feature selection
([10.1109/ICoABCD63526.2024.10704264](https://doi.org/10.1109/ICoABCD63526.2024.10704264)) and
Extra Trees tuning ([10.59395/ijadis.v6i3.1428](https://doi.org/10.59395/ijadis.v6i3.1428)).
Both abstract only †.

### 2.3 Papers that apply BER

| Paper | Problem | Dimensions | Budget | Data | Compared with | Random search or standard method? | Read |
|---|---|---|---|---|---|---|---|
| Heliyon 2023, [10.1016/j.heliyon.2023.e22828](https://doi.org/10.1016/j.heliyon.2023.e22828) | Hybrid energy sizing | 7 | 50 × 100 and 50 × 200 | One site | Other metaheuristics | No. Modified BER has the worst cost in Table 7 (4.23 M$; the best is 3.28) | Partly † |
| IJLCT 2024, [10.1093/ijlct/ctae073](https://doi.org/10.1093/ijlct/ctae073) | RBF network, fuel cell | About 24–80 (*inference*) | 450 iterations, not equal between methods | Fuel cell data | Other models | Not found | Partly † |
| CMC 2024, [10.32604/cmc.2024.049582](https://doi.org/10.32604/cmc.2024.049582) | ARIMA tuning | 3 | Not found | Not recorded | Not recorded | Not found. Its MSE and RMSE values do not agree with each other | Partly † |
| Energies 2023, [10.3390/en16031370](https://doi.org/10.3390/en16031370) | Tuning a meta-learner | Not found | 10 × 80, 20 repeats | Energy series | Other metaheuristics | No random search | Partly † |
| Biomimetics 2023, [10.3390/biomimetics8030321](https://doi.org/10.3390/biomimetics8030321) | RNN tuning | Not found | Not found | Not recorded | Other metaheuristics | Not found | Partly † |

- The Energies paper and [10.3389/fenrg.2023.1220085](https://doi.org/10.3389/fenrg.2023.1220085)
  report the same LSTM and BiLSTM scores although they describe different datasets †. The cause is
  not known.
- [10.3389/fenrg.2023.1221032](https://doi.org/10.3389/fenrg.2023.1221032) was retracted on
  19 Dec 2025 † ([notice](https://doi.org/10.3389/fenrg.2025.1764778)). Not used as evidence.
- BER for feature selection ([10.1038/s41598-025-92187-2](https://doi.org/10.1038/s41598-025-92187-2))
  is covered in the BER feature selection note.

### 2.4 Papers on the uses examined here (no KMA or BER)

| Paper | Problem | Dimensions | Budget | Data | Compared with | Random search or standard method? | Read |
|---|---|---|---|---|---|---|---|
| Gribel & Vidal 2019, [10.1016/j.patcog.2018.12.022](https://doi.org/10.1016/j.patcog.2018.12.022), [arXiv:1804.09813](https://arxiv.org/abs/1804.09813) | Clustering (sum of squares) | clusters × features; 2–5,000 features | Up to 5,000 restarts | 29 datasets, 235 setups | k-means, k-means++, others | Standard: yes | Partly (sections 1–4.4, most of 4.5) |
| Zhang et al. 2026, [10.1080/10618600.2026.2614076](https://doi.org/10.1080/10618600.2026.2614076), [arXiv:2407.13663](https://arxiv.org/abs/2407.13663) | Projection pursuit, jellyfish swarm (JSO) | 2 × (6, 8, 10, 12) in the pipe test | 100 × 100 for JSO; up to 1,000 tries per iteration for random search; 50 repeats | Simulated only (pipe, sine) | Creeping random search | Random search: yes, budgets not equal | Main text |
| Espezua et al. 2012, [10.5220/0003784400930102](https://doi.org/10.5220/0003784400930102) | Projection pursuit, GA | 13, 30, 60, 166 | Population 10p, up to 5,000 generations, 300 replicates | Wine, WDBC, Sonar, Musk | Other GA operators | Neither | Partly (all but the ending) |
| Berro et al. 2010, [10.1007/s10472-010-9211-0](https://doi.org/10.1007/s10472-010-9211-0) | Projection pursuit, GA and PSO | Not found | Not found | Not found | Not found | Not found | Not read; known through [REPPlab](https://arxiv.org/abs/1612.06518) (sections 1–3 read) |
| Murthy et al. 1994 (OC1), [10.1613/jair.63](https://doi.org/10.1613/jair.63), [arXiv:cs/9408103](https://arxiv.org/abs/cs/9408103) | Oblique tree splits | features + 1 | 20 restarts, 5 jumps per node | 6 real datasets, plus artificial ones | CART-LC, C4.5, simulated annealing tree | Standard: yes. Near-random search: yes | Partly (1.2, 3.2, 4.1–4.3) |
| Rivera-Lopez & Canul-Reich 2018, [10.5772/intechopen.75694](https://doi.org/10.5772/intechopen.75694) | Oblique trees, differential evolution | features + 1 per node; 4–90 features | Population 250–500; generations not found | 20 UCI datasets | J48, SimpleCART, random forest, others | Standard: yes. No OC1, no random search | Partly (section 5; rest skimmed) |
| Cantú-Paz & Kamath 2003, [10.1109/TEVC.2002.806857](https://doi.org/10.1109/TEVC.2002.806857) | Oblique trees, evolution strategy and GA | Not found | Not found | Not found | 3 oblique methods, 1 axis-parallel | Standard: yes | Abstract only |

## 3. Clustering: rejected

The position would be the cluster centres, so the dimension is clusters × features and one
evaluation is cheap. The use fails on the third requirement.

Average gap to the best known solution, from Gribel & Vidal (lower is better):

| Method | 16 small and medium datasets (Table 2) | Large datasets (Table 3) |
|---|---:|---:|
| k-means, 1 run | 294.07% | |
| k-means, 5,000 runs | 60.81% | |
| k-means++, 1 run | 10.46% | |
| **k-means++, 5,000 runs** | **1.00%** | **−0.14%** |
| HG-means (genetic) | −0.40% | −0.26% |

- Little is left to win once k-means++ is restarted often. On Iris both methods reach 0.00.
- HG-means wins because each individual is improved by k-means. Moving centres with KMA or BER
  alone would drop the part that does the work (*inference*).
- With k-means inside KMA, the result would be a new hybrid, not KMA (*inference*). HG-means would
  then be the opponent, and it is also faster than the 5,000 restarts.
- Swapping two cluster labels gives the same solution at another position, and a moved centre can
  end up with no rows. Both waste evaluations (*inference*).
- No paper was found that places cluster centres with KMA or BER.

A different clustering objective, one k-means cannot optimise, was not examined.

## 4. Other uses rejected

| Use | Why not |
|---|---|
| Undersampling | The position is a row mask, the same kind of problem as feature selection. Only an abstract was available. Class weights and a moved threshold are simple alternatives (*inference*) |
| Neural network weights | Backpropagation is the standard, and random forest beat plain KMA on most metrics in the paper above |
| Travelling salesman, itineraries | Strong dedicated solvers exist, and the input is not an Orange data table |
| Portfolio | Exact solvers cover the basic problem, and it does not fit Orange |
| Curve fitting | Few parameters, and Orange already has Curve Fit |
| Engineering design, ARIMA | 3 to 7 parameters |

## 5. Candidates, ranked

| Requirement | 1. Projection pursuit | 2. Oblique splits |
|---|---|---|
| Dimensions | p for a 1-D view, 2p for 2-D: 13–120 on the datasets below | p + 1 per node: 5–37 on the datasets below |
| Cheap evaluation | One matrix product plus the index. Not timed | One matrix product plus class counts, repeated at every node. Not timed |
| No good standard method | Partly: no formula for the maximum of a general index, but local search is strong on smooth ones | Weak: OC1 is a good heuristic |
| Fits a widget | Yes, as a projection like Zest PCA | Yes, as a learner like Zest Extra Trees |
| In Orange 3.40 already | No projection pursuit found in the source | No oblique tree found in the source |

### Candidate 1: projection pursuit

**The use.** PCA looks for the direction with the most variance. Projection pursuit looks for the
direction that scores highest on an index of interesting shape, such as clusters or a hole in the
middle. Data in; projected data and the direction out.

**Algorithm: KMA, full version including Phase 2.** BER only as an optional second arm.

- Zhang et al. report that a swarm method far outperforms creeping random search on the pipe data.
- Only the direction of the vector matters, not its length. The pull towards the origin therefore
  loses its easy win, and no optimum sits at zero (*inference*).
- KMA must use the paper's small-male step, `r(k_j − k_i)`. The step in the author's code,
  `r·k_j − k_i`, also distorts the direction (*inference*).
- BER is less suited. Its mutation puts the same value in every dimension, which favours the
  diagonal direction; in a 2-D view both axes would then be the same (*inference*).

**Datasets.** All from UCI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

| Dataset | Rows × features | DOI |
|---|---:|---|
| [Wine](https://archive.ics.uci.edu/dataset/109/wine) | 178 × 13 | [10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J) |
| [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | 569 × 30 | [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) |
| [Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) | 351 × 34 | [10.24432/C5W01B](https://doi.org/10.24432/C5W01B) |
| [Sonar](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) | 208 × 60 | [10.24432/C5T01Q](https://doi.org/10.24432/C5T01Q) |

Simulated data with a known answer is needed as well, so that a found direction can be checked.
The R package [tourr](https://cran.r-project.org/web/packages/tourr/index.html) (MIT) implements
the random and geodesic searches used as references.

**Strongest baselines**, all on the same index with the same number of counted evaluations:

1. Local search with many restarts. Laa & Cook 2020
   ([10.1007/s00180-020-00954-8](https://doi.org/10.1007/s00180-020-00954-8),
   [arXiv:1902.00181](https://arxiv.org/abs/1902.00181), read partly) find geodesic search the most
   effective on smooth indexes.
2. Random directions. Espezua et al. cite Webb-Robertson et al. 2005
   ([10.1016/j.chemolab.2004.09.014](https://doi.org/10.1016/j.chemolab.2004.09.014), **not read**)
   as calling the GA slow and proposing random sampling instead.
3. FastICA, already in scikit-learn, and PCA. FastICA
   ([10.1016/S0893-6080(00)00026-5](https://doi.org/10.1016/S0893-6080(00)00026-5), not read) is
   the fast standard for non-Gaussian directions.

**Strongest reason it can fail.** A better search may only find better-looking noise. Bickel, Kur
& Nadler 2018 ([10.1073/pnas.1801177115](https://doi.org/10.1073/pnas.1801177115), abstract and
introduction read) show that when features are many relative to rows, some projection of pure
Gaussian noise looks non-Gaussian. Sonar, with 208 rows and 60 features, is exposed to this. A
spike needs a Gaussian control and rows held out from the search. Two further risks:

- On a smooth index, local search with restarts may simply win. The open cases are the non-smooth
  indexes.
- In Zhang et al. the swarm's success falls as features are added (odds ratio 0.58 per dimension),
  and it struggles above 8. All four datasets above have more.

### Candidate 2: oblique splits in a decision tree

**The use.** An ordinary tree splits on one feature, `x1 ≤ 3`. An oblique tree splits on a
weighted sum, `2·x1 − x2 ≤ 3`, and the weights must be searched at every node. Data in; a learner
and model out. This extends the decision-tree family the project already has.

**Algorithm: KMA, full version.** BER is not recommended, for the reasons in candidate 1.

- Finding the best oblique split is NP-hard (Murthy et al., citing Heath 1992).
- Directed search paid off in OC1: 10 to 20 times less effort than a tree built with nearly random
  simulated annealing.
- Differential evolution, a related method, had a better average rank than J48 on 20 datasets
  (2.175 against 2.825), but the difference was not significant (adjusted p = 0.111).

**Datasets.** All from UCI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

| Dataset | Rows × features | DOI |
|---|---:|---|
| [Balance Scale](https://archive.ics.uci.edu/dataset/12/balance+scale) (easy case) | 625 × 4 | [10.24432/C5488X](https://doi.org/10.24432/C5488X) |
| [Vehicle Silhouettes](https://archive.ics.uci.edu/dataset/149/statlog+vehicle+silhouettes) | 946 × 18 on the page; 846 in Rivera-Lopez | [10.24432/C5HG6N](https://doi.org/10.24432/C5HG6N) |
| [Image Segmentation](https://archive.ics.uci.edu/dataset/50/image+segmentation) | 2,310 × 19 | [10.24432/C5GP4N](https://doi.org/10.24432/C5GP4N) |
| [Waveform](https://archive.ics.uci.edu/dataset/107/waveform+database+generator+version+1) | 5,000 × 21 | [10.24432/C5CS3C](https://doi.org/10.24432/C5CS3C) |
| [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | 569 × 30 | [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) |
| [Landsat Satellite](https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite) | 6,435 × 36 | [10.24432/C55887](https://doi.org/10.24432/C55887) |

**Strongest baselines:**

1. OC1 with restarts, given the same number of tested hyperplanes per node.
2. A linear SVM at each node, as in ODTE
   ([10.1016/j.eswa.2025.126833](https://doi.org/10.1016/j.eswa.2025.126833), abstract only).
3. Random hyperplanes at the same budget.
4. For the whole model: Orange's Tree, Random Forest and Logistic Regression.

**Strongest reason it can fail.** OC1 already searches this space well and cheaply, so KMA may add
time and no accuracy. The recent CART-ELC comparison
([arXiv:2505.05402](https://arxiv.org/abs/2505.05402), sections 1–3 read) finds a significant
difference from OC1 on one dataset only. Even a win over OC1 may not matter to a user: random
forest had a better average rank than the per-node differential evolution tree (2.125
against 3.700). The search also repeats at every node and every cross-validation fold.

## 6. Limits and next step

- The search used Crossref, Europe PMC, Semantic Scholar and the web, in English and Indonesian.
  The lists of papers citing KMA and BER were not complete, so a relevant paper may be missing.
- Most application papers were read partly or as an abstract (section 2). "Not recorded" in those
  tables means the detail was not noted down, not that the paper leaves it out.
- Candidate links and DOIs were checked on 30 Dec 2026. The UCI, CRAN and arXiv pages loaded. The
  paper DOIs match their titles in the Crossref or DOI records; publisher pages were not all opened.
- If candidate 1 is taken up, it starts as a new spike with its own rules committed first, as the
  [adoption procedure](../adding-an-algorithm.md) requires: equal counted evaluations, random
  search and restarted local search as baselines, and a Gaussian control.
