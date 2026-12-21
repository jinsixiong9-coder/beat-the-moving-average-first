# Beat the Moving Average First: Evaluation Pitfalls in Forecasting Protein Distances from Molecular Dynamics

*Cross-trajectory and cross-protein experiments on 32 ATLAS entries*

**Aaron Wu**<br>
Independent researcher<br>
<aaron.wu.research@gmail.com>

**Abstract.** In molecular dynamics forecasting, baseline choice, data splits, and sample counts can inflate apparent performance; when we controlled for all three and matched the available history, neither the multilayer perceptron (MLP) nor the Transformer consistently beat a multiscale moving average with just nine weights per horizon. At 100 ps across 24 primary entries, the MLP reduced mean absolute error (MAE) by 11.36% relative to the current value but by only 1.13% relative to the 12-frame mean. The latter bootstrap interval included zero. In cross-protein tests at 1 ns across 32 entries, equal and fitted weights reduced MAE by 6.39% and 7.45% relative to the 12-frame mean. Fitting the weights reduced MAE by 1.14% relative to equal weighting. We recommend holding out entire trajectories or proteins, matching the history of the moving-average baseline, reporting uncertainty across entries, and checking for autocorrelation between windows.

**Keywords.** Molecular dynamics; forecasting; cross-protein generalization; moving average; autocorrelation.

## 1  What is forecast, and what information is available?

Carrying the current value forward preserves fast fluctuations. Against that baseline, smoothing alone can look like learned dynamics [1]. Distance forecasting illustrates how baseline choice, splits, sample counts, and access to past observations shape conclusions.

Each of 32 ATLAS entries [2] has three 100 ns trajectories sampled every 10 ps. We split each chain into three contiguous segments of nearly equal length and computed the centroid of the Cα atoms in each segment. We forecast the three pairwise distances between centroids from distance history alone, without sequence input. The outputs are three scalar point forecasts, not three-dimensional conformations.

We selected entries in two batches and prespecified 100 ps as the primary horizon for the second batch of 24. For each entry we rotated the three trajectories through training, validation, and testing in all six permutations. The multilayer perceptron (MLP) and Transformer with positional encoding (T+) each had about 5,350 parameters and used 12 consecutive frames spanning 110 ps. We report the eight pilot entries separately. Analyses of window splits, longer horizons, and unseen proteins across all 32 entries were exploratory.

## 2  Choose the baseline before measuring improvement

For entry i, Eᵢ(C) and Eᵢ(B) are candidate and baseline MAEs averaged over test origins, distances, and folds. We average Eq. (1) equally across entries. Positive values favor the candidate.

gᵢ = 100 × [1 − Eᵢ(C) / Eᵢ(B)]  %    (1)

**Table 1. The same MLP forecasts against two baselines (24 primary entries).**

| Horizon (ps) | Current | 12-frame mean | MLP | vs. current (%) | vs. mean (%) | 95% interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.23747 | 0.26433 | 0.21607 | +9.78 | +15.77 | 12.77 to 18.87 |
| 50 | 0.32968 | 0.30998 | 0.29612 | +11.57 | +3.72 | 2.54 to 4.92 |
| 100 | 0.37518 | 0.34315 | 0.33864 | +11.36 | +1.13 | −0.04 to 2.21 |

The first three error columns give MAE in Å. Reductions are means of entry-level percentages, not ratios of mean errors. Intervals for the last comparison use 50,000 paired bootstrap resamples of entries and describe sensitivity to panel composition only.

At 100 ps the MLP beat T+ on 22 entries but beat the 12-frame mean on only 17. The reduction for T+ was −0.06% against that mean. On the eight pilot entries, the 12-frame mean had lower MAE than the MLP (0.18612 vs. 0.18629 Å). A stable ranking between networks need not imply a reliable gain over smoothing.

## 3  Random window splits turn extrapolation into interpolation

We fixed 2,490 test origins in the second half of each of 96 trajectories and varied the source of 2,489 training windows for ordinary least squares (OLS). Under random interleaving, 99.76% of test target frames also occurred in training inputs. This deliberate leak is a diagnostic, not a valid forecast evaluation.

**Table 2. Split design and MAE at 100 ps for identical test origins (32 entries).**

| Training windows | Relation to test segment | OLS (Å) | 12-frame mean (Å) |
| :--- | :--- | ---: | ---: |
| Same trajectory, random in second half | Training and test windows interleaved | 0.28273 | 0.29694 |
| Same trajectory, random in first half | 21 origins excluded; no shared frames | 0.31336 | 0.29694 |
| Other two trajectories, fitted separately | Same time indices as interleaving | 0.36660 | 0.29694 |

OLS beat the 12-frame mean only with interleaving. The other splits also change the distribution of times or the trajectory itself, so the entire error gap cannot be attributed to leakage.

## 4  Adjacent windows are not independent replicates

Each trajectory yields 9,979 windows. The paired difference in absolute error between the MLP and the 12-frame mean had a median lag-one autocorrelation of 0.49. We estimated the standard error of its mean in contiguous time blocks [3]. For 0.5, 2, and 5 ns blocks, the median ratio to the independent-window estimate was 1.96, 2.21, and 2.56, respectively. At 2 ns, the retained 9,800 origins were equivalent to about 2,006 independent observations. This depends on the statistic and block length; it does not measure training set size.

## 5  Why does a linear model win in training but lose on another trajectory?

The 12-frame mean equals the current value plus the sum of the 11 earlier deviations from it divided by 12. OLS with an intercept can represent it exactly. In the primary cohort, training mean squared error was 0.22706 Å² for OLS and 0.25904 Å² for the mean. On held-out trajectories, it rose to 0.30790 Å² for OLS but remained 0.25904 Å² for the mean. Each trajectory serves equally often in training and testing over six folds, so the 12-frame mean has identical average errors in the two roles. The ranking reverses even under squared error, ruling out a change of scoring metric as the sole explanation.

![Cross-trajectory mean shift and OLS excess error](figures/figure1.png)

**Figure 1. Cross-trajectory mean shift and excess OLS error over the 12-frame mean at 100 ps.**

Filled points denote primary entries and open points pilot entries. The horizontal axis averages over folds the root mean square of the three mean shifts scaled by their training standard deviations. Positive vertical values indicate higher OLS MAE.

In the primary cohort, the shift correlated with excess OLS error (Spearman ρ = 0.91; Figure 1). Keeping only differences and dropping absolute distances cut test MAE from 0.36725 to 0.33423 Å, beating the 12-frame mean on all 24 entries. Full OLS may rely on trajectory-specific mean distances.

## 6  From new trajectories of the same protein to unseen proteins

### 6.1  Two test settings

At 9,000 fixed origins per trajectory, we forecast 0.1, 1, and 5 ns ahead using only past and current frames, without generating intermediate frames. Networks predicted residuals from the 12-frame mean. The origins and targets changed, so comparing the two 100 ps analyses does not measure model improvement.

**Cross-trajectory.** For each entry we fitted models on two trajectories and tested on the third, rotating three times. Comparators included direct multistep vector autoregression (VAR), a linear overdamped Langevin model with independent channels (OU), a quadratic Koopman approximation (EDMD) [4], and a 32-state Markov state model (MSM) [5]. The last three use only current distances to estimate conditional means.

**Cross-protein.** We split the 32 entries into four groups. Each fold used 16 entries for training, eight for validation, and eight for testing. All three trajectories of an entry stayed together. Groups shared neither UniProt accessions nor known CATH topologies. Four entries lacked topology labels, and homology cannot be ruled out. Neither scaling nor tuning used full-trajectory statistics from test proteins.

**Table 3. MAE (Å) at common forecast origins across all 32 entries.**

| Method | Frames | Cross-trajectory 0.1 ns | Cross-trajectory 1 ns | Cross-trajectory 5 ns | Cross-protein 0.1 ns | Cross-protein 1 ns | Cross-protein 5 ns |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current value | 1 | 0.33628 | 0.47297 | 0.59489 | 0.33628 | 0.47297 | 0.59489 |
| OU | 1 | 0.32749 | 0.46302 | 0.59991 | — | — | — |
| EDMD | 1 | 0.36890 | 0.55806 | 0.78298 | — | — | — |
| MSM | 1 | 0.51255 | 0.60854 | 0.72495 | — | — | — |
| 12-frame mean | 12 | 0.30211 | 0.43095 | 0.55750 | 0.30211 | 0.43095 | 0.55750 |
| VAR | 12 | 0.29873 | 0.45230 | 0.62772 | 0.29713 | 0.43334 | 0.56949 |
| Differences-only VAR | 12 | 0.29497 | 0.42943 | 0.55733 | 0.29679 | 0.43034 | 0.55790 |
| MLP | 12 | 0.29511 | 0.43246 | 0.56896 | 0.29709 | 0.43207 | 0.56379 |
| T+ | 12 | 0.29829 | 0.42383 | 0.55132 | 0.30026 | 0.43193 | 0.56510 |
| Single-window mean | Varies | 0.30019 | 0.41380 | 0.52245 | 0.30211 | 0.42062 | 0.52591 |
| Nine-scale weighted average | 501 | 0.28603 | 0.39802 | 0.51113 | 0.28814 | 0.39876 | 0.51103 |

The single window was chosen separately for each horizon using both training trajectories in cross-trajectory tests and validation entries in cross-protein tests. A dash means not fitted. OU, EDMD, and MSM model each protein separately; we did not assume a shared state space. These point forecasts do not validate kinetic timescales or transition probabilities.

### 6.2  Match the length of the available history

Giving the network more history than its baseline confounds the value of history with that of the model. At 1 ns, T+ had lower MAE than the 12-frame mean in cross-trajectory tests but slightly higher MAE in cross-protein tests. With 12 frames, cross-protein reductions were −0.54% for the MLP and −0.39% for T+ under these settings. Training data and selection rules differed, so the gap does not isolate the cost of transfer.

The last two rows of Table 3 allow longer histories. In cross-protein tests, window selection means choosing one of nine candidate windows by validation MAE. At 1 ns the four folds selected 100, 200, 50, and 200 frames. The selected window reduced MAE by 3.49% relative to the 12-frame mean. The nine-scale weighted average reduced MAE by a further 4.04% relative to the selected window and won on 31 entries.

Both estimates give each entry equal weight after applying Eq. (1). Dividing the mean MAEs in Table 3 instead gives reductions of about 2.40% and 5.20%, effectively weighting entries by their baseline MAE.

## 7  With matched history, what do fitted weights add?

At each origin we took means over the last 1, 3, 6, 12, 24, 50, 100, 200, and 501 frames, spanning up to 5 ns. We either averaged these nine values equally or fitted nine nonnegative weights summing to one by least squares on training proteins. Each horizon had its own weights, shared across distances. The equal-weight baseline and networks with matched history were exploratory controls added after inspecting Table 3.

![Entry-level reductions at 0.1, 1, and 5 ns](figures/figure2.png)

**Figure 2. Cross-protein MAE reductions for the nine-scale weighted average vs. equal weights.**

Each point is one entry, offset vertically for clarity. Positive reductions favor fitted weights, which won on 12, 31, and 32 entries, respectively. The right column shows mean reductions across 32 entries and paired entry-level bootstrap intervals.

At 1 ns, MAE was 0.43095 Å for the 12-frame mean, 0.40273 Å for equal weights, and 0.39876 Å for the nine-scale weighted average. Against the 12-frame mean, equal weights gained 6.39% and fitted weights gained 7.45% (32 wins). Fitting only the four shortest windows gained 0.01%. Fitted weights beat equal weights by 1.14% at 1 ns (all four folds) and 3.16% at 5 ns, with no consistent gain at 0.1 ns.

Using the same nine scales at 1 ns, the MLP and T+ had MAEs of 0.40021 and 0.40191 Å. Reductions vs. the nine-scale weighted average were −0.06% (−0.35% to 0.20%) and −0.64% (−0.90% to −0.39%). Neither network consistently beat this matched-history baseline.

## 8  Discussion and limitations

### Evaluation checklist

1. Hold out entire trajectories or entire proteins for testing.
2. Use a multiscale moving average based on the same history as the model.
3. Summarize uncertainty by entry; assess dependence in contiguous time blocks.
4. Before comparing models, give every method the same length of history.

**Limitations.** These 32 entries illustrate the pitfalls but cannot establish whether complex models offer gains on larger datasets. We reused a hand-picked panel, and training sets overlapped across folds. Resampling omits retraining variability. We did not adjust for multiple comparisons. Held-out entries are not independent external validation, and distance forecasts do not establish the ability to detect conformational transitions.

## References

[1] Hewamalage H, Ackermann K, Bergmeir C. Forecast evaluation for data scientists: common pitfalls and best practices. Data Mining and Knowledge Discovery, 2023, 37: 788-832. doi:10.1007/s10618-022-00894-5.

[2] Vander Meersche Y, Cretin G, Gheeraert A, et al. ATLAS: protein flexibility description from atomistic molecular dynamics simulations. Nucleic Acids Research, 2024, 52(D1): D384-D392. doi:10.1093/nar/gkad1084.

[3] Flyvbjerg H, Petersen H G. Error estimates on averages of correlated data. Journal of Chemical Physics, 1989, 91(1): 461-466. doi:10.1063/1.457480.

[4] Williams M O, Kevrekidis I G, Rowley C W. A data-driven approximation of the Koopman operator: extending dynamic mode decomposition. Journal of Nonlinear Science, 2015, 25: 1307-1346. doi:10.1007/s00332-015-9258-5.

[5] Prinz J H, Wu H, Sarich M, et al. Markov models of molecular kinetics: generation and validation. Journal of Chemical Physics, 2011, 134: 174105. doi:10.1063/1.3565032.

[6] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. Advances in Neural Information Processing Systems, 2017, 30: 5998-6008. arXiv:1706.03762.

## Appendix A.  Checks and sensitivity analyses

### A.1  The gap between networks narrows with a second training trajectory

At 100 ps we swapped training and validation trajectories for each primary entry, chose the update count at minimum mean validation MAE, refitted on both, and tested on the third. Because data volume and epoch selection both changed, we cannot attribute the difference to sample size alone.

**Table A1. Training trajectories and test MAE in the primary cohort (12-frame mean: 0.34315 Å).**

| Model | One (Å) | Two (Å) | One: gain (%) | Two: gain (%) | Two: wins |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Full OLS | 0.36725 | 0.33768 | −4.78 | +1.41 | 20/24 |
| Differences-only OLS | 0.33423 | 0.33389 | +2.12 | +2.21 | 24/24 |
| MLP | 0.33864 | 0.33418 | +1.13 | +2.28 | 22/24 |
| T+ | 0.34360 | 0.33438 | −0.06 | +2.22 | 21/24 |

Gains and wins are relative to the 12-frame mean. T+ vs. MLP changed from −1.20% to −0.06% (−0.25% to 0.14%). This neither proves equivalence nor supports a general ranking of self-attention models.

### A.2  How robust is the correlation when both axes share a denominator?

![Reductions for the 12-frame mean and T+ relative to the MLP](figures/figureA1.png)

**Figure A1. Two gains vs. the MLP at 100 ps.**

Filled and open points in Figure A1 denote primary and pilot entries. Across all 32 entries, Pearson r was −0.56 (−0.77 to −0.24) and Spearman ρ was −0.57. Pearson r was −0.28 (−0.58 to 0.01) in the primary cohort and −0.27 in the 27 entries left after excluding the five that motivated the hypothesis (1PUC, 7RSA, 2W9Y, 1CUO, 3CYI). Using separate test trajectories for the two axes gave a mean r of −0.36 over six pairings. Both axes divide by MLP error. Using MAE differences in Å instead gave a pooled r of only −0.01. The association depends on the metric.

With one training trajectory in the primary cohort, T+ and MLP training MAEs were 0.32454 and 0.32688 Å; test MAEs were 0.34360 and 0.33864 Å. Channel values fell outside the prior 12-frame range in 4.72% and 2.36% of predictions vs. 30.26% of targets. Extrapolation can be correct, and correlation does not prove overfitting.

### A.3  Implementation, controls, and independent checks

The original inputs were current distances and 11 sets of differences from them. Outputs were changes at 10, 50, and 100 ps. The MLP used widths 36, 46, 65, and 9 with SiLU hidden activations. T+ used two self-attention layers [6], two heads, width 16, and sinusoidal positional encoding. We used AdamW, squared error, training-only scaling, and predictions averaged over three seeds.

Cross-trajectory networks trained for six epochs at nanosecond horizons. Cross-protein training and validation used every tenth origin; testing used all. Validation MAE selected the learning rate (0.001 or 0.003) and epoch (3, 6, or 12). Nine-scale networks used window means minus current values. With nine nonoverlapping origins per trajectory, fitted weights still beat equal weights by 0.81% (0.31% to 1.29%) at 1 ns.

OU clipped each horizon’s coefficient to [0, 1], with no shared relaxation rate. EDMD used constant, linear, and quadratic terms in standardized distances. The MSM clustered training distances, counted transitions at each lag, and predicted the conditional mean of destination centers. Neither Markovianity nor kinetic fidelity was tested.

Training used an A100 initially and a local CPU later. An independent NumPy check of 1,224 selected weight sets found score differences below 0.000001 Å. The archive includes splits, entry-level results, weights, and scripts.

Data: ATLAS [2], Vander Meersche et al., CC BY-NC 4.0. We reanalyzed three centroid distances. This work was not publicly preregistered or peer reviewed and does not represent the data providers’ views.
