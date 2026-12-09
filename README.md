<h1 align="center">Beyond the Wind Tunnel: Machine Learning for F1 Front Wing Aerodynamics</h1>

<p align="center">
  <img src="images/21_targets_explained.png" alt="Side profile of an F1 car with a 5x downforce arrow pointing down onto the body and a 1x drag arrow at the rear. The front wing is highlighted orange and carries 30 percent of the downforce; the floor, rear wing and rest of the car are slate gray and carry 70 percent" width="90%">
</p>

<p align="center">
  <sub>Car illustration: <a href="https://freesvg.org/formula-one-car">"Formula One car"</a> from OpenClipart via freesvg.org (public domain, CC0), recoloured for this figure. Not part of the CFD data; it is only an illustration of what the two targets mean.</sub>
</p>

**Author:** Christopher Won  
**Institution:** Institut Polytechnique de Paris  
**Date:** April 2026 (updated December 2026: models now scored with R² and 5-fold cross-validation instead of a single-split MSE)

**Quick links:** [Notebook](Predicting_Aerodynamic_Efficiency_and_Balance.ipynb) · [Dataset](f1project_dataset.csv) · [Results](#results) · [Cross-validation](#how-stable-are-these-scores) · [Key findings](#key-findings) · [Reference](#reference)

---

## Overview

This project applies supervised regression to predict two aerodynamically meaningful targets from CFD simulation data of a Formula 1 front wing:

- **Aerodynamic Efficiency** (CL/CD): the downforce-to-drag ratio
- **Aero Balance** (CLF/CL): the front-to-total downforce ratio

The dataset consists of 5,000 CFD timesteps with 12 input features (pressure and viscous force/moment components across X, Y, Z axes), sourced from Shah (2025). The targets are derived from the coefficients published in that paper, but the models are given only the raw force and moment measurements, as if the coefficients were not available.

**How models are scored.** The headline metric is **R²**, the fraction of a target's variance that a model explains: 1 is a perfect prediction, 0 is no better than always predicting the mean, and a negative value is worse than that. The two targets sit on very different scales (CL/CD is about 5, CLF/CL about 0.3), so their MSE values cannot be compared with each other; R² can. For one target on one test set, R² and MSE rank the models identically, so MSE is still reported alongside. Every score is given twice: on a single random 80/20 split, and as the mean ± standard deviation over 5-fold cross-validation.

<p align="center">
  <img src="images/pipeline.png" alt="Pipeline: CFD simulation, 12 force and moment features, standardise and split, four models (PCA regression, LASSO, Ridge, Random Forest), predict CL/CD and CLF/CL and compare test R² and MSE, then 5-fold cross-validation" width="95%">
</p>

## The Data

Each row is one timestep of the simulation. Both targets take extreme values at the very start of the run, while the solver is still working out the airflow, then settle: efficiency at about **4.8** (roughly 5 N of downforce for every 1 N of drag) and balance at about **0.30**.

<p align="center">
  <img src="images/timeseries_targets.png" alt="CL/CD and CLF/CL over the 5000 simulation timesteps, with a sharp transient at the start and a flat steady state afterwards" width="90%">
</p>

The same shape appears in the underlying forces. Pressure forces dominate: roughly 210 N of downforce and 40 N of drag at steady state, while viscous (skin friction) forces are a few newtons or less.

<p align="center">
  <img src="images/pressure_forces_over_time.png" alt="Pressure force components in X, Y and Z over simulation time, each with an initial transient followed by a steady state" width="85%">
</p>

### Transient versus Steady state

The start of the run behaves very differently from the rest. The box-plots below split the data at timestep 500: the early phase carries all the extreme outliers, including a CL/CD value of 28.6 and CLF/CL swings between about 0.02 and 0.33, while the steady-state phase is almost a single point.

The most extreme values are concentrated in the first dozen or so timesteps. CL/CD reads 2.2, 2.7, 3.7, 10.2, 28.6, 3.8 and 2.7 over the first seven timesteps, and every timestep with CL/CD below 4.5 or above 5.5 falls within the first 26. **All models are trained and evaluated on all 5,000 timesteps**, so these few start-up points are in the data, and they turn out to dominate the CL/CD scores (see [How stable are these scores?](#how-stable-are-these-scores)).

<p align="center">
  <img src="images/transient_vs_steady_state.png" alt="Boxplots of CL/CD and CLF/CL for the steady-state and transient phases, showing large outliers only in the transient phase" width="80%">
</p>

### Redundant features

The 12 features move together, so the information in them is highly redundant. Many pairs are strongly correlated, and PCA needs only 3 components to explain about 90% of the variance (PC1 alone is over 70%).

<table>
  <tr>
    <td align="center" width="50%"><img src="images/full_correlation_heatmap.png" alt="Correlation matrix of the 12 features and 2 targets"></td>
    <td align="center" width="50%"><img src="images/pca_scree.png" alt="PCA scree plot and cumulative explained variance"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Correlation matrix.</b> Strong blocks of correlated features</sub></td>
    <td align="center"><sub><b>PCA.</b> 3 components explain about 90% of variance</sub></td>
  </tr>
</table>

<details>
<summary><b>More data exploration</b></summary>
<br>

<table>
  <tr>
    <td align="center" width="50%"><img src="images/viscous_forces_over_time.png" alt="Viscous force components over simulation time"></td>
    <td align="center" width="50%"><img src="images/pca_loadings.png" alt="PCA loadings heatmap"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Viscous forces</b> are much smaller than pressure forces (about 2 N or less, against roughly 40 to 210 N)</sub></td>
    <td align="center"><sub><b>PCA loadings:</b> which original features define each component</sub></td>
  </tr>
</table>

<p align="center">
  <img src="images/train_test_distributions.png" alt="Train and test target distributions overlapping closely" width="70%">
</p>
<p align="center"><sub><b>Split check.</b> Train and test targets cover the same narrow range. The test split holds none of the extreme start-up values (its lowest CL/CD is about 3.1).</sub></p>

</details>

## Results

### Models compared

R² (higher is better). *Test* is the single 80/20 split (1,000 held-out timesteps); *CV* is the mean ± SD over the 5 cross-validation folds.

| Model | CL/CD: test R² | CL/CD: CV R² | CLF/CL: test R² | CLF/CL: CV R² |
|---|---|---|---|---|
| PCA Regression (baseline) | −1.460 | −2.04 ± 2.29 | 0.763 | 0.735 ± 0.131 |
| LASSO Regression | 0.285 | 0.221 ± 0.145 | 0.973 | 0.938 ± 0.059 |
| Ridge Regression | 0.202 | 0.191 ± 0.150 | 0.969 | **0.948 ± 0.039** |
| **Random Forest** | **0.973** | **0.660 ± 0.457** | **0.981** | 0.860 ± 0.145 |

<p align="center">
  <img src="images/final_model_comparison.png" alt="Bar charts of test set R-squared for each model, for CL/CD and for CLF/CL. PCA regression is negative for CL/CD; Random Forest is close to 1" width="90%">
</p>

For reference, the same test split in MSE:

| Model | CL/CD MSE | CLF/CL MSE |
|---|---|---|
| PCA Regression (baseline) | 0.020249 | 0.000009 |
| LASSO Regression | 0.005883 | 0.000001 |
| Ridge Regression | 0.006566 | 0.000001 |
| **Random Forest** | **0.000220** | **0.000001** |

**CL/CD.** Random Forest is the only model that explains most of the variance (test R² 0.973, CV mean 0.660), against at most 0.285 for the linear methods. PCA regression is worse than predicting the mean (R² −1.46): its MSE of 0.020 looks small, but CL/CD varies by only about 0.09 around its mean in the test set, so a typical error of 0.14 is larger than that spread. In MSE terms on the test split, Random Forest is about 92× lower than PCA and about 27× lower than LASSO. (Random Forest's MSE moves by roughly 10 to 15% with the order of the training rows alone, 0.000220 versus 0.000251 in the degradation study, so these ratios are approximate.)

**CLF/CL.** All three non-PCA models do well on the test split (R² 0.969 to 0.981), with Random Forest nominally first. Under cross-validation the order changes (Ridge 0.948, LASSO 0.938, Random Forest 0.860), and the differences are within the fold-to-fold spread, so none of the three can be called the winner. Only PCA regression is clearly behind (0.763 test, 0.735 CV).

### How stable are these scores?

A single split gives one number, so each model was also re-fitted and scored under 5-fold cross-validation over all 5,000 timesteps (scaler and PCA refitted inside every fold, hyperparameters kept at the values tuned below).

<p align="center">
  <img src="images/cv_r2_comparison.png" alt="Cross-validated R-squared per fold for each model, for CL/CD and CLF/CL. Dots are individual folds and the black diamond is the mean with one standard deviation. Random Forest has the highest mean for CL/CD but a wide spread" width="95%">
</p>

For CL/CD the Random Forest advantage is real but much less certain than the single split suggests. Its fold scores are 0.97, 0.48, 0.97, 0.95 and −0.07, so the test-split value (0.973) sits at the top of that range. A diagnostic on the out-of-fold errors shows why:

- **One fold contains the two most extreme timesteps.** Timestep 4 has CL/CD = 28.6 and timestep 3 has 10.2. The variance of CL/CD in that fold is 0.599, about 40 to 86 times that of the other folds (0.007 to 0.015). Every model's MSE there is roughly equal to that variance, so **every model scores R² ≈ 0 in that fold**.
- **A few timesteps carry most of the error.** The single worst timestep accounts for 76% (PCA regression) to 93% (Random Forest) of a model's total out-of-fold squared error, and Random Forest's five worst timesteps are 0, 3, 4, 6 and 12. The large errors come from the first dozen or so solver timesteps, not from the whole 500-step transient window.
- **Why the single split looked so good.** The test-split variance (about 0.008) matches the folds that contain no extreme start-up values. In those folds Random Forest scores 0.95 to 0.97 and its MSE is more than 10 times lower than that of every linear method.

So the cross-validated R² for CL/CD depends heavily on whether the first few solver timesteps land in the held-out data. The mean ± SD (0.660 ± 0.457) mixes folds without them (about 0.95 to 0.97) with the two folds that contain them.

### Predicted versus Actual

Each panel plots held-out test predictions against the true values; points on the dashed line are perfect. Each figure shows one model, CL/CD on the left and CLF/CL on the right.

<table>
  <tr>
    <td align="center" width="50%"><img src="images/pca_pred_vs_actual.png" alt="PCA regression predicted versus actual on the test set, for CL/CD and CLF/CL"></td>
    <td align="center" width="50%"><img src="images/lasso_pred_vs_actual.png" alt="LASSO predicted versus actual on the test set, for CL/CD and CLF/CL"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>PCA regression</b></sub></td>
    <td align="center"><sub><b>LASSO</b></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="images/ridge_pred_vs_actual.png" alt="Ridge predicted versus actual on the test set, for CL/CD and CLF/CL"></td>
    <td align="center"><img src="images/rf_pred_vs_actual.png" alt="Random Forest predicted versus actual on the test set, for CL/CD and CLF/CL"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Ridge</b></sub></td>
    <td align="center"><sub><b>Random Forest</b></sub></td>
  </tr>
</table>

For **CL/CD**, LASSO and Ridge predict a nearly constant value of about 4.7 to 4.85 whatever the true value, so their points form a flat band and miss the lower values. PCA regression scatters around 4.8 to 5.2 and makes one large miss (it predicts 0.35 where the true value is 3.1), which alone accounts for over a third of its test MSE. Random Forest follows the diagonal closely over the whole test range (about 3.1 to 5.1). The test split contains none of the most extreme start-up values (it has no CL/CD above about 5.1), which is part of why this single split looks so favorable to Random Forest (see [How stable are these scores?](#how-stable-are-these-scores)).

For **CLF/CL**, LASSO, Ridge and Random Forest all sit close to the line (test R² 0.97 to 0.98), while PCA regression lags (0.76). Because cross-validation shows Random Forest slightly behind the linear methods for this target, the choice among those three barely matters.

### Relevant features

LASSO's L1 penalty zeroes out coefficients, which doubles as feature selection. For **CL/CD** it keeps just 2 of 12 features, `PRESSURE_MOMENT_Y` and `PRESSURE_FORCE_X`, which is physically sensible because drag directly enters the CL/CD denominator. For **CLF/CL** it keeps 7 of 12. All viscous force features are zeroed out for CL/CD, consistent with their tiny magnitude. Note that for CL/CD this LASSO model explains only about 29% of the variance, so the selected features show what matters *linearly*, not that the model predicts efficiency well.

<p align="center">
  <img src="images/lasso_coefficients.png" alt="LASSO coefficients for CL/CD (only two non-zero) and CLF/CL (seven non-zero)" width="90%">
</p>

Random Forest tells a consistent story from a different angle. For CL/CD, `PRESSURE_FORCE_X` and `PRESSURE_FORCE_Y` carry the most importance; for CLF/CL, the moment features dominate, led by `VISCOUS_MOMENT_Z`, `VISCOUS_MOMENT_X` and `PRESSURE_MOMENT_Z`.

<p align="center">
  <img src="images/rf_feature_importance.png" alt="Random Forest feature importances for CL/CD and CLF/CL" width="90%">
</p>

### Amount of data models require

The degradation study retrains each model on smaller random subsets of the training data and scores it on the same fixed 1,000 timestep test set. **Each fraction is a single random draw (seed 42)**, so individual points, especially the collapses below, partly reflect which timesteps were drawn and not only the training size.

<p align="center">
  <img src="images/model_degradation.png" alt="Test R-squared against number of training samples for each model, for CL/CD and CLF/CL" width="95%">
</p>

- **Random Forest** needs roughly 1,200 training samples (30% of the data) before it is reliable for CL/CD: from there on its test R² is between 0.92 and 0.98 at every fraction. With less data it is unreliable (R² 0.16 at 200 samples, 0.40 at 400, and −4.5 at the 800-sample draw).
- **The 800-sample draw** is a collapse for PCA regression (R² −39.6), LASSO (−4.9) and Random Forest (−4.5); only Ridge stays near zero. A likely cause is that this draw contains training timesteps with extreme start-up values, but this was not checked directly.
- **PCA regression** is also unstable with large training sets (R² −8.5 at 2,800 samples and −1.5 at 4,000), so its failure is not only a small-sample effect.
- **LASSO** has R² close to zero up to 2,400 samples (except the collapse above) and reaches only 0.29 to 0.34 from 2,800 samples on. **Ridge** is the most stable linear method (R² between −0.07 and 0.29), but stable at a poor level of accuracy.
- **For CLF/CL**, LASSO is the most data-efficient (R² 0.85 at 200 samples); Ridge and Random Forest need about 800 to 1,200 samples. From 1,200 samples on, all three sit between 0.95 and 0.99, while PCA regression stays between 0.70 and 0.81.

<details>
<summary><b>Hyperparameter tuning and diagnostics</b></summary>
<br>

All hyperparameters were chosen by 5-fold cross-validation on the training set, minimising the cross-validated MSE (LASSO and Ridge: regularisation strength α; Random Forest: number of trees). On any fixed validation fold, MSE and R² rank candidate settings the same way.

<table>
  <tr>
    <td align="center" width="50%"><img src="images/lasso_alpha_tuning.png" alt="LASSO cross-validation curves over alpha"></td>
    <td align="center" width="50%"><img src="images/ridge_alpha_tuning.png" alt="Ridge cross-validation curves over alpha"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>LASSO:</b> best α = 0.174753 (CL/CD), 0.000071 (CLF/CL)</sub></td>
    <td align="center"><sub><b>Ridge:</b> best α = 21544.347 (CL/CD), 77.426 (CLF/CL)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="images/rf_tree_cv.png" alt="Random Forest cross-validation over number of trees"></td>
    <td align="center"><img src="images/ridge_coefficients.png" alt="Ridge coefficients, all retained but shrunk"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Random Forest:</b> 200 trees (CL/CD), 50 trees (CLF/CL)</sub></td>
    <td align="center"><sub><b>Ridge coefficients:</b> none zeroed, all shrunk</sub></td>
  </tr>
</table>

<p align="center">
  <img src="images/pca_residuals.png" alt="Residual plots for PCA regression" width="70%">
</p>
<p align="center"><sub><b>PCA regression residuals.</b> Most CL/CD residuals lie within ±0.5, but one reaches −2.8; together they exceed the natural spread of the target (test R² −1.46).</sub></p>

<table>
  <tr>
    <td align="center" width="50%"><img src="images/final_model_comparison_mse.png" alt="Bar charts of test set MSE for each model, for CL/CD and for CLF/CL"></td>
    <td align="center" width="50%"><img src="images/model_degradation_mse.png" alt="Test MSE against number of training samples for each model, for CL/CD and CLF/CL"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Test MSE</b> by model (same split as the R² chart)</sub></td>
    <td align="center"><sub><b>Degradation study in MSE</b> (same runs as the R² chart)</sub></td>
  </tr>
</table>

</details>

## Key Findings

- **Random Forest is the only model that explains most of the CL/CD variance** (test R² 0.973, CV mean 0.660), pointing to non-linear structure that linear methods cannot capture. Its score is much less stable than the single split suggests: fold R² ranges from −0.07 to 0.97, and the weak folds are the ones that contain the first few solver timesteps.
- **PCA regression is worse than predicting the mean for CL/CD** (test R² −1.46) and explains about three quarters of the CLF/CL variance (0.763). PCA maximises variance in the inputs, not predictive power for the targets.
- **LASSO** reduced CL/CD prediction to just 2 of 12 features (`PRESSURE_MOMENT_Y`, `PRESSURE_FORCE_X`), which is physically interpretable, as drag directly enters the CL/CD denominator, but it explains only about 29% of the CL/CD variance.
- **Ridge** was the most stable linear method across data fractions, although it never fits CL/CD well.
- **Aero balance is a near-linear target**: LASSO, Ridge and Random Forest are hard to separate (CV R² 0.86 to 0.95), and only PCA regression falls clearly behind.

> **The central finding:** the choice of regression method matters most for aerodynamic efficiency (CL/CD), where only Random Forest explains most of the variance (with high fold-to-fold variability), whereas for aero balance (CLF/CL) the regularised linear methods and Random Forest are hard to separate.

### Caveats

- **One simulation run.** Splits and folds are random, so the results measure interpolation within this run, not generalisation to other speeds, yaw angles or wing configurations.
- **CL/CD scores hinge on the first few timesteps.** Whether the extreme start-up values land in the held-out data changes the R² from about 0.97 to about 0 for every model.
- **Single random draws in the degradation study.** Repeating each fraction many times would give a more reliable data-efficiency curve.
- **Random Forest MSE is not exactly reproducible across row orderings** (roughly 10 to 15%, between 0.000220 and 0.000251), so quote it as roughly 2 × 10⁻⁴.

## Repository Contents

| File | Description |
|---|---|
| [`Predicting_Aerodynamic_Efficiency_and_Balance.ipynb`](Predicting_Aerodynamic_Efficiency_and_Balance.ipynb) | Full analysis notebook: data exploration, the derivations behind each model, results (R² and MSE), cross-validation, and discussion |
| [`f1project_dataset.csv`](f1project_dataset.csv) | CFD dataset (5,000 timesteps, 12 features + targets) |
| [`images/`](images) | Figures from the notebook, used in this README |

## Reference

Shah, 2025. *Physics-Informed Neural Networks for F1 Aerodynamics*  
[https://arxiv.org/abs/2509.01963](https://arxiv.org/abs/2509.01963)
