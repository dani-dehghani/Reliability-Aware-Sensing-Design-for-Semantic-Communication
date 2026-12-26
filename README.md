# Reliability-Aware Sensing Design for Semantic Communication under Probabilistic Channel Mismatch

This repository contains the code and results of my Master's research project. The project studies a sensing and semantic communication system in which the receiver does not only make a hard decision, but reports a full probability distribution over the possible states. The main question is how the sensing configuration should be chosen when the receiver uses a wrong model of the semantic channel, so that the reported probabilities stay useful and reliable.

All results, figures and tables in this repository can be reproduced with one command.

## Contents

1. [Motivation](#motivation)
2. [System model](#system-model)
3. [Research extensions and main results](#research-extensions-and-main-results)
4. [Repository structure](#repository-structure)
5. [Installation](#installation)
6. [How to run](#how-to-run)
7. [Figures and tables](#figures-and-tables)
8. [Testing and reproducibility](#testing-and-reproducibility)

## Motivation

In integrated sensing and semantic communication, a sensor observes a physical state, a semantic extractor turns the observation into a short token, and the token is sent over a channel to a receiver. In this project the receiver is a Bayesian receiver: it outputs a posterior probability for every state. These probabilities can later be used for sensor fusion, risk assessment or control, so they must be correct and not only the most likely state.

A problem appears when the channel at deployment is different from the channel model that the receiver uses. The receiver can still choose the right state, but with a wrong level of confidence. The amount of damage does not only depend on how large the mismatch is. It also depends on which semantic directions the sensing configuration resolves well. Two sensing designs with almost the same accuracy can therefore have very different reliability. This project investigates this interaction and uses it for sensing design.

## System model

The complete chain is

```
X  ->  Y_u  ->  Z  ->  M
```

| Symbol | Meaning |
|---|---|
| `X` | unknown state (four states from two binary factors: range and radial velocity) |
| `u`, `alpha` | sensing configuration; `alpha` moves sensing precision between range (`alpha = 1`) and velocity (`alpha = 0`) |
| `Y_u` | two-dimensional Gaussian measurement |
| `Z` | semantic token, produced by a two-bit sign extractor |
| `S_u` | state-to-token matrix, the finite experiment created by sensing and extraction |
| `W` | actual semantic channel at deployment (independent bit flips) |
| `W_hat` | channel model used by the receiver |
| `M` | symbol observed by the receiver |

The receiver computes the posterior with `W_hat`, while the data are generated with `W`. The main reliability metric is the mismatch-induced Brier loss `L_mis`, which is the extra expected Brier loss caused only by using the wrong channel model. The useful information of a design is measured by `R_task`, the reduction of Brier risk compared to a receiver that always reports the prior.

**Baseline result.** The designs `alpha = 0` and `alpha = 1` have exactly the same hard accuracy (0.4688), but with a receiver that is too optimistic about the range bit, their mismatch loss differs by a factor of **6.37**.

![Orientation control](figures/fig2_orientation_control.png)

## Research extensions and main results

All extensions use the same baseline model. Unless stated otherwise, the setting is a uniform prior, bit-flip probability 0.10 on both bits, and a receiver that assumes 0.02 for the range bit.

### Extension 1: Task informativeness and mismatch vulnerability

Minimising `L_mis` alone is not a good objective, because a sensor that gives no information is also not vulnerable. I therefore compared five design rules on the same model: maximum accuracy, maximum `R_task`, minimum `L_mis`, maximum `V_prob = R_task - L_mis`, and the weighted objective `J_lambda = R_task - lambda * L_mis`.

- The information-only design is `alpha = 0.5`. When the mismatch is in the range direction, the weighted objective moves sensing away from the range mode: `alpha* = 0.39` for `lambda = 5` and `alpha* = 0.24` for `lambda = 10`.
- At `lambda = 10` the mismatch loss is reduced by **35 %**, while the accuracy drops from 0.525 to 0.513. This is a reduction of the mismatch loss only. The total loss of this design is slightly higher (see below).
- For moderate weights the informative mode is kept. For `lambda` larger than about 15, the optimal design gives up the range mode completely (`alpha* = 0`).
- When the mismatch direction is completely uncertain (`q = 0.5`), the problem is symmetric and the optimum stays at `alpha = 0.5` until it jumps to one of the two ends.

![Pareto frontier](figures/fig3_pareto_frontier.png)

**Total expected Brier loss.** A lower mismatch loss does not automatically give a better receiver, because a larger `lambda` also removes information. The total expected Brier loss of the mismatched receiver is

```
total loss = prior risk - R_task + L_mis
```

so the design with `lambda = 1` (maximum `V_prob`) is the design with the smallest total loss. I evaluated the total loss of the designs for `lambda` = 0, 1, 5, 10 and 20 for different mismatch magnitudes. The mismatch stays on the range bit and its size is changed in two ways: the receiver assumption is varied from 0.001 to 0.45 with the true flip probability fixed at 0.10, and the true flip probability is varied from 0.02 to 0.40 with the receiver assumption fixed at 0.02. The reference is the information-only design (`lambda = 0`).

| Setting (true / assumed range flip probability) | `lambda = 1` | `lambda = 5` | `lambda = 10` | `lambda = 20` |
|---|---|---|---|---|
| 0.10 / 0.02 (baseline) | +0.00 % | -0.09 % | -0.63 % | -2.56 % |
| 0.10 / 0.20 | +0.01 % | -0.26 % | -2.39 % | -2.39 % |
| 0.10 / 0.30 | +0.19 % | -0.99 % | -0.99 % | -0.99 % |
| 0.10 / 0.40 | +1.27 % | +1.25 % | +1.25 % | +1.25 % |
| 0.10 / 0.45 | +2.64 % | +2.64 % | +2.64 % | +2.64 % |
| 0.20 / 0.02 | +0.38 % | +0.38 % | +0.38 % | +0.38 % |

The values are the improvement of the total loss over the information-only design. Negative values mean that the reliability-aware design is worse. The full table is in `results/ext1_total_loss_table.md`.

- In the baseline setting the total loss is 0.6414 for the information-only design, 0.6419 for `lambda = 5`, 0.6455 for `lambda = 10` and 0.6578 for `lambda = 20`. The reduction of the mismatch loss is paid with a larger loss of information.
- `lambda = 1` is never worse than the information-only design, but its gain is at most 0.05 % as long as the assumed value is 0.25 or lower.
- An improvement above 1 % appears only when the receiver assumption is far from the true channel (assumed 0.40 or 0.45 for a true value of 0.10). In these cases the mismatch loss is no longer small compared to `R_task`.
- When the true channel is varied, the largest gain is 0.38 % (true value 0.20). For a true value of 0.25 or more the information-only design is already `alpha = 0`, so all designs are the same.
- These conditions hold for the investigated model and parameter grid only.

![Total loss](figures/fig3b_total_loss_vs_mismatch.png)

### Extension 2: Robust sensing with channel-realizable uncertainty

The spectral worst-case bound is derived under balanced assumptions (uniform prior, doubly-stochastic matrices). It also allows any positive semidefinite mismatch, which may not come from a real channel. I compared it with the worst case over valid channels inside a Frobenius ball, searched numerically with random search and projected gradient ascent (21 values of `alpha`, 7 radii, 2 nominal channels, 3 seeds). Two channel sets were used: doubly-stochastic channels, which match the assumptions of the bound, and row-stochastic channels, which are all valid channels but lie outside these assumptions.

The numerical worst cases are **estimates**. The search does not guarantee a global optimum, so every reported value is a lower bound on the true worst case.

| Channel set | Estimate below spectral value | Estimated / spectral loss | Same robust design |
|---|---|---|---|
| doubly-stochastic | 294 of 294 cases | 0.82 to 1.00 | 14 of 14 |
| row-stochastic | 0 of 294 cases | 1.06 to 2.41 | 2 of 14 |

- For doubly-stochastic channels no estimate is above the spectral value. The estimate is close to it for an interior nominal channel and lower near the boundary of the probability simplex and for large radii. Both select the same robust design.
- For row-stochastic channels the spectral expression is used outside the assumptions of its derivation, and it is **not an upper bound** there: a valid channel with a larger loss was found in all 294 cases. The selected design is also different. The estimated robust design moves sensing away from the misjudged range mode (`alpha` around 0.25 to 0.35), and the spectral choice has up to 11.6 % more estimated worst-case loss.

**Structure of the adversarial perturbations.** The estimated worst-case channels are saved and analysed. For a uniform prior and a doubly-stochastic receiver model, the mismatch loss of a true channel `W` can be written as

```
L_mis = 1/C * sum_m ||H (d_m + c_m * W_hat[:, m])||^2 / (1 + c_m)
```

where `d_m` is column `m` of `W_hat - W` and `c_m` is the change of the column sum of `W`. With `c = 0` this is the balanced trace formula (the direct part). The term with `c_m` exists only when `W` is not doubly stochastic.

| Nominal channel | alpha | Column-sum change | Direct part / spectral | Estimated / spectral |
|---|---|---|---|---|
| near boundary | 0.0 | 1.01 x eps | 0.66 | 1.35 |
| near boundary | 0.5 | 1.51 x eps | 0.39 | 2.00 |
| near boundary | 1.0 | 1.04 x eps | 0.69 | 1.48 |
| interior | 0.0 | 0.69 x eps | 0.87 | 1.14 |
| interior | 0.5 | 1.25 x eps | 0.60 | 1.67 |
| interior | 1.0 | 1.17 x eps | 0.63 | 1.55 |

The table shows the row-stochastic set (means over the seven radii). The full table is in `results/ext2_perturbation_table.md`.

- In the doubly-stochastic set the column sums cannot change, and the direct part is the whole loss.
- In the row-stochastic set the adversary uses a large part of the radius to change the column sums. The direct part alone stays below the spectral value (0.39 to 0.87), so the excess comes from the column-sum term.
- The column-sum term contains the receiver model `W_hat`, so it is weighted by the mode gains of the nominal channel. For the near-boundary nominal channel these gains are 0.96 for the range mode and 0.80 for the velocity mode, because the receiver assumes a flip probability of 0.02 for range and 0.10 for velocity. The adversary therefore gains more through the range mode (estimated / spectral 1.48 at `alpha = 1` against 1.35 at `alpha = 0`), which explains why the robust design is not symmetric and moves towards velocity sensing.

### Extension 3: Semantic-channel probing and adaptation budget

In practice `W` must be estimated by sending known tokens. I implemented multinomial probing and compared uniform, frequency-based and sensitivity-aware probe allocation, with an oracle version and a practical two-stage version.

- All errors decrease with the number of probes as expected, and the predicted loss from the second-order formula matches the Monte Carlo results.
- The token-dependent channel is not doubly stochastic, so the general sensitivity weights are used for it, also in the two-stage rule (weights from a 20 % pilot estimate).
- Sensitivity-aware probing saves probes only when the channel is token-dependent, and the oracle saving and the practical saving are different:

| Heterogeneity h | Oracle, analytic | Oracle, Monte Carlo | Two-stage (practical), Monte Carlo |
|---|---|---|---|
| 0.00 | 0.0 % | -0.2 % ± 1.6 | -0.4 % ± 1.6 |
| 0.50 | 1.5 % | 2.9 % ± 1.5 | -0.1 % ± 1.6 |
| 1.00 | 8.8 % | 9.2 % ± 1.5 | 3.7 % ± 1.7 |
| 1.20 | 18.3 % | 20.0 % ± 1.5 | 6.9 % ± 1.7 |

- The oracle rule knows the true channel and is only an upper reference. The two-stage rule, which can be used in practice, reaches less than half of the oracle saving (N = 512 probes), and for h up to 0.75 its saving is within two standard errors of zero.
- With a non-uniform prior, the balanced sensitivity weights are worse than uniform probing (loss 3.55e-4 against 3.19e-4 at N = 512). The general weights fix this for the oracle rule (3.08e-4). The two-stage rule is equal to uniform probing there (3.19e-4).
- In the joint sensing and probing budget experiment, both parameters (sensing allocation `alpha` and budget fraction `beta`) are selected on the selection runs, and the selected configuration is evaluated on independent runs. The selected split is `beta = 0.98`, `alpha = 0.50` with 48 probes, and its final Brier loss is 0.6335 ± 0.0025.

![Probe budget scaling](figures/fig7_probe_budget_scaling.png)

### General-model validation

The balanced formulas only hold for a uniform prior and doubly-stochastic matrices. For the general case I derived a local quadratic approximation of `L_mis` and compared it with the exact value for four priors, three channels and three mismatch types (6000 evaluations).

- The quadratic approximation has a median relative error of 0.5 to 1 % at mismatch size 0.01 and 4 to 10 % at 0.1. The error grows linearly with the mismatch size, as expected for a second-order approximation.
- The balanced trace formula has an error of 23 to 87 % in the same cases, even for very small mismatch.
- At a realistic mismatch level, the quadratic approximation selects the same least-vulnerable design as the exact loss in 20 of 20 cases.

### Extension 4: Reliability beyond the Brier score

To check that the results are not specific to the Brier score, I repeated the main experiments with the logarithmic score (KL divergence between the true and the reported posterior), using exactly the same configurations and random samples.

- For the directional mismatch of Extension 1, both scores rank all 101 sensing designs in the same order (Spearman correlation 1.000) and select the same designs.
- The log score is more conservative. It penalises the vulnerable direction 1.6 to 3.3 times more, so the design rule moves away from the misjudged mode earlier.
- In the probing experiment, the best allocation rule agrees under both scores at all budgets, within Monte Carlo error.
- The two scores disagree when the receiver is overconfident about the whole channel. In this case the Brier score prefers a specialised design and the log score prefers a balanced one. Inspection of the posteriors shows that the log score strongly punishes the under-weighting of unlikely states.

### Summary of design choices

The table below shows the design selected by some of the criteria, all evaluated in the same setting. The required probe budget is the number of probes needed for an excess Brier loss of at most `1e-4` after channel estimation. The full table is in `results/summary_tables.md`.

| Criterion | alpha | Accuracy | L_mis vs information-only | Total Brier loss | Required probes |
|---|---|---|---|---|---|
| maximum accuracy / maximum R_task | 0.50 | 0.525 | 0 % | 0.6414 | 2394 |
| J_lambda, lambda = 10 | 0.24 | 0.513 | -35 % | 0.6455 | 2250 |
| realizable robust, row-stochastic | 0.35 | 0.521 | -19 % | 0.6426 | 2346 |
| minimum L_mis | 0.00 | 0.469 | -79 % | 0.6578 | 1860 |

A design that moves away from the vulnerable mode has a lower mismatch loss and needs fewer probes to reach the same reliability (up to 22 % fewer), but in this setting its total Brier loss is higher. The predicted budgets were checked by Monte Carlo simulation and agree within 2 %.

## Repository structure

```
configs/
  baseline.json          model parameters and base random seed
src/
  sensing.py             state means, covariance, sampling
  semantic.py            sign extractor, analytic and Monte Carlo S_u
  channel.py             actual and nominal bit-flip channels
  posterior.py           end-to-end likelihood, evidence and posteriors
  metrics.py             Brier loss, L_mis, R_task, design objectives, log score
  sensitivity.py         Gram matrices, trace formula, spectral bound, quadratic approximation
  design.py              alpha sweeps, design rules, Pareto front, alpha* map
  robust.py              channel projections and worst-case search
  probing.py             probing, allocation rules, probe-budget prediction
experiments/
  make_system_diagram.py Figure 1
  exp00_baseline.py      baseline checks and Figure 2
  exp01_task_vs_mismatch.py  Extension 1
  exp02_general_model.py general-model validation
  exp03_robust_realizable.py Extension 2
  exp04_probing.py       Extension 3
  exp05_scoring_rules.py Extension 4
  make_summary_tables.py summary tables
  run_all.py             runs the full pipeline
tests/                   numerical checks and unit tests
results/                 saved results (JSON) and tables
figures/                 saved figures (PNG)
```

## Installation

The project uses Python 3.13. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` contains the direct dependencies (NumPy, SciPy, Matplotlib, pytest) with fixed versions. `requirements-lock.txt` contains the complete environment that was used to produce the results.

## How to run

Run everything (tests first, then all experiments):

```powershell
.\.venv\Scripts\python.exe -m experiments.run_all
```

Faster run that reuses the saved worst-case search of Extension 2:

```powershell
.\.venv\Scripts\python.exe -m experiments.run_all --quick
```

Run a single experiment:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp01_task_vs_mismatch
```

The scripts must be started as modules from the project root (`-m experiments.<name>`). Starting them as files, for example `python experiments/exp01_task_vs_mismatch.py`, fails with `No module named src`.

## Figures and tables

| Output | Script |
|---|---|
| Figure 1: system diagram | `make_system_diagram` |
| Figure 2: orientation control, `control_table.md` | `exp00_baseline` |
| Figure 3: Pareto frontier, Figure 3b: total loss vs mismatch magnitude, Figure 4: optimal allocation map, `ext1_total_loss_table.md` | `exp01_task_vs_mismatch` |
| Figure 5: general-model validation | `exp02_general_model` |
| Figures 6 and 6b: spectral vs realizable worst case, `ext2_perturbation_table.md` | `exp03_robust_realizable` |
| Figures 7 and 7b: probe budget and probe saving, Figure 8: joint budget map | `exp04_probing` |
| Figure 9: Brier vs log score | `exp05_scoring_rules` |
| `summary_tables.md`: matched-control and extension summary tables | `make_summary_tables` |

`exp03_robust_realizable --figures-only` rebuilds Figures 6 and 6b from the saved results without repeating the search. `exp05_scoring_rules` and `make_summary_tables` read results saved by the earlier scripts, so `run_all` runs the scripts in the correct order.

## Testing and reproducibility

- The test suite checks, among other things, that all probability matrices and posteriors are normalised, that `L_mis` is zero for a matched receiver, that the exact identity and the trace formula agree with the direct computation, that `R_task` agrees with the risk difference, that probe estimates converge to the true channel, that all channels found by the worst-case search are valid, and that the split of the mismatch loss into the direct part and the column-sum part agrees with the exact loss.
- `run_all` runs the tests first and stops if any test fails.
- All random numbers are generated from the seed in `configs/baseline.json`. Running the full pipeline twice gives identical result files.
- Model selection and final evaluation use different random seeds. In the joint budget experiment the evaluation runs are not used for the selection.
- Every experiment saves its parameters and metrics as JSON in `results/`, and all figures and tables are created from these saved results.

Run the tests alone with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
