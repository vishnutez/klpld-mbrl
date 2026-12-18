# Tabular comparison of transition smoothers (var-gaus)

The finite-MDP experiment of `notes/experiment_plan_klpld.md` ("Tabular comparison"). CPU only;
numpy, scipy, matplotlib (all in the `klpld` env).

| File | What it holds |
|---|---|
| `vargaus.py` | GPLD's var-gaus MDP (ICLR App. G), the ±4-neighbour circle graph, colouring |
| `estimators.py` | MLE, Dirichlet, SG (eq. 4), GPLD (block CD; ADMM of App. F optional), KLPLD joint (block CD) |
| `smoothing.py` | θ̄, the average neighbour weight: exact for linear smoothers, probed otherwise |
| `metrics.py` | Wasserstein-1 on the circle, TV, KL(P*‖P̂), support errors, strata |
| `planning.py` | policy iteration; exact expected return on the true MDP |
| `offline.py` | offline stage: same data for every estimator, κ grid; one unit per (method, schedule, T, dataset) |
| `online.py` | online stage: GPLD's ε-greedy protocol, regret |
| `analyze.py` | curves, best-κ table, bias/variance from the saved estimates, error-vs-smoothing figures |
| `offline.sbatch` | the full offline grid as one 112-CPU SLURM job (units are single-threaded) |
| `../tests/test_tabular.py` | solver checks against generic optimizers, probe vs exact, metrics |

## Run

```bash
python -m pytest tests/test_tabular.py -q                            # ~3 min
python -m tabular.offline --out OUT --schedules const --T 256 4096 --seeds 0 1 --jobs 8
python -m tabular.analyze OUT                                        # OUT/analysis/
sbatch tabular/offline.sbatch                                        # full grid -> ../runs/tabular/offline
python -m tabular.online --out OUT --method gpld --schedule per_state --kappa 1 --jobs 20
```

## Conventions

- **One coefficient enters every method the same way.** A schedule gives a per-row λ_s
  (`const`: κ; `global`: κ√(|S||A|/T); `per_state`: κ/√N, κ if unvisited), and the graph methods use
  edge weights W_sk (λ_s + λ_k)/2, as GPLD does. Dirichlet uses α_s = λ_s.
- **Penalties.** GPLD: λ Σ over unordered pairs W‖P_s − P_k‖² (App. F, eq. 11; the authors' code
  sums ordered pairs, i.e. 2× this). KL joint and SG: Σ_s Σ_k W_sk KL(P_k‖P_s), i.e. Jeffreys per
  unordered pair; SG is its stop-gradient equilibrium (N + L)P = c. Equal κ is **not** equal
  strength across methods, which is why results are plotted against smoothing strength.
- **Smoothing strength, the x-axis: borrowed mass** `borrow` = mean over visited (s, a) of
  TV(P̂_s, p̂_s), the mass each row moved away from its own empirical distribution. It applies to any
  estimator and does not use the truth.
- **θ̄** (1 − the own-data weight) is also recorded: exact for MLE, Dirichlet and SG, and from a
  masked finite-difference probe for GPLD and KL (`smoothing.py`; on SG the probe matches the exact
  value, tested). It is **not** a weight for GPLD: a count added at a successor the row has not
  observed, where GPLD has borrowed a little mass, moves GPLD's estimate several times more than it
  moves the MLE (own > 1, so θ̄ < 0). The L2 penalty's curvature is absolute while the likelihood's
  grows as c/P², so at low-probability entries one count dominates. KL's response stays below 1.
  This is why θ̄ cannot be the shared axis.
- **Solvers run to convergence.** GPLD: exact block-coordinate descent (each row update is App.
  F's Θ-step with ρ = 2S_s centred on the neighbour average; all unvisited rows are one exact
  block, the harmonic extension), with safeguarded Anderson acceleration. It matches App. F's
  ADMM (`solver='admm'`, also available with the paper's `fixed_iters=200`; the paper does not
  give ρ) to 1e-7, tested; ADMM is much slower when data are sparse. KL: exact block-coordinate
  descent with Lambert-W rows, warm-started from SG, with Anderson acceleration in log space.
  Stopping: one sweep changes no entry by more than 1e-10.
- **Grid:** κ ∈ 10^{-2 … 4} in half-decades, walked upward with warm starts; a dataset's walk stops
  once two consecutive steps raise `borrow` by under 1%.

## Departures from the paper's protocol (none specified there)

- Reward placement: the 0.1 / −0.8 states are drawn with `reward_seed` (default 0) from outside
  the goal region. Optimal expected return is 3041 here; the paper reports 3031.
- Evaluation is the exact expected return over 5,120 steps from a uniform start, not the mean of
  10 sampled episodes.
- Offline datasets come from the uniform random policy; dataset `seed` is one trajectory, and
  the dataset at size T is its first T transitions.
