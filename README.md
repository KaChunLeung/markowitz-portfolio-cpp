# Markowitz Portfolio Optimiser & Backtester — in modern C++

![C++](https://img.shields.io/badge/C%2B%2B-11-00599C?logo=cplusplus&logoColor=white)
![Build](https://img.shields.io/badge/build-Make%20%2F%20g%2B%2B-informational)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

A from-scratch, dependency-free C++ engine that estimates the inputs to the
**Markowitz mean–variance model**, solves for the optimal portfolio by applying
the **conjugate-gradient method** to the KKT system, and **backtests** the
strategy on a rolling, out-of-sample basis over 83 FTSE‑100 stocks and 700 daily
returns.

It also answers the question every quant course should ask but rarely does:
*does the model actually make money out-of-sample?* The short answer, delivered
by the chart below, is **mostly no — and the reason why is the interesting part.**

<p align="center">
  <img src="plots/fig1_efficient_frontier.png" width="620"
       alt="In-sample vs out-of-sample efficient frontier">
</p>

> The blue curve is the frontier the model **promises** in-sample; the red curve
> is what the market actually **delivers** out-of-sample. They are barely the same
> asset class. Everything in this repo exists to build that comparison honestly.

---

## Highlights

- 🧱 **Clean OO design** — eight single-responsibility classes wired by a clear
  data-flow pipeline; the solver sits behind an abstract interface so the
  iterative method can be swapped for, and validated against, a direct one.
- ➗ **All numerics hand-rolled** — `Vector`/`Matrix`, sample covariance,
  conjugate gradient, and Gaussian elimination, with **no external libraries**
  (builds with the two-line `Makefile`).
- 🔬 **A real numerical finding** — the KKT matrix is symmetric **indefinite**, so
  the tolerance suggested in most textbooks (`ε = 1e-6`) stops CG with the weights
  still *wrong by ‖·‖ ≈ 1.4*. This repo shows it, explains it, and fixes it.
- 📉 **An honest backtest** — 50 rolling windows, 600 out-of-sample days, 20 target
  returns, with realised return, volatility, Sharpe, leverage, drawdown and a
  fully-rebalanced wealth path for each.
- ✅ **Verified** — reproduces the reference direct solution to machine precision
  and matches an independent NumPy re-implementation to **< 4 × 10⁻⁷**.

---

## What it does

The program implements the three stages of an empirical Markowitz study:

| Stage | Description |
|------|-------------|
| **A · Estimation** | Sample mean `r̄` and unbiased covariance `Σ` over a 100-day in-sample window. |
| **B · Optimisation** | Solve `Qx = b` for the optimal weights, where `Q` is the `(n+2)×(n+2)` KKT matrix combining `Σ`, the budget constraint `eᵀw = 1`, and the target-return constraint `r̄ᵀw = r_P`. Solved by conjugate gradient. |
| **C · Backtest** | Apply the in-sample weights to the next 12 unseen days, roll forward 12 days, and repeat to the end of the data — then aggregate realised performance per target. |

With 700 days, a 100-day window and a 12-day step, this is exactly **50 windows /
600 out-of-sample days** — every day after the first window is scored once, live.

---

## Architecture

```mermaid
flowchart TD
    CSV["asset_returns.csv"] --> MD["MarketData<br/>returns[day][asset] · rolling windows"]
    MD -->|"100-day window"| PE["ParameterEstimator<br/>mean r̄ · covariance Σ"]
    PE --> MM["MarkowitzModel<br/>assembles KKT system Q, b"]
    MM -->|"Q x = b"| LS{"LinearSolver<br/>(interface)"}
    LS --> CG["ConjugateGradientSolver<br/>Algorithm 1"]
    LS --> DS["DirectSolver<br/>Gaussian elim · ground truth"]
    CG --> PF["Portfolio<br/>weights, λ, µ · rᵀw, wᵀΣw"]
    PF --> BT["Backtester<br/>rolling loop · metrics · CSV"]
    BT --> OUT["results/*.csv"]
    LA["LinearAlgebra<br/>Vector · Matrix"] -.-> PE
    LA -.-> MM
    LA -.-> CG
```

Each class does one job: `MarketData` serves windows, `ParameterEstimator`
produces moments, `MarkowitzModel` builds and caches the KKT system (once per
window — only the right-hand side changes across targets), a `LinearSolver`
solves it, `Portfolio` scores the weights against *any* set of moments, and the
`Backtester` orchestrates the roll.

---

## Key results

Pushing the target return from 0 % to 10 % per day barely moves the realised
return but multiplies realised risk **thirteen-fold**, because the optimiser
funds each extra basis point of *apparent* edge with ever more extreme long/short
leverage that is tuned to in-sample noise and wrong out-of-sample.

| Target /day | In-sample risk | **Realised** return | **Realised** risk | Sharpe | Leverage `Σ\|w\|` | Total return |
|--:|--:|--:|--:|--:|--:|--:|
| 0.0 % | 0.48 % | 0.160 % | 3.5 % | **0.045** | 8.5× | **+78 %** |
| 1.05 % | 0.75 % | 0.220 % | 5.6 % | 0.039 | 13.0× | +40 % |
| 2.11 % | 1.33 % | 0.279 % | 10.0 % | 0.028 | 23.1× | −77 % |
| 5.26 % | 3.25 % | 0.457 % | 24.3 % | 0.019 | 56.8× | −100 % |
| 10.0 % | 6.19 % | 0.724 % | 46.2 % | 0.016 | 108.3× | −100 % |

*Full 20-row table: [`results/frontier_by_target.csv`](results/frontier_by_target.csv).*

The best **risk-adjusted** portfolio is the low-target, minimum-variance corner —
the only one whose structure is stable enough to generalise. Compounding the
realised returns makes it visceral: low targets grind out a profit; aggressive
targets are wiped out.

<p align="center">
  <img src="plots/fig5_wealth_paths.png" width="49%" alt="Rebalanced wealth paths">
  <img src="plots/fig8_weights_heatmap.png" width="49%" alt="Optimal weights vs target">
</p>

<p align="center"><sub>Left: rebalanced wealth (log scale) — low targets compound, high targets blow up.
Right: optimal weights fan into huge long (red) / short (blue) bets as the target rises.</sub></p>

### The numerical twist

The KKT matrix is a **saddle-point** system: symmetric but *indefinite* (it has
negative eigenvalues), which classical conjugate gradient is not built for. Its
`Σ` block has entries of order `1e-3`, so a small residual does **not** imply
accurate weights. At the textbook tolerance `ε = 1e-6` CG halts after 10
iterations with the weights off by `‖·‖ ≈ 1.4` — even though `eᵀw = 1` and
`r̄ᵀw = target` already look perfect, because those two constraints live directly
in the residual. Driving `sᵀs → 1e-16` recovers the true solution.

<p align="center">
  <img src="plots/fig9_cg_convergence.png" width="560"
       alt="CG weight error vs iteration on the indefinite KKT system">
</p>

This is why the solver is validated against a direct factorisation, and why the
backtest runs at a tight tolerance.

---

## Build & run

Requires only a C++11 compiler (`g++`) and `make`. Python + matplotlib are used
solely to redraw the figures.

```bash
cd src
make            # builds ./portfolioSolver  (your code is held to -Wall -Werror)
make run        # runs the full verification + backtest, writing ../results/*.csv

# or explicitly:
./portfolioSolver ../data/asset_returns.csv ../results

# redraw the figures (optional)
cd ..
python scripts/make_plots.py      # writes plots/*.png
```

Running the program prints a solver **verification** block (CG vs direct solve at
several tolerances) followed by the full **backtest summary** table, then writes
the result CSVs.

---

## Project structure

```
markowitz-portfolio-cpp/
├── src/                    # C++ source (one class per header/impl pair) + Makefile
│   ├── LinearAlgebra.*     # Vector, Matrix
│   ├── MarketData.*        # data loading + rolling windows
│   ├── ParameterEstimator.*# mean & covariance          (Part A)
│   ├── MarkowitzModel.*    # KKT assembly               (Part B)
│   ├── LinearSolver.h      # abstract solver interface
│   ├── ConjugateGradientSolver.*   # Algorithm 1        (Part B)
│   ├── DirectSolver.*      # Gaussian elimination (verification)
│   ├── Portfolio.*         # weights + performance metrics
│   ├── Backtester.*        # rolling out-of-sample loop (Part C)
│   ├── main.cpp            # wiring, verification, reporting
│   └── csv.{h,cpp}         # provided CSV parser (see credits)
├── data/                   # 700×83 daily returns (+ a tiny sample)
├── results/                # example CSV outputs from a full run
├── plots/                  # figures rendered from the results
└── scripts/make_plots.py   # regenerates the figures
```

---

## Validation

- **Reference:** on the full sample at target 3 %, the direct solver returns
  `eᵀw = 1.000000`, `r̄ᵀw = 0.030000`, residual `≈ 4.5e-31`.
- **CG vs direct:** agree to `~1e-6` once the tolerance is tightened (see chart above).
- **Independent oracle:** every summary metric, for all 20 targets, matches a
  standalone NumPy backtest to **≤ 3.9 × 10⁻⁷**.

---

## What I'd build next

- **Covariance shrinkage** (Ledoit–Wolf) and mean shrinkage to tame the
  conditioning that drives the runaway leverage.
- A **no-short / leverage cap** constraint, turning the problem into an
  inequality-constrained QP — which would have prevented the ruinous books outright.
- **MINRES** in place of CG: purpose-built for symmetric indefinite systems,
  removing the tolerance fragility documented above. It slots straight into the
  existing `LinearSolver` interface.

---

## Credits & notes

- Built for *Computational Finance with C++* (Imperial College Business School).
- `src/csv.{h,cpp}` is the CSV parser supplied with the coursework (a variant of
  the classic parser from Kernighan & Pike, *The Practice of Programming*); all
  other code is my own.
- The dataset is a sample of anonymised FTSE‑100 daily returns provided for the
  exercise, included here so the project is reproducible end-to-end.

## License

[MIT](LICENSE) © 2026 Daniel Leung
