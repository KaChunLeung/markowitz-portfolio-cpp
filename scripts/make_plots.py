"""
make_plots.py -- Visualise the Markowitz backtest produced by portfolioSolver.

Reads the CSV tables in ../results and writes PNG figures to ../plots.
Run:  python scripts/make_plots.py   (from the project root)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "plots")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def load_csv(name):
    path = os.path.join(RES, name)
    return np.genfromtxt(path, delimiter=",", names=True)

# ---------------------------------------------------------------- data ------
fr = load_csv("frontier_by_target.csv")
detail = load_csv("backtest_detail.csv")

tgt   = fr["target_return"] * 100
is_std  = fr["avg_in_sample_std"] * 100
oos_ret = fr["avg_realized_return"] * 100
oos_std = fr["realized_std_avgcov"] * 100
oos_stdpath = fr["realized_std_path"] * 100
sharpe = fr["sharpe_path"]
lev = fr["avg_gross_leverage"]
totret = fr["total_return_pct"]
maxdd = fr["max_drawdown"] * 100
cgit = fr["cg_avg_iterations"]

ACCENT = "#1f5fa8"
RED = "#c0392b"
GREEN = "#1e8449"

# --- Fig 1: efficient frontier, in-sample vs out-of-sample -------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(is_std, tgt, "o-", color=ACCENT, label="In-sample (predicted) frontier")
ax.plot(oos_std, oos_ret, "s-", color=RED, label="Out-of-sample (realised) frontier")
for x, y, t in zip(is_std, tgt, tgt):
    if t in (tgt[0], tgt[-1]):
        ax.annotate(f"{t:.0f}%", (x, y), textcoords="offset points", xytext=(6, 2),
                    color=ACCENT, fontsize=8)
ax.set_xlabel("Portfolio risk  (std of return, % per day)")
ax.set_ylabel("Portfolio return  (% per day)")
ax.set_title("Efficient frontier: promised in-sample vs delivered out-of-sample")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_efficient_frontier.png")); plt.close(fig)

# --- Fig 2: target/predicted vs realised return ------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(tgt, tgt, "--", color="gray", label="Target = in-sample return")
ax.plot(tgt, oos_ret, "s-", color=RED, label="Realised out-of-sample return")
ax.set_xlabel("Target return  (% per day)")
ax.set_ylabel("Average return  (% per day)")
ax.set_title("The Markowitz promise vs reality")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_return_vs_target.png")); plt.close(fig)

# --- Fig 3: risk vs target ---------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(tgt, is_std, "o-", color=ACCENT, label="In-sample risk")
ax.plot(tgt, oos_std, "s-", color=RED, label="Out-of-sample risk (w'Σ_oos w)")
ax.plot(tgt, oos_stdpath, "^-", color="#8e44ad", label="Realised path volatility")
ax.set_xlabel("Target return  (% per day)")
ax.set_ylabel("Risk  (std of return, % per day)")
ax.set_title("Risk inflation out-of-sample")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_risk_vs_target.png")); plt.close(fig)

# --- Fig 4: Sharpe ratio vs target ------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(tgt, sharpe, "o-", color=GREEN)
ibest = int(np.argmax(sharpe))
ax.scatter([tgt[ibest]], [sharpe[ibest]], color=RED, zorder=5,
           label=f"best: target {tgt[ibest]:.1f}%  (Sharpe {sharpe[ibest]:.3f})")
ax.set_xlabel("Target return  (% per day)")
ax.set_ylabel("Out-of-sample Sharpe ratio (daily)")
ax.set_title("Risk-adjusted performance is best for low-target portfolios")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_sharpe_vs_target.png")); plt.close(fig)

# --- Fig 5: wealth paths for selected targets --------------------------------
wp = load_csv("wealth_paths.csv")
names = wp.dtype.names[1:]  # skip 'day'
days = wp["day"]
sel_idx = [0, 3, 6, 10, 19]  # 0%, ~1.6%, ~3.2%, ~5.3%, 10%
fig, ax = plt.subplots(figsize=(8, 5))
cmap = plt.cm.viridis(np.linspace(0, 0.9, len(sel_idx)))
for c, i in zip(cmap, sel_idx):
    w = wp[names[i]]
    ax.plot(days, np.maximum(w, 1e-6), color=c, label=f"target {tgt[i]:.1f}%")
ax.set_yscale("log")
ax.axhline(1.0, color="gray", lw=0.8, ls="--")
ax.set_xlabel("Out-of-sample day (rebalanced every 12 days)")
ax.set_ylabel("Cumulative wealth (start = 1, log scale)")
ax.set_title("Rebalanced wealth: low targets compound, high targets blow up")
ax.legend(ncol=2, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_wealth_paths.png")); plt.close(fig)

# --- Fig 6: leverage and drawdown vs target ----------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(tgt, lev, "o-", color=ACCENT, label="Gross leverage  Σ|w|")
ax.set_xlabel("Target return  (% per day)")
ax.set_ylabel("Gross leverage  (Σ|w|)", color=ACCENT)
ax.tick_params(axis="y", labelcolor=ACCENT)
ax2 = ax.twinx(); ax2.grid(False)
ax2.plot(tgt, maxdd, "s-", color=RED, label="Max drawdown")
ax2.set_ylabel("Max drawdown (%)", color=RED)
ax2.tick_params(axis="y", labelcolor=RED)
ax.set_title("Leverage and tail risk explode with the target return")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_leverage_drawdown.png")); plt.close(fig)

# --- Fig 7: per-window realised vs predicted (dispersion) --------------------
fig, ax = plt.subplots(figsize=(7, 5))
for ti, color in [(0, ACCENT), (10, "#e67e22"), (19, RED)]:
    t = tgt[ti]
    mask = np.isclose(detail["target_return"] * 100, t)
    rr = detail["realized_return"][mask] * 100
    ax.scatter(np.full(rr.shape, t), rr, s=14, alpha=0.5, color=color)
    ax.scatter([t], [rr.mean()], marker="_", s=400, color="black", zorder=5)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("Target return  (% per day)")
ax.set_ylabel("Realised return per window  (% per day)")
ax.set_title("Out-of-sample realised returns scatter wildly around the target")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig7_realized_scatter.png")); plt.close(fig)

# --- Fig 8: first-window weights heatmap -------------------------------------
ww = np.genfromtxt(os.path.join(RES, "first_window_weights.csv"),
                   delimiter=",", names=True)
wnames = ww.dtype.names[1:]
W = np.vstack([ww[nm] for nm in wnames])  # [target][asset]
fig, ax = plt.subplots(figsize=(9, 5))
vmax = np.percentile(np.abs(W), 99)
im = ax.imshow(W, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
               extent=[0, W.shape[1], tgt[-1], tgt[0]])
ax.set_xlabel("Asset index")
ax.set_ylabel("Target return (% per day)")
ax.set_title("First-window optimal weights: long/short positions grow with target")
fig.colorbar(im, ax=ax, label="weight")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig8_weights_heatmap.png")); plt.close(fig)

# --- Fig 9: CG accuracy vs tolerance (reproduces C++ verification) -----------
data = np.loadtxt(os.path.join(ROOT, "data", "asset_returns.csv"), delimiter=",")
n = data.shape[1]
mean = data.mean(0); cov = np.cov(data, rowvar=False); e = np.ones(n)
A = np.zeros((n + 2, n + 2)); A[:n, :n] = cov; A[:n, n] = -mean; A[:n, n + 1] = -e
A[n, :n] = -mean; A[n + 1, :n] = -e
b = np.zeros(n + 2); b[n] = -0.03; b[n + 1] = -1
xd = np.linalg.solve(A, b)
def cg(tol, maxit=5000):
    x = np.ones(n + 2); s = b - A @ x; p = s.copy(); rs = s @ s; k = 0
    errs = []
    while rs > tol and k < maxit:
        Ap = A @ p; alpha = rs / (p @ Ap); x = x + alpha * p; s = s - alpha * Ap
        rsn = s @ s; p = s + (rsn / rs) * p; rs = rsn; k += 1
        errs.append(np.linalg.norm(x[:n] - xd[:n]))
    return errs
errs = cg(1e-20)
fig, ax = plt.subplots(figsize=(7, 5))
ax.semilogy(range(1, len(errs) + 1), errs, color=ACCENT)
ax.axhline(1e-3, color="gray", ls="--", lw=0.8)
ax.set_xlabel("Conjugate-gradient iteration")
ax.set_ylabel("‖w_cg − w_direct‖  (weight error)")
ax.set_title("CG on the indefinite KKT system: weight error vs iteration (target 3%)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig9_cg_convergence.png")); plt.close(fig)

print("Wrote figures to", OUT)
for f in sorted(os.listdir(OUT)):
    print("  ", f)
