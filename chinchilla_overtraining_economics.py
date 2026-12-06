
# %% Setup: pinned installs, imports, seeds
%pip install -q "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import math
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
import scipy
import matplotlib
from scipy.optimize import minimize_scalar

SEED = 0
np.random.seed(SEED)  # nothing here is random; seeded anyway so readers' extensions stay reproducible
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
print(f"numpy {np.__version__} | scipy {scipy.__version__} | matplotlib {matplotlib.__version__}")

# %% Chinchilla law and compute-optimal closed form
@dataclass(frozen=True)
class ScalingFit:
    """Parametric loss L(N, D) = E + A N^-alpha + B D^-beta."""
    name: str
    E: float
    A: float
    B: float
    alpha: float
    beta: float

    def loss(self, N, D):
        return self.E + self.A * N ** -self.alpha + self.B * D ** -self.beta


HOFFMANN = ScalingFit("Hoffmann 2022", E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)
EPOCH = ScalingFit("Epoch 2024", E=1.82, A=482.01, B=2085.43, alpha=0.3478, beta=0.3658)


def chinchilla_optimum(fit: ScalingFit, C: float) -> tuple[float, float]:
    """Minimize L(N, D) subject to 6ND = C. Balance: alpha A N^-alpha = beta B D^-beta."""
    a, b = fit.alpha, fit.beta
    G = (a * fit.A / (b * fit.B)) ** (1 / (a + b))
    N = G * (C / 6) ** (b / (a + b))  # N* grows as C^(beta / (alpha + beta))
    return N, C / (6 * N)


print(f"{'C (FLOPs)':>10} | {'Epoch N*':>9} {'D*':>9} {'D/N':>5} | {'Hoffmann D/N':>12}")
for C in [1e21, 1e22, 1e23, 1e24, 1e25]:
    N, D = chinchilla_optimum(EPOCH, C)
    Nh, Dh = chinchilla_optimum(HOFFMANN, C)
    print(f"{C:>10.0e} | {N:>9.2e} {D:>9.2e} {D / N:>5.1f} | {Dh / Nh:>12.1f}")

# Geometry: iso-loss contours vs iso-compute lines (straight lines of slope -1 in log-log space)
logN, logD = np.meshgrid(np.linspace(8.5, 12, 300), np.linspace(10, 14, 300))
fig, ax = plt.subplots(figsize=(6.5, 5))
cs = ax.contour(logN, logD, EPOCH.loss(10 ** logN, 10 ** logD), levels=np.arange(1.95, 2.45, 0.05), cmap="viridis")
ax.clabel(cs, fmt="%.2f", fontsize=7)
for C in [1e21, 1e22, 1e23, 1e24, 1e25]:
    n = np.linspace(8.5, 12, 2)
    ax.plot(n, np.log10(C / 6) - n, "k:", lw=0.8)
    N, D = chinchilla_optimum(EPOCH, C)
    ax.plot(np.log10(N), np.log10(D), "ro", ms=5)
ax.plot([8.5, 12], [8.5 + np.log10(20), 12 + np.log10(20)], "r--", lw=1, label="D = 20 N")
ax.set(xlim=(8.5, 12), ylim=(10, 14), xlabel="log10 N (parameters)", ylabel="log10 D (training tokens)",
       title="Compute-optimal = iso-loss tangent to iso-compute (Epoch fit)")
ax.legend(loc="upper left")
plt.show()

# %% Inference-aware optimizer on the iso-loss curve
C_REF = 1e23
N_CH, D_CH = chinchilla_optimum(EPOCH, C_REF)  # a ~30B Chinchilla-optimal model
L0 = EPOCH.loss(N_CH, D_CH)                   # the target loss every model below must hit


def lifecycle_cost(N, D_tr, D_inf, cost_ratio=1.0):
    """Training (6 N D_tr) plus serving (2 N per token), serving FLOPs weighted by cost_ratio."""
    return 6 * N * D_tr + cost_ratio * 2 * N * D_inf


def tokens_on_iso_loss(fit: ScalingFit, N: float, L0: float) -> float:
    """Solve L(N, D) = L0 for D: the training tokens a model of size N needs (inf if it never gets there)."""
    gap = L0 - fit.E - fit.A * N ** -fit.alpha
    return (fit.B / gap) ** (1 / fit.beta) if gap > 0 else math.inf


def lifecycle_optimum(fit: ScalingFit, L0: float, D_inf: float, cost_ratio: float = 1.0) -> tuple[float, float]:
    """Minimize lifecycle cost on the iso-loss curve L(N, D_tr) = L0 (constraint eliminated by solving for D)."""
    N_floor = (fit.A / (L0 - fit.E)) ** (1 / fit.alpha)  # below this size, infinite data still misses L0
    cost_at = lambda logN: math.log(lifecycle_cost(10 ** logN, tokens_on_iso_loss(fit, 10 ** logN, L0), D_inf, cost_ratio))
    res = minimize_scalar(cost_at, bounds=(math.log10(N_floor) + 1e-6, 12.0), method="bounded", options={"xatol": 1e-10})
    N = 10 ** res.x
    return N, tokens_on_iso_loss(fit, N, L0)


def balance_ratio(fit: ScalingFit, N: float, D: float) -> float:
    """Left side of the optimality condition: alpha A N^-alpha / (beta B D^-beta)."""
    return (fit.alpha * fit.A * N ** -fit.alpha) / (fit.beta * fit.B * D ** -fit.beta)


print(f"Target loss L0 = {L0:.4f}  (Chinchilla-optimal at C=1e23: N={N_CH:.2e}, D={D_CH:.2e})\n")
print(f"{'D_inf':>8} | {'N*':>9} {'D_tr*':>9} {'D/N':>7} | {'LHS':>7} {'1+D_inf/3D':>10}")
D_INF_GRID = np.logspace(10, 15, 26)
sweep = []
for D_inf in np.concatenate([[0.0], D_INF_GRID]):
    N, D = lifecycle_optimum(EPOCH, L0, D_inf)
    sweep.append((D_inf, N, D))
    if D_inf == 0 or math.log10(D_inf) % 1 == 0:
        print(f"{D_inf:>8.0e} | {N:>9.2e} {D:>9.2e} {D / N:>7.0f} | {balance_ratio(EPOCH, N, D):>7.3f} {1 + D_inf / (3 * D):>10.3f}")
print(f"\nD_inf = 0 reproduces cell 2: N* matches closed form -> {np.isclose(sweep[0][1], N_CH, rtol=1e-3)}")

sweep = np.array(sweep[1:])
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.loglog(sweep[:, 0], sweep[:, 1], "b-", label="N* (parameters)")
ax.loglog(sweep[:, 0], sweep[:, 2] / sweep[:, 1], "r-", label="D_tr* / N* (tokens per param)")
ax.axhline(N_CH, color="b", ls=":", lw=1)
ax.set(xlabel="lifetime served tokens D_inf", title=f"Fixed loss L0 = {L0:.3f}: serving demand shrinks the model")
ax.legend()
plt.show()

# %% Dollar-weighted inference
COST_RATIOS = [1.0, 5.0, 10.0]  # c_inf / c_tr: how much more a serving FLOP costs than a training FLOP
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for c in COST_RATIOS:
    Ns = [lifecycle_optimum(EPOCH, L0, D_inf, cost_ratio=c)[0] for D_inf in D_INF_GRID]
    ax.loglog(D_INF_GRID, Ns, label=f"c_inf / c_tr = {c:g}")
ax.set(xlabel="lifetime served tokens D_inf", ylabel="optimal N*", title="Pricier inference = more traffic, same curve")
ax.legend()

# The condition only ever sees c * D_inf, so cost ratio 10 at D_inf equals ratio 1 at 10 * D_inf
same = [np.allclose(lifecycle_optimum(EPOCH, L0, D_inf, cost_ratio=10.0),
                    lifecycle_optimum(EPOCH, L0, 10 * D_inf, cost_ratio=1.0), rtol=1e-3)
        for D_inf in [1e11, 1e12, 1e13]]
print(f"ratio 10 @ D_inf  ==  ratio 1 @ 10*D_inf : {same}")
for c in COST_RATIOS:
    N, D = lifecycle_optimum(EPOCH, L0, 1e13, cost_ratio=c)
    print(f"D_inf = 1e13, c = {c:>4g}: N* = {N:.2e}, D_tr*/N* = {D / N:,.0f}")
plt.show()

# %% Lifecycle cost and breakeven
COST_RATIO = 5.0  # illustrative decode-vs-training cost gap
train_ch = 6 * N_CH * D_CH
print(f"Chinchilla-optimal: N = {N_CH / 1e9:.1f}B, D = {D_CH / 1e12:.2f}T, train = {train_ch:.2e} FLOPs\n")
print(f"{'N':>5} {'D_tr':>7} {'D/N':>6} {'train x':>8} | {'breakeven tokens':>16} | days @ 1e9 / 1e10 / 1e11 tok/day")
for N_ot in [6e9, 8e9, 10e9, 14e9, 20e9]:
    D_ot = tokens_on_iso_loss(EPOCH, N_ot, L0)
    premium = 6 * N_ot * D_ot - train_ch
    breakeven = premium / (COST_RATIO * 2 * (N_CH - N_ot))  # served tokens where the totals cross
    days = "  ".join(f"{breakeven / r:>7,.0f}" for r in [1e9, 1e10, 1e11])
    print(f"{N_ot / 1e9:>4.0f}B {D_ot / 1e12:>6.2f}T {D_ot / N_ot:>6.0f} {6 * N_ot * D_ot / train_ch:>8.2f} | {breakeven:>16.2e} | {days}")

N_OT = 8e9
D_OT = tokens_on_iso_loss(EPOCH, N_OT, L0)
TRAFFIC = 1e11  # served tokens per day, illustrative for a widely deployed model
days = np.linspace(0, 60, 400)
for N, D, name in [(N_CH, D_CH, f"Chinchilla {N_CH / 1e9:.1f}B"), (N_OT, D_OT, "overtrained 8B")]:
    plt.plot(days, lifecycle_cost(N, D, days * TRAFFIC, COST_RATIO) / train_ch, label=name)
day_cross = (6 * N_OT * D_OT - train_ch) / (COST_RATIO * 2 * (N_CH - N_OT)) / TRAFFIC
plt.axvline(day_cross, color="gray", ls=":", label=f"breakeven: day {day_cross:.0f}")
plt.gca().set(xlabel="days of serving at 1e11 tokens/day", ylabel="cost / Chinchilla training cost",
              title=f"Same loss, c_inf/c_tr = {COST_RATIO:g}")
plt.legend()
plt.show()

# %% Hardware cliffs
BYTES_PER_PARAM = 2.0 * 1.2  # bf16 weights + 20% headroom for KV cache / activations
TIERS = [(24e9, 0.7, "1x24GB"), (80e9, 1.0, "1x80GB"), (160e9, 1.3, "2x80GB TP"),
         (320e9, 1.6, "4x80GB TP"), (640e9, 1.9, "8x80GB TP")]  # (VRAM, serving-cost multiplier, label)


def serving_multiplier(N):
    """Step penalty: cheaper single small GPU, extra all-reduce overhead for each tensor-parallel tier."""
    mem = np.asarray(N, dtype=float) * BYTES_PER_PARAM
    return np.select([mem <= v for v, _, _ in TIERS], [m for _, m, _ in TIERS], default=np.inf)


def constrained_optimum(D_inf: float, cost_ratio: float, hardware: bool) -> float:
    """Grid search along the iso-loss curve (the step penalty breaks gradient-based solvers)."""
    Ns = np.logspace(9.65, 11.3, 6000)
    Ds = np.array([tokens_on_iso_loss(EPOCH, n, L0) for n in Ns])
    mult = serving_multiplier(Ns) if hardware else 1.0
    return Ns[np.argmin(6 * Ns * Ds + cost_ratio * 2 * Ns * D_inf * mult)]


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
D_INF_DEMO = 6e12
logN, logD = np.meshgrid(np.linspace(9.6, 11.3, 400), np.linspace(11, 14, 400))
cost = 6 * 10 ** logN * 10 ** logD + 2 * 10 ** logN * D_INF_DEMO * serving_multiplier(10 ** logN)
ax1.pcolormesh(logN, logD, np.log10(cost), cmap="magma", shading="auto")
ax1.contour(logN, logD, EPOCH.loss(10 ** logN, 10 ** logD), levels=[L0], colors="c")
for N_star, mk, lab in [(constrained_optimum(D_INF_DEMO, 1, False), "wo", "smooth optimum"),
                        (constrained_optimum(D_INF_DEMO, 1, True), "c*", "with VRAM cliffs")]:
    ax1.plot(np.log10(N_star), np.log10(tokens_on_iso_loss(EPOCH, N_star, L0)), mk, ms=10, label=f"{lab}: {N_star / 1e9:.1f}B")
for v, _, lab in TIERS[:3]:
    ax1.axvline(np.log10(v / BYTES_PER_PARAM), color="w", ls="--", lw=0.8)
ax1.set(xlabel="log10 N", ylabel="log10 D_tr", title=f"log10 lifecycle cost, D_inf = {D_INF_DEMO:.0e}")
ax1.legend(loc="upper right", fontsize=8)

smooth = [constrained_optimum(d, 1, False) for d in D_INF_GRID]
stepped = [constrained_optimum(d, 1, True) for d in D_INF_GRID]
ax2.semilogx(D_INF_GRID, np.array(smooth) / 1e9, "k--", label="smooth optimum")
ax2.semilogx(D_INF_GRID, np.array(stepped) / 1e9, "c-", lw=2, label="with VRAM cliffs")
for v, _, lab in TIERS[:2]:
    ax2.axhline(v / BYTES_PER_PARAM / 1e9, color="gray", ls=":", lw=1)
    ax2.text(D_INF_GRID[0], v / BYTES_PER_PARAM / 1e9 + 0.5, f"{lab} limit", fontsize=8)
ax2.set(xlabel="lifetime served tokens D_inf", ylabel="N* (billions)", title="Optima stick just below memory tiers")
ax2.legend()
for v, _, lab in TIERS:
    print(f"{lab:>10}: fits N <= {v / BYTES_PER_PARAM / 1e9:6.1f}B")
plt.show()

# %% Reading a model card
N_CARD, D_CARD = 8e9, 15e12  # an 8B model trained on 15T tokens
L_card = EPOCH.loss(N_CARD, D_CARD)
lhs = balance_ratio(EPOCH, N_CARD, D_CARD)
print(f"8B @ 15T: D/N = {D_CARD / N_CARD:,.0f} (~{D_CARD / N_CARD / 20:.0f}x Chinchilla), loss = {L_card:.4f}")
for c in [1.0, 5.0, 10.0]:
    implied = 3 * D_CARD * (lhs - 1) / c  # invert  LHS = 1 + c * D_inf / (3 D)
    print(f"  optimal if lifetime serving D_inf ~ {implied:.1e} tokens  (c_inf/c_tr = {c:g})")

C_same = 6 * N_CARD * D_CARD
lo, hi = 1e20, 1e26  # bisect on compute for the Chinchilla model with the same loss
for _ in range(100):
    mid = math.sqrt(lo * hi)
    lo, hi = (mid, hi) if EPOCH.loss(*chinchilla_optimum(EPOCH, mid)) > L_card else (lo, mid)
N_eq, D_eq = chinchilla_optimum(EPOCH, hi)
print(f"Chinchilla model with same loss: {N_eq / 1e9:.1f}B on {D_eq / 1e12:.2f}T "
      f"(training FLOPs {C_same / (6 * N_eq * D_eq):.1f}x cheaper, serving {N_eq / N_CARD:.1f}x pricier per token)\n")

R_STAR = 15.4  # Muennighoff et al.: value of repeated tokens decays exponentially, e-folding scale ~15 extra epochs
UNIQUE = 5e12  # illustrative pool of unique tokens
print(f"Unique pool {UNIQUE / 1e12:.0f}T, repeated:  epochs -> effective tokens -> loss of an 8B model")
for epochs in [1, 2, 3, 4, 8, 16, 32]:
    R = epochs - 1
    D_eff = UNIQUE + UNIQUE * R_STAR * (1 - math.exp(-R / R_STAR))
    print(f"  {epochs:>3} epochs ({epochs * UNIQUE / 1e12:>5.0f}T seen) -> {D_eff / 1e12:5.1f}T effective "
          f"({D_eff / (epochs * UNIQUE):4.0%}) -> loss {EPOCH.loss(N_CARD, D_eff):.4f}")
print(f"  ceiling: {UNIQUE * (1 + R_STAR) / 1e12:.0f}T effective tokens no matter how many epochs")
