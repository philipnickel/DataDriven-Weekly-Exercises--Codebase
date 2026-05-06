# Week 4 - Exercise 7.7
# PDE-FIND: recover the Korteweg-de Vries equation
#
#     u_t + 6 u u_x + u_xxx = 0   <=>   u_t = -6 u u_x - u_xxx
#
# from spatio-temporal snapshots of a soliton-collision solution. A library of
# 10 candidate spatial-derivative / polynomial terms is regressed against u_t
# via sequential thresholded least squares (STLS / STRidge); only u u_x and
# u_xxx should survive, with coefficients close to (-6, -1).
#
# (a) Recover xi at chosen (lambda, tau) and report
# (b) Pareto sweep over threshold tau
# (c) Noise robustness sweep over sigma in {0, 1%, 5%}
# (d) Compare central FD vs. spectral spatial differentiation

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

plt.style.use("./science.mplstyle")

DATA_DIR = Path("DATA/W4-SINDy/KdV")
FIGURES_DIR = Path("figures/W4-SINDy/ex_7_7")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Load snapshots
# =============================================================================

uu = np.load(DATA_DIR / "kdv_uu.npy")  # (Nx, Nt)
xx = np.load(DATA_DIR / "kdv_xx.npy")
tt = np.load(DATA_DIR / "kdv_tt.npy")

Nx, Nt = uu.shape
dx = xx[1] - xx[0]
dt = tt[1] - tt[0]
print(f"Loaded uu: {uu.shape}, dx={dx:.4g}, dt={dt:.4g}")

# =============================================================================
# Derivative operators
# =============================================================================

K_FFT = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)


def spectral_dx(u, order=1, k_cut=None):
    """Periodic spatial derivative of order `order` via FFT (column-wise).

    If ``k_cut`` is given, modes with |k| > k_cut are zeroed out before
    the differentiation. This low-pass filter is essential when ``u``
    contains noise: the operator (i k)^n amplifies high-k components
    by k^n, so even modest white noise dominates after one or two
    derivatives. The KdV soliton spectrum decays exponentially, so a
    cutoff of a few units in k preserves the signal.
    """
    Uhat = np.fft.fft(u, axis=0)
    if k_cut is not None:
        mask = np.abs(K_FFT) <= k_cut
        Uhat = Uhat * mask[:, None]
    factor = (1j * K_FFT) ** order
    return np.real(np.fft.ifft(factor[:, None] * Uhat, axis=0))


def fd_dt4(u):
    """4th-order central FD in time, returning the interior (skip 2 cells)."""
    return (-u[:, 4:] + 8.0 * u[:, 3:-1] - 8.0 * u[:, 1:-3] + u[:, :-4]) / (12.0 * dt)


def fd_dx(u, order=1):
    """Central FD in x with periodic wrap-around."""
    if order == 1:
        return (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * dx)
    if order == 2:
        return (np.roll(u, -1, axis=0) - 2.0 * u + np.roll(u, 1, axis=0)) / dx**2
    if order == 3:
        return (
            np.roll(u, -2, axis=0)
            - 2.0 * np.roll(u, -1, axis=0)
            + 2.0 * np.roll(u, 1, axis=0)
            - np.roll(u, 2, axis=0)
        ) / (2.0 * dx**3)
    raise ValueError(f"order {order} not supported")


# Stencil for 4th-order time differentiation skips the first two and last two
# time samples; index slice into the original snapshot matrix.
T_INTERIOR = slice(2, -2)

# =============================================================================
# Library construction
# =============================================================================

LIBRARY_NAMES = [
    "1",
    "u",
    "u_x",
    "u_{xx}",
    "u_{xxx}",
    "u^2",
    "u u_x",
    "u u_{xx}",
    "u u_{xxx}",
    "u^2 u_x",
]
# Indices we expect to be active for KdV (u u_x and u_xxx)
TRUE_SUPPORT = {4, 6}
TRUE_XI = np.zeros(len(LIBRARY_NAMES))
TRUE_XI[4] = -1.0
TRUE_XI[6] = -6.0


def build_library(u, ux, uxx, uxxx):
    """Stack the 10 candidate columns into a 2D feature matrix."""
    cols = [
        np.ones_like(u),
        u,
        ux,
        uxx,
        uxxx,
        u**2,
        u * ux,
        u * uxx,
        u * uxxx,
        u**2 * ux,
    ]
    return np.stack([c.ravel() for c in cols], axis=1)


def savgol_dx(u, order, window=21, polyorder=5):
    """Spatial derivative of order ``order`` via Savitzky-Golay (periodic).

    Local polynomial fit smooths and differentiates simultaneously; this
    is the standard PDE-FIND denoising step (Rudy et al. 2017). The
    window is wrapped (mode='wrap') because our domain is periodic.
    """
    return savgol_filter(
        u, window, polyorder, deriv=order, delta=dx, axis=0, mode="wrap"
    )


def derivatives(u, mode="spectral", k_cut=None, sg_window=21, sg_order=5):
    """Return (u_x, u_xx, u_xxx) on the same grid as u."""
    if mode == "spectral":
        return (
            spectral_dx(u, 1, k_cut=k_cut),
            spectral_dx(u, 2, k_cut=k_cut),
            spectral_dx(u, 3, k_cut=k_cut),
        )
    if mode == "fd":
        return fd_dx(u, 1), fd_dx(u, 2), fd_dx(u, 3)
    if mode == "savgol":
        return (
            savgol_dx(u, 1, sg_window, sg_order),
            savgol_dx(u, 2, sg_window, sg_order),
            savgol_dx(u, 3, sg_window, sg_order),
        )
    raise ValueError(mode)


def savgol_smooth(u, window=21, polyorder=5):
    """Smooth u in space via Savitzky-Golay (periodic boundary)."""
    return savgol_filter(u, window, polyorder, deriv=0, axis=0, mode="wrap")


# =============================================================================
# STLS / STRidge sparse regression
# =============================================================================


def sindy(Theta, dX, lam=0.01, n_iter=10):
    """Sequential thresholded least squares (reused as-is from ex 7.4)."""
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    for _ in range(n_iter):
        small = np.abs(Xi) < lam
        Xi[small] = 0
        for i in range(dX.shape[1]):
            big_idx = Xi[:, i] != 0
            if np.sum(big_idx) == 0:
                continue
            Xi[big_idx, i] = np.linalg.lstsq(
                Theta[:, big_idx], dX[:, i], rcond=None
            )[0]
    return Xi


def stridge(Theta, b, lam_ridge=0.0, tau=0.5, n_iter=10):
    """Sequential thresholded ridge regression for a single target column.

    Step 0: ridge regression Xi = (Th^T Th + lam I)^-1 Th^T b
    Step k: zero coefficients with |xi_j| < tau, refit on the remaining
            columns; iterate until the support stops changing.
    """
    n_features = Theta.shape[1]
    if lam_ridge > 0.0:
        TtT = Theta.T @ Theta + lam_ridge * np.eye(n_features)
        xi = np.linalg.solve(TtT, Theta.T @ b)
    else:
        xi = np.linalg.lstsq(Theta, b, rcond=None)[0]
    prev_support = np.where(np.abs(xi) >= tau)[0]
    for _ in range(n_iter):
        keep = np.abs(xi) >= tau
        xi_new = np.zeros_like(xi)
        if np.any(keep):
            Ts = Theta[:, keep]
            if lam_ridge > 0.0:
                TtT = Ts.T @ Ts + lam_ridge * np.eye(Ts.shape[1])
                xi_new[keep] = np.linalg.solve(TtT, Ts.T @ b)
            else:
                xi_new[keep] = np.linalg.lstsq(Ts, b, rcond=None)[0]
        new_support = np.where(np.abs(xi_new) >= tau)[0]
        xi = xi_new
        if np.array_equal(new_support, prev_support):
            break
        prev_support = new_support
    return xi


def report_xi(xi, tol=1e-6, prefix="  "):
    """Pretty-print non-zero entries of the recovered coefficient vector."""
    active = np.where(np.abs(xi) > tol)[0]
    if len(active) == 0:
        print(f"{prefix}(all zero)")
    for j in active:
        print(f"{prefix}{LIBRARY_NAMES[j]:>10s} : {xi[j]: .5f}")


def fit_pde(
    u,
    lam_ridge=0.0,
    tau=0.5,
    deriv_mode="spectral",
    smooth_window=None,
    smooth_order=5,
):
    """Compute u_t (4th-order FD) and run STRidge on the 10-column library.

    When ``smooth_window`` is given the field ``u`` is smoothed in space
    via Savitzky-Golay before differentiation -- the standard PDE-FIND
    denoising step.
    """
    if smooth_window is not None:
        u_d = savgol_smooth(u, smooth_window, smooth_order)
    else:
        u_d = u
    ux, uxx, uxxx = derivatives(u_d, mode=deriv_mode)
    ut = fd_dt4(u_d)
    Theta = build_library(
        u_d[:, T_INTERIOR],
        ux[:, T_INTERIOR],
        uxx[:, T_INTERIOR],
        uxxx[:, T_INTERIOR],
    )
    b = ut.ravel()
    xi = stridge(Theta, b, lam_ridge=lam_ridge, tau=tau)
    return xi, Theta, b


# =============================================================================
# Figure: KdV space-time field
# =============================================================================

print("=" * 60)
print("7.7 -- KdV PDE-FIND")
print("=" * 60)

fig, ax = plt.subplots(figsize=(7, 4))
pcm = ax.pcolormesh(tt, xx, uu, shading="auto", cmap="RdBu_r")
ax.set_xlabel("$t$")
ax.set_ylabel("$x$")
ax.set_title("KdV two-soliton collision $u(x,t)$")
fig.colorbar(pcm, ax=ax, label="$u$")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "kdv_spacetime.pdf", bbox_inches="tight")
plt.close(fig)

# =============================================================================
# 7.7(a) -- STRidge sweep
# =============================================================================

print("\n7.7(a) -- STRidge sweep over (lambda, tau)")
ux_full, uxx_full, uxxx_full = derivatives(uu, mode="spectral")
ut_full = fd_dt4(uu)
Theta = build_library(
    uu[:, T_INTERIOR],
    ux_full[:, T_INTERIOR],
    uxx_full[:, T_INTERIOR],
    uxxx_full[:, T_INTERIOR],
)
b = ut_full.ravel()
print(f"Theta shape: {Theta.shape}, b shape: {b.shape}")

for lam_ridge in [1e-3, 1e-2, 1e-1]:
    for tau in [1e-2, 1e-1, 5e-1]:
        xi = stridge(Theta, b, lam_ridge=lam_ridge, tau=tau)
        active = [LIBRARY_NAMES[j] for j in np.where(np.abs(xi) > 1e-6)[0]]
        print(f"  lam={lam_ridge:.0e}, tau={tau:.0e} -> active={active}")

# Best settings: small ridge, tau ~ 0.5 isolates exactly the two true terms
xi_ref = stridge(Theta, b, lam_ridge=1e-3, tau=0.5)
print("\nRecovered coefficients (lam=1e-3, tau=0.5):")
report_xi(xi_ref)
print("  true:  u u_x -> -6,  u_xxx -> -1")
err_uux = abs(xi_ref[6] - (-6.0)) / 6.0 * 100
err_uxxx = abs(xi_ref[4] - (-1.0)) / 1.0 * 100
print(f"  rel. error: u u_x = {err_uux:.3f}%,  u_xxx = {err_uxxx:.3f}%")
support_clean = set(np.where(np.abs(xi_ref) > 1e-6)[0])
print(
    f"  support match {{u u_x, u_xxx}} -> {support_clean == TRUE_SUPPORT}"
)

# =============================================================================
# 7.7(b) -- Pareto sweep over the threshold tau
# =============================================================================

print("\n7.7(b) -- Pareto sweep over tau")
taus = np.logspace(-3, 1, 60)
n_active = []
residuals = []
b_norm = np.linalg.norm(b)
for tau in taus:
    xi = stridge(Theta, b, lam_ridge=1e-3, tau=tau)
    active = np.abs(xi) > 1e-12
    n_active.append(int(active.sum()))
    pred = Theta @ xi
    residuals.append(np.linalg.norm(pred - b) / b_norm)
n_active = np.array(n_active)
residuals = np.array(residuals)

# =============================================================================
# 7.7(c) -- Noise robustness sweep
# =============================================================================

print("\n7.7(c) -- Noise robustness sweep")
sigma_levels = [0.0, 0.005, 0.01, 0.02, 0.05]
n_repeats = 3
u_amp = float(np.std(uu))
print(f"  data std (used as noise reference): {u_amp:.4f}")

records = {sigma: {"err_uux": [], "err_uxxx": [], "support_ok": []} for sigma in sigma_levels}
rng = np.random.default_rng(7)

# Savitzky-Golay window/polyorder is tuned to the noise level: a wider
# window damps more noise but also smooths real soliton features, so the
# best (w, p) shifts with sigma. Spectral derivatives are sufficient when
# sigma == 0.
SG_PER_SIGMA = {
    0.0: ("spectral", None, None),
    0.005: ("savgol", 19, 7),
    0.01: ("savgol", 21, 7),
    0.02: ("savgol", 21, 7),
    0.05: ("savgol", 21, 7),
}

for sigma in sigma_levels:
    mode, window, poly = SG_PER_SIGMA[sigma]
    for _ in range(n_repeats):
        if sigma > 0.0:
            u_noisy = uu + sigma * u_amp * rng.standard_normal(uu.shape)
        else:
            u_noisy = uu
        if mode == "spectral":
            xi, _, _ = fit_pde(
                u_noisy, lam_ridge=1e-3, tau=0.5, deriv_mode="spectral"
            )
        else:
            ux_n = savgol_dx(u_noisy, 1, window, poly)
            uxx_n = savgol_dx(u_noisy, 2, window, poly)
            uxxx_n = savgol_dx(u_noisy, 3, window, poly)
            ut_n = fd_dt4(u_noisy)
            Theta_n = build_library(
                u_noisy[:, T_INTERIOR],
                ux_n[:, T_INTERIOR],
                uxx_n[:, T_INTERIOR],
                uxxx_n[:, T_INTERIOR],
            )
            b_n = ut_n.ravel()
            xi = stridge(Theta_n, b_n, lam_ridge=1e-3, tau=0.5)
        support = set(np.where(np.abs(xi) > 1e-6)[0])
        records[sigma]["support_ok"].append(support == TRUE_SUPPORT)
        records[sigma]["err_uux"].append(abs(xi[6] - (-6.0)) / 6.0)
        records[sigma]["err_uxxx"].append(abs(xi[4] - (-1.0)) / 1.0)
    avg_uux = np.mean(records[sigma]["err_uux"])
    avg_uxxx = np.mean(records[sigma]["err_uxxx"])
    succ = np.mean(records[sigma]["support_ok"])
    print(
        f"  sigma={sigma:.3f} -> support_ok={succ:.2f}, "
        f"err(u u_x)={avg_uux * 100:.2f}%, err(u_xxx)={avg_uxxx * 100:.2f}%"
    )

# =============================================================================
# 7.7(d) -- Spectral vs. central-FD spatial differentiation
# =============================================================================

print("\n7.7(d) -- Spectral vs. central-FD spatial differentiation")
xi_fd, _, _ = fit_pde(uu, lam_ridge=1e-3, tau=0.5, deriv_mode="fd")
print("  Central FD:")
report_xi(xi_fd)
print("  Spectral:")
report_xi(xi_ref)

# =============================================================================
# Figures
# =============================================================================

# library_columns.pdf -- show u_x, u_xxx, u u_x at a representative time
t_idx = Nt // 4
fig, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
axes[0].plot(xx, ux_full[:, t_idx])
axes[0].set_ylabel(r"$u_x$")
axes[1].plot(xx, uxxx_full[:, t_idx])
axes[1].set_ylabel(r"$u_{xxx}$")
axes[2].plot(xx, (uu * ux_full)[:, t_idx])
axes[2].set_ylabel(r"$u\,u_x$")
axes[2].set_xlabel(r"$x$")
axes[0].set_title(f"Selected library columns at $t = {tt[t_idx]:.2f}$")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "library_columns.pdf", bbox_inches="tight")
plt.close(fig)

# coefficient_pareto.pdf -- bar of recovered xi + Pareto curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
idx = np.arange(len(LIBRARY_NAMES))
ax1.bar(idx, xi_ref, color="tab:blue", label="recovered $\\xi$")
ax1.plot(idx, TRUE_XI, "o", color="tab:red", label="true")
ax1.set_xticks(idx)
ax1.set_xticklabels([f"${n}$" for n in LIBRARY_NAMES], rotation=45, ha="right")
ax1.set_ylabel(r"$\xi_j$")
ax1.set_title(r"Recovered coefficients ($\lambda=10^{-3},\;\tau=0.5$)")
ax1.legend()

ax2.plot(n_active, residuals, "-o", markersize=4)
ax2.set_xlabel("\\# active terms")
ax2.set_ylabel(r"relative residual $\|\Theta\xi - u_t\|/\|u_t\|$")
ax2.set_yscale("log")
ax2.set_title(r"Pareto frontier (sweep over $\tau$)")
if 2 in n_active:
    j = int(np.where(n_active == 2)[0][0])
    ax2.annotate(
        r"elbow ($u\,u_x,\;u_{xxx}$)",
        xy=(2, residuals[j]),
        xytext=(4, residuals[j] * 5),
        arrowprops=dict(arrowstyle="->"),
    )
plt.tight_layout()
plt.savefig(FIGURES_DIR / "coefficient_pareto.pdf", bbox_inches="tight")
plt.close(fig)

# noise_robustness.pdf -- coefficient-error and support-success vs sigma
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
sigmas_arr = np.array(sigma_levels)
err_uux_avg = np.array([np.mean(records[s]["err_uux"]) for s in sigma_levels]) * 100
err_uxxx_avg = np.array([np.mean(records[s]["err_uxxx"]) for s in sigma_levels]) * 100
succ = np.array([np.mean(records[s]["support_ok"]) for s in sigma_levels])

ax1.plot(sigmas_arr * 100, err_uux_avg, "o-", label=r"$u\,u_x$")
ax1.plot(sigmas_arr * 100, err_uxxx_avg, "s-", label=r"$u_{xxx}$")
ax1.set_xlabel(r"noise level $\sigma$ (\% of $\sigma_u$)")
ax1.set_ylabel(r"relative coefficient error (\%)")
ax1.set_title("Coefficient error vs. noise")
ax1.legend()

ax2.plot(sigmas_arr * 100, succ, "o-", color="tab:green")
ax2.set_xlabel(r"noise level $\sigma$ (\% of $\sigma_u$)")
ax2.set_ylabel("support recovery rate")
ax2.set_ylim(-0.05, 1.05)
ax2.set_title(r"Correct support $\{u\,u_x,\,u_{xxx}\}$")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "noise_robustness.pdf", bbox_inches="tight")
plt.close(fig)

print(f"\nAll figures saved to {FIGURES_DIR}")
