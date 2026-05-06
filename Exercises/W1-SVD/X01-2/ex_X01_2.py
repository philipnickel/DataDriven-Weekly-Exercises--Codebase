# Week 1 - Exercise X01.2
# Physics-informed least-squares regression (PI-LSR) for the 2-D vorticity
# transport equation: estimate the Reynolds number of cylinder flow from
# snapshot data following Nielsen et al. (2025), arXiv:2508.19249, S 8.1.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

plt.style.use("science.mplstyle")

FIGURES_DIR = Path("figures/W1-SVD/ex_X01_2")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Grid / time / cylinder parameters (Brunton & Kutz cylinder dataset)
# =============================================================================

NX, NY = 449, 199
DX = DY = 0.02
DT = 0.202
RE_TRUE = 100.0
CYL_X, CYL_Y = 49, 99   # cylinder centre (grid index)
CYL_R = 12.5            # diameter = 25 grid nodes -> radius = 12.5

# =============================================================================
# Load data and reshape to (Nx, Ny, Nt)
# =============================================================================

mat = sio.loadmat("DATA/FLUIDS/CYLINDER_ALL.mat")
VORTALL = mat["VORTALL"].reshape(NX, NY, -1)
UALL = mat["UALL"].reshape(NX, NY, -1)
VALL = mat["VALL"].reshape(NX, NY, -1)
NT = VORTALL.shape[2]
print(f"Loaded data: VORTALL {VORTALL.shape}, UALL {UALL.shape}, VALL {VALL.shape}")

# =============================================================================
# 2nd-order central finite-difference derivative fields
# =============================================================================

# Spatial derivatives over the 1-cell interior (NX-2, NY-2, NT)
omega_x = (VORTALL[2:, 1:-1, :] - VORTALL[:-2, 1:-1, :]) / (2 * DX)
omega_y = (VORTALL[1:-1, 2:, :] - VORTALL[1:-1, :-2, :]) / (2 * DY)
omega_xx = (
    VORTALL[2:, 1:-1, :] - 2 * VORTALL[1:-1, 1:-1, :] + VORTALL[:-2, 1:-1, :]
) / DX**2
omega_yy = (
    VORTALL[1:-1, 2:, :] - 2 * VORTALL[1:-1, 1:-1, :] + VORTALL[1:-1, :-2, :]
) / DY**2

omega_int = VORTALL[1:-1, 1:-1, :]
u_int = UALL[1:-1, 1:-1, :]
v_int = VALL[1:-1, 1:-1, :]

# Time central difference at interior time levels (skip n=0 and n=Nt-1)
omega_t = (omega_int[:, :, 2:] - omega_int[:, :, :-2]) / (2 * DT)

# Trim spatial fields to interior time index slice
omega_x = omega_x[:, :, 1:-1]
omega_y = omega_y[:, :, 1:-1]
omega_xx = omega_xx[:, :, 1:-1]
omega_yy = omega_yy[:, :, 1:-1]
u_t = u_int[:, :, 1:-1]
v_t = v_int[:, :, 1:-1]

# Parameter-linear residuals: b = omega_t + u*omega_x + v*omega_y, A = laplacian(omega)
B_field = omega_t + u_t * omega_x + v_t * omega_y
A_field = omega_xx + omega_yy

# =============================================================================
# Wake-region sensor mask (downstream of the cylinder, away from boundaries)
# =============================================================================

nx_int, ny_int = B_field.shape[:2]
ii, jj = np.meshgrid(np.arange(nx_int), np.arange(ny_int), indexing="ij")
i_full = ii + 1   # back to full-grid coordinates
j_full = jj + 1
# Stay well clear of the immersed-boundary cylinder (residual IBM artefacts
# extend several cells downstream of the cylinder edge) and restrict to the
# active near-wake band where vortex shedding produces strong, well-resolved
# gradients.  The far wake suffers from grid-stretching and weaker signal.
wake = (
    (i_full > 80)
    & (i_full < 150)
    & (j_full > CYL_Y - 20)
    & (j_full < CYL_Y + 20)
)
wake_idx = np.argwhere(wake)
print(f"Wake-region sensor candidates: {len(wake_idx)}")


def estimate_Re(N_s, rng, lam=0.0):
    """Sample N_s sensors in the wake and solve OLS / ridge for x = 1/Re."""
    chosen = wake_idx[rng.choice(len(wake_idx), size=N_s, replace=False)]
    A_rows = A_field[chosen[:, 0], chosen[:, 1], :]
    b_rows = B_field[chosen[:, 0], chosen[:, 1], :]
    A_mat = A_rows.reshape(-1, 1)
    b_vec = b_rows.reshape(-1)
    if lam > 0.0:
        AtA = (A_mat.T @ A_mat).item()
        Atb = (A_mat.T @ b_vec).item()
        x_star = Atb / (AtA + lam)
    else:
        sol, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        x_star = float(sol[0])
    return 1.0 / x_star


# =============================================================================
# Figure 1: vorticity snapshot with sampled sensor positions
# =============================================================================

rng_demo = np.random.default_rng(0)
N_s_demo = 16
demo_idx = wake_idx[rng_demo.choice(len(wake_idx), size=N_s_demo, replace=False)]

x_axis = np.arange(NX) * DX
y_axis = np.arange(NY) * DY
omega_snap = VORTALL[:, :, 50]

fig, ax = plt.subplots(figsize=(9, 4))
levels = np.linspace(-5, 5, 41)
cf = ax.contourf(x_axis, y_axis, omega_snap.T, levels=levels, cmap="coolwarm", extend="both")
fig.colorbar(cf, ax=ax, label=r"$\omega$")
ax.scatter(
    (demo_idx[:, 0] + 1) * DX,
    (demo_idx[:, 1] + 1) * DY,
    marker="x",
    color="black",
    s=40,
    label="sensors",
)
theta = np.linspace(0.0, 2 * np.pi, 200)
ax.plot(
    CYL_X * DX + CYL_R * DX * np.cos(theta),
    CYL_Y * DY + CYL_R * DY * np.sin(theta),
    "k-",
    linewidth=1,
)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title(f"Vorticity snapshot ($t$-index 50) with $N_s={N_s_demo}$ wake sensors")
ax.set_aspect("equal")
ax.legend(loc="upper right")
fig.savefig(FIGURES_DIR / "vorticity_with_sensors.pdf", bbox_inches="tight")
plt.close(fig)

# =============================================================================
# Sweep over N_s with 20 random seeds, OLS and ridge variants
# =============================================================================

Ns_list = [1, 2, 4, 8, 16, 32]
N_seeds = 20
LAMBDA = 1.0e3

re_ols = np.zeros((len(Ns_list), N_seeds))
re_ridge = np.zeros((len(Ns_list), N_seeds))

for k, N_s in enumerate(Ns_list):
    for s in range(N_seeds):
        rng = np.random.default_rng(1000 * (k + 1) + s)
        re_ols[k, s] = estimate_Re(N_s, rng, lam=0.0)
        rng2 = np.random.default_rng(1000 * (k + 1) + s)
        re_ridge[k, s] = estimate_Re(N_s, rng2, lam=LAMBDA)

mean_ols, std_ols = re_ols.mean(axis=1), re_ols.std(axis=1)
mean_ridge, std_ridge = re_ridge.mean(axis=1), re_ridge.std(axis=1)

print("\n  Ns | mean(OLS) | std(OLS) | rel.err(OLS)% | mean(ridge) | rel.err(ridge)%")
for k, N_s in enumerate(Ns_list):
    err_ols = 100.0 * abs(mean_ols[k] - RE_TRUE) / RE_TRUE
    err_rid = 100.0 * abs(mean_ridge[k] - RE_TRUE) / RE_TRUE
    print(
        f"  {N_s:2d} | {mean_ols[k]:9.3f} | {std_ols[k]:8.3f} | "
        f"{err_ols:11.3f}   | {mean_ridge[k]:11.3f} | {err_rid:11.3f}"
    )

# =============================================================================
# Figure 2: Re-hat vs N_s
# =============================================================================

fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(Ns_list, mean_ols, yerr=std_ols, fmt="o-", capsize=3, label="OLS")
ax.axhline(RE_TRUE, color="k", linestyle="--", label="true Re")
ax.set_xscale("log")
ax.set_xlabel(r"$N_s$ (number of sensors)")
ax.set_ylabel(r"$\widehat{\mathrm{Re}}$")
ax.set_title(r"$\widehat{\mathrm{Re}}$ vs.\ $N_s$ (mean $\pm$ 1 std, 20 seeds)")
ax.legend()
fig.savefig(FIGURES_DIR / "Re_vs_Nsensors.pdf", bbox_inches="tight")
plt.close(fig)

# =============================================================================
# Figure 3: relative error vs N_s, OLS vs ridge
# =============================================================================

rel_err_ols = 100.0 * np.abs(re_ols - RE_TRUE) / RE_TRUE
rel_err_ridge = 100.0 * np.abs(re_ridge - RE_TRUE) / RE_TRUE
mean_err_ols = rel_err_ols.mean(axis=1)
std_err_ols = rel_err_ols.std(axis=1)
mean_err_ridge = rel_err_ridge.mean(axis=1)
std_err_ridge = rel_err_ridge.std(axis=1)

fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(Ns_list, mean_err_ols, yerr=std_err_ols, fmt="o-", capsize=3, label="OLS")
ax.errorbar(
    Ns_list,
    mean_err_ridge,
    yerr=std_err_ridge,
    fmt="s-",
    capsize=3,
    label=rf"Ridge ($\lambda={LAMBDA:.0f}$)",
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$N_s$ (number of sensors)")
ax.set_ylabel(r"Relative error $|\widehat{\mathrm{Re}}-\mathrm{Re}|/\mathrm{Re}\ (\%)$")
ax.set_title(r"Relative error in $\widehat{\mathrm{Re}}$ vs.\ $N_s$")
ax.legend()
fig.savefig(FIGURES_DIR / "relative_error_vs_Nsensors.pdf", bbox_inches="tight")
plt.close(fig)
