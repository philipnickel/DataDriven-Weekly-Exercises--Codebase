# Week 4 - Exercise 7.5
# SINDy (Sparse Identification of Nonlinear Dynamics) on the Rossler system
#
# (a) Minimum data length T for correct identification
# (b) Effect of sampling rate dt on identification
# (c) Noise sensitivity analysis

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3D projection)
from scipy.integrate import solve_ivp

plt.style.use("./science.mplstyle")
if shutil.which("latex") is None:
    plt.rcParams["text.usetex"] = False

FIGURES_DIR = Path("figures/W4-SINDy/ex7_5")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Rossler system
# =============================================================================

A = 0.2
B = 0.2
C = 5.7


def rossler(t, x):
    return [
        -x[1] - x[2],
        x[0] + A * x[1],
        B + x[2] * (x[0] - C),
    ]


# =============================================================================
# SINDy building blocks (re-used from ex7_4)
# =============================================================================


def polynomial_library(X):
    """Build polynomial feature library up to degree 2."""
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    return np.column_stack(
        [
            np.ones(len(x)),
            x,
            y,
            z,
            x * y,
            x * z,
            y * z,
            x**2,
            y**2,
            z**2,
        ]
    )


def sindy(Theta, dX, lam=0.01, n_iter=10):
    """Sparse regression via sequential thresholded least squares (STLS)."""
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]

    for _ in range(n_iter):
        small = np.abs(Xi) < lam
        Xi[small] = 0

        for i in range(dX.shape[1]):
            big_idx = Xi[:, i] != 0
            if np.sum(big_idx) == 0:
                continue
            Xi[big_idx, i] = np.linalg.lstsq(Theta[:, big_idx], dX[:, i], rcond=None)[0]

    return Xi


def check_rossler_structure(Xi, tol=1e-3):
    """Check if identified coefficient matrix has the correct Rossler sparsity.

    Library column order:
        0: 1, 1: x, 2: y, 3: z, 4: x*y, 5: x*z, 6: y*z,
        7: x^2, 8: y^2, 9: z^2

    Target support:
        dx -> {y, z}                  rows 2, 3 in column 0
        dy -> {x, y}                  rows 1, 2 in column 1
        dz -> {1, z, x*z}             rows 0, 3, 5 in column 2
    """
    structure = np.abs(Xi) > tol
    # Required nonzeros
    required = (
        structure[2, 0]
        and structure[3, 0]
        and structure[1, 1]
        and structure[2, 1]
        and structure[0, 2]
        and structure[3, 2]
        and structure[5, 2]
    )
    # Required zeros (no spurious terms)
    nonzero_count = structure.sum()
    return required and nonzero_count == 7


# =============================================================================
# Reference trajectory (used for the attractor figure and as a clean source)
# =============================================================================

print("=" * 60)
print("Generating reference Rossler trajectory")
print("=" * 60)


def trim_to_first_spike(t, X, z_threshold=5.0):
    """Trim leading samples until z first crosses ``z_threshold``.

    The Rössler attractor (with the standard parameters and IC=[1,1,1])
    spends ~24 time units on the slow x-y spiral before the first z-spike.
    Trimming to the first spike removes that transient and ensures the data
    window is on the chaotic attractor with regular spikes thereafter.
    """
    spikes = np.where(X[:, 2] > z_threshold)[0]
    if spikes.size == 0:
        raise RuntimeError("No z-spike found in trajectory; integrate longer.")
    start = spikes[0]
    return t[start:] - t[start], X[start:]


dt_ref = 1e-3
t_ref_end = 200.0
t_eval_ref = np.arange(0.0, t_ref_end, dt_ref)
sol_ref = solve_ivp(
    rossler,
    [0.0, t_ref_end],
    [1.0, 1.0, 1.0],
    t_eval=t_eval_ref,
    method="RK45",
    rtol=1e-9,
    atol=1e-12,
)

t_ref, X_ref = trim_to_first_spike(sol_ref.t, sol_ref.y.T)
dX_ref = np.array([rossler(0.0, x) for x in X_ref])

# 3-D attractor figure
fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(111, projection="3d")
ax.plot(X_ref[:, 0], X_ref[:, 1], X_ref[:, 2], lw=0.4, color="C0", alpha=0.7)
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_zlabel("$z$")
ax.set_title("R\\\"ossler attractor")
plt.savefig(FIGURES_DIR / "rossler_attractor.pdf", bbox_inches="tight")
plt.close()

# =============================================================================
# 7.5(a) - Minimum data length for identification
# =============================================================================

print("\n" + "=" * 60)
print("7.5(a) - Sweep data length T")
print("=" * 60)

dt_a = 1e-3
T_values = np.linspace(0.5, 50.0, 50)
correct_T = None
correct_Xi = None

for T in T_values:
    n = int(T / dt_a)
    if n >= len(X_ref):
        break

    Theta = polynomial_library(X_ref[:n])
    Xi = sindy(Theta, dX_ref[:n], lam=0.05)

    if check_rossler_structure(Xi):
        correct_T = T
        correct_Xi = Xi
        print(f"\nIdentified at T = {T:.4f}")
        print(np.round(Xi, 4))
        break

if correct_T is None:
    print("Model not identified in sweep range")
else:
    n_used = int(correct_T / dt_a)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].plot(X_ref[:n_used, 0], X_ref[:n_used, 1], lw=0.6)
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    axes[1].plot(X_ref[:n_used, 0], X_ref[:n_used, 2], lw=0.6)
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$z$")
    axes[2].plot(X_ref[:n_used, 1], X_ref[:n_used, 2], lw=0.6)
    axes[2].set_xlabel("$y$")
    axes[2].set_ylabel("$z$")
    fig.suptitle(
        f"R\\\"ossler trajectory used for identification ($T = {correct_T:.2f}$)"
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "min_data_trajectory.pdf", bbox_inches="tight")
    plt.close()

print(f"Minimum T for correct model: {correct_T}")

# Quick coefficient-accuracy check
if correct_Xi is not None:
    target = {
        (2, 0): -1.0,  # dx <- -y
        (3, 0): -1.0,  # dx <- -z
        (1, 1): 1.0,   # dy <- x
        (2, 1): A,     # dy <-  a*y
        (0, 2): B,     # dz <-  b
        (3, 2): -C,    # dz <- -c*z
        (5, 2): 1.0,   # dz <-  x*z
    }
    max_err = max(abs(correct_Xi[i, j] - v) for (i, j), v in target.items())
    print(f"Max coefficient error vs ground truth: {max_err:.2e}")

# =============================================================================
# 7.5(b) - Effect of sampling rate on identification
# =============================================================================

print("\n" + "=" * 60)
print("7.5(b) - Sweep sampling rate dt")
print("=" * 60)

dt_values = np.logspace(-3, -1, 8)
results = []

for dt_test in dt_values:
    t_span = (0.0, 200.0)
    t_eval_test = np.arange(0.0, 200.0, dt_test)
    sol_test = solve_ivp(
        rossler,
        t_span,
        [1.0, 1.0, 1.0],
        t_eval=t_eval_test,
        method="RK45",
        rtol=1e-9,
        atol=1e-12,
    )
    _, X_test = trim_to_first_spike(sol_test.t, sol_test.y.T)
    dX_test = np.array([rossler(0.0, x) for x in X_test])

    T_sweep = np.linspace(0.5, 60.0, 60)
    found_T = None

    for T in T_sweep:
        n = int(T / dt_test)
        if n >= len(X_test) or n < 20:
            continue

        Theta = polynomial_library(X_test[:n])
        Xi = sindy(Theta, dX_test[:n], lam=0.05)

        if check_rossler_structure(Xi):
            found_T = T
            break

    N_samples = int(found_T / dt_test) if found_T is not None else None
    results.append((dt_test, found_T, N_samples))
    status = f"T={found_T:.3f}, N={N_samples}" if found_T else "not identified"
    print(f"  dt={dt_test:.5f} | {status}")

identified = [(dt_v, T, N) for dt_v, T, N in results if T is not None]
if identified:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    dts = [r[0] for r in identified]
    Ts = [r[1] for r in identified]
    Ns = [r[2] for r in identified]

    ax1.semilogx(dts, Ts, "o-")
    ax1.set_xlabel("$\\Delta t$")
    ax1.set_ylabel("Minimum $T$")
    ax1.set_title("Required data length vs sampling rate")
    ax1.grid(True)

    ax2.loglog(dts, Ns, "o-")
    ax2.set_xlabel("$\\Delta t$")
    ax2.set_ylabel("Minimum $N$ samples")
    ax2.set_title("Required samples vs sampling rate")
    ax2.grid(True, which="both")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sampling_rate_sweep.pdf", bbox_inches="tight")
    plt.close()

# =============================================================================
# 7.5(c) - Noise sensitivity
# =============================================================================

print("\n" + "=" * 60)
print("7.5(c) - Noise sensitivity")
print("=" * 60)

dt_noise = 1e-2
t_span_noise = (0.0, 200.0)
t_eval_noise = np.arange(0.0, 200.0, dt_noise)
sol_noise = solve_ivp(
    rossler,
    t_span_noise,
    [1.0, 1.0, 1.0],
    t_eval=t_eval_noise,
    method="RK45",
    rtol=1e-9,
    atol=1e-12,
)
_, X_clean = trim_to_first_spike(sol_noise.t, sol_noise.y.T)
dX_clean = np.array([rossler(0.0, x) for x in X_clean])

# Noise std is given in absolute units, matching the Ex 7.4 convention.
# (1% / 5% / 10% should be read as σ = 0.01 / 0.05 / 0.10 on the state vector.)
noise_levels = [0.0, 0.01, 0.05, 0.10]
num_realizations = 20
T_noise_values = np.linspace(2.0, 50.0, 20)

rng = np.random.default_rng(0)

plt.figure(figsize=(8, 5))

for noise_std in noise_levels:
    success_rates = []

    for T in T_noise_values:
        n = int(T / dt_noise)
        if n >= len(X_clean):
            break

        success_count = 0
        for _ in range(num_realizations):
            noise = noise_std * rng.standard_normal(X_clean[:n].shape)
            X_noisy = X_clean[:n] + noise

            Theta = polynomial_library(X_noisy)
            Xi = sindy(Theta, dX_clean[:n], lam=0.1)

            if check_rossler_structure(Xi):
                success_count += 1

        success_rates.append(success_count / num_realizations)

    plt.plot(
        T_noise_values[: len(success_rates)],
        success_rates,
        marker="o",
        label=f"$\\sigma = {noise_std:g}$",
    )
    print(
        f"  noise={noise_std:.2f} | success rates (T<=10): "
        + ", ".join(f"{s:.2f}" for s in success_rates[:5])
    )

plt.xlabel("Data length $T$")
plt.ylabel("Success rate")
plt.title("R\\\"ossler SINDy identification success vs data length")
plt.legend()
plt.grid(True)
plt.savefig(FIGURES_DIR / "noise_sensitivity.pdf", bbox_inches="tight")
plt.close()
print(f"\nAll figures saved to {FIGURES_DIR}")
