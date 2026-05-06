# Week 4 - Exercise 7.7
# KdV data generator: pseudo-spectral ETDRK4 integration of
#
#     u_t + 6 u u_x + u_xxx = 0
#
# on a periodic domain, starting from a two-soliton initial condition.
# Snapshots are saved once to DATA/W4-SINDy/KdV/ for reuse by ex7_7.py.

from pathlib import Path

import numpy as np

DATA_DIR = Path("DATA/W4-SINDy/KdV")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Grid
# =============================================================================

# Spatial grid follows the issue (L=50, Nx=256). The time grid is finer
# (Nt=801, dt_save=0.05) than the issue's suggestion of Nt=201 because the
# fast soliton has speed c=4 and a 4th-order FD reconstruction of u_t needs
# the smaller stencil size to keep truncation error below 1%.
L = 50.0
Nx = 256
T = 40.0
Nt = 801

x = np.linspace(-L / 2, L / 2, Nx, endpoint=False)
dx = x[1] - x[0]

# Wavenumbers for FFT (periodic)
k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)

# 2/3 dealiasing mask
dealias = np.abs(k) < (2.0 / 3.0) * np.max(np.abs(k))

# =============================================================================
# Two-soliton initial condition
#
# Single-soliton solution of u_t + 6 u u_x + u_xxx = 0 is
#     u(x,t) = (c/2) sech^2( sqrt(c)/2 * (x - c t - x0) ).
# Choosing c1 = 1 (slow, small) and c2 = 4 (fast, tall) gives a clean
# overtaking collision well inside [0, T].
# =============================================================================

c1, x1 = 1.0, -8.0
c2, x2 = 4.0, -16.0

u0 = (c1 / 2.0) * 1.0 / np.cosh(np.sqrt(c1) / 2.0 * (x - x1)) ** 2 + (
    c2 / 2.0
) * 1.0 / np.cosh(np.sqrt(c2) / 2.0 * (x - x2)) ** 2

# =============================================================================
# ETDRK4 (Cox & Matthews / Kassam & Trefethen) for u_hat_t = L u_hat + N(u_hat)
#
# KdV in Fourier: linear part L = i k^3 (since -u_xxx -> -(ik)^3 = i k^3)
# Nonlinear part: N = -3 i k * fft(u^2)         (since -6 u u_x = -3 (u^2)_x)
# =============================================================================

Lhat = 1j * k**3

# Internal time step (small enough for accuracy of the nonlinear evaluation
# and stability of the dealiased pseudo-spectral scheme)
dt = 0.001
n_save = max(int(round(T / (Nt - 1) / dt)), 1)
dt = T / ((Nt - 1) * n_save)

# Precompute ETDRK4 coefficients via contour integration over M roots
M = 32
r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
LR = dt * Lhat[:, None] + r[None, :]

E = np.exp(dt * Lhat)
E2 = np.exp(dt * Lhat / 2.0)
Q = dt * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1))
f1 = dt * np.real(
    np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / LR**3, axis=1)
)
f2 = dt * np.real(np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR**3, axis=1))
f3 = dt * np.real(
    np.mean((-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / LR**3, axis=1)
)


def Nfun(v_hat):
    # Compute -3 (u^2)_x in Fourier with 2/3 dealiasing of the product
    u = np.real(np.fft.ifft(v_hat))
    return -3.0j * k * (np.fft.fft(u * u) * dealias)


# =============================================================================
# Time-stepping
# =============================================================================

uu = np.zeros((Nx, Nt))
tt = np.zeros(Nt)
uu[:, 0] = u0
v = np.fft.fft(u0)

print(f"Integrating KdV: Nx={Nx}, Nt={Nt}, dt={dt:.4g}, total steps={(Nt - 1) * n_save}")
for n in range(1, Nt):
    for _ in range(n_save):
        Nv = Nfun(v)
        a = E2 * v + Q * Nv
        Na = Nfun(a)
        b = E2 * v + Q * Na
        Nb = Nfun(b)
        c = E2 * a + Q * (2.0 * Nb - Nv)
        Nc = Nfun(c)
        v = E * v + Nv * f1 + 2.0 * (Na + Nb) * f2 + Nc * f3
    uu[:, n] = np.real(np.fft.ifft(v))
    tt[n] = n * n_save * dt
    if n % 40 == 0:
        mass = np.trapezoid(uu[:, n], x)
        print(f"  t={tt[n]:6.2f}  max|u|={np.max(np.abs(uu[:, n])):.4f}  mass={mass:.4f}")

# =============================================================================
# Save
# =============================================================================

np.save(DATA_DIR / "kdv_uu.npy", uu)
np.save(DATA_DIR / "kdv_xx.npy", x)
np.save(DATA_DIR / "kdv_tt.npy", tt)
print(f"Saved snapshots to {DATA_DIR}")
