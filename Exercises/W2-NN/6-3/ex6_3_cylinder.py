"""
Exercise 6.3 - Neural-network forecasting of 2D cylinder flow in POD-coefficient space.

Self-contained script: data loading, POD truncation, model definition (MLP +
LSTM), Hydra/wandb-driven training, autoregressive rollout, and figure
generation all live here. Configuration is registered inline via hydra-zen so
nothing new is added under conf/.

Usage (from repository root):
    uv run python Exercises/W2-NN/6-3/ex6_3_cylinder.py
    uv run python Exercises/W2-NN/6-3/ex6_3_cylinder.py r=20 training.epochs=400
    uv run python Exercises/W2-NN/6-3/ex6_3_cylinder.py model=lstm
    uv run python Exercises/W2-NN/6-3/ex6_3_cylinder.py --multirun model=mlp,lstm
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from shutil import which as _which

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from hydra_zen import MISSING, ZenStore, builds, make_config, store, zen
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, random_split

import wandb as wandb_mod
from ML import trainer
from ML.models import MLPTimestepper

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="findfont:.*")

# Default to mathtext when LaTeX is not installed -- keeps plots usable on CI
# while preserving the `science.mplstyle` LaTeX rendering when available. We
# patch ``plt.style.use`` so the trainer's plot helpers (which re-apply the
# project style) do not silently re-enable usetex on a LaTeX-less host.
_HAS_LATEX = _which("latex") is not None
if not _HAS_LATEX:
    matplotlib.rcParams.update({"text.usetex": False})
    _orig_style_use = matplotlib.style.use

    def _safe_style_use(style, *a, **kw):
        out = _orig_style_use(style, *a, **kw)
        matplotlib.rcParams.update({"text.usetex": False})
        return out

    matplotlib.style.use = _safe_style_use
    plt.style.use = _safe_style_use

# -----------------------------------------------------------------------------
# Repository-rooted paths (Hydra changes cwd to outputs/.../, so we need the
# original repo root for both data loading and figure output).
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_PATH = REPO_ROOT / "DATA" / "FLUIDS" / "CYLINDER_ALL.mat"
FIGURES_DIR = REPO_ROOT / "figures" / "W2-NN" / "ex_6_3"
NX, NY = 449, 199
DT = 0.202

# =============================================================================
# Dataset: vorticity snapshots -> truncated POD coefficients (w_k, w_{k+1})
# =============================================================================


class CylinderPODDataset(Dataset):
    """
    Truncated POD-coefficient dataset for the cylinder vorticity flow.

    Loads ``VORTALL`` from CYLINDER_ALL.mat, removes the temporal mean, computes
    the truncated SVD at rank ``r``, and exposes the POD time-coefficient
    matrix ``W = Sigma_r V_r^T`` as paired (w_k, w_{k+1}) samples in normalised
    space (per-component zero mean / unit std).

    Attributes
    ----------
    W : ndarray, shape (m, r)
        Coefficient time series (rows are snapshots).
    Wn : ndarray, shape (m, r)
        Per-component normalised coefficient time series.
    U_r : ndarray, shape (N, r)
        Truncated POD basis used for inverse projection.
    x_mean : ndarray, shape (N,)
        Temporal mean snapshot used for inverse projection.
    sigma : ndarray, shape (rank_full,)
        All singular values (for the energy-spectrum plot).
    energy_fraction : ndarray
        Cumulative energy fraction.
    """

    def __init__(
        self,
        data_path: str | Path = str(DEFAULT_DATA_PATH),
        r: int = 10,
        dt: float = DT,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        path = Path(data_path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        mat = sio.loadmat(str(path))
        X = np.asarray(mat["VORTALL"], dtype=np.float64)  # (N, m)
        self.N, self.m = X.shape

        self.x_mean = X.mean(axis=1)  # (N,)
        X_fluct = X - self.x_mean[:, None]

        U, S, Vt = np.linalg.svd(X_fluct, full_matrices=False)
        self.sigma = S
        self.energy_fraction = np.cumsum(S**2) / np.sum(S**2)

        self.r = int(r)
        self.U_r = U[:, : self.r]                         # (N, r)
        self.W = (np.diag(S[: self.r]) @ Vt[: self.r, :]).T  # (m, r)

        self.times = np.arange(self.m) * dt
        self.dt = dt

        if normalize:
            self.W_mean = self.W.mean(axis=0)
            self.W_std = self.W.std(axis=0)
            self.W_std = np.where(self.W_std > 0, self.W_std, 1.0)
        else:
            self.W_mean = np.zeros(self.r)
            self.W_std = np.ones(self.r)
        self.Wn = ((self.W - self.W_mean) / self.W_std).astype(np.float32)

    # ------------------------------------------------------------------
    # Time-stepper interface: (w_k, w_{k+1}) one-step pairs
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.m - 1

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.Wn[idx]), torch.from_numpy(self.Wn[idx + 1])

    # ------------------------------------------------------------------
    # Helpers used during rollout / reconstruction
    # ------------------------------------------------------------------
    def denormalize(self, Wn: np.ndarray) -> np.ndarray:
        return Wn * self.W_std + self.W_mean

    def reconstruct(self, W: np.ndarray) -> np.ndarray:
        """W: (m, r) -> X: (N, m) full vorticity field."""
        return self.x_mean[:, None] + self.U_r @ W.T


# =============================================================================
# Models: MLP (reused) + small LSTM time-stepper for the bonus comparison
# =============================================================================


class LSTMTimestepper(nn.Module):
    """
    Stateful recurrent time-stepper.

    Train and rollout both feed one coefficient vector at a time; the LSTM
    hidden state is what gives the model memory across the rollout horizon.
    Training uses one-step pairs (w_k, w_{k+1}) (compatible with the existing
    ``ML.trainer`` fit loop). At rollout we keep the (h, c) state across steps
    so the LSTM behaves like a learned recurrent integrator.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, r)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])

    @torch.no_grad()
    def rollout(self, x0: torch.Tensor, n_steps: int) -> torch.Tensor:
        if x0.dim() == 1:
            x0 = x0.unsqueeze(0)
        traj = [x0]
        x = x0.unsqueeze(1)  # (1, 1, r)
        h = c = None
        for _ in range(n_steps):
            out, (h, c) = self.lstm(x, None if h is None else (h, c))
            nxt = self.head(out[:, -1, :])  # (1, r)
            traj.append(nxt)
            x = nxt.unsqueeze(1)
        return torch.cat(traj, dim=0)


# =============================================================================
# Hydra-zen configs (registered inline)
# =============================================================================

DataCfg = builds(
    CylinderPODDataset,
    data_path=str(DEFAULT_DATA_PATH),
    r="${r}",
    dt=DT,
    normalize=True,
    populate_full_signature=True,
)

MLPCfg = builds(
    MLPTimestepper,
    input_dim="${r}",
    hidden_dims=[64, 64, 64],
    activation="gelu",
    populate_full_signature=True,
)

LSTMCfg = builds(
    LSTMTimestepper,
    input_dim="${r}",
    hidden_dim=64,
    num_layers=1,
    dropout=0.0,
    populate_full_signature=True,
)


@dataclass
class TrainingCfg:
    epochs: int = 300
    batch_size: int = 16
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-6
    scheduler_step: int = 100
    scheduler_gamma: float = 0.5
    train_frac: float = 0.8
    log_every: int = 20


@dataclass
class WandbCfg:
    project: str = "02671-ex6-cyl"
    group: str = "W2-NN/ex_6_3"
    job_type: str = "train"
    entity: str | None = None
    mode: str = "offline"
    tags: tuple[str, ...] = ("ex6-3", "cylinder", "POD")


# Two model store entries -> CLI override `model=mlp` or `model=lstm`.
model_store = ZenStore(name="ex6_3_cylinder_models")
model_store(MLPCfg, name="mlp", group="model")
model_store(LSTMCfg, name="lstm", group="model")
model_store.add_to_hydra_store()

Config = make_config(
    hydra_defaults=["_self_", {"model": "mlp"}],
    model=MISSING,
    data=DataCfg,
    training=TrainingCfg,
    wandb=WandbCfg,
    seed=42,
    r=10,
    rollout_steps=120,
)
store(Config, name="ex6_3_cylinder")
store.add_to_hydra_store()


# =============================================================================
# Plotting (saves all four required PDFs)
# =============================================================================


def _use_style() -> None:
    import contextlib

    style_path = REPO_ROOT / "science.mplstyle"
    if style_path.exists():
        with contextlib.suppress(Exception):
            plt.style.use(str(style_path))
    if _which("latex") is None:
        plt.rcParams.update({"text.usetex": False, "font.family": "serif"})


def plot_pod_energy(dataset: CylinderPODDataset, out_dir: Path) -> Path:
    _use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    idx = np.arange(1, len(dataset.sigma) + 1)
    ax1.semilogy(idx, dataset.sigma / dataset.sigma[0], "o-", ms=3)
    ax1.axvline(dataset.r, color="r", ls="--", label=fr"$r={dataset.r}$")
    ax1.set(xlabel="Mode index", ylabel=r"$\sigma_i/\sigma_1$", title="Singular spectrum")
    ax1.legend()

    ax2.plot(idx, dataset.energy_fraction, "o-", ms=3)
    ax2.axvline(dataset.r, color="r", ls="--", label=fr"$r={dataset.r}$")
    ax2.axhline(0.99, color="k", ls=":", lw=0.8, label=r"$\eta=0.99$")
    ax2.set(xlabel="Mode index", ylabel="Cumulative energy", title="Energy fraction")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    out = out_dir / "pod_energy_spectrum.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_coeff_rollout(
    W_true: np.ndarray, preds: dict[str, np.ndarray], times: np.ndarray, t_split: float, out_dir: Path
) -> Path:
    _use_style()
    n_modes = min(4, W_true.shape[1])
    fig, axes = plt.subplots(n_modes, 1, figsize=(7, 2.0 * n_modes), sharex=True)
    axes = np.atleast_1d(axes)
    for j, ax in enumerate(axes):
        ax.plot(times, W_true[:, j], "k-", lw=1.0, label="true")
        for name, W_pred in preds.items():
            ax.plot(times[: len(W_pred)], W_pred[:, j], "--", lw=1.0, label=name)
        ax.axvline(t_split, color="grey", ls=":", lw=0.8)
        ax.set_ylabel(fr"$w_{{{j + 1}}}$")
        ax.legend(fontsize=8, ncol=len(preds) + 1)
    axes[-1].set_xlabel("$t$")
    fig.tight_layout()
    out = out_dir / "coeff_rollout.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_flow_snapshots(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    times: np.ndarray,
    indices: Sequence[int],
    out_dir: Path,
    label: str = "pred",
) -> Path:
    _use_style()
    n = len(indices)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n, 5.0))
    for col, k in enumerate(indices):
        true_field = X_true[:, k].reshape(NX, NY)
        pred_field = X_pred[:, k].reshape(NX, NY)
        v = max(abs(true_field).max(), abs(pred_field).max())
        for row, (data, lab) in enumerate(((true_field, "true"), (pred_field, label))):
            ax = axes[row, col]
            cs = ax.contourf(data.T, levels=30, cmap="RdBu_r", vmin=-v, vmax=v)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(fr"$t={times[k]:.2f}$")
            if col == 0:
                ax.set_ylabel(lab)
            fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout()
    out = out_dir / "flow_rollout_snapshots.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_error_growth(errors: dict[str, np.ndarray], times: np.ndarray, t_split: float, out_dir: Path) -> Path:
    _use_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, e in errors.items():
        ax.semilogy(times[: len(e)], e, label=name)
    ax.axvline(t_split, color="grey", ls=":", lw=0.8, label="train/val split")
    ax.set(xlabel="$t$", ylabel=r"relative $L^2$ error")
    ax.legend()
    fig.tight_layout()
    out = out_dir / "rollout_error_growth.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# Training / rollout helpers
# =============================================================================


def make_dataloaders_seq(dataset: CylinderPODDataset, train_frac: float, batch_size: int, seed: int):
    """Random split for the one-step regression. Same convention as ML.trainer."""
    n_total = len(dataset)
    n_train = int(train_frac * n_total)
    n_val = n_total - n_train
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, n_train


def autoregressive_rollout(model: nn.Module, w0: np.ndarray, n_steps: int, device) -> np.ndarray:
    model.eval()
    x0 = torch.from_numpy(w0.astype(np.float32)).to(device)
    with torch.no_grad():
        traj = model.rollout(x0, n_steps).cpu().numpy()  # (n_steps + 1, r)
    return traj


def _load_caches(cache_dir: Path, expected_shape: tuple[int, ...], expected_len: int):
    """Load any sibling rollout caches that match the current rank/horizon."""
    preds: dict[str, np.ndarray] = {}
    errs: dict[str, np.ndarray] = {}
    if not cache_dir.exists():
        return preds, errs
    for npz_path in sorted(cache_dir.glob("*.npz")):
        try:
            data = np.load(npz_path, allow_pickle=False)
        except Exception:  # noqa: BLE001
            continue
        if "W_pred" not in data or data["W_pred"].shape != expected_shape:
            continue
        if data["W_pred"].shape[0] != expected_len:
            continue
        name = str(data["model"]) if "model" in data else npz_path.stem
        preds[name] = data["W_pred"]
        errs[name] = data["rel_err"] if "rel_err" in data else np.array([])
    return preds, errs


# =============================================================================
# Entry point (hydra-zen)
# =============================================================================


def run_experiment(
    model: nn.Module,
    data: CylinderPODDataset,
    training: TrainingCfg,
    wandb: WandbCfg,
    seed: int,
    r: int,
    rollout_steps: int,
) -> None:
    wandb_cfg = wandb
    torch.manual_seed(seed)
    np.random.seed(seed)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    device = trainer.get_device()
    model = model.to(device)
    model_name = type(model).__name__
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device} | Model: {model_name} ({n_params:,} params) | r={r}")
    print(f"Dataset: m={data.m}, N={data.N}, dt={data.dt:.4f}")
    print(f"Energy captured at r={r}: {data.energy_fraction[r - 1]:.4f}")

    # Persist the energy plot once per run -- depends only on data.
    plot_pod_energy(data, FIGURES_DIR)

    train_loader, val_loader, n_train = make_dataloaders_seq(
        data, training.train_frac, training.batch_size, seed
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=training.scheduler_step, gamma=training.scheduler_gamma
    )
    criterion = nn.MSELoss()

    resolved = {
        "model": {"name": model_name, "n_params": n_params},
        "training": OmegaConf.to_container(OmegaConf.structured(training)),
        "wandb": OmegaConf.to_container(OmegaConf.structured(wandb_cfg)),
        "seed": seed,
        "r": r,
        "rollout_steps": rollout_steps,
    }

    with wandb_mod.init(
        entity=wandb_cfg.entity,
        project=wandb_cfg.project,
        group=wandb_cfg.group,
        job_type=wandb_cfg.job_type,
        mode=wandb_cfg.mode,
        name=f"{model_name}-r{r}-lr{training.learning_rate}",
        tags=list(wandb_cfg.tags) + [model_name],
        config=resolved,
    ) as run:
        run.watch(model, log="gradients", log_freq=50)
        results = trainer.fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            epochs=training.epochs,
            log_every=training.log_every,
            figures_dir=FIGURES_DIR / model_name.lower(),
            log_fn=run.log,
            cfg=resolved,
        )
        run.summary["best_val_loss"] = results["best_val_loss"]
        run.unwatch(model)

    # -------------------------------------------------------------------------
    # Autoregressive rollout from the very first snapshot through the full
    # trajectory. We use n_train as the train/val split so the validation tail
    # is purely autoregressive.
    # -------------------------------------------------------------------------
    n_steps = min(rollout_steps, data.m - 1)
    traj_pred_n = autoregressive_rollout(model, data.Wn[0], n_steps, device)  # (n+1, r)
    W_pred = data.denormalize(traj_pred_n)                                    # (n+1, r)
    W_true = data.W[: n_steps + 1]
    times = data.times[: n_steps + 1]
    t_split = data.times[n_train]

    rel_err = np.linalg.norm(W_pred - W_true, axis=1) / np.maximum(
        np.linalg.norm(W_true, axis=1), 1e-12
    )
    final_err = float(rel_err[-1])
    one_step_mse = float(((traj_pred_n[1] - data.Wn[1]) ** 2).mean())
    print(f"One-step rollout MSE (normalised): {one_step_mse:.6e}")
    print(f"Final rollout relative L2 error: {final_err:.4f}")

    # -------------------------------------------------------------------------
    # Cache the rollout under the figures directory so a subsequent run with
    # another architecture (e.g. ``model=lstm``) is automatically picked up by
    # the comparison plots below.
    # -------------------------------------------------------------------------
    label = model_name
    cache_dir = FIGURES_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_dir / f"{label}.npz",
        model=label,
        W_pred=W_pred,
        W_true=W_true,
        times=times,
        rel_err=rel_err,
        t_split=t_split,
    )

    cached_preds, cached_errs = _load_caches(cache_dir, W_true.shape, len(W_true))
    cached_preds[label] = W_pred  # ensure freshly-trained model is present
    cached_errs[label] = rel_err

    plot_coeff_rollout(W_true, cached_preds, times, t_split, FIGURES_DIR)
    plot_error_growth(cached_errs, times, t_split, FIGURES_DIR)

    # Canonical flow-snapshot figure shows the MLP (primary architecture);
    # the bonus LSTM rollout is documented through the coefficient + error
    # plots.
    snap_indices = np.linspace(0, n_steps, 4, dtype=int).tolist()
    primary_label = "MLPTimestepper" if "MLPTimestepper" in cached_preds else label
    primary_W = cached_preds[primary_label]
    X_true = data.reconstruct(W_true)
    X_pred = data.reconstruct(primary_W)
    plot_flow_snapshots(X_true, X_pred, times, snap_indices, FIGURES_DIR, label=primary_label)

    print(f"Cached rollout under {cache_dir}")
    print(f"Figures saved under {FIGURES_DIR}")


def main() -> None:
    zen(run_experiment).hydra_main(
        config_path=None,
        config_name="ex6_3_cylinder",
        version_base="1.3",
    )


if __name__ == "__main__":
    main()
