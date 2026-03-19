"""Exercise X02: Helmholtz BVP with PINN.

Solve u'' - u = 0 on [0, L] with u(0) = c, u(L) = d using a physics-informed
neural network. Compare activation functions and AD vs FD gradient estimation.

Usage:
    uv run python Exercises/W6-PINN/X02/ex_X02.py +experiment=ex_X02_helmholtz
    uv run python Exercises/W6-PINN/X02/ex_X02.py +experiment=ex_X02_helmholtz pinn.activation=tanh
    uv run python Exercises/W6-PINN/X02/ex_X02.py +experiment=ex_X02_helmholtz gradient_method=fd

    # Sweep all activations x gradient methods:
    uv run python Exercises/W6-PINN/X02/ex_X02.py --multirun \\
        +experiment=ex_X02_helmholtz \\
        pinn.activation=sigmoid,tanh,relu,elu,leaky_relu,silu \\
        gradient_method=ad,fd
"""

import time
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

import wandb

plt.style.use("./science.mplstyle")

FIGURES_DIR = Path("figures/W6-PINN/ex_X02")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

ACTIVATIONS = {
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "leaky_relu": nn.LeakyReLU,
    "silu": nn.SiLU,
}


# =============================================================================
# Model
# =============================================================================


class HelmholtzPINN(nn.Module):
    """MLP for the Helmholtz BVP with configurable activation."""

    def __init__(self, hidden_dim=10, n_layers=3, activation="sigmoid"):
        super().__init__()
        act_cls = ACTIVATIONS[activation]
        layers = [nn.Linear(1, hidden_dim), act_cls()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), act_cls()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# =============================================================================
# Physics
# =============================================================================


def exact_solution(x, c, d, L):
    """Analytical solution: u(x) = c1*exp(x) + c2*exp(-x)."""
    e_L, e_nL = np.exp(L), np.exp(-L)
    c1 = (d - c * e_nL) / (e_L - e_nL)
    c2 = c - c1
    return c1 * np.exp(x) + c2 * np.exp(-x)


def ansatz(net, x, c, d, L):
    """Strongly enforce BCs: u(x) = c + (d-c)/L * x + x*(L-x)*N(x; theta)."""
    N_x = net(x)
    return c + (d - c) / L * x + x * (L - x) * N_x


def residual_ad(net, x, c, d, L):
    """PDE residual u'' - u via automatic differentiation."""
    x = x.detach().requires_grad_(True)
    u = ansatz(net, x, c, d, L)
    (u_x,) = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)
    (u_xx,) = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)
    return u_xx - u


def residual_fd(net, x, c, d, L, eps=0.01):
    """PDE residual u'' - u via central finite differences."""
    u = ansatz(net, x, c, d, L)
    u_plus = ansatz(net, x + eps, c, d, L)
    u_minus = ansatz(net, x - eps, c, d, L)
    u_xx = (u_plus - 2.0 * u + u_minus) / eps**2
    return u_xx - u


# =============================================================================
# Evaluation & plotting
# =============================================================================


def evaluate(net, cfg, n_test=200):
    """Evaluate trained PINN against exact solution."""
    x_test = torch.linspace(0, cfg.problem.L, n_test).unsqueeze(1)
    with torch.no_grad():
        u_pred = ansatz(net, x_test, cfg.problem.c, cfg.problem.d, cfg.problem.L)
    x_np = x_test.squeeze().numpy()
    u_np = u_pred.squeeze().numpy()
    u_exact = exact_solution(x_np, cfg.problem.c, cfg.problem.d, cfg.problem.L)
    return x_np, u_np, u_exact


def make_solution_figure(net, cfg):
    """Plot predicted vs exact solution and pointwise error."""
    x_np, u_np, u_exact = evaluate(net, cfg)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    ax = axes[0]
    ax.plot(x_np, u_exact, "k--", lw=1.5, label="Exact")
    ax.plot(x_np, u_np, label="PINN", alpha=0.8)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x)$")
    ax.set_title("Solution")
    ax.legend()

    ax = axes[1]
    ax.semilogy(x_np, np.abs(u_np - u_exact))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$|u_{pred} - u_{exact}|$")
    ax.set_title("Pointwise error")

    act = cfg.pinn.activation
    gm = cfg.gradient_method.upper()
    fig.suptitle(f"{act} / {gm}")
    fig.tight_layout()
    return fig


# =============================================================================
# Main
# =============================================================================


@hydra.main(version_base=None, config_path="../../../conf", config_name="config")
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    activation = cfg.pinn.activation
    gradient_method = cfg.gradient_method
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    run_name = f"{activation}-{gradient_method}"
    print(f"Training: {run_name}")

    # -----------------------------------------------------------------
    # wandb
    # -----------------------------------------------------------------
    wandb_cfg = resolved["wandb"]
    with wandb.init(
        entity=wandb_cfg["entity"],
        project=wandb_cfg["project"],
        group=wandb_cfg["group"],
        job_type=wandb_cfg["job_type"],
        mode=wandb_cfg["mode"],
        name=run_name,
        tags=wandb_cfg["tags"] + [activation, gradient_method],
        config=resolved,
    ) as run:
        # -------------------------------------------------------------
        # Train
        # -------------------------------------------------------------
        net = HelmholtzPINN(cfg.pinn.hidden_dim, cfg.pinn.n_layers, activation)
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg.training.lr)
        x_col = torch.linspace(0, cfg.problem.L, cfg.training.n_collocation).unsqueeze(1)

        t0 = time.perf_counter()

        for epoch in range(cfg.training.epochs):
            optimizer.zero_grad()
            if gradient_method == "ad":
                res = residual_ad(net, x_col, cfg.problem.c, cfg.problem.d, cfg.problem.L)
            else:
                res = residual_fd(
                    net, x_col, cfg.problem.c, cfg.problem.d, cfg.problem.L, cfg.fd_epsilon
                )
            loss = torch.mean(res**2)
            loss.backward()
            optimizer.step()

            if epoch % cfg.training.log_every == 0:
                run.log({"loss": loss.item(), "epoch": epoch})

        elapsed = time.perf_counter() - t0
        final_loss = loss.item()

        # -------------------------------------------------------------
        # Evaluate & log summary
        # -------------------------------------------------------------
        x_np, u_np, u_exact = evaluate(net, cfg)
        l2_error = np.sqrt(np.mean((u_np - u_exact) ** 2))
        max_error = np.max(np.abs(u_np - u_exact))

        run.summary["final_loss"] = final_loss
        run.summary["l2_error"] = l2_error
        run.summary["max_error"] = max_error
        run.summary["wall_time_s"] = elapsed
        run.summary["activation"] = activation
        run.summary["gradient_method"] = gradient_method

        # Log solution figure
        fig = make_solution_figure(net, cfg)
        run.log({"solution": wandb.Image(fig)})
        fig.savefig(
            FIGURES_DIR / f"solution_{activation}_{gradient_method}.pdf", bbox_inches="tight"
        )
        plt.close(fig)

        print(f"  loss={final_loss:.3e}  L2={l2_error:.3e}  time={elapsed:.2f}s")

    print(f"Figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
