"""Accompanying script for the paper
    A. Muravlev, A. Shiryaev, M. Zhitlukhin (2026)
    "Sequential changepoint detection for fractional Brownian motion under an interval criterion"

This script solves the optimal stopping problems for given combinations of parameters and saves
the results.

Usage:
    python fbm_changepoint.py

Output:
    results/results.csv
"""

import csv
import os
import itertools
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import quad
from scipy.special import gamma, hyp2f1


### Configuration ###

# Values of mu, H and d (all combinations will be tried)
mus = [1.0, 2.0, 3.0]
Hs = [0.25, 0.5, 0.75]
ds = [3, 5, 10, 15, 20, 25]

# Other common parameters
@dataclass
class CPDConfig:
    steps: int = 100                 # number of Euler scheme time steps (T = 1 everywhere)
    train_iters: int = 1000          # Adam iterations
    lr: float = 1e-3                 # Adam learning rate
    batch_size: int = 2 ** 13        # paths per Adam iteration (batch size)
    q: int = 5                       # number of Hermite polynomials
    x_star_paths: int = 2 ** 17      # number of paths to find threshold x*
    x_star_grid_size: int = 200      # number of quantile points for x*
    evaluation_paths: int = 2 ** 17  # number of paths to compute all estimates (test sample size)
    train_seed: int = 1610
    test_seed: int = 1624
    log_every: int = 200
    device = None                    # GPU or CPU

    def __post_init__(self):
        if self.device is None:
            if torch.cuda.is_available(): 
                print("Using GPU")
                self.device = torch.device("cuda")
            else:
                print("Using CPU")
                self.device = torch.device("cpu")


CONFIG = CPDConfig()


### Drift function mu(u, s) ###

def C_H(H: float) -> float:
    return sqrt(gamma(2 - 2*H) / (2*H*gamma(0.5 + H) * gamma(1.5 - H)**3))


def mu_unit(u: float, s: float, H: float) -> float:
    """mu(u, s) for mu = 1."""
    # We use the representation of mu(u,s) from the proof of Lemma 1 of the paper
    if u <= s:
        return 0.0
    f = lambda z: hyp2f1(0.5 - H, 1.0, 1.5 - H, z)
    ch = C_H(H)
    zmax = 1.0 if s == 0.0 else 1.0 - s / u
    integral = quad(lambda z: (z * (1 - z))**(0.5 - H) * f(z), 0.0, zmax, limit=200)[0]
    first_term = ch * (1.5 - H) * u**(0.5 - H) * integral
    if s == 0.0:
        return first_term
    return first_term + ch * (u**(H - 1.5) * s**(1.5 - H) * (u - s)**(0.5 - H) * f(1.0 - s/u))


@lru_cache(maxsize=None)
def kernel_matrix(H: float, steps: int) -> np.ndarray:
    """Array mu[m, k] = mu(t_{m+1}, t_k) for mu = 1, k <= m, T = 1."""
    t = np.linspace(0.0, 1.0, steps + 1)
    mu = np.zeros((steps, steps))
    for m in range(steps):
        for k in range(m + 1):
            mu[m, k] = mu_unit(t[m + 1], t[k], H)
    return mu


### Orthonormal Hermite basis

def hermite_basis(y: torch.Tensor, deg: int) -> torch.Tensor:
    """Values of orthonormal Hermite polynomials psi_1(y), ..., psi_deg(y)."""
    psi_prev = torch.ones_like(y)          # psi_0
    psi_curr = y                           # psi_1
    out = torch.empty(*y.shape, deg, device=y.device, dtype=y.dtype)
    out[..., 0] = psi_curr
    for k in range(1, deg):
        a = 1.0 / sqrt(k + 1.0)
        b = sqrt(k / (k + 1.0))
        psi_next = a * y * psi_curr - b * psi_prev
        out[..., k] = psi_next
        psi_prev, psi_curr = psi_curr, psi_next
    return out


### Stopping times

def first_time_over_threshold(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """First time when a sequence reaches a threshold."""
    stop = x >= threshold
    stop = torch.cat([stop[..., :-1], torch.ones_like(stop[..., -1:])], dim=-1)
    return torch.argmax(stop.int(), dim=-1)


def stopped_value(x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Values of a sequence at a stopping time."""
    return x.gather(1, tau[:, None]).squeeze(1)


### Discretized changepoint detection problem

class CPD:
    """Discretized changepoint problem for given (mu, H, N, d) with T = 1."""

    def __init__(self, mu: float, H: float, steps: int, d: int, device: torch.device):
        self.mu, self.H = mu, H
        self.steps, self.d = steps, d
        self.dt = 1.0 / steps
        self.h = d / steps
        self.L = steps - 2 * d + 1          # number of stopping moments n = d..steps-d
        self.M = steps - d                  # number of simulated increments
        self.device = device

        # Coefficient matrix of the affine map dY -> R:
        #   W[r, j*d+i] = mu(t_{r+1}, t_{j+i}) for j+i <= r <= j+d-1,
        #               = 0 otherwise,
        # so that
        #   R[:, j, i] = (dY @ W)[:, j*d+i] + drift  (n = j+d, k = j+i)
        # where
        #   dY = (Y_{t_1} - Y_{t_0}, ..., Y_{t_M} - Y_{t_{M-1}}), M = N - d,
        #   drift[j, i] = -(dt/2) * sum_{r=j+i}^{j+d-1} mu(t_{r+1}, t_{j+i})^2
        #               = -(dt/2) * sum_r W[r, j*d+i]^2.
        base = mu * kernel_matrix(H, steps)[: self.M, : self.M]
        W = np.zeros((self.M, self.L * d))
        for j in range(self.L):
            for i in range(d):
                k = j + i
                W[k: j + d, j * d + i] = base[k: j + d, k]
        self.W = torch.tensor(W, dtype=torch.float32, device=device)

        # drift term
        self.r_drift = -0.5 * self.dt * (self.W ** 2).sum(dim=0).view(self.L, d)
        
        # stopping moments
        self.tvec = (torch.arange(d, steps - d + 1, device=device, dtype=torch.float32) * self.dt)

    def simulate(self, npaths: int, gen: torch.Generator):
        """Simulation of paths.
        
        Returns (A, Z), where A is the statistic A_n^N of shape (npaths, L), and
        Z is the state vectors Z_n of shape (npaths, L, d).

        Index j along the second dimension corresponds to n = j + d (the corresponding
        times t_n are stored in self.tvec).
        """
        dY = torch.normal(0.0, sqrt(self.dt), size=(npaths, self.M), generator=gen, device=self.device)
        Z = dY.unfold(1, self.d, 1)
        R = (dY @ self.W).view(npaths, self.L, self.d) + self.r_drift
        A = torch.exp(R).mean(dim=-1)                   # A_n^N = (1/d) sum_k exp(R_n^k)
        return A, Z

    def soft_value(self, lam: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """Value of the randomized rule E A_nu estimated by Monte Carlo."""
        lam = torch.cat([lam[:, :-1], torch.ones_like(lam[:, -1:])], dim=1)  # enforce lambda_last=1
        # survival probabilities prod_{i<n} (1 - lambda_i)
        surv_prev = torch.cat(
            [torch.ones_like(lam[:, :1]),
             torch.cumprod(1.0 - lam[:, :-1], dim=1)], dim=1)
        w = lam * surv_prev                      # stopping distribution
        return (w * A).sum(dim=1)

    def martingale(self, coef: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        """Martingale M_n from its Hermite expansion coefficients.
        
        This function computes 
          M_d = 0,
          dM_{n+1} = sum_i h^i(n, Z_n) psi_i(dY_{t_{n+1}}/sqrt(dt)),
        where coef[:, j, :] = h^i(n=j+d, Z_n), and psi_i are Hermite polynomials.
        """
        y = Z[:, 1:, -1] / sqrt(self.dt)                # (npaths, L-1), ~ N(0,1)
        psi = hermite_basis(y, coef.shape[-1])          # (npaths, L-1, q)
        dM = (coef[:, :-1, :] * psi).sum(dim=-1)
        return torch.cat([torch.zeros_like(dM[:, :1]), dM.cumsum(dim=1)], dim=1)


### Networks

class PrimalNet(nn.Module):
    """Randomized stopping time (stopping probability) lambda(n, z; p)."""

    def __init__(self, d: int, dt: float):
        super().__init__()
        self.dt = dt
        width = 4 * max(d, 8)
        self.net = nn.Sequential(
            nn.Linear(d + 1, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1), nn.Sigmoid(),
        )

    def forward(self, t, Z):
        # Concatenate t and normalized Z
        net_input = torch.cat([t.expand(Z.shape[:-1]).unsqueeze(-1), Z / sqrt(self.dt)], dim=-1)
        return self.net(net_input).squeeze(-1)    # (npaths, L) shape


class DualNet(nn.Module):
    """Functions h^1(n, z; p), ..., h^q(n, z; p) of the martingale increments."""

    def __init__(self, d: int, q: int, dt: float):
        super().__init__()
        self.dt = dt
        width = 4 * max(d, 8)
        self.net = nn.Sequential(
            nn.Linear(d + 1, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, q),
        )

    def forward(self, t, Z):
        net_input = torch.cat([t.expand(Z.shape[:-1]).unsqueeze(-1), Z / sqrt(self.dt)], dim=-1)
        return self.net(net_input)                # (npaths, L, q) shape


### Training ###

def train(cpd: CPD, net: nn.Module, loss_fn, cfg: CPDConfig, tag: str) -> nn.Module:
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8)
    gen = torch.Generator(cpd.device)
    gen.manual_seed(cfg.train_seed)
    running = 0.0
    for k in range(cfg.train_iters):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(*cpd.simulate(cfg.batch_size, gen))
        loss.backward()
        opt.step()
        running += loss.item()
        if (k + 1) % cfg.log_every == 0:
            print(f"  [{tag}] step {k + 1}/{cfg.train_iters}: objective {abs(running / cfg.log_every):.5f}")
            running = 0.0
    net.eval()
    return net


def train_primal(cpd: CPD, cfg: CPDConfig) -> PrimalNet:
    torch.manual_seed(cfg.train_seed)               # reproducible initialization of the NN weights
    net = PrimalNet(cpd.d, cpd.dt).to(cpd.device)

    def loss_fn(A, Z):
        return -cpd.soft_value(net(cpd.tvec, Z), A).mean()

    return train(cpd, net, loss_fn, cfg, "primal")


def train_dual(cpd: CPD, cfg: CPDConfig) -> DualNet:
    torch.manual_seed(cfg.train_seed)
    net = DualNet(cpd.d, cfg.q, cpd.dt).to(cpd.device)

    def loss_fn(A, Z):
        M = cpd.martingale(net(cpd.tvec, Z), Z)
        return (A - M).max(dim=1).values.mean()

    return train(cpd, net, loss_fn, cfg, "dual")


### Optimal threshold rule

def find_threshold_rule(cpd: CPD, cfg: CPDConfig) -> float:
    """Optimal threshold x* of the rule nu_x = min{n : A_n^N >= x}."""
    gen = torch.Generator(cpd.device)
    gen.manual_seed(cfg.train_seed)
    A, _ = cpd.simulate(cfg.x_star_paths, gen)                          # (npaths, L)

    # Quantiles of the distribution of max_{n <= N} A_n
    qs = torch.linspace(0.005, 0.995, cfg.x_star_grid_size, device=A.device)
    grid = torch.quantile(A.max(dim=1).values, qs).unique()
    
    runmax = torch.cummax(A, dim=1).values
    idx = torch.searchsorted(runmax, grid.expand(A.shape[0], -1).contiguous())
    idx = idx.clamp(max=cpd.L - 1)
    values = A.gather(1, idx).mean(dim=0)
    return grid[values.argmax()].item()


### Evaluation on the independent test sample

def evaluate(cpd: CPD, pnet: PrimalNet, dnet: DualNet, x_star: float, cfg: CPDConfig) -> dict:
    """Computes the lower and the upper bounds, and the covering probability of the threshold rule."""
    gen = torch.Generator(cpd.device)
    gen.manual_seed(cfg.test_seed)
    with torch.no_grad():
        # The values E A_nu and E max_n (A_n - M_n) are estimated on the test sample and then
        # converted into covering probabilities h * (1 + value)
        A, Z = cpd.simulate(cfg.evaluation_paths, gen)
        # stop if stopping probability >= 1/2
        lower = stopped_value(A, first_time_over_threshold(pnet(cpd.tvec, Z), 0.5))
        upper = (A - cpd.martingale(dnet(cpd.tvec, Z), Z)).max(dim=1).values
        thr_value = stopped_value(A, first_time_over_threshold(A, x_star))

    def stats(x):
        x = x.double()
        # covering probability and its standard error
        return cpd.h * (1 + x.mean().item()), cpd.h * (x.std() / sqrt(len(x))).item()

    (lo, lo_se), (up, up_se), (th, th_se) = stats(lower), stats(upper), stats(thr_value)
    return {"lower": lo, "lower_se": lo_se, "upper": up, "upper_se": up_se,
            "thr_value": th, "thr_value_se": th_se, "x_star": x_star,
            "rel_width": (up - lo) / lo}


### Experiment drivers

def run_experiment(mu: float, H: float, d: int, cfg: CPDConfig) -> dict:
    """Full computation pipeline for one (mu, H, d).
    
    This function trains the primal and the dual networks, find the 
    optimal threshold rule x*, and evaluate them on the test sample."""
    # Create CPD problem
    cpd = CPD(mu, H, cfg.steps, d, cfg.device)
    print(f"## mu = {mu:.2f}, H = {H:.2f}, d = {d} (h = {cpd.h:.2f}) ##")
    
    # Solve primal and dual problems, and find the optimal threshold rule
    pnet = train_primal(cpd, cfg)
    dnet = train_dual(cpd, cfg)
    x_star = find_threshold_rule(cpd, cfg)

    # Evaluate
    res = {"mu": mu, "H": H, "d": d, "h": cpd.h, "steps": cfg.steps}
    res.update(evaluate(cpd, pnet, dnet, x_star, cfg))

    print(f"  lower {res['lower']:.4f} ({res['lower_se']:.1e})  "
            f"upper {res['upper']:.4f} ({res['upper_se']:.1e})  "
            f"relative width {res['rel_width']:.2%}")
    print(f"  threshold rule prob. {res['thr_value']:.4f} ({res['thr_value_se']:.1e})  "
          f"x* = {x_star:.4f}")
    
    return res


if __name__ == "__main__":
    # Run experiments and record results
    results = []
    for (i, (mu, H, d)) in enumerate(itertools.product(mus, Hs, ds)):
        results.append(run_experiment(mu, H, d, CONFIG))

    # Write results to results.csv
    RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["mu", "H", "d", "h", "steps", "lower", "lower_se", "upper", "upper_se",
                           "thr_value", "thr_value_se", "x_star", "rel_width"])
        writer.writeheader()
        writer.writerows(results)
