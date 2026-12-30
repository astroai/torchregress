"""Time the library's heavier paths and fail when one is far slower than it was.

    python -m tools.benchmark_smoke            # print the times, exit 1 above a limit
    python -m tools.benchmark_smoke --write    # set each limit to 6x the time measured here

The limits in ``tools/benchmark_limits.json`` are loose on purpose: they catch a path that lost
its vectorisation, not a slow runner.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import MultivariateNormal, Normal

import torchregress.conformal as conformal
import torchregress.losses as losses
import torchregress.metrics as metrics
from torchregress.algorithms import (
    BatchedIRLSProblem,
    batched_iteratively_reweighted_fit,
)
from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    StudentTMixture,
    censor,
    convolve,
    interval,
    mixture,
    propagate,
)
from torchregress.inference import (
    doubly_robust_scores,
    maximize_score,
    ppi_mean,
    ppi_quantile,
    profile_interval,
)
from torchregress.models import create_flow_model

LIMITS = Path(__file__).with_name("benchmark_limits.json")
N, D, K, S = 1024, 4, 5, 128  # rows, targets, components or levels, draws


class LeastSquares:
    """A linear regression, also used as a classifier of two classes."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> LeastSquares:
        self.w = np.linalg.lstsq(x, y)[0]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = (0.5 + self.predict(x)).clip(0.1, 0.9)
        return np.stack([1 - p, p], axis=1)


def cases() -> dict[str, Callable[[], Any]]:
    """Name -> a call on inputs that are already built."""
    y, yd, x = torch.randn(N), torch.randn(N, D), torch.randn(N, 8)
    net = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1))
    mean, scale = torch.randn(N), torch.rand(N) + 0.5
    a = torch.randn(N, D, D)
    cov = a @ a.mT + torch.eye(D)
    normal = Normal(mean, scale)
    members = Normal(torch.randn(K, N), torch.rand(K, N) + 0.5)
    draws, joint_draws = Empirical(torch.randn(S, N)), Empirical(torch.randn(S, N, D), event_dims=1)
    levels = torch.linspace(0.05, 0.95, 19)
    quantiles = QuantileDistribution(levels, normal.icdf(levels[:, None]).T)
    half = N // 2
    first, last = Normal(mean[:half], scale[:half]), Normal(mean[half:], scale[half:])
    treated = torch.rand(N) < 0.5
    grid = torch.linspace(-1, 1, 512)
    basis = torch.stack([grid**k for k in range(6)], -1)
    spectra, precision = torch.randn(64, 512), torch.rand(64, 512) + 0.5
    robust = BatchedIRLSProblem.gauss_newton(lambda theta, rows: theta @ basis.T)
    tril = 0.1 * a[:, None].tril(-1) + torch.eye(D)
    t_mixture = StudentTMixture(
        torch.randn(N, K), torch.randn(N, K, D), scale_tril=tril.expand(-1, K, -1, -1), df=5.0
    )
    design = torch.randn(N, K, 16, D)
    box = [[-5.0, 5.0]] * 2

    def score(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return -(x[:, :2] - theta).square().sum(1) / 2 + 0.1 * torch.tanh(theta * x[:, 2:4]).sum(1)

    best = maximize_score(score, x, box)

    heads = {
        "gaussian": losses.GaussianNLLLoss(),
        "gaussian_full": losses.MultivariateGaussianLoss(D),
        "gaussian_low_rank": losses.LowRankGaussianLoss(D, 2),
        "mdn_diagonal": losses.MixtureDensityLoss(K, D),
        "mdn_full": losses.MixtureDensityLoss(K, D, "full"),
    }
    inputs = {k: (f, torch.randn(N, f.n_outputs or 2 * D), yd) for k, f in heads.items()}
    inputs["ordinal"] = (
        losses.CumulativeLinkLoss(),
        torch.randn(N, K - 1).sort(-1, descending=True).values,
        torch.randint(K, (N,)),
    )
    flow = create_flow_model(D, 8, n_transforms=2, hidden_dims=(32, 32))
    inputs["flow"] = (losses.NormalizingFlowLoss(flow), x, yd)

    return {
        **{f"loss_{k}": (lambda f=f, a=a, b=b: f(a, b)) for k, (f, a, b) in inputs.items()},
        "nll_censored": lambda: metrics.nll(censor(normal, high=1.0), y.clamp(max=1.0)),
        "nll_convolved": lambda: metrics.nll(convolve(normal, Normal(0.0, 0.3)), y),
        "nll_propagated": lambda: metrics.nll(propagate(net, Normal(x, 0.1)), y),
        "crps_draws": lambda: metrics.crps(draws, y),
        "crps_quantiles": lambda: metrics.crps(quantiles, y),
        "energy_score": lambda: metrics.energy_score(joint_draws, yd),
        "hpd_level": lambda: metrics.hpd_level(MultivariateNormal(yd.flip(0), cov), yd),
        "report": lambda: metrics.report(normal, y),
        "mixture_interval": lambda: interval(mixture(members, dim=0), alpha=0.1),
        "split_conformal": lambda: interval(
            conformal.SplitConformal(0.1).fit(mean[:half], y[:half])(mean[half:])
        ),
        "level_set_conformal": lambda: interval(conformal.CTI(0.1).fit(first, y[:half])(last)),
        "ppi_mean": lambda: ppi_mean(y[:200], mean[:200], mean[200:]),
        "ppi_quantile": lambda: ppi_quantile(y[:200], mean[:200], mean[200:], 0.9),
        "batched_irls": lambda: batched_iteratively_reweighted_fit(
            robust, torch.zeros(64, 6), spectra, precision
        ),
        "student_t_mixture": lambda: t_mixture.component_observation_log_prob(
            torch.randn(N, 16), design, torch.full((N, 16), 0.1)
        ),
        "maximize_score": lambda: maximize_score(score, x, box),
        "profile_interval": lambda: profile_interval(score, x, best.theta, best.score, 0, box),
        "doubly_robust": lambda: doubly_robust_scores(
            y, treated, x, outcome_model=LeastSquares(), propensity_model=LeastSquares()
        ),
    }


def run(repeats: int = 5) -> dict[str, float]:
    """Median milliseconds per case, after one untimed call."""
    torch.manual_seed(0)
    out = {}
    for name, call in cases().items():
        call()
        times = []
        for _ in range(repeats):
            start = perf_counter()
            call()
            times.append(1e3 * (perf_counter() - start))
        out[name] = median(times)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="store new limits")
    args = parser.parse_args(argv)
    times = run()
    if args.write:
        limits = {name: float(f"{max(5.0, 6 * ms):.2g}") for name, ms in times.items()}
        LIMITS.write_text(json.dumps(limits, indent=2) + "\n")
    limits = json.loads(LIMITS.read_text())
    slow = [name for name, ms in times.items() if ms > limits.get(name, 0.0)]
    for name, ms in times.items():
        flag = "  TOO SLOW" if name in slow else ""
        print(f"{name:28s}{ms:10.2f} ms   limit {limits.get(name, 0.0):8.1f}{flag}")
    return int(bool(slow))


if __name__ == "__main__":
    raise SystemExit(main())
