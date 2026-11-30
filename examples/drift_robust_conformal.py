"""
Conformal intervals under a drift of p(y | x), with a declared budget.

Weighted conformal prediction corrects a change in p(x); nothing computed from
unlabelled inputs can see a change in p(y | x).  This example shows what plain
and weighted split conformal do under such drift, what a declared drift
budget (``torchregress.calibration.DriftRobustConformal``) restores, what it
costs in width, and how to check a budget with a few target labels::

    python examples/drift_robust_conformal.py --dataset synthetic   # three drift scenarios
    python examples/drift_robust_conformal.py --dataset diabetes    # sklearn Diabetes, by sex

Synthetic scenarios (y = x + noise, least-squares model, averaged over seeds):

- ``location``: the target residual mean moves by 0.6 sd (KL 0.18 nats).
- ``tail selection``: the target over-represents the source 10% residual tail
  by an odds factor of 5.
- ``covariate + location``: p(x) moves (oracle weights) and p(y | x) moves too.

Diabetes: ``sex`` is dropped from the features and used as the environment.
The model is fitted and calibrated on one sex and applied to the other, so any
dependence of y on sex at fixed features is conditional drift.  The budget is
backtested on age groups of the calibration rows, then checked with a few
labelled target rows.
"""

import argparse
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from sklearn.datasets import load_diabetes

from torchregress.calibration import (
    DriftBudget,
    DriftRobustConformal,
    check_budget,
    labels_needed,
    worst_subgroup_budget,
)
from torchregress.comparison import set_comparison_seed, write_comparison_summary_json

DATASETS = ("synthetic", "diabetes")
EXAMPLE = "examples/drift_robust_conformal.py"


@dataclass
class DriftExampleConfig:
    """Synthetic scenarios (``--dataset synthetic``)."""

    alpha: float = 0.1
    n_train: int = 500
    n_cal: int = 1000
    n_test: int = 2000
    seeds: int = 50
    shift: float = 0.6
    tilt: float = 5.0
    seed: int = 0


@dataclass
class DiabetesDriftConfig:
    """sklearn Diabetes split by sex (``--dataset diabetes``)."""

    alpha: float = 0.1
    train_frac: float = 0.5
    check_labels: int = 30
    budget_family: str = "kl"
    seed: int = 0


def _fit_linear(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    design = torch.cat([torch.ones(x.shape[0], 1, dtype=x.dtype), x], dim=1)
    return torch.linalg.lstsq(design, y.reshape(-1, 1)).solution.reshape(-1)


def _predict(coef: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return coef[0] + x @ coef[1:]


def _tail_tilted_noise(n: int, tilt: float, gen: torch.Generator) -> torch.Tensor:
    """N(0, 1) noise whose 10% tail |z| > 1.645 is up-weighted by ``tilt``."""
    t0 = 1.6448536269514722
    p_tail = 0.1 * tilt / (0.1 * tilt + 0.9)
    tail = torch.rand(n, generator=gen, dtype=torch.float64) < p_tail
    u = torch.rand(n, generator=gen, dtype=torch.float64)
    # Inverse CDF of |Z| restricted to the tail or the body, then a random sign.
    phi0 = torch.special.ndtr(torch.tensor(t0, dtype=torch.float64))
    lo = torch.where(tail, phi0, torch.full_like(u, 0.5))
    hi = torch.where(tail, torch.ones_like(u), phi0)
    mag = torch.special.ndtri(lo + u * (hi - lo)).clamp_max(40.0)
    sign = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).to(torch.float64)
    return sign * mag


def _summarise(rows: Dict[str, Dict[str, list]], scenario: str) -> List[dict]:
    out = []
    for method, vals in rows.items():
        cov = torch.tensor(vals["coverage"], dtype=torch.float64)
        width = torch.tensor(vals["width"], dtype=torch.float64)
        finite = torch.isfinite(width)
        out.append(
            {
                "Method": method,
                "Scenario": scenario,
                "Coverage": float(cov.mean()),
                "Coverage_sd": float(cov.std()) if cov.numel() > 1 else 0.0,
                "Width": float(width[finite].mean()) if bool(finite.any()) else None,
                "Infinite_frac": float(torch.tensor(vals["infinite"]).mean()),
                "Budget": vals["budget"][0],
            }
        )
    return out


def run_synthetic(cfg: DriftExampleConfig) -> List[dict]:
    """Coverage and width per method and scenario, averaged over ``cfg.seeds`` draws."""
    alpha = cfg.alpha
    kl_shift = cfg.shift**2 / 2
    scenarios = {
        "location": {
            "Split CP": DriftBudget.none(),
            f"KL budget {kl_shift:.2f}": DriftBudget.kl(kl_shift),
            f"Levy-Prokhorov local {cfg.shift:g}": DriftBudget.levy_prokhorov(
                local=cfg.shift, mass=0.0
            ),
        },
        "tail selection": {
            "Split CP": DriftBudget.none(),
            f"Odds tilt {cfg.tilt:g}": DriftBudget.odds_tilt(cfg.tilt),
            "KL budget 0.10": DriftBudget.kl(0.1),
        },
        "covariate + location": {
            "Weighted CP (oracle weights)": DriftBudget.none(),
            f"Weighted + KL budget {kl_shift:.2f}": DriftBudget.kl(kl_shift),
        },
    }
    rows: List[dict] = []
    for scenario, methods in scenarios.items():
        acc: Dict[str, Dict[str, list]] = {
            m: {"coverage": [], "width": [], "infinite": [], "budget": [b.describe()]}
            for m, b in methods.items()
        }
        for rep in range(cfg.seeds):
            gen = torch.Generator().manual_seed(cfg.seed + 1000 * rep)
            covariate = scenario == "covariate + location"
            n_all = cfg.n_train + cfg.n_cal
            x_src = torch.randn(n_all, 1, generator=gen, dtype=torch.float64)
            y_src = x_src[:, 0] + torch.randn(n_all, generator=gen, dtype=torch.float64)
            coef = _fit_linear(x_src[: cfg.n_train], y_src[: cfg.n_train])
            x_cal, y_cal = x_src[cfg.n_train :], y_src[cfg.n_train :]
            scores = (y_cal - _predict(coef, x_cal)).abs()
            x_test = torch.randn(cfg.n_test, 1, generator=gen, dtype=torch.float64)
            if covariate:
                x_test = x_test + 1.0
            if scenario == "tail selection":
                noise = _tail_tilted_noise(cfg.n_test, cfg.tilt, gen)
            else:
                noise = torch.randn(cfg.n_test, generator=gen, dtype=torch.float64) + cfg.shift
            y_test = x_test[:, 0] + noise
            pred = _predict(coef, x_test)
            w_cal = torch.exp(x_cal[:, 0] - 0.5) if covariate else None
            w_test = torch.exp(x_test[:, 0] - 0.5) if covariate else None
            for method, budget in methods.items():
                cp = DriftRobustConformal(alpha, budget).calibrate(
                    scores, w_cal, weights_known=True
                )
                lo, hi = cp.interval(pred, test_weights=w_test)
                inside = (y_test >= lo) & (y_test <= hi)
                width = hi - lo
                finite = torch.isfinite(width)
                acc[method]["coverage"].append(float(inside.double().mean()))
                acc[method]["width"].append(
                    float(width[finite].mean()) if bool(finite.any()) else math.inf
                )
                acc[method]["infinite"].append(float((~finite).double().mean()))
        rows += _summarise(acc, scenario)
    return rows


def run_diabetes(cfg: DiabetesDriftConfig) -> List[dict]:
    """Fit and calibrate on one sex, predict the other; budgets backtested on age groups."""
    data = load_diabetes()
    x_all = torch.tensor(data.data, dtype=torch.float64)
    y_all = torch.tensor(data.target, dtype=torch.float64)
    sex = x_all[:, 1]
    features = torch.cat([x_all[:, :1], x_all[:, 2:]], dim=1)  # drop sex
    levels = torch.unique(sex)
    rows: List[dict] = []
    gen = torch.Generator().manual_seed(cfg.seed)
    for source_level, target_level in ((levels[0], levels[1]), (levels[1], levels[0])):
        src = torch.nonzero(sex == source_level).reshape(-1)
        tgt = torch.nonzero(sex == target_level).reshape(-1)
        src = src[torch.randperm(src.numel(), generator=gen)]
        n_train = int(cfg.train_frac * src.numel())
        tr, cal = src[:n_train], src[n_train:]
        coef = _fit_linear(features[tr], y_all[tr])
        scores = (y_all[cal] - _predict(coef, features[cal])).abs()
        # Backtest on age tertiles of the calibration rows.
        age = features[cal, 0]
        cuts = torch.quantile(age, torch.tensor([1 / 3, 2 / 3], dtype=torch.float64))
        groups = torch.bucketize(age, cuts)
        sub = worst_subgroup_budget(
            scores,
            groups,
            cfg.budget_family,  # type: ignore[arg-type]
            cfg.alpha,
            min_group_size=15,
        )
        pred = _predict(coef, features[tgt])
        perm = tgt[torch.randperm(tgt.numel(), generator=gen)]
        check_rows = perm[: cfg.check_labels]
        env = f"sex group {int(source_level > 0)} -> {int(target_level > 0)}"
        for method, budget in (
            ("Split CP", DriftBudget.none()),
            (f"Backtested {cfg.budget_family} budget", sub.budget),
        ):
            cp = DriftRobustConformal(cfg.alpha, budget).calibrate(scores)
            lo, hi = cp.interval(pred)
            inside = (y_all[tgt] >= lo) & (y_all[tgt] <= hi)
            lo_c, hi_c = cp.interval(_predict(coef, features[check_rows]))
            checked = (y_all[check_rows] >= lo_c) & (y_all[check_rows] <= hi_c)
            check = check_budget(checked, cfg.alpha)
            bd = float(cp.breakdown_budget()[0]) if budget.family != "none" else None
            rows.append(
                {
                    "Method": method,
                    "Scenario": env,
                    "Coverage": float(inside.double().mean()),
                    "Width": float((hi - lo).mean()),
                    "Budget": budget.describe(),
                    "Breakdown": bd,
                    "Check_misses": check.misses,
                    "Check_p_value": check.p_value,
                    "n_cal": int(cal.numel()),
                    "n_target": int(tgt.numel()),
                }
            )
    return rows


def _print_rows(rows: List[dict]) -> None:
    print(f"{'Scenario':24s} {'Method':34s} {'Coverage':>9s} {'Width':>8s}  Infinite")
    for row in rows:
        inf_frac = row.get("Infinite_frac", 0.0)
        print(
            f"{row['Scenario']:24s} {row['Method']:34s} {row['Coverage']:9.3f} "
            f"{row['Width'] if row['Width'] is not None else math.inf:8.3f}  {inf_frac:.3f}"
        )


def main(
    cfg: Optional[object] = None,
    *,
    summary_json_path: Optional[str] = None,
    dataset: str = "synthetic",
) -> List[dict]:
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    set_comparison_seed(0)
    is_real = dataset == "diabetes"
    if is_real:
        config = cfg if isinstance(cfg, DiabetesDriftConfig) else DiabetesDriftConfig()
        rows = run_diabetes(config)
    else:
        config = cfg if isinstance(cfg, DriftExampleConfig) else DriftExampleConfig()
        rows = run_synthetic(config)
    _print_rows(rows)
    print(
        "\nPlain and weighted split conformal lose coverage when p(y | x) drifts; a budget "
        "that contains the drift restores it at the cost of width. Beyond the breakdown "
        "budget no finite set exists at this sample size."
    )
    if is_real:
        alpha = config.alpha  # type: ignore[union-attr]
        print(
            f"Labels to detect a miss rate of {2 * alpha:g} (power 0.8): "
            f"{labels_needed(alpha, 2 * alpha)}"
        )
    if summary_json_path is not None:
        notes = [
            "Coverage and width on target rows; DriftRobustConformal at each budget",
            "Budgets are declared (synthetic: the true drift) or backtested on source subgroups",
        ]
        if is_real:
            notes.insert(
                0,
                "Dataset: sklearn diabetes; sex removed from features and used as environment",
            )
        out = write_comparison_summary_json(
            summary_json_path,
            example=f"{EXAMPLE} --dataset diabetes" if is_real else EXAMPLE,
            task=(
                "Conditional drift / drift budgets (real-data)"
                if is_real
                else "Conditional drift / drift budgets"
            ),
            config=config,
            rows=rows,
            notes=notes,
        )
        print(f"\nWrote summary JSON: {out}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the drift-budgeted conformal example")
    parser.add_argument("--dataset", choices=DATASETS, default="synthetic")
    parser.add_argument("--summary-json-path", type=str, default=None)
    args = parser.parse_args()
    main(summary_json_path=args.summary_json_path, dataset=args.dataset)
