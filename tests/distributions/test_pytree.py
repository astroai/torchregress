"""Distributions as pytrees: flatten, rebuild, index, stack, vmap and export.

Every registered class is built with batch shape ``[N]`` and must survive a
round trip, row indexing, stacking, ``vmap`` in both directions and a JSON
round trip of its tree structure; a subset also goes through ``torch.export``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest
import torch
import torch.distributions as D
import torch.utils._pytree as pytree
from torch.distributions import constraints
from torch.func import functional_call, stack_module_state, vmap

from tests.distributions._cases import CASES, N
from torchregress import cdf, crps, nll, quantile
from torchregress._predictions import mean_and_variance
from torchregress.algorithms import RegressionCalibration, simex
from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    censor,
    convolve,
    from_table,
    marginal,
    mixture,
    propagate,
    to_table,
    tree_map,
    truncate,
)
from torchregress.distributions._draws import kept_draws
from torchregress.distributions.pytree import _draw, _lean
from torchregress.ensemble import stacking_weights
from torchregress.experimental.semi_supervised import uncertainty_to_weight
from torchregress.joint import as_joint
from torchregress.metrics import (
    dawid_sebastiani,
    energy_score,
    hpd_level,
    uncertainty_decomposition,
)

# torch says this of every first draw of a Wishart
pytestmark = pytest.mark.filterwarnings("ignore:Singular sample")


def _masked_assignment_vmaps() -> bool:
    """Whether vmap batches ``x[mask] = 0``: torch 2.14 cannot, torch 2.16 can."""

    def zero_positive(t: torch.Tensor) -> torch.Tensor:
        t = t.clone()
        t[t > 0] = 0
        return t

    try:
        vmap(zero_positive)(torch.ones(2, 3))
    except RuntimeError:
        return False
    return True


# torch's own code branches on tensor values here, which vmap forbids: the
# Wishart constructor, and log_prob of Multinomial and LKJCholesky. Geometric's
# log_prob assigns through a boolean mask, which older torch cannot batch.
_NO_VMAP_BUILD = {"Wishart"}
_NO_VMAP_LOG_PROB = {"Multinomial", "Wishart", "LKJCholesky"}
if not _masked_assignment_vmaps():
    _NO_VMAP_LOG_PROB |= {name for name in CASES if name.startswith("Geometric")}


def _score(d: D.Distribution, y: torch.Tensor) -> torch.Tensor:
    """A row-wise function of ``d`` that pins its parameters."""
    if isinstance(d, Empirical):
        return d.mean if d.event_dims else d.cdf(y)
    return d.log_prob(y)


def _sample(d: D.Distribution) -> torch.Tensor:
    torch.manual_seed(1)
    if isinstance(d, D.MixtureSameFamily):
        # torch cannot sample a mixture whose weights are shared by every row.
        comp = d.component_distribution
        return comp.sample().select(-1 - len(comp.event_shape), 0)
    return d.sample()


@pytest.fixture(params=sorted(CASES))
def case(request: pytest.FixtureRequest) -> tuple[str, D.Distribution]:
    return request.param, CASES[request.param]()


def test_every_case_is_registered(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    assert type(d) in pytree.SUPPORTED_NODES
    leaves = pytree.tree_leaves(d)
    assert leaves and all(isinstance(t, torch.Tensor) for t in leaves)
    # The batch leads on every leaf, so a function of each leaf acts on rows.
    assert all(t.shape[: len(d.batch_shape)] == d.batch_shape for t in leaves)


def test_round_trip(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    leaves, spec = pytree.tree_flatten(d)
    back = pytree.tree_unflatten(leaves, spec)
    assert type(back) is type(d)
    assert back.batch_shape == d.batch_shape and back.event_shape == d.event_shape
    y = _sample(d)
    torch.testing.assert_close(_score(back, y), _score(d, y))


def test_spec_survives_json(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    leaves, spec = pytree.tree_flatten(d)
    loaded = pytree.treespec_loads(pytree.treespec_dumps(spec))
    assert loaded == spec
    y = _sample(d)
    torch.testing.assert_close(_score(pytree.tree_unflatten(leaves, loaded), y), _score(d, y))


def test_rows_by_index(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    sub = tree_map(lambda t: t[1:3], d)
    assert sub.batch_shape == (2,)
    y = _sample(d)
    torch.testing.assert_close(_score(sub, y[1:3]), _score(d, y)[1:3])


def test_stack_and_cast(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    stacked = tree_map(lambda *t: torch.stack(t), d, d)
    assert stacked.batch_shape == (2, N)
    y = _sample(d)
    torch.testing.assert_close(_score(stacked, y), torch.stack([_score(d, y)] * 2))
    single = tree_map(lambda t: t.to(torch.float32), d)
    assert all(t.dtype == torch.float32 for t in pytree.tree_leaves(single))


def test_expand_adds_batch_axes(case: tuple[str, D.Distribution]) -> None:
    """Operators expand the parts they combine, so every class needs a working ``expand``."""
    _, d = case
    grown = d.expand((2, N))
    assert grown.batch_shape == (2, N) and grown.event_shape == d.event_shape
    y = _sample(d)
    torch.testing.assert_close(_score(grown, y), torch.stack([_score(d, y)] * 2))


@pytest.mark.filterwarnings("ignore:.*performance")  # operations that vmap takes row by row
def test_vmap_returns_distribution(case: tuple[str, D.Distribution]) -> None:
    name, d = case
    shift = torch.zeros(3, dtype=torch.float64)

    y = _sample(d)
    if name not in _NO_VMAP_BUILD:
        # Rebuilding inside vmap runs every constructor on batched leaves.
        out = vmap(lambda s: tree_map(lambda t: t + s.to(t.dtype), d))(shift)
        assert type(out) is type(d)
        assert out.batch_shape == (3, N)
        torch.testing.assert_close(_score(out, y), torch.stack([_score(d, y)] * 3))

    if name in _NO_VMAP_LOG_PROB:
        return
    stacked = tree_map(lambda *t: torch.stack(t), d, d)
    scores = vmap(lambda dd: _score(dd, y))(stacked)
    torch.testing.assert_close(scores, torch.stack([_score(d, y)] * 2))


_EXPORT_CASES = [
    "Normal",
    "MultivariateNormal",
    "MixtureSameFamily",
    "Transformed_affine_float",
    "SkewT",
    "Empirical",
    "QuantileDistribution",
    "Histogram",
    "StudentTMixture",
]


@pytest.mark.filterwarnings("ignore:No complete tensor found")  # buffers that share memory
@pytest.mark.parametrize("name", _EXPORT_CASES)
def test_export_returns_distribution(name: str, tmp_path: pytest.TempPathFactory) -> None:
    d = CASES[name]()
    leaves, spec = pytree.tree_flatten(d)

    class Head(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for i, t in enumerate(leaves):
                self.register_buffer(f"leaf{i}", t.clone())

        def forward(self, x: torch.Tensor) -> D.Distribution:
            bufs = [getattr(self, f"leaf{i}") for i in range(len(leaves))]
            moved = [b + 0.0 * x.sum() for b in bufs]
            return pytree.tree_unflatten(moved, spec)

    x = torch.zeros(2, dtype=torch.float64)
    ep = torch.export.export(Head(), (x,))
    path = tmp_path / f"{name}.pt2"  # type: ignore[operator]
    torch.export.save(ep, path)
    out = torch.export.load(path).module()(x)
    assert type(out) is type(d)
    y = _sample(d)
    torch.testing.assert_close(_score(out, y), _score(d, y))


def test_vmapped_ensemble_returns_one_distribution() -> None:
    torch.manual_seed(0)
    members = [
        torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
        for _ in range(3)
    ]
    params, buffers = stack_module_state(members)
    base = members[0]

    def member(p: dict, b: dict, x: torch.Tensor) -> D.Normal:
        out = functional_call(base, (p, b), (x,))
        return D.Normal(out[:, 0], out[:, 1].exp(), validate_args=False)

    x = torch.randn(7, 5)
    dists = vmap(member, in_dims=(0, 0, None))(params, buffers, x)
    assert isinstance(dists, D.Normal) and dists.batch_shape == (3, 7)
    first = members[0](x)
    torch.testing.assert_close(dists.loc[0], first[:, 0])


def test_rows_of_a_law_that_transforms_each_target_in_its_own_way() -> None:
    """Its constants are those of all rows. Four rows and constants for four targets: a row's
    index would also select a target."""
    loc, scale = torch.arange(4.0), torch.arange(1.0, 5.0)
    each = D.CatTransform([D.ExpTransform(), D.AffineTransform(loc, scale)], -1, [1, 4])
    base = D.Independent(D.Normal(torch.randn(4, 5), torch.ones(4, 5)), 1)
    d = D.TransformedDistribution(base, D.IndependentTransform(each, 1))
    y, rows = d.sample(), torch.tensor([2, 0, 3, 1])
    out = tree_map(lambda t: t[rows], d)
    assert out.batch_shape == (4,) and out.event_shape == (5,)
    torch.testing.assert_close(out.log_prob(y[rows]), d.log_prob(y)[rows])


def test_quantile_levels_per_row() -> None:
    levels = torch.tensor([[0.1, 0.5, 0.9], [0.25, 0.5, 0.75]], dtype=torch.float64)
    values = torch.tensor([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]], dtype=torch.float64)
    d = QuantileDistribution(levels, values)
    rows = [QuantileDistribution(levels[i], values[i : i + 1]) for i in range(2)]
    y = torch.tensor([0.4, -0.7], dtype=torch.float64)
    u = torch.tensor([0.3, 0.8], dtype=torch.float64)
    for i, row in enumerate(rows):
        torch.testing.assert_close(d.cdf(y)[i], row.cdf(y[i : i + 1])[0])
        torch.testing.assert_close(d.log_prob(y)[i], row.log_prob(y[i : i + 1])[0])
        torch.testing.assert_close(d.icdf(u)[i], row.icdf(u[i : i + 1])[0])
        torch.testing.assert_close(d.mean[i], row.mean[0])


def _normal(loc: torch.Tensor, factor: torch.Tensor) -> D.MultivariateNormal:
    return D.MultivariateNormal(loc, scale_tril=factor)


@pytest.mark.parametrize(
    "law",
    [
        _normal,
        lambda *p: D.Independent(_normal(*p), 1),
        lambda *p: D.TransformedDistribution(_normal(*p), D.ExpTransform()),
        lambda *p: D.MixtureSameFamily(D.Categorical(torch.ones(4, 2)), _normal(*p)),
    ],
    ids=["normal", "independent", "transformed", "mixture"],
)
def test_draws_of_normals_are_those_of_torch(law) -> None:
    """Without its copy of the factor for each draw."""
    params = torch.randn(4, 2, 3, requires_grad=True), torch.eye(3).repeat(4, 2, 1, 1)
    params[1].requires_grad_()
    d = law(*params)
    torch.manual_seed(0)
    ours = _draw(d, 5)
    torch.manual_seed(0)
    theirs = (d.rsample if d.has_rsample else d.sample)((5,))
    torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-5)
    if d.has_rsample:
        grads = (torch.autograd.grad(x.square().sum(), params) for x in (ours, theirs))
        torch.testing.assert_close(*grads, rtol=1e-5, atol=1e-5)


def test_registration_is_idempotent() -> None:
    from torchregress.distributions import pytree as tr_pytree

    tr_pytree._register_torch_families()
    tr_pytree._register_transforms()
    tr_pytree._register_torchregress()


def test_tree_map_compiles_without_graph_breaks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Dynamo does not trace torch's argument checks, and StudentT builds its Chi2 with the
    # default setting: compiled code that builds distributions runs with the checks off.
    monkeypatch.setattr(D.Distribution, "_validate_args", False)
    x = torch.randn(16)

    def nll_of_rows(x: torch.Tensor) -> torch.Tensor:
        d = D.StudentT(5.0, x, x.exp())
        return -tree_map(lambda t: t[:8], d).log_prob(x[:8]).sum()

    compiled = torch.compile(nll_of_rows, fullgraph=True)
    torch.testing.assert_close(compiled(x), nll_of_rows(x))


# ── classes that a user wrote ─────────────────────────────────────────────────


def _own_normal(**members: Any) -> Any:
    """A new class each time, as a notebook cell that runs again makes one: a normal law with
    what a user writes for a density and a CDF, and ``members`` on top."""

    class Mine(D.Distribution):
        arg_constraints = {"loc": constraints.real, "scale": constraints.positive}
        support = constraints.real

        def __init__(self, loc, scale):
            self.loc, self.scale = torch.broadcast_tensors(loc, torch.as_tensor(scale))
            super().__init__(self.loc.shape)

        def log_prob(self, value):
            return D.Normal(self.loc, self.scale).log_prob(value)

        def cdf(self, value):
            return D.Normal(self.loc, self.scale).cdf(value)

    for name, value in members.items():
        setattr(Mine, name, value)
    return Mine


_LOC, _SCALE = torch.tensor([[0.0], [1.0], [-2.0], [0.5]]), torch.tensor([[1.0], [0.5], [2.0], [1]])
_Y, _LAPLACE = torch.tensor([[0.3], [1.2], [0.4], [2.0]]), D.Laplace(_LOC, _SCALE)
_COMPOSE: dict[str, Callable[[Any, Any], Any]] = {
    "itself": lambda law, other: law,
    "rows": lambda law, other: tree_map(lambda t: t[[2, 0, 1, 3]], law),
    "same family": lambda law, other: mixture([law, other], torch.tensor([0.0, 1.0])),
    "other family": lambda law, other: mixture([law, _LAPLACE]),
    "over the rows": lambda law, other: mixture(law, dim=0),
    "normal noise": lambda law, other: convolve(law, D.Normal(0.0, 0.3)),
    "other noise": lambda law, other: convolve(law, D.Gumbel(0.0, 0.5)),
    "difference": lambda law, other: convolve(law, propagate(D.AffineTransform(0.0, -1.0), other)),
    "transformed": lambda law, other: propagate(D.SoftplusTransform(), law),
    "censored": lambda law, other: censor(law, low=torch.tensor([[-1.0], [0], [0], [0]])),
    "truncated": lambda law, other: truncate(law, low=-1.0),
    "far in the tail": lambda law, other: truncate(law, low=_LOC + 3.0 * _SCALE),
    "marginal": lambda law, other: tree_map(
        lambda t: t[:, None], marginal(D.Independent(law, 1), 0)
    ),
}


def _agree(got: D.Distribution, want: D.Distribution, tol: float = 1e-4) -> None:
    levels = torch.tensor([0.2, 0.5, 0.9])
    assert got.batch_shape == want.batch_shape
    torch.testing.assert_close(nll(got, _Y), nll(want, _Y), rtol=tol, atol=1e-4)
    torch.testing.assert_close(crps(got, _Y), crps(want, _Y), rtol=2e-3, atol=1e-4)
    torch.testing.assert_close(quantile(got, levels), quantile(want, levels), rtol=tol, atol=1e-4)
    try:
        moments = mean_and_variance(want, "the test")
    except TypeError:  # beyond a limit
        return
    for a, b in zip(mean_and_variance(got, "the test"), moments, strict=True):
        torch.testing.assert_close(a, b, rtol=tol, atol=1e-5)


@pytest.mark.parametrize("name", sorted(_COMPOSE))
def test_a_distribution_of_the_user_composes_as_those_of_torch(name: str) -> None:
    laws = [(cls(_LOC, _SCALE), cls(_LOC + 1.0, 0.7)) for cls in (_own_normal(), D.Normal)]
    _agree(*(_COMPOSE[name](*pair) for pair in laws))


@pytest.mark.parametrize("name", sorted(_COMPOSE))
def test_a_class_without_draws_has_those_of_its_cdf_everywhere(name: str) -> None:
    laws = [(cls(_LOC, _SCALE), cls(_LOC + 1.0, 0.7)) for cls in (_own_normal(), D.Normal)]
    mine, normal = (_COMPOSE[name](*pair) for pair in laws)
    torch.manual_seed(0)
    draws = _draw(mine, 4000)
    x = quantile(normal, torch.tensor([0.2, 0.5, 0.9]))
    share = (draws <= x[:, None]).float().mean(1)
    torch.testing.assert_close(share, cdf(normal, x), rtol=0.0, atol=0.04)  # five standard errors
    if name != "censored":
        mean, variance = mean_and_variance(normal, "the test")
        assert ((draws.mean(0) - mean).abs() < 5.0 * (variance / 4000).sqrt()).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_draws_from_a_cdf_have_gradients(dtype: torch.dtype) -> None:
    loc, scale = (t.to(dtype).requires_grad_() for t in (_LOC, _SCALE))
    law = _lean(_own_normal()(loc, scale))
    torch.manual_seed(0)
    draws = law.rsample(torch.Size([2000]))
    torch.manual_seed(0)
    exact = loc + scale * torch.special.ndtri(torch.rand(2000, 4, 1, dtype=dtype))
    assert law.has_rsample and draws.dtype == dtype
    tol = {"rtol": 0.0, "atol": 2e-3 if dtype == torch.float32 else 1e-9}
    torch.testing.assert_close(draws, exact, **tol)
    pairs = (torch.autograd.grad(x.square().mean(), (loc, scale)) for x in (draws, exact))
    for got, want in zip(*pairs, strict=True):
        torch.testing.assert_close(got, want, **tol)


def test_counts_of_the_user_have_draws() -> None:
    class Counts(D.Distribution):
        arg_constraints = {"rate": constraints.positive}
        support = constraints.nonnegative_integer

        def __init__(self, rate):
            self.rate = rate
            super().__init__(rate.shape)

        def cdf(self, value):
            return torch.special.gammaincc(value.floor() + 1.0, self.rate)

    rate = torch.tensor([0.3, 2.0, 40.0])
    law = _lean(Counts(rate))
    torch.manual_seed(0)
    draws = law.sample(torch.Size([20_000]))
    assert not law.has_rsample and torch.equal(draws, draws.round())
    for k in (0.0, 2.0, 38.0):
        share = (draws <= k).float().mean(0)
        torch.testing.assert_close(share, cdf(D.Poisson(rate), k), rtol=0.0, atol=0.02)


_FIRST: dict[str, Callable[[Any, Any], torch.Tensor]] = {
    "energy": lambda pair, y: energy_score(D.Independent(pair[0], 1), y, n_samples=2000),
    "weights by density": lambda pair, y: stacking_weights(pair, y, score="log"),
    "weights by CRPS": lambda pair, y: stacking_weights(pair, y, score="crps"),
    "variances": lambda pair, y: uncertainty_decomposition(pair)["total"].mean(),
    "entropies": lambda pair, y: torch.stack(
        [
            part.mean()
            for part in uncertainty_decomposition(pair, measure="entropy", n_samples=2000).values()
        ]
    ),
}


@pytest.mark.parametrize("name", sorted(_FIRST))
def test_a_function_that_is_the_first_to_meet_a_class_of_the_user(name: str) -> None:
    torch.manual_seed(0)
    loc, scale = torch.randn(300, 1), 0.5 + torch.rand(300, 1)
    y, both = D.Normal(loc, scale).sample(), []
    for cls in (_own_normal(), D.Normal):
        torch.manual_seed(1)
        both.append(_FIRST[name]([cls(loc, scale), cls(loc + 0.5, 1.5 * scale)], y))
    torch.testing.assert_close(*both, rtol=0.0, atol=0.04)


def test_noisy_inputs_and_trust_of_a_class_of_the_user() -> None:
    torch.manual_seed(0)
    w, out = torch.randn(4000), []
    y = w + 0.1 * torch.randn(4000)
    for cls in (_own_normal(), D.Normal):
        torch.manual_seed(1)
        x = cls(w, 0.4)
        clean = RegressionCalibration().fit(x)(x)
        slope = simex(lambda x: (x * y).mean() / x.var(), x)["estimate"]
        out.append([clean.mean, clean.stddev, uncertainty_to_weight(x, tau=1.0), slope])
    for got, want in zip(*out, strict=True):
        torch.testing.assert_close(got, want, rtol=0.0, atol=1e-5 if got.dim() else 0.02)


def test_the_joint_operations_of_a_class_of_the_user() -> None:
    """``as_joint`` may be the first to meet the class."""
    loc, scale = _LOC + _LOC.mT, _SCALE.expand(-1, 4)
    laws = [as_joint(D.Independent(cls(loc, scale), 1)) for cls in (_own_normal(), D.Normal)]
    for read in (
        lambda law: law.mean,
        lambda law: law.variance,
        lambda law: law.covariance_matrix,
        lambda law: law.marginal([0, 2]).log_prob(loc[:, :2]),
    ):
        torch.testing.assert_close(*(read(law) for law in laws), rtol=1e-5, atol=1e-5)
    torch.manual_seed(0)
    draws = laws[0].sample(torch.Size([4000]))
    torch.testing.assert_close(draws.mean(0), loc, rtol=0.0, atol=0.16)  # five standard errors


def test_what_a_class_without_draws_and_cdf_lacks_is_said() -> None:
    law = _own_normal(cdf=D.Distribution.cdf)(_LOC, _SCALE)
    with pytest.raises(NotImplementedError, match="Mine has no draws, and no cdf to make them"):
        energy_score(law, _Y)

    class Joint(D.Distribution):
        arg_constraints = {"loc": constraints.real_vector}

        def __init__(self, loc):
            self.loc = loc
            super().__init__(loc.shape[:-1], loc.shape[-1:])

    with pytest.raises(NotImplementedError, match="Joint has no draws: give it an rsample method"):
        energy_score(Joint(_LOC), _Y)


def test_a_joint_law_of_the_user_with_bounds_for_every_target() -> None:
    class Waits(D.Distribution):
        """Two waiting times, by a formula that also gives numbers below zero."""

        arg_constraints = {"rate": constraints.positive}
        support = constraints.independent(constraints.nonnegative, 1)

        def __init__(self, rate):
            self.rate = rate
            super().__init__(rate.shape[:-1], rate.shape[-1:])

        def log_prob(self, y):
            return (self.rate.log() - self.rate * y).sum(-1)

    rate, y = torch.rand(3, 2) + 0.5, torch.tensor([[0.2, 1.0], [-0.1, 1.0], [0.3, -2.0]])
    want = nll(D.Independent(D.Exponential(rate), 1), y, reduction="none")
    assert want.isinf().tolist() == [False, True, True]
    torch.testing.assert_close(nll(Waits(rate), y, reduction="none"), want)


def test_a_level_that_a_cdf_cannot_reach() -> None:
    """``1 - F`` has few digits left above a far cut: its last step stands for a higher level."""
    low = _LOC + 4.0 * _SCALE
    laws = [truncate(cls(_LOC, _SCALE), low=low) for cls in (_own_normal(), D.Normal)]
    for q, tol in ((0.9, 0.01), (0.999, 0.3), (1.0 - 1e-6, 1.5)):
        got, want = ((quantile(law, q) - low) / _SCALE for law in laws)
        torch.testing.assert_close(got, want, rtol=0.0, atol=tol)


class _Book(D.Distribution):
    """``Beta(1, a)`` as a book writes it: at 1 it is infinite for ``a < 1``, ``0 * inf`` for
    ``a = 1`` and 0 above."""

    arg_constraints = {"a": constraints.positive}
    support = constraints.unit_interval

    def __init__(self, a: torch.Tensor, validate_args: Any = None) -> None:
        self.a = a
        super().__init__(a.shape, validate_args=validate_args)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        return self.a.log() + (self.a - 1.0) * (1.0 - y).log()

    def cdf(self, y: torch.Tensor) -> torch.Tensor:
        return 1.0 - (1.0 - y) ** self.a


@pytest.mark.parametrize("a", [0.3, 1.0, 1.7])
def test_a_density_that_is_not_finite_at_an_end_of_its_support(a: float) -> None:
    y, rows = torch.tensor([-0.1, 0.5, 1.2]), []
    for law in (_Book, lambda a: D.Beta(torch.ones(3), a)):
        shape = torch.full((3,), a, requires_grad=True)
        noisy = convolve(law(shape), D.Normal(0.0, 0.2))
        loss = nll(noisy, y)
        rows.append(torch.stack([loss, crps(noisy, y), *torch.autograd.grad(loss, shape)[0]]))
    torch.testing.assert_close(*rows, rtol=1e-4, atol=1e-5)
    # Of the draws, 0.7% are nearer to 1 than the last digit for a = 0.3.
    law = D.Beta(torch.ones(3), torch.full((3,), a))
    torch.manual_seed(0)
    for same in (_Book(law.concentration0), truncate(law, low=0.0)):
        entropy = uncertainty_decomposition([same, same], measure="entropy", n_samples=20_000)
        torch.testing.assert_close(entropy["total"], law.entropy(), rtol=0.0, atol=0.1)


def test_noise_of_the_user() -> None:
    """A single number for all rows, of a class that does not say how it expands."""
    _agree(*(convolve(_LAPLACE, cls(torch.tensor(0.1), 0.3)) for cls in (_own_normal(), D.Normal)))


def test_a_parameter_of_the_user_may_be_a_vector_for_all_rows() -> None:
    """The constraint tells that the weights, as many as there are rows, are not one per row."""

    class Steps(D.Distribution):
        arg_constraints = {"probs": constraints.simplex, "loc": constraints.real}

        def __init__(self, probs, loc, width=1.0, validate_args=None):
            self.probs, self.loc, self.width = probs, loc, width
            super().__init__(loc.shape, validate_args=validate_args)

        def cdf(self, value):
            below = torch.arange(self.probs.shape[-1])
            share = ((value - self.loc)[..., None] / self.width - below).clamp(0, 1)
            return (share * self.probs).sum(-1)

    probs, loc = torch.tensor([0.1, 0.2, 0.3, 0.4]), torch.arange(4.0)
    law = Steps(probs, loc, width=0.5)
    part = tree_map(lambda t: t[1:3], law)
    assert part.probs.shape == (2, 4) and part.width == 0.5
    torch.testing.assert_close(part.cdf(torch.tensor([1.6, 2.6])), law.cdf(loc + 0.6)[1:3])


class _Clipped(D.Distribution):
    """Its constructor keeps something else than it is given."""

    arg_constraints = {"loc": constraints.real, "scale": constraints.positive}
    support = constraints.real

    def __init__(self, loc, scale, unit=1.0):
        self.loc, self.scale, self.unit = loc, scale * unit, unit
        super().__init__(loc.shape, validate_args=False)

    def log_prob(self, value):
        return D.Normal(self.loc, self.scale).log_prob(value)

    def cdf(self, value):
        return D.Normal(self.loc, self.scale).cdf(value)


class _Shifted(_Clipped):
    """It has an option that its constructor does not name."""

    def __init__(self, loc, scale, **options):
        super().__init__(loc, scale)
        self.shift = options.pop("shift", 0.0)

    def log_prob(self, value):
        return super().log_prob(value - self.shift)

    def cdf(self, value):
        return super().cdf(value - self.shift)


def _by_another_name(loc, scale):
    class Law(_Clipped):
        def __init__(self, loc, log_scale):
            super().__init__(loc, log_scale.exp())

    return Law(loc, scale.log())


def _of_a_function(loc, scale):
    class Law(_Clipped):
        def __init__(self, loc, link):
            self.link = link
            super().__init__(loc, link(loc))

    return Law(loc, lambda _: scale)


@pytest.mark.parametrize(
    ("law", "why"),
    [
        (lambda m, s: _own_normal(arg_constraints={})(m, s), "do not list the tensor 'loc'"),
        (lambda m, s: _Clipped(m, s / 2, unit=2.0), "its constructor changes its arguments"),
        (_by_another_name, "does not keep its argument 'log_scale'"),
        (_of_a_function, "its argument 'link' is a function"),
        (lambda m, s: _Shifted(m - 1.0, s, shift=1.0), "no argument with a name .* gives 'shift'"),
    ],
)
def test_a_class_written_in_another_way_works_until_its_parameters_are_needed(law, why) -> None:
    for simple in (_Clipped(_LOC, _SCALE), _Shifted(_LOC, _SCALE)):
        assert vars(tree_map(torch.clone, simple)).keys() == vars(simple).keys()
    kept_draws(simple)  # as for the marginals of several targets
    tree_map(torch.clone, simple)
    mine, normal, y = law(_LOC, _SCALE), D.Normal(_LOC, _SCALE), _LOC + 0.3
    noisy = [convolve(d, D.Normal(0.0, 0.3)) for d in (mine, normal)]
    mixed = [mixture([d, D.Laplace(_LOC, 1.0)]) for d in (mine, normal)]
    for got, want in ((mine, normal), noisy, mixed):
        torch.testing.assert_close(crps(got, y), crps(want, y), rtol=2e-3, atol=0.0)
        torch.testing.assert_close(quantile(got, 0.9), quantile(want, 0.9), rtol=1e-4, atol=1e-4)
    for change in (lambda: tree_map(lambda t: t[:2], mine), lambda: mixture(mine, dim=0)):
        with pytest.raises(TypeError, match=f"needs each parameter of a .*, but .*{why}"):
            change()


def test_a_class_of_the_user_met_first_under_vmap() -> None:
    mine = _own_normal()

    def rows(loc: torch.Tensor) -> torch.Tensor:
        return tree_map(lambda t: 2 * t, mine(loc, 1.0)).cdf(torch.tensor(0.0))

    with pytest.raises(TypeError, match="used outside of vmap before"):
        vmap(rows)(_LOC[:, 0])
    want = torch.stack([rows(loc) for loc in _LOC[:, 0]])
    torch.testing.assert_close(vmap(rows)(_LOC[:, 0]), want)
    mine = _Shifted
    with pytest.raises(TypeError, match="kwargs, which vmap cannot look into"):
        vmap(rows)(_LOC[:, 0])


_CALLS = ("log_prob", "cdf", "icdf", "rsample", "sample")
_ALL = (*_CALLS, "mean", "variance", "covariance_matrix")


def _derived(base: type, law: Callable[[Any], D.Distribution], own: Sequence[str] = _ALL) -> Any:
    """A class derived from the family ``base`` with the law ``law(self)``, which writes the members
    ``own`` for it."""

    def member(name: str) -> Any:
        if name in _CALLS:
            return lambda self, *args: getattr(law(self), name)(*args)
        return property(lambda self: getattr(law(self), name))

    members = {name: member(name) for name in ("support", *own)}
    return type("Derived", (base,), {**members, "__module__": __name__})


@pytest.mark.parametrize("own", [_ALL, ("log_prob", "cdf")], ids=["all", "two"])
@pytest.mark.parametrize("base", [D.Normal, D.Cauchy, D.LogNormal, D.Gumbel, D.Gamma, D.Beta])
def test_a_class_derived_from_a_family_has_its_own_law(base: type, own: Sequence[str]) -> None:
    """Not the formulas of the family, such as that of its CRPS, nor the quantiles, the moments and
    the draws that it inherits."""
    a, b = base.arg_constraints

    def law(d: Any) -> D.Distribution:
        return D.Laplace(getattr(d, a), getattr(d, b), validate_args=False)

    mine, values = _derived(base, law, own), ((_LOC, _SCALE), (_LOC + 1.0, 0.7 * _SCALE))
    laws = [mine(*v, validate_args=False) for v in values]
    torch.manual_seed(0)
    for compose in _COMPOSE.values():
        got, want = compose(*laws), compose(*(D.Laplace(*v) for v in values))
        _agree(got, want)
        x = quantile(want, torch.tensor([0.2, 0.5, 0.9]))
        share = (_draw(got, 4000) <= x[:, None]).float().mean(1)
        torch.testing.assert_close(share, cdf(want, x), rtol=0.0, atol=0.04)  # 5 standard errors


@pytest.mark.parametrize("own", ["rsample", "sample"])
def test_a_derived_class_draws_with_the_method_that_it_has(own: str) -> None:
    """That of the family for the other one is not for it, also as a part of another."""

    def law(d: Any) -> D.Distribution:
        return D.Normal(d.loc + 9.0, d.scale)

    mine = _derived(D.Normal, law, ("log_prob", "cdf", own))(_LOC, _SCALE)
    for d in (
        mine,
        convolve(mine, D.Laplace(torch.zeros(4, 1), 0.1)),
        censor(mine, low=-90.0),
        propagate(D.SoftplusTransform(), mine),
        as_joint(D.Independent(mine, 1)),
    ):
        assert _lean(d).has_rsample == (own == "rsample")
        for draws in (_draw(d, 500), _lean(d).sample(torch.Size([500]))):
            assert ((draws.mean(0) - _LOC - 9.0).abs() < 0.5).all()


@pytest.mark.parametrize(
    ("family", "parameters"),
    [
        (D.StudentT, {"df": torch.tensor(5.0), "loc": _LOC, "scale": _SCALE}),
        (D.Beta, {"concentration1": 1.0 + _SCALE, "concentration0": _SCALE}),
        (D.Weibull, {"scale": _SCALE, "concentration": torch.tensor(1.5)}),
        (D.Poisson, {"rate": 3.0 * _SCALE}),
        (D.NegativeBinomial, {"total_count": torch.tensor(4.0), "logits": _LOC}),
    ],
)
def test_a_class_with_the_law_of_its_family_has_its_formulas(family: type, parameters: Any) -> None:
    """As those of Pyro. For some families torch has no CDF."""
    same = type("Same", (family,), {"__module__": __name__})(**parameters)
    law = family(**parameters)
    y, noise = quantile(law, 0.6), D.Normal(0.0, 0.3)
    for score in (nll, crps):
        torch.testing.assert_close(score(same, y), score(law, y))
        noisy = [score(convolve(d, noise), y + 0.1) for d in (same, law)]
        torch.testing.assert_close(*noisy)
    for q in (1e-6, 0.3, 0.99):
        torch.testing.assert_close(quantile(same, q), quantile(law, q))


def _unchanged(cls: type) -> Any:
    """A class derived from ``cls`` that changes nothing, as Pyro has one for each of torch."""
    return type("Same", (cls,), {"__module__": __name__})


_GRID = _LOC + _LOC.mT
_MADE_OF: dict[str, Callable[[Any], Any]] = {
    "one family": lambda c: c(D.Normal)(_LOC, _SCALE),
    "independent": lambda c: c(D.Independent)(c(D.Normal)(_GRID, _SCALE), 1),
    "mixture": lambda c: c(D.MixtureSameFamily)(
        D.Categorical(torch.ones(4, 1, 4)), c(D.Normal)(_GRID[:, None], _SCALE[:, None])
    ),
    "transformed": lambda c: c(D.TransformedDistribution)(
        c(D.Normal)(_LOC, _SCALE), [D.AffineTransform(1.0, 2.0), D.TanhTransform()]
    ),
}


@pytest.mark.parametrize("name", sorted(_MADE_OF))
def test_a_class_that_changes_nothing_is_that_of_torch(name: str) -> None:
    mine, law = (_MADE_OF[name](kind) for kind in (_unchanged, lambda cls: cls))
    torch.manual_seed(0)
    y = law.sample().clamp(-0.9, 0.9)
    for call in (
        lambda d: nll(d, y),
        lambda d: crps(d, y),
        lambda d: hpd_level(d, y),
        lambda d: crps(tree_map(lambda t: t[1:3], d), y[1:3]),
        lambda d: crps(censor(d, low=-0.9), y),
        lambda d: nll(truncate(d, low=-1.0), y),
        lambda d: crps(propagate(D.ExpTransform(), d), y.exp()),
        lambda d: crps(from_table(*to_table(d)), y),
        lambda d: stacking_weights([d, d], y, score="crps"),
    ):
        torch.manual_seed(1)
        got = call(mine)
        torch.manual_seed(1)
        torch.testing.assert_close(got, call(law))
    if name in ("one family", "mixture"):
        table = to_table(mine, "mixture")
        torch.testing.assert_close(crps(from_table(*table), y), crps(law, y))


@pytest.mark.parametrize("own", [_ALL, ("log_prob", "cdf")], ids=["all", "two"])
@pytest.mark.parametrize("name", ["mixture", "transformed"])
def test_a_class_made_of_others_has_its_own_law(name: str, own: Sequence[str]) -> None:
    """Not that of its parts."""
    made: Any = {"mixture": D.MixtureSameFamily, "transformed": D.TransformedDistribution}[name]

    def law(d: Any) -> D.Distribution:
        return D.Laplace(_LOC + 1.0, _SCALE)

    mine = _MADE_OF[name](lambda cls: _derived(cls, law, own) if cls is made else cls)
    _agree(mine, law(mine))
    _agree(convolve(mine, D.Normal(0.0, 0.3)), convolve(law(mine), D.Normal(0.0, 0.3)))


def test_a_joint_class_has_its_own_law() -> None:
    tril = torch.tensor([[1.0, 0.0], [0.6, 0.8]]).expand(4, 2, 2)
    y = _GRID[:, :2]

    def law(d: Any) -> D.Distribution:
        return D.MultivariateNormal(d.base_dist.loc, scale_tril=tril)

    parts = D.Normal(y - 0.5, 1.0)
    mine = _derived(D.Independent, law, ("log_prob", "rsample"))(parts, 1)
    exact = law(mine)
    for call in (
        lambda d: nll(d, y),
        lambda d: nll(mixture([d, d]), y),
        lambda d: nll(propagate(D.ExpTransform(), d), y.exp()),
        lambda d: -as_joint(d).log_prob(y).mean(),
    ):
        torch.testing.assert_close(call(mine), call(exact))
    torch.manual_seed(0)
    covariance = as_joint(mine).covariance_matrix
    torch.testing.assert_close(covariance, exact.covariance_matrix, rtol=0.0, atol=0.2)
    with pytest.raises(ValueError, match="Derived has no exact marginal"):
        nll(mine, y, mask=torch.tensor([True, False]).expand(4, 2))
    with pytest.raises(TypeError, match="does not keep its argument 'base_distribution'"):
        tree_map(lambda t: t[:2], mine)


def test_a_class_with_a_law_of_its_own_says_what_it_lacks() -> None:
    def lacking(*own: str) -> Any:
        return _derived(D.Normal, lambda d: D.Laplace(d.loc, d.scale), own)(_LOC, _SCALE)

    for law in (lacking("log_prob"), convolve(lacking("log_prob"), D.Normal(0.0, 1.0))):
        with pytest.raises(NotImplementedError, match="Derived has no cdf of its own; write one"):
            quantile(law, 0.5)
    for name in ("rsample", "sample"):
        law, draws = lacking("log_prob", name), rf"Empirical\(dist.{name}\(\(1000,\)\)\)"
        with pytest.raises(NotImplementedError, match=f"no cdf of its own; use draws .*{draws}"):
            cdf(law, _Y)


class _GP(D.MultivariateNormal):
    """As the one of GPyTorch: the law of torch's, whose density it computes in another way, from
    arguments with other names."""

    __module__ = "gpytorch.distributions.multivariate_normal"

    def __init__(self, mean, covariance):
        super().__init__(mean, covariance)

    def log_prob(self, value):
        return super().log_prob(value)

    @property
    def variance(self):
        return self.covariance_matrix.diagonal(dim1=-2, dim2=-1)


class _Tasks(_GP):
    """And its Gaussian over points times targets."""

    def __init__(self, mean, covariance):
        self._axes = mean.shape[-2:]
        super().__init__(mean.flatten(-2), covariance)

    @property
    def event_shape(self):
        return self._axes

    @property
    def mean(self):
        return self.loc.unflatten(-1, self._axes)

    @property
    def variance(self):
        return super().variance.unflatten(-1, self._axes)

    def log_prob(self, value):
        return super().log_prob(value.flatten(-2))

    def rsample(self, sample_shape=()):
        eps = torch.randn(torch.Size(sample_shape) + self.loc.shape)
        draws = self.loc + (self.scale_tril @ eps[..., None])[..., 0]
        return draws.unflatten(-1, self._axes)


def _gaussians(cls: type) -> list[Any]:
    root = torch.tensor([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [-0.3, 0.2, 0.7]])
    locs = torch.arange(6.0).reshape(2, 3), torch.ones(2, 3)
    return [cls(loc, k * root @ root.T) for k, loc in zip((1.0, 0.5), locs, strict=True)]


def test_a_gaussian_process_has_the_formulas_of_a_gaussian() -> None:
    y = torch.tensor([[0.4, 0.0, 2.5], [3.0, 5.0, 4.0]])
    for call in (
        lambda d, e: nll(d, y, mask=y > 0.0),
        lambda d, e: crps(d, y),
        lambda d, e: hpd_level(d, y),
        lambda d, e: dawid_sebastiani(d, y),
        lambda d, e: quantile(marginal(d, 1), 0.9),
        lambda d, e: marginal(d, [2, 0]).log_prob(y[:, [2, 0]]),
        lambda d, e: nll(tree_map(lambda t: t[1:], d), y[1:]),
        lambda d, e: nll(mixture([d, e]), y),
        lambda d, e: nll(mixture(d, dim=0), y),
        lambda d, e: nll(convolve(d, D.Independent(D.Normal(torch.zeros(3), 0.5), 1)), y),
        lambda d, e: nll(propagate(lambda x: x[..., :2] - x[..., 1:], d), y[:, :2]),
        lambda d, e: as_joint(d).to_latent(y),
    ):
        got, want = (call(*_gaussians(cls)) for cls in (_GP, D.MultivariateNormal))
        torch.testing.assert_close(got, want)


def test_a_gaussian_process_of_several_targets() -> None:
    """The formulas read one axis of targets, so they are not for it."""
    torch.manual_seed(0)
    root = torch.randn(3, 6, 6).tril(-1) + 2.0 * torch.eye(6)
    law = _Tasks(torch.randn(3, 3, 2), root @ root.mT)
    flat, y = D.MultivariateNormal(law.loc, scale_tril=root), law.rsample()
    torch.testing.assert_close(nll(law, y), nll(flat, y.flatten(-2)))
    level = hpd_level(flat, y.flatten(-2))
    torch.testing.assert_close(hpd_level(law, y, n_samples=4000), level, rtol=0.0, atol=0.04)
    each = D.Normal(law.mean, law.variance.sqrt())
    torch.testing.assert_close(crps(law, y), crps(each, y), rtol=0.1, atol=0.0)


def test_a_class_derived_from_the_multivariate_normal_has_its_own_law() -> None:
    loc, tril = torch.zeros(3, 2), torch.tensor([[1.0, 0.0], [0.6, 0.8]]).expand(3, 2, 2)
    y = torch.tensor([[0.5, -1.0], [2.0, 0.3], [0.0, 1.0]])

    def wide(d: Any) -> D.Distribution:
        return D.MultivariateNormal(d.loc, scale_tril=3.0 * d.scale_tril)

    mine = _derived(D.MultivariateNormal, wide)(loc, scale_tril=tril)
    for score in (nll, dawid_sebastiani):
        torch.testing.assert_close(score(mine, y), score(wide(mine), y))
    drawn = _derived(D.MultivariateNormal, wide, ("log_prob", "rsample"))(loc, scale_tril=tril)
    for got in (marginal(drawn, 0), as_joint(drawn), as_joint(mine)):
        want = torch.full_like(got.variance, 9.0)  # not 1, which it inherits
        torch.testing.assert_close(got.variance, want, rtol=0.2, atol=0.0)
    with pytest.raises(NotImplementedError, match="Derived has no draws: give it an rsample"):
        crps(_derived(D.MultivariateNormal, wide, ("log_prob",))(loc, scale_tril=tril), y)
    observed = torch.tensor([True, False]).expand(3, 2)
    with pytest.raises(ValueError, match="Derived has no exact marginal"):
        nll(mine, y, mask=observed)
    plain = type("Plain", (D.MultivariateNormal,), {"__module__": __name__})(loc, scale_tril=tril)
    want = nll(D.MultivariateNormal(loc, scale_tril=tril), y, mask=observed)
    torch.testing.assert_close(nll(plain, y, mask=observed), want)


class _Power(D.Transform):
    """``x ** a`` for positive ``x``, with ``a`` a number or one per row."""

    domain = codomain = constraints.positive
    bijective, sign = True, +1

    def __init__(self, a):
        super().__init__()
        self.a = a

    def _call(self, x):
        return x**self.a

    def _inverse(self, y):
        return y ** (1 / self.a)

    def log_abs_det_jacobian(self, x, y):
        return (self.a * y / x).log()


class _RowPower(_Power):
    arg_constraints = {"a": constraints.positive}


@pytest.mark.parametrize("a", [2.0, torch.tensor(2.0), torch.tensor([[2.0], [1.0], [0.5], [3.0]])])
def test_a_transform_of_the_user_composes_as_those_of_torch(a: Any) -> None:
    laws = D.LogNormal(_LOC, _SCALE), D.LogNormal(_LOC + 1.0, 0.7)
    mine, theirs = _RowPower(a), D.PowerTransform(torch.as_tensor(a))
    for maps in ((mine, theirs), (mine.inv, theirs.inv)):
        pairs = [[propagate(fn, law) for law in laws] for fn in maps]
        for compose in _COMPOSE.values():
            _agree(*(compose(*pair) for pair in pairs), tol=1e-3)


def test_a_transform_that_does_not_list_its_tensor_works_until_it_is_needed() -> None:
    law = D.LogNormal(_LOC, _SCALE)
    tree_map(torch.clone, propagate(_Power(2.0), law))  # a number needs no constraint
    mine, theirs = (propagate(fn(torch.tensor(2.0)), law) for fn in (_Power, D.PowerTransform))
    _agree(mine, theirs)
    torch.testing.assert_close(mine.mean, theirs.mean)
    with pytest.raises(TypeError, match="do not list the tensor 'a'"):
        tree_map(lambda t: t[:2], mine)
    assert type(mixture([mine, mine])).__name__ == "Mixture"
