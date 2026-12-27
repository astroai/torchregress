"""Distributions as tables: every kind round trips through arrays and JSON text."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.distributions as D
import torch.utils._pytree as pytree
from scipy import stats

from tests.distributions._cases import CASES
from torchregress.distributions import (
    Empirical,
    Histogram,
    QuantileDistribution,
    censor,
    convolve,
    from_table,
    mixture,
    to_table,
    tree_map,
    truncate,
)
from torchregress.losses import NormalizingFlowLoss
from torchregress.models import create_flow_model

WRAPPERS = {
    "censor": lambda: censor(D.Normal(torch.zeros(4), torch.ones(4)), low=torch.tensor(-1.0)),
    "truncate": lambda: truncate(D.Normal(torch.zeros(4), torch.ones(4)), low=-1.0, high=2.0),
    "mixture": lambda: mixture(
        [D.Normal(torch.zeros(4), torch.ones(4)), D.Laplace(torch.zeros(4), torch.ones(4))]
    ),
    "convolve": lambda: convolve(D.Laplace(torch.zeros(4), torch.ones(4)), D.Normal(0.0, 0.5)),
}


class _Plain(D.Normal):
    """A class of a user with the law of its family."""


class _Own(D.Normal):
    """A class of a user with a law of its own."""

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        return super().log_prob(value)

    def cdf(self, value: torch.Tensor) -> torch.Tensor:
        return super().cdf(value)


def _gmm(n: int = 5, k: int = 3) -> D.MixtureSameFamily:
    g = torch.Generator().manual_seed(0)
    return D.MixtureSameFamily(
        D.Categorical(logits=torch.randn(n, k, generator=g, dtype=torch.float64)),
        D.Normal(
            torch.randn(n, k, generator=g, dtype=torch.float64),
            torch.rand(n, k, generator=g, dtype=torch.float64) + 0.5,
        ),
    )


def _through_text(columns: dict[str, torch.Tensor], meta: dict[str, str]):
    """What a file round trip gives back: numpy columns and metadata parsed from text."""
    return {k: v.numpy() for k, v in columns.items()}, json.loads(json.dumps(meta))


@pytest.mark.parametrize("name", sorted({**CASES, **WRAPPERS}))
def test_params_round_trip(name: str) -> None:
    d = {**CASES, **WRAPPERS}[name]()
    columns, meta = to_table(d)
    back = from_table(*_through_text(columns, meta))
    assert type(back) is type(d)
    assert back.batch_shape == d.batch_shape
    leaves, back_leaves = pytree.tree_leaves(d), pytree.tree_leaves(back)
    assert len(columns) == len(leaves)
    # Categorical and Histogram renormalize their weights when rebuilt.
    for a, b in zip(leaves, back_leaves):
        tol = 1e-6 if a.dtype == torch.float32 else 1e-12
        torch.testing.assert_close(b, a, rtol=tol, atol=tol)


@pytest.mark.parametrize("name", sorted({**CASES, **WRAPPERS}))
def test_a_table_without_rows(name: str) -> None:
    d = {**CASES, **WRAPPERS}[name]()
    empty = tree_map(lambda t: t[:0], d)
    assert empty.batch_shape == (0, *d.batch_shape[1:])
    kinds = ("params",) if name == "Wishart" else ("params", "samples")  # torch draws none of it
    for kind in kinds:
        back = from_table(*_through_text(*to_table(empty, kind)))
        assert (back.batch_shape, back.event_shape) == (empty.batch_shape, d.event_shape)


def test_params_names_are_paths_in_the_tree() -> None:
    columns, _ = to_table(_gmm())
    assert list(columns) == [
        "mixture_distribution.logits",
        "component_distribution.loc",
        "component_distribution.scale",
    ]
    columns, _ = to_table(WRAPPERS["mixture"]())
    assert list(columns)[:2] == ["logits", "components[0].loc"]


def test_metadata_fits_in_a_fits_header() -> None:
    _, meta = to_table(_gmm(), "quantiles", levels=[0.1, 0.5, 0.9])
    assert set(meta) == {"TRKIND", "TRVERS", "TRMETA"}
    assert all(k.isupper() and len(k) <= 8 for k in meta)
    assert all(isinstance(v, str) for v in meta.values())


def test_multi_axis_batch_is_stored_as_rows() -> None:
    d = D.Normal(torch.randn(2, 3), torch.rand(2, 3) + 0.5)
    for kind, kw in [("params", {}), ("quantiles", {"levels": [0.25, 0.75]})]:
        columns, meta = to_table(d, kind, **kw)
        assert all(c.shape[0] == 6 for c in columns.values())
        assert from_table(columns, meta).batch_shape == (2, 3)


def test_scalar_batch_is_one_row() -> None:
    d = D.MultivariateNormal(torch.zeros(2), torch.eye(2, dtype=torch.float32))
    columns, meta = to_table(d)
    assert columns["scale_tril"].shape == (1, 4)
    back = from_table(columns, meta)
    assert back.batch_shape == () and back.event_shape == (2,)
    with pytest.raises(ValueError, match="one distribution"):
        from_table({k: torch.cat([v, v]) for k, v in columns.items()}, meta)


def test_quantiles_match_icdf_and_rebuild() -> None:
    d = D.Normal(torch.randn(5, dtype=torch.float64), torch.rand(5, dtype=torch.float64) + 0.5)
    levels = [0.05, 0.5, 0.95]
    columns, meta = to_table(d, "quantiles", levels=levels)
    assert list(columns) == ["q0.05", "q0.5", "q0.95"]
    for name, q in zip(columns, levels):
        torch.testing.assert_close(columns[name], d.icdf(torch.tensor(q, dtype=torch.float64)))
    back = from_table(*_through_text(columns, meta))
    assert isinstance(back, QuantileDistribution)
    torch.testing.assert_close(back.icdf(torch.tensor(0.5, dtype=torch.float64)), d.mean)


def test_the_quantiles_of_several_targets_are_those_of_each() -> None:
    scale = torch.tensor([[1.0, 0.0], [3.0, 4.0]], dtype=torch.float64)
    d = D.MultivariateNormal(torch.randn(4, 2, dtype=torch.float64), scale_tril=scale)
    columns, meta = to_table(d, "quantiles", levels=[0.1, 0.5, 0.9])
    assert {c.shape for c in columns.values()} == {(4, 2)}
    each = D.Normal(d.mean, torch.tensor([1.0, 5.0], dtype=torch.float64))
    q = torch.tensor(0.9, dtype=torch.float64)
    torch.testing.assert_close(columns["q0.9"], each.icdf(q))
    back = from_table(*_through_text(columns, meta))
    assert isinstance(back, QuantileDistribution) and back.batch_shape == (4, 2)
    torch.testing.assert_close(back.icdf(q), each.icdf(q))


def test_default_levels_and_draws() -> None:
    d = D.Normal(torch.randn(5), 1.0)
    columns, _ = to_table(d, "quantiles")
    assert list(columns) == [f"q{k / 20:g}" for k in range(1, 20)]
    torch.testing.assert_close(columns["q0.95"], d.icdf(torch.tensor(0.95)))
    own = QuantileDistribution([0.1, 0.4], torch.randn(2, 3, 2).sort(-1).values)
    assert list(to_table(own, "quantiles")[0]) == ["q0.1", "q0.4"]
    assert to_table(d, "samples")[0]["samples"].shape == (5, 1000)


def test_quantiles_by_bisection() -> None:
    # A mixture has no icdf; a Student t with df < 2 has an infinite variance,
    # so the bracket cannot start at the mean +/- 10 standard deviations.
    gmm = _gmm()
    columns, _ = to_table(gmm, "quantiles", levels=[0.1, 0.9])
    torch.testing.assert_close(gmm.cdf(columns["q0.1"]), torch.full((5,), 0.1, dtype=torch.float64))
    t = D.StudentT(torch.tensor([1.5, 4.0], dtype=torch.float64), 0.0, 1.0)
    columns, _ = to_table(t, "quantiles", levels=[0.01, 0.99])
    expected = stats.t.ppf(0.99, [1.5, 4.0])
    np.testing.assert_allclose(columns["q0.99"].numpy(), expected, rtol=1e-6)


def test_samples_round_trip() -> None:
    e = Empirical(torch.randn(50, 4, 2), event_dims=1)
    columns, meta = to_table(e, "samples")
    assert columns["samples"].shape == (4, 100)  # [rows, S * event] stored flat
    back = from_table(*_through_text(columns, meta))
    assert isinstance(back, Empirical) and back.event_shape == (2,)
    torch.testing.assert_close(back.samples, e.samples)

    torch.manual_seed(0)
    columns, meta = to_table(_gmm(), "samples", n_samples=200)
    back = from_table(columns, meta)
    assert back.batch_shape == (5,) and back.samples.shape == (200, 5)


def test_histogram_shared_and_per_row_edges() -> None:
    gmm = _gmm()
    edges = torch.linspace(-4.0, 4.0, 9, dtype=torch.float64)
    columns, meta = to_table(gmm, "histogram", edges=edges)
    assert list(columns) == ["probs"]
    torch.testing.assert_close(columns["probs"], gmm.cdf(edges[:, None]).T.diff(dim=-1))
    back = from_table(*_through_text(columns, meta))
    assert isinstance(back, Histogram)
    torch.testing.assert_close(back.edges, edges)

    d = D.Normal(torch.randn(2, 3, dtype=torch.float64), 1.0)
    rows = d.loc[..., None] + torch.linspace(-3.0, 3.0, 7, dtype=torch.float64)  # [2, 3, 7]
    columns, meta = to_table(d, "histogram", edges=rows)
    assert columns["edges"].shape == (6, 7)
    back = from_table(columns, meta)
    assert back.batch_shape == (2, 3)
    torch.testing.assert_close(back.edges, rows)
    # Every row sees the same standardized bins.
    torch.testing.assert_close(columns["probs"], columns["probs"][:1].expand(6, 6))


def test_mixture_kind() -> None:
    gmm = _gmm()
    columns, meta = to_table(gmm, "mixture")
    assert list(columns) == ["weights", "means", "scales"]
    back = from_table(*_through_text(columns, meta))
    y = torch.randn(5, dtype=torch.float64)
    torch.testing.assert_close(back.log_prob(y), gmm.log_prob(y))

    d = D.Normal(torch.randn(5), torch.rand(5) + 0.5)
    columns, meta = to_table(d, "mixture")
    assert columns["weights"].shape == (5, 1)
    torch.testing.assert_close(from_table(columns, meta).log_prob(d.loc), d.log_prob(d.loc))


def test_tables_written_in_parts_read_back_whole() -> None:
    gmm = _gmm(n=6)
    a, meta = to_table(tree_map(lambda t: t[:4], gmm))
    b, _ = to_table(tree_map(lambda t: t[4:], gmm))
    whole = from_table({k: torch.cat([a[k], b[k]]) for k in a}, meta)
    assert whole.batch_shape == (6,)
    y = torch.zeros(6, dtype=torch.float64)
    torch.testing.assert_close(whole.log_prob(y), gmm.log_prob(y))


def test_reads_fits_and_parquet_conventions() -> None:
    d = D.Normal(torch.randn(4, dtype=torch.float64), 1.0)
    columns, meta = to_table(d, "quantiles", levels=[0.25, 0.75])
    # FITS stores big-endian arrays; Parquet schema metadata is bytes.
    big_endian = {k: v.numpy().astype(">f8") for k, v in columns.items()}
    as_bytes = {k.encode(): v.encode() for k, v in meta.items()}
    back = from_table(big_endian, as_bytes)
    torch.testing.assert_close(back.values, torch.stack(list(columns.values()), dim=-1))
    # A list column (one array per cell), as pandas gives multi-value cells.
    columns, meta = to_table(d, "samples", n_samples=3)
    cells = np.empty(4, dtype=object)
    cells[:] = list(columns["samples"].numpy())
    assert from_table({"samples": cells}, meta).samples.shape == (3, 4)


def test_columns_are_detached() -> None:
    loc = torch.zeros(3, requires_grad=True)
    columns, _ = to_table(D.Normal(loc, 1.0))
    assert not any(c.requires_grad for c in columns.values())


def test_a_class_that_a_reader_may_not_have() -> None:
    loc, scale = torch.randn(2, 3), torch.ones(2, 3)
    assert type(from_table(*to_table(_Plain(loc, scale)))) is D.Normal
    d = _Own(loc, scale)
    with pytest.raises(TypeError, match="another session may not have the class _Own"):
        to_table(d)
    columns, meta = to_table(d, "quantiles", levels=[0.25, 0.5])
    assert columns["q0.5"].shape == (6,)
    assert from_table(columns, meta).batch_shape == (2, 3)
    with pytest.raises(TypeError, match="RelaxedBernoulli is not a registered pytree node"):
        to_table(D.RelaxedBernoulli(torch.tensor(1.0), logits=loc))


@pytest.mark.parametrize(
    ("dist", "kind", "kw", "error", "match"),
    [
        (D.Normal(0.0, 1.0), "moments", {}, ValueError, "kind must be one of"),
        (D.Normal(0.0, 1.0), "quantiles", {"levels": [0.5]}, ValueError, "two levels"),
        (D.Normal(0.0, 1.0), "quantiles", {"levels": [0.5, 0.1]}, ValueError, "increasing"),
        (D.Normal(0.0, 1.0), "quantiles", {"levels": [0.0, 0.5]}, ValueError, "inside"),
        (
            D.Normal(0.0, 1.0),
            "quantiles",
            {"levels": [0.5, 0.5000001]},
            ValueError,
            "six significant",
        ),
        (D.Normal(0.0, 1.0), "histogram", {}, ValueError, "needs edges"),
        (D.Normal(0.0, 1.0), "histogram", {"edges": [1.0, 0.0]}, ValueError, "increasing"),
        (D.Normal(0.0, 1.0), "histogram", {"edges": [50.0, 51.0]}, ValueError, "no mass"),
        (
            D.Normal(torch.zeros(3), 1.0),
            "histogram",
            {"edges": torch.ones(2, 4).cumsum(-1)},
            ValueError,
            "do not broadcast",
        ),
        (D.Laplace(0.0, 1.0), "mixture", {}, ValueError, "Gaussian mixtures"),
        (
            D.VonMises(torch.zeros(2), torch.ones(2)),
            "quantiles",
            {"levels": [0.25, 0.5]},
            NotImplementedError,
            "cdf",
        ),
    ],
)
def test_errors(dist, kind: str, kw: dict, error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        to_table(dist, kind, **kw)


def test_a_law_that_holds_a_network() -> None:
    loss = NormalizingFlowLoss(create_flow_model(1, 3, n_transforms=1, hidden_dims=(8,)))
    dist = loss.distribution(torch.randn(4, 3))
    with pytest.raises(TypeError, match="FlowDistribution: .*; use kind='samples'"):
        to_table(dist)
    assert to_table(dist, "samples", n_samples=8)[0]["samples"].shape == (4, 8)


def test_from_table_errors() -> None:
    columns, meta = to_table(D.Normal(torch.zeros(2, 3), 1.0))
    with pytest.raises(ValueError, match="version"):
        from_table(columns, {**meta, "TRVERS": "2"})
    with pytest.raises(ValueError, match="do not fill"):
        from_table({k: v[:4] for k, v in columns.items()}, meta)
