---
icon: lucide/layers
---

# Ensembles and model uncertainty

A network that predicts a spread knows the noise in its data. It does not know that it has never
seen an input like this one. Several networks do: they agree where there was data and disagree
elsewhere.

![Twelve curves that fit the same points: close together where the points are, far apart in the gap](../assets/concepts/kinds.png){ width="861" }

## Deep ensemble

Train the same network from several random starts, and pool the predictions with
[`mixture`][torchregress.distributions.mixture]:

```python
import torch
from torchregress.distributions import interval, mixture
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import nll, uncertainty_decomposition

torch.manual_seed(0)
x = 3 * torch.rand(1000, 1) - 2                      # inputs from -2 to 1
y = torch.sin(2 * x) + 0.2 * torch.randn_like(x)
x_new = 3 * torch.rand(1000, 1) - 2
y_new = torch.sin(2 * x_new) + 0.2 * torch.randn_like(x_new)
x_far = torch.tensor([[-1.0], [1.0], [2.0], [3.0]])  # the last two are outside

loss_fn = GaussianNLLLoss()
head = loss_fn.distribution


def make_net(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(),
        torch.nn.Linear(64, 64), torch.nn.SiLU(),
        torch.nn.Linear(64, 2),
    )


def train(net, steps=600):
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-2)
    for _ in range(steps):
        rows = torch.randint(len(x), (100,))
        opt.zero_grad()
        loss_fn(net(x[rows]), y[rows]).backward()
        opt.step()
    return net.requires_grad_(False)


nets = [train(make_net(seed)) for seed in range(5)]
pred = mixture([head(net(x_new)) for net in nets])  # one predictive distribution
low, high = interval(pred, alpha=0.1)

parts = uncertainty_decomposition([head(net(x_far)) for net in nets])
noise, doubt = parts["aleatoric"].sqrt(), parts["epistemic"].sqrt()
for i in range(4):
    print(f"x = {x_far[i, 0]:2.0f}: noise {noise[i, 0]:.2f}, "
          f"disagreement {doubt[i, 0]:.2f}")
```

```text
x = -1: noise 0.18, disagreement 0.04
x =  1: noise 0.19, disagreement 0.07
x =  2: noise 0.14, disagreement 0.31
x =  3: noise 0.14, disagreement 0.60
```

The true noise is 0.20. The example [Know when the model is guessing](../examples/deep-ensemble.md)
draws both parts.

## One network, many versions

Five networks cost five trainings. These methods get their versions from one:

=== "BatchEnsemble"

    ```python
    from torchregress.ensemble import BatchEnsembleLinear

    torch.manual_seed(0)
    bnet = torch.nn.Sequential(  # 32 networks that share their weights
        BatchEnsembleLinear(1, 64, n_members=32), torch.nn.SiLU(),
        BatchEnsembleLinear(64, 64, n_members=32), torch.nn.SiLU(),
        BatchEnsembleLinear(64, 2, n_members=32),
    )
    opt = torch.optim.AdamW(bnet.parameters(), lr=5e-3, weight_decay=1e-2)
    for _ in range(600):
        rows = torch.randint(len(x), (100,))
        opt.zero_grad()
        loss_fn(bnet(x[rows]), y[rows, None].expand(-1, 32, -1)).backward()  # each fits y
        opt.step()


    def batch_pred(x_new):
        return mixture(head(bnet(x_new)), dim=1)
    ```

=== "Laplace"

    ```python
    from torchregress.ensemble import laplace, posterior_predictive

    body, last = nets[0][:-1], nets[0][-1]  # a trained network, as it is
    posterior = laplace(last, body(x), head)


    def laplace_pred(x_new):
        return posterior_predictive(last, body(x_new), head, posterior=posterior)
    ```

=== "SWAG"

    ```python
    from torchregress.ensemble import SWAG

    net = train(make_net(0)).requires_grad_(True)
    opt, swag = torch.optim.SGD(net.parameters(), lr=0.002), SWAG(net)
    for step in range(400):  # go on with a constant learning rate
        rows = torch.randint(len(x), (100,))
        opt.zero_grad()
        loss_fn(net(x[rows]), y[rows]).backward()
        opt.step()
        if step % 20 == 0:
            swag.update_parameters(net)


    def swag_pred(x_new):
        return posterior_predictive(net, x_new, head, posterior=swag.posterior())
    ```

=== "IVON"

    ```python
    from torchregress.ensemble import IVON

    vnet = make_net(0)
    ivon = IVON(vnet.parameters(), n_data=len(x), n_steps=1000)


    def closure():  # called at a draw of the weights
        ivon.zero_grad()
        loss = loss_fn(vnet(x[rows]), y[rows])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vnet.parameters(), 5.0)
        return loss


    for _ in range(1000):  # in the place of Adam, from the start
        rows = torch.randint(len(x), (100,))
        ivon.step(closure)


    def ivon_pred(x_new):
        return posterior_predictive(vnet, x_new, head, posterior=ivon.posterior())
    ```

=== "MC dropout"

    ```python
    torch.manual_seed(0)
    dnet = train(torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Dropout(0.1),
        torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Dropout(0.1),
        torch.nn.Linear(64, 2),
    ))


    def dropout_pred(x_new):
        return posterior_predictive(dnet, x_new, head)
    ```

=== "Snapshots"

    ```python
    import copy

    net, snapshots = make_net(0), []
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=1e-2)
    cycles = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150)
    for step in range(750):
        rows = torch.randint(len(x), (100,))
        opt.zero_grad()
        loss_fn(net(x[rows]), y[rows]).backward()
        opt.step()
        cycles.step()
        if (step + 1) % 150 == 0:  # the learning rate jumps back up
            snapshots.append(copy.deepcopy(net).requires_grad_(False))


    def snapshot_pred(x_new):
        return mixture([head(net(x_new)) for net in snapshots])
    ```

```python
def deep_pred(x_new):
    return mixture([head(net(x_new)) for net in nets])


methods = {
    "one network": lambda x_new: head(nets[0](x_new)),
    "deep ensemble": deep_pred,
    "BatchEnsemble": batch_pred,
    "Laplace": laplace_pred,
    "SWAG": swag_pred,
    "IVON": ivon_pred,
    "MC dropout": dropout_pred,
    "snapshots": snapshot_pred,
}
x_out = 1 + torch.rand(1000, 1)  # beyond the training inputs
y_out = torch.sin(2 * x_out) + 0.2 * torch.randn_like(x_out)
for name, predict in methods.items():
    with torch.no_grad():
        inside, outside = nll(predict(x_new), y_new), nll(predict(x_out), y_out)
        at_2, at_3 = predict(x_far).stddev[2:, 0]
    print(f"{name:13}  nll inside {inside:.3f}, outside {outside:5.2f}, "
          f"spread at 2 and 3: {at_2:.2f}, {at_3:.2f}")
```

```text
one network    nll inside -0.165, outside  8.91, spread at 2 and 3: 0.12, 0.09
deep ensemble  nll inside -0.178, outside  4.66, spread at 2 and 3: 0.34, 0.62
BatchEnsemble  nll inside -0.169, outside  4.72, spread at 2 and 3: 0.31, 0.67
Laplace        nll inside -0.167, outside  1.84, spread at 2 and 3: 0.60, 1.62
SWAG           nll inside -0.182, outside  8.27, spread at 2 and 3: 0.12, 0.09
IVON           nll inside -0.148, outside  4.48, spread at 2 and 3: 0.33, 0.43
MC dropout     nll inside -0.100, outside 25.04, spread at 2 and 3: 0.27, 0.49
snapshots      nll inside -0.184, outside  4.13, spread at 2 and 3: 0.22, 0.22
```

The order changes with the problem, but one thing is general: a single network is the most confident
where it knows the least.

## Which method

| Method | It costs | Use it |
|:--|:--|:--|
| Deep ensemble | five trainings | when inputs may lie far from the data |
| [`BatchEnsembleLinear`][torchregress.ensemble.BatchEnsembleLinear] | two trainings, and the memory of one network | first, for a table |
| [`IVON`][torchregress.ensemble.IVON] | as much as Adam | for large networks with many rows |
| Snapshots | one longer training | with any network and optimizer |
| [`laplace`][torchregress.ensemble.laplace] | nothing but the last layer's Hessian | on a network that is already trained |
| [`SWAG`][torchregress.ensemble.SWAG] | some more epochs | the same; its learning rate sets the width |
| [`VariationalLinear`][torchregress.ensemble.VariationalLinear] | twice the weights | for a small Bayesian network |
| MC dropout | nothing, if the network has dropout | for a quick look |

On the ten tables of our [benchmarks](../benchmarks/distributional.md#ensembles), 32 members in one
`BatchEnsembleLinear` network had a better likelihood than five networks on nine, in half the time,
and IVON on all ten, in a third of it.

`mixture` pools networks, snapshots and the members of `BatchEnsembleLinear`;
[`posterior_predictive`][torchregress.ensemble.posterior_predictive] draws the versions of the others.

## Weigh the members

Members of different kinds deserve different weights.
[`stacking_weights`][torchregress.ensemble.stacking_weights] finds the best pool on held-out rows:

```python
from torchregress.ensemble import stacking_weights

names = ("one network", "IVON", "MC dropout")
val, test = slice(0, 300), slice(300, None)
with torch.no_grad():
    weights = stacking_weights([methods[k](x_new[val]) for k in names], y_new[val])
    preds = [methods[k](x_new[test]) for k in names]
for name, w, p in zip(names, weights, preds):
    print(f"{name:12} weight {w:.2f}, nll {nll(p, y_new[test]):.3f}")
pool = mixture(preds, logits=weights.log())
print(f"the pool: nll {nll(pool, y_new[test]):.3f}, "
      f"with equal weights {nll(mixture(preds), y_new[test]):.3f}")
```

```text
one network  weight 0.65, nll -0.180
IVON         weight 0.25, nll -0.160
MC dropout   weight 0.09, nll -0.109
the pool: nll -0.184, with equal weights -0.169
```

[Pool models of different kinds](../examples/pool-models.md) does so with a line, trees and neighbours.

## Notes

- **Read the split with care.** The epistemic part is the disagreement between the members. It is a
  good way to rank inputs, and to choose the next label. As a variance it is as good as the members
  are different.
- **Pools are wide.** The mixture of calibrated members is too wide on average, so
  [recalibrate](calibration.md) the pool, not the members.
- **No promise outside the data.** Nothing here guarantees a coverage. Inside,
  [conformal intervals](intervals.md) do.
- **Members with several modes or targets**: `uncertainty_decomposition(..., measure="entropy")`.
- **Speed**: `torch.func.vmap` trains and runs the members as one batch
  ([Compose predictions](compose.md#ensembles)).

Definitions: [ensembles and uncertainty](../math/uncertainty.md). API:
[ensemble](../api/ensemble.md).
