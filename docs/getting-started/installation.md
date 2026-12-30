---
icon: lucide/download
---

# Installation

```bash
pip install torchregress
pip install "torchregress[viz]"       # with matplotlib, for the plots
pip install scikit-learn statsmodels  # for the data of the quick start and the examples
```

torchregress needs Python 3.12 or newer and PyTorch 2.13 or newer. For a specific CUDA version,
install PyTorch first with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

In a [pixi](https://pixi.sh) project, take PyTorch from conda-forge and torchregress from PyPI:

```bash
pixi add pytorch
pixi add --pypi torchregress
```

Check it:

```python
import torch
import torchregress as tr

pred = torch.distributions.Normal(torch.zeros(3), 1.0)
print(tr.__version__, tr.interval(pred, alpha=0.1), torch.cuda.is_available())
```

## From source

```bash
git clone https://github.com/astroai/torchregress.git
cd torchregress
pixi install

pixi run test        # pytest
pixi run lint        # ruff
pixi run typecheck   # ty
pixi run docs        # zensical build --strict
pixi run ci          # all of them
```

`pip install -e ".[all]"` works without pixi. [Contributing](../project/contributing.md) has the
rest.
