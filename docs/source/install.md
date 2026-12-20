# Install

## From PyPI

```bash
pip install certifip
```

## With extras

```bash
pip install "certifip[torch]"    # DEQ adapter in PyTorch
pip install "certifip[jax]"      # JAX back-end for Sinkhorn
pip install "certifip[plot]"     # convergence plotting helpers
pip install "certifip[dev]"      # tests, ruff, mypy, hypothesis
pip install "certifip[docs]"     # mkdocs-material + mkdocstrings
```

## Via conda

```bash
conda env create -f environment.yml
conda activate certifip
```

## From source

```bash
git clone https://github.com/AIRINA-Labs/certifip
cd certifip
pip install -e ".[dev]"
```

## Verify

```bash
pytest -q
```

Expected: the whole suite passes on CPython 3.10, 3.11, 3.12.

## Supported platforms

Linux, macOS, Windows. CPython 3.10+ required.

The core package depends only on `numpy` and `scipy`, so it runs anywhere those
do. Optional backends (`torch`, `jax`) come with their own platform constraints.
