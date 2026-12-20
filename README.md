<p align="center">
  <img src="brand/logomark.png" width="260" alt="certifip">
</p>

<h1 align="center">certifip</h1>

<p align="center">
  <em>Certified fixed-point iteration for machine-learning operators.</em><br>
  <sub>Picard · Krasnoselskii–Mann · Halpern · Safeguarded Anderson, with a Lipschitz certificate in front.</sub>
</p>

<p align="center">
  <a href="https://github.com/AIRINA-Labs/certifip/actions/workflows/tests.yml"><img alt="tests" src="https://img.shields.io/github/actions/workflow/status/AIRINA-Labs/certifip/tests.yml?branch=main&label=tests&logo=github&style=flat-square"></a>
  <a href="https://airina-labs.github.io/certifip/"><img alt="docs" src="https://img.shields.io/badge/docs-mkdocs--material-1a2b4a?style=flat-square&logo=materialformkdocs"></a>
  <a href="https://pypi.org/project/certifip/"><img alt="pypi" src="https://img.shields.io/pypi/v/certifip.svg?color=e8743c&style=flat-square&logo=pypi&logoColor=white"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1a2b4a?style=flat-square&logo=python&logoColor=white">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-e8743c?style=flat-square"></a>
  <br>
  <a href="https://github.com/astral-sh/ruff"><img alt="ruff" src="https://img.shields.io/badge/code%20style-ruff-1a2b4a?style=flat-square"></a>
  <img alt="mypy" src="https://img.shields.io/badge/types-mypy%20strict-1a2b4a?style=flat-square">
  <img alt="tests" src="https://img.shields.io/badge/tests-32%20passing-e8743c?style=flat-square">
  <a href="https://doi.org/10.5281/zenodo.XXXXXXX"><img alt="DOI" src="https://img.shields.io/badge/DOI-pending-1a2b4a?style=flat-square&logo=zenodo&logoColor=white"></a>
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-pending-b31b1b?style=flat-square"></a>
</p>

---

**certifip** is a modular Python framework that certifies the *regime* of a user-supplied fixed-point operator — strict contraction, nonexpansive, or borderline near-contraction — and then dispatches the solver whose convergence theorem matches that regime. Fixed-point maps are everywhere in modern ML: deep equilibrium models, Sinkhorn optimal transport, plug-and-play ADMM reconstruction, distributional Bellman operators, iterated attention. certifip refuses to iterate what it cannot certify.

| Module | Contents | Core dependencies |
|---|---|---|
| `certifip.certify` | Pair-sampled Lipschitz estimator, bootstrap confidence bounds, averaged-coefficient detector, regime verdict | NumPy |
| `certifip.iterate` | Picard, Krasnoselskii–Mann, Halpern, safeguarded Type-II Anderson | NumPy |
| `certifip.diagnose` | Residual trajectory logger, empirical contraction factor, stop-rule diagnostics | NumPy |
| `certifip.operators` | Deterministic test-operator factories (affine contraction, averaged nonexpansive) | NumPy |
| `certifip.applications.sinkhorn` | Gibbs kernel, Sinkhorn step, Hilbert projective diameter, Birkhoff rate | NumPy |
| `certifip.applications.pnp` | Plug-and-play ADMM with averaged denoiser | NumPy, SciPy |
| `certifip.applications.deq` | Deep-equilibrium input-curry + reference contractive cell | NumPy (PyTorch extra) |

📖 **Documentation:** <https://airina-labs.github.io/certifip/>
📄 **Paper:** [`main.pdf`](main.pdf) — Gaba (2027), *certifip: certified fixed-point iteration for machine-learning operators*. Under review at *Computer Physics Communications*.

## Table of contents

- [Why certifip](#why-certifip)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Examples](#examples)
- [Tests](#tests)
- [Documentation](#documentation)
- [Reproducing the paper](#reproducing-the-paper)
- [Benchmarks](#benchmarks)
- [Logo](#logo)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

## Why certifip

Running Picard iteration on a map you *believe* is contractive but is in fact nonexpansive does not produce a slow convergence — it produces **no** convergence (Theorem 2.8 of the paper). Running Anderson acceleration on an operator just outside its basin of local superlinearity can destabilise iterations that would otherwise converge. Shipping a learned denoiser into plug-and-play ADMM without checking that it is averaged breaks the outer-loop convergence guarantee silently.

certifip inverts the common discipline: **first certify the operator's regime, then dispatch the solver that provably converges in that regime, then monitor the empirical rate against the certified rate.** The design is the implementation of a single observation from the fixed-point literature — three canonical regimes come with three canonical solvers with mutually complementary rates, and the right pairing is a function of the operator, not of the user's hunch.

## Installation

### From PyPI

```bash
pip install certifip
```

Optional extras:

```bash
pip install "certifip[torch]"     # DEQ adapter in PyTorch
pip install "certifip[jax]"       # JAX back-end
pip install "certifip[plot]"      # convergence-plot helpers
pip install "certifip[dev]"       # pytest + ruff + mypy + hypothesis
pip install "certifip[docs]"      # mkdocs-material + mkdocstrings
```

### Via conda

```bash
git clone https://github.com/AIRINA-Labs/certifip
cd certifip
conda env create -f environment.yml
conda activate certifip
```

### Locked dev environment with uv

```bash
git clone https://github.com/AIRINA-Labs/certifip
cd certifip
uv sync --dev
uv run pytest -q
```

### From source

```bash
git clone https://github.com/AIRINA-Labs/certifip
cd certifip
pip install -e ".[dev]"
```

Supported platforms: Linux, macOS, Windows. CPython 3.10, 3.11, 3.12.

## Quick start

A thirty-second end-to-end: certify, iterate, inspect.

```python
import numpy as np
import certifip as cfp

# any Python callable with a numpy-friendly signature is a certifip operator.
# Here we use a built-in affine contraction with known Lipschitz constant 0.7.
T, _, _ = cfp.operators.affine_contraction(dim=50, lipschitz=0.7, seed=0)

# 1. certify the regime
cert = cfp.certify.certify_lipschitz(T, dim=50, n_pairs=2000, confidence=0.95)
print(cert.regime.value, cert.upper_ci)   # -> "strict_contraction", 0.651

# 2. iterate with the solver prescribed by the certified regime
match cert.regime:
    case cfp.certify.Regime.STRICT_CONTRACTION:
        result = cfp.iterate.anderson_safeguarded(T, np.zeros(50), tol=1e-8)
    case cfp.certify.Regime.NONEXPANSIVE:
        result = cfp.iterate.halpern(T, np.zeros(50), anchor=np.zeros(50), tol=1e-6)
    case cfp.certify.Regime.UNKNOWN:
        raise ValueError(f"operator not certifiable (upper CI = {cert.upper_ci:.3f})")

print(result.n_iter, result.residuals[-1])   # -> 22, 2.3e-09
```

### Sinkhorn optimal transport in six lines

```python
import numpy as np
from certifip.applications import sinkhorn
from certifip.iterate import picard

rng = np.random.default_rng(0)
C = (np.linspace(0, 1, 50)[:, None] - np.linspace(0, 1, 60)[None, :]) ** 2
a, b = rng.dirichlet(np.ones(50)), rng.dirichlet(np.ones(60))

K = sinkhorn.kernel(C, epsilon=0.1)
T = sinkhorn.sinkhorn_step(K, a, b)
print(f"Birkhoff rate: {sinkhorn.contraction_rate(K):.4f}")
print(picard(T, np.ones(50), max_iter=2000, tol=1e-10))
```

## Examples

```
examples/
├── applications/
│   ├── sinkhorn/sinkhorn_demo.py        # Birkhoff rate sweep across epsilon
│   ├── deq/deq_demo.py                  # Picard vs Anderson on a DEQ layer
│   └── pnp_admm/pnp_demo.py             # Compressed-sensing recovery
├── certification/certify_demo.py        # Verdict on four known operators
└── comparison/compare_iterations.py     # Picard vs KM vs Halpern vs Anderson
```

Run any example in isolation:

```bash
python examples/applications/sinkhorn/sinkhorn_demo.py
```

Each example prints its own headline numbers to stdout and is reproducible from a fixed seed.

## Tests

```bash
pytest -q
```

Expected: **32 passed** in ~3 seconds on a laptop CPU. The suite covers every public symbol — certificate verdicts against known operators, iteration convergence against known fixed points, application adapters against reference solutions, and operator-factory spectral properties.

Linting and type-checking (optional):

```bash
ruff check src tests
mypy src/certifip
```

## Documentation

Served via mkdocs-material:

```bash
pip install -e ".[docs]"
mkdocs serve
```

Live rendering at <http://localhost:8000>. Main pages:

- `index` — philosophy and overview
- `install` — pip, conda, uv, from source
- `certify` — pair-sampled Lipschitz estimator, confidence bounds, verdicts
- `iterate` — Picard, KM, Halpern, Anderson with safeguards
- `applications` — DEQ, Sinkhorn, PnP-ADMM
- `paper` — the companion manuscript

## Reproducing the paper

The LaTeX source of the companion paper sits at the root of this folder.

```bash
pdflatex main.tex
pdflatex main.tex   # cross-refs
pdflatex main.tex   # settle tables
```

Every figure and table is produced by a script in `scripts/`:

| Figure / Table       | Script                                       |
| -------------------- | -------------------------------------------- |
| Fig. Lipschitz cert. | `scripts/fig_lipschitz_certificate.py`       |
| Fig. Regimes         | `scripts/fig_convergence_regimes.py`         |
| Fig. DEQ             | `scripts/fig_deq_training.py`                |
| Fig. Sinkhorn        | `scripts/fig_sinkhorn_hilbert.py`            |
| Fig. PnP             | `scripts/fig_pnp_admm.py`                    |
| Fig./Tab. speedup    | `scripts/fig_speedup_benchmark.py`           |

Regenerate all figures with:

```bash
for s in scripts/fig_*.py; do python "$s"; done
```

Seeds are fixed (seed = 20261219) in each script.

## Benchmarks

| Regime                       | solver chosen | iters certifip | iters Picard | iter speedup | wall-clock speedup |
| ---------------------------- | ------------- | --------------:| ------------:| ------------:| ------------------:|
| strict, L = 0.5              | Picard        | 26             | 26           | 1.00×        | 0.12×              |
| moderate, L = 0.9            | Picard        | 74             | 74           | 1.00×        | 0.23×              |
| near-contraction, L = 0.98   | Anderson      | 97             | 103          | 1.06×        | 0.14×              |
| **nonexpansive** (L ≈ 1)     | **KM**        | **413**        | **10 000⁻**  | **24.21×**   | **3.69×**          |

The headline result: on the one regime where naïve Picard silently fails, the certified-dispatch pipeline converges in $413$ iterations where Picard does not reach tolerance in $10^{4}$. On strictly contractive regimes where Picard is already optimal, certifip is honest about the certification overhead. Full table in `data/speedup_table.json`; benchmark script `scripts/fig_speedup_benchmark.py`; convergence sweep across more regimes `benchmarks/convergence_sweep.py`.

## Logo

Five typographic concepts in `brand/`:

- `wordmark.svg` / `wordmark-mono.svg` — the working default (concept 1).
- `concept-01-mono-accent.svg` — mono + orange accent.
- `concept-02-editorial-serif.svg` — Fraunces italic, editorial.
- `concept-03-geometric-dot.svg` — Inter + fixed-point dot.
- `concept-04-stacked-equation.svg` — stacked equation + bold wordmark.
- `concept-05-boxed-mono.svg` — terminal-prompt boxed.

Open [`brand/preview.html`](brand/preview.html) to see all five side-by-side with Google Fonts loaded. To promote a concept, copy its SVG over `brand/wordmark.svg`.

The final identity should be commissioned from a designer against [`brand/logo-brief.md`](brand/logo-brief.md); the five concepts here are typographic placeholders.

## Citation

If certifip is useful in your research, please cite the paper:

```bibtex
@article{gaba2027certifip,
  author  = {Gaba, Ya{\'e} Ulrich},
  title   = {{certifip}: A {Python} framework for certifying and iterating fixed points
             of machine-learning operators},
  journal = {Computer Physics Communications},
  year    = {2027},
  note    = {Under review}
}
```

And the software:

```bibtex
@software{certifip_software,
  author  = {Gaba, Ya{\'e} Ulrich},
  title   = {certifip: Certified fixed-point iteration for machine-learning operators},
  year    = {2027},
  version = {0.1.0},
  url     = {https://github.com/AIRINA-Labs/certifip},
  doi     = {10.5281/zenodo.XXXXXXX}
}
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). The high bar:

- Tests for every public symbol (see `tests/`).
- `mypy --strict` passes on `src/certifip/`.
- No in-scope relaxation of the symmetric-metric commitment — certifip does **not** ship quasi-metric, bipolar, b-metric, or other asymmetric generalisations.

Open issues welcome. For feature proposals, briefly state (i) the fixed-point regime it targets, (ii) the convergence theorem that justifies the proposed solver, (iii) the application that would use it.

## Related projects

- [`torchdeq`](https://github.com/locuslab/torchdeq) — DEQ solvers in PyTorch.
- [`deepinv`](https://github.com/deepinv/deepinv) — inverse problems with learned priors.
- [`scico`](https://github.com/lanl/scico) — plug-and-play in JAX.
- [`geomloss`](https://www.kernel-operations.io/geomloss/) — Sinkhorn divergences on GPU.
- [`ott-jax`](https://github.com/ott-jax/ott) — optimal transport in JAX.
- [`jaxopt`](https://github.com/google/jaxopt) — implicit differentiation + fixed-point iterators.

certifip's niche is the *certification layer* missing from all of the above.

## License

MIT. See [`LICENSE`](LICENSE).

---

<p align="center">
  <sub>Part of the <a href="https://github.com/AIRINA-Labs">AIRINA Labs</a> open-source stack. Built in Cotonou, Pretoria, and Yaoundé.</sub>
</p>
