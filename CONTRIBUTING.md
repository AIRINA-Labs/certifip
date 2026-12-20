# Contributing to certifip

Thanks for your interest. certifip aims to stay a small, honest package: a certified
fixed-point iteration kit, not a model zoo. Contributions should fit that scope.

## Scope

In scope:

- New symmetric-metric iteration schemes with explicit convergence guarantees
  (Ishikawa, Mann with varying step, viscosity-Halpern, inertial KM, Chambolle-Pock
  split-step in its fixed-point form).
- Better Lipschitz / averaged / strong-monotonicity certification methods, with
  explicit sample complexity.
- Application adapters that expose a clean `Operator`-typed surface for existing
  ML workflows (DEQ variants, Sinkhorn variants, generic PnP, distributional
  Bellman operators).
- Benchmarks against classical baselines, with reproducible seeds and honest axes.
- Documentation, type-annotated code, and tests.

Out of scope:

- Quasi-metric, asymmetric metric, bipolar metric, cone metric, b-metric, and
  related generalisations. certifip commits to the symmetric metric setting.
- Model training loops. The operator comes from outside; certifip iterates it.
- GPU kernels tied to a specific framework; keep the core numpy-only.

## Development setup

```bash
git clone https://github.com/AIRINA-Labs/certifip
cd certifip
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install            # if you use it; not required
```

## Code style

- `ruff format` and `ruff check` are the formatter and linter.
- `mypy --strict` must pass on `src/certifip/`.
- Public functions carry full type annotations and a one-line docstring (plus a
  body paragraph only when the "why" is non-obvious).
- Prefer `numpy.typing.NDArray[np.float64]` over bare `np.ndarray`.

## Tests

```bash
pytest -q
```

A PR that adds code without adding tests will be sent back. The test bar is:

- Every public function has at least one test against a known-answer case.
- Every iteration scheme has a test on a strict contraction (asserts geometric decay)
  **and** on a nonexpansive map (asserts non-increase of the residual over a window).
- Every certification method has tests on all three regimes (strict contraction,
  nonexpansive, non-Lipschitz).

## Benchmarks

Benchmarks live in `benchmarks/`. New schemes should be benchmarked against the
existing schemes on at least one standard problem (toy contraction, Sinkhorn
on a small cost matrix, averaged-denoiser PnP).

Report wall-clock times with a cold-cache run on a laptop CPU; do not rely on
GPU throughput as the comparison baseline.

## Commit and PR hygiene

- Rebase onto `main`; prefer small, reviewable PRs.
- Commit messages describe the *why*, not the *what*.
- No "co-authored by" trailers.

## Reporting bugs

Open an issue with:

1. a minimal operator that reproduces the problem (one function, no external data),
2. the call site that misbehaves,
3. the expected vs observed behaviour,
4. the version of certifip, numpy, and Python.

## License

By contributing you agree your contribution is released under MIT.
