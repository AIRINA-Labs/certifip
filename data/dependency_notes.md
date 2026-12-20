# Dependency install attempts — real-world benchmark

Hardware: Windows 11 Pro, Intel i5-1335U @ 3.4 GHz, 16 GB RAM, Python 3.13.5.
Date: 2026-12-19.

## Summary

| Package | Attempted | Outcome | Used in benchmark |
|---|---|---|---|
| `torchdeq` | `pip install torchdeq --timeout 60` | SUCCESS (v0.1.0, wheel) | DEQ (Workload 1) comparator (iv) |
| `ott-jax` | `pip install ott-jax` | Install OK, **import FAILS** (lineax → equinox → `noinline_p` symbol) | Replaced with log-domain-stable Sinkhorn w/ heavy-ball momentum (fallback as specified) |
| `scico` | `pip install scico` | **FAIL at install** — Windows long-path OS error on `orbax` payload; `jax` corruption recovered by reinstalling `jax==0.12.1` | Replaced with TV-regularised ADMM via CVXPY (already specified as baseline (iii)) |

## Details

### torchdeq (success)

```
Downloading torchdeq-0.1.0-py3-none-any.whl (45 kB)
Successfully installed torchdeq-0.1.0
```

API used: `from torchdeq.solver import anderson_solver`.

### ott-jax (install OK, import broken)

```
Successfully installed jaxopt-0.8.5 lineax-0.1.1 numpy-2.5.5 ott-jax-0.6.0
```

But at import time:

```
File "C:\Users\User\Anaconda3\Lib\site-packages\equinox\internal\_finalise_jaxpr.py", line 187
    from ._noinline import noinline_p
ImportError: cannot import name 'noinline_p'
```

Root cause: `equinox` pinned by `lineax` is out of sync with the installed `jax 0.12.1`
(the only version `pip` offers given the `jaxlib` Windows wheels). Pinning `jax==0.4.30`
is blocked because no matching `jaxlib` wheel is available on PyPI for Windows at that
version (only `jaxlib>=0.4.34`). We therefore fall back to the hand-rolled
log-domain-stable Sinkhorn with Nesterov-style momentum, as the task spec permits.

### scico (install failed)

```
ERROR: Could not install packages due to an OSError: [Errno 2] No such file or directory:
  'C:\\Users\\User\\Anaconda3\\Lib\\site-packages\\orbax\\checkpoint\\experimental\\v1\\_src\\testing\\compatibility\\...'
HINT: This error might have occurred since this system does not have Windows Long Path support enabled.
```

The scico install pulls `orbax-checkpoint` which includes a test-data tree whose paths
exceed Windows' 260-char `MAX_PATH`. Long-path support cannot be enabled without admin
elevation. We fall back to the classical-baseline TV-regularised ADMM already specified
as PnP Workload (iii), and skip (iv) for this run.

## Environment after the three installs (and recovery)

```
numpy 2.5.5
scipy 1.18.1
matplotlib 3.10.0
torch 2.10.0+cpu
jax 0.12.1
jaxlib 0.12.1
torchdeq 0.1.0
pytest 8.x
```

certifip's 32-test suite remains green after all installs.
