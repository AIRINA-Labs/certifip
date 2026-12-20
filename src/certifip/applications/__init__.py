"""Application adapters bundled with certifip.

Each submodule exposes the operator of interest as a plain `Callable`, so the
core `iterate.*` and `certify.*` routines apply directly. Keep adapters minimal:
no training loops, no model zoos; just the fixed-point map.
"""
from certifip.applications import deq, pnp, sinkhorn

__all__ = ["deq", "pnp", "sinkhorn"]
