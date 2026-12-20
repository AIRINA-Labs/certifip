# Applications

Three fixed-point maps recur in modern ML. certifip ships thin adapters so each
of them presents a standard `Operator`-typed surface to `iterate.*` and
`certify.*`.

## Sinkhorn optimal transport

Entropy-regularised OT:

$$
\min_{P \in \Pi(a, b)} \langle C, P \rangle + \varepsilon\, H(P)
$$

The Sinkhorn scaling fixed-point map on the positive scaling vector $u$ is

$$
T(u) = a \oslash K \left( b \oslash K^{\top} u \right),
$$

with $K_{ij} = e^{-C_{ij}/\varepsilon}$. On $\mathbb{R}^n_{>0}$ equipped with
the Hilbert projective metric, $T$ is a strict contraction with Birkhoff rate

$$
\rho(K) = \tanh \! \left( \tfrac{\mathrm{diam}_H(K)}{4} \right) < 1.
$$

```python
from certifip.applications import sinkhorn
from certifip.iterate import picard

K = sinkhorn.kernel(C, epsilon=0.1)
T = sinkhorn.sinkhorn_step(K, a, b)
print(f"Hilbert diameter: {sinkhorn.hilbert_diameter(K):.3f}")
print(f"Birkhoff rate:    {sinkhorn.contraction_rate(K):.4f}")

result = picard(T, u0=np.ones(n), max_iter=2000, tol=1e-10)
```

As $\varepsilon \to 0$ the diameter blows up and the Birkhoff rate tends to 1 —
Sinkhorn stalls numerically before it fails theoretically. certifip reports both
the theoretical rate and the empirical contraction factor, so the stall is
visible.

## Plug-and-Play ADMM

For an inverse problem $\min_x \frac{1}{2} \|Ax - y\|^2 + g(x)$ with a learned
denoiser $D$ replacing $\mathrm{prox}_g$. When $D$ is $\alpha$-averaged
($\alpha \le 1$) the PnP-ADMM outer iteration is nonexpansive and converges.

```python
from certifip.applications.pnp import pnp_admm, soft_threshold, PnPConfig

x_hat, residuals = pnp_admm(
    A, y, denoiser=lambda z: soft_threshold(z, lam=0.05),
    cfg=PnPConfig(rho=1.0, max_iter=300, tol=1e-7),
)
```

`soft_threshold` is a stand-in; drop in a learned averaged denoiser (DnCNN
constrained to be averaged, DRUNet in averaged mode, etc.) for real work.
Verify the denoiser is actually averaged with `certifip.certify.averaged_coefficient`.

## Deep Equilibrium Models

A DEQ layer is defined by $z^{\star} = T_\theta(z^{\star}, x)$. The fixed-point
map in $z$ is the input-curry of $T_\theta$:

```python
from certifip.applications import deq
from certifip.iterate import anderson_safeguarded

T_two = deq.contractive_linear_deq(d_z=64, d_x=16, lipschitz=0.9, seed=0)
T = deq.fix_input(T_two, x=input_vector)

result = anderson_safeguarded(T, z0=np.zeros(64), m=5, tol=1e-6)
```

In training, you back-propagate through the fixed point via the implicit
function theorem: certifip's residual trajectory is useful for inspecting whether
the layer is converging at every forward pass; failed convergence is a training
signal, not a silent bug.

The reference `contractive_linear_deq` is a numpy toy: for real DEQs use a
PyTorch-wrapped operator and pass it to `fix_input` with a `numpy`-compatible
view (or install the PyTorch extra and work directly in PyTorch — thin adapter
coming in `v0.2`).
