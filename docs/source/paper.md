# Paper

> Gaba, Y. U. **certifip: A Python framework for certifying and iterating fixed
> points of machine-learning operators.** Submitted to *Computer Physics
> Communications* (Computer Programs in Physics), 2027.

## Abstract

Fixed-point maps appear throughout machine learning: deep equilibrium models,
entropy-regularised optimal transport (Sinkhorn), plug-and-play reconstruction,
distributional Bellman operators, and iterated attention blocks. Yet most
implementations choose one iteration scheme a priori and iterate it without
checking whether the underlying operator is actually contractive. certifip is a
small Python framework that enforces the discipline of first *certifying* the
operator's regime (strict contraction, nonexpansive, or unknown) with an
explicit confidence bound, then *iterating* with a scheme that provably
converges in that regime (Picard, Krasnoselskii-Mann, Halpern, or safeguarded
Anderson acceleration), and finally *diagnosing* convergence against the
regime's known rate. The framework ships with adapters for DEQ, Sinkhorn, and
PnP-ADMM, and reports a 24.2× iteration speedup and a 3.7× wall-clock speedup
on the nonexpansive regime relative to naïve Picard.

## Reproducibility

Every figure and table in the paper is produced by a script in `scripts/`.
See [`MANIFEST.md`](https://github.com/AIRINA-Labs/certifip/blob/main/MANIFEST.md)
for the figure → script map.

## Citation

```bibtex
@article{gaba2027certifip,
  author  = {Gaba, Ya{\'e} Ulrich},
  title   = {certifip: A Python framework for certifying and iterating fixed
             points of machine-learning operators},
  journal = {Computer Physics Communications},
  year    = {2027},
  note    = {Under review}
}
```
