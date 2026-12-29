```@meta
CurrentModule = Tilde
```

# Tilde.jl

**Tilde.jl** is a probabilistic programming compiler for Julia built on a sharp three-package mathematical architecture:

> **[`MeasureBase.jl`](https://github.com/JuliaMath/MeasureBase.jl) defines what measures are.**
> **[`MeasureTheory.jl`](https://github.com/JuliaMath/MeasureTheory.jl) reasons about measures.**
> **`Tilde.jl` makes measures expressible as programs.**

Most probabilistic programming systems treat a model exclusively as a black-box normalized probability density evaluator. Tilde instead treats a `@model` program as a first-class mathematical measure:

- **Unnormalized, improper, and weighted measures are first-class.** Unused improper sites (`y ~ Lebesgue()`) retain their exact infinite mass (`massof == Inf`), and projecting out dependent unnormalized kernels induces exact marginal-likelihood potentials rather than silently dropping normalizing constants.
- **Multiple representations coexist via equality saturation.** Tilde lowers transparent program structure into `MeasureTheory.Symbolic` (`ModelSemantics`), where `Metatheory.jl` v3 equality saturation and query-directed extraction discover closed-form marginals, evidence-preserving posterior disintegrations, sufficient-statistic / link canonicalizations, and Radon–Nikodym cancellations.
- **Trace semantics vs return-value semantics are cleanly separated.** Querying `return_measure(mc)` can analytically collapse intermediate latent variables (`x ~ Normal(m, s); y ~ Normal(x, t); return y` $\to \mathcal{N}(m, s^2 + t^2)$), while `rand(mc)` and trace-retaining `ExecutionContext`s preserve the full joint trace `(x, y)`.
- **Zero-allocation staged machine code.** For imperative models, hierarchical submodels, and continuous-time Piecewise-Deterministic Markov Processes (`ZigZagBoomerang.jl`), Tilde compiles closure-free, `0`-byte Julia code matching hand-written likelihoods and directional/coordinate derivatives.

## Showcase Tutorials

1. **[Programs as Measure Algebra](tutorials/01-programs-as-measures.md)** — Unifying `For` and imperative `for` loops into `IndexedProduct`, mass-preserving projection with improper measures, and diagonal sharing `(x, x)` vs product independence `μ ⊗ μ`.
2. **[Exact Conditioning & Collapse](tutorials/02-exact-conditioning-and-collapse.md)** — Evidence-preserving Beta–Binomial disintegration (exact Bayes factors + $O(1)$ normalized posterior sampling) and trace-sensitive Gaussian collapse.
3. **[Importance Sampling via Radon–Nikodym](tutorials/03-importance-sampling-logd.md)** — Formulating importance weights as symbolic Radon–Nikodym derivatives `logdensity_rel(target, proposal, x)` that cancel shared (even improper!) priors at compile time with `0` bytes allocated.
4. **[Sticky & Sparse Graphical PDMPs](tutorials/04-sticky-and-sparse-pdmp.md)** — Continuous-time Sticky Zig-Zag with exact Dirac point-mass sparsity at zero and factorized graphical Zig-Zag on latent AR(1) state-space models.
5. **[Plain Julia Without Compromise](tutorials/05-zero-overhead-julia.md)** — Staging-time submodel inlining, overflow-proof link canonicalization, zero-overhead lifted lambdas, and compile-time `BoxedCaptureError` safety.
