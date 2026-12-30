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

## Standard Walkthroughs

Complete start-to-finish Bayesian analyses — prior predictive checks, conditioning (`|`), posterior sampling (`sample`), posterior predictive criticism (`posterior_predictive`), and decision/forecast visualization:

1. **[Linear & Robust Regression](tutorials/walkthrough-01-linear-and-robust-regression.md)** — Prior predictive checks, posterior credible ribbons, catching outliers with `y_rep` checks, and upgrading to heavy-tailed `StudentT` regression in one line.
2. **[Bayesian Logistic Regression](tutorials/walkthrough-02-logistic-regression.md)** — Fitting the 1986 Challenger O-ring thermal-distress dataset with overflow-safe `Bernoulli(logitp = ...)`, propagating uncertainty to the $31^\circ\text{F}$ launch forecast, and checking calibration.
3. **[Eight Schools Partial Pooling](tutorials/walkthrough-03-eight-schools.md)** — Comparing no pooling, complete pooling, and non-centered hierarchical partial pooling on Rubin's Eight Schools benchmark, with native vector parameters and shrinkage profiles.
4. **[Discrete Change-Point Detection](tutorials/walkthrough-04-changepoint-detection.md)** — Inferring the ~1890 UK coal-mining safety regime shift directly with a discrete `Categorical` switchpoint and continuous `Exponential` rates — no manual marginalization required.

## Closure Under Composition

> *The result of manipulating a model is itself a model, or more generally a measure, which can participate in all the same operations as the original.*

Start with **[Closure Under Composition](composability.md)** for the full mapping between ordinary programming idioms and their probabilistic counterparts, then dive into the executed composability tutorials:

1. **[Models as Building Blocks](tutorials/06-models-as-building-blocks.md)** — Higher-order `observe` (including recursive self-application and symbolic Gaussian collapse), curried distribution decorators (`contaminate`, `round_to`, `censor` vs `truncated`, `missing_at_random`), `errors_in_variables`, and `parameterize` with `Dirac` collapse.
2. **[Models Returning Functions & Measures](tutorials/07-random-functions-and-measures.md)** — Distributions over functions (`random_line`, `random_quadratic`, `random_fourier_series`), exact posterior function measures (`posterior_return`), algebraic random-function combinators (`add_functions`, `multiply_functions`, `differentiate_functions`), models returning distributions (`random_coin`), `shared` vs `fresh` scope (`BetaBinomial` vs `Binomial`), and multilevel `exchangeable`.
3. **[Model Transformations as Functions](tutorials/08-model-transformations.md)** — Refactoring with `prior` and `predictive`, type-stable sequential Bayesian updating as `foldl` and `accumulate` (`normalize_and_mass`), posterior-to-inventory decision optimization, Bayesian channel `invert` (`(KL)†_μ = L†_{μK} K†_μ`), causal `intervene` vs `condition`, and `y_rep` posterior predictive checks (`posterior_predictive`).
4. **[Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)** — Five-layer modular linear regression compiled via `MeasureTheory.Symbolic` into a `0`-byte $O(1)$ sufficient-statistic evaluator (`explain_logdensity`), plug-and-play `statespace` inference, submodel marginalization (`collapse`), probabilistic circuits (`simplify_circuit`), composable language models & prequential MDL, and finite queries against `InfiniteIID` at index $10^9$.

## Showcase Tutorials

1. **[Programs as Measure Algebra](tutorials/01-programs-as-measures.md)** — Unifying `For` and imperative `for` loops into `IndexedProduct`, mass-preserving projection with improper measures, and diagonal sharing `(x, x)` vs product independence `μ ⊗ μ`.
2. **[Exact Conditioning & Collapse](tutorials/02-exact-conditioning-and-collapse.md)** — Evidence-preserving Beta–Binomial disintegration (exact Bayes factors + $O(1)$ normalized posterior sampling) and trace-sensitive Gaussian collapse.
3. **[Importance Sampling via Radon–Nikodym](tutorials/03-importance-sampling-logd.md)** — Formulating importance weights as symbolic Radon–Nikodym derivatives `logdensity_rel(target, proposal, x)` that cancel shared (even improper!) priors at compile time with `0` bytes allocated.
4. **[Sticky & Sparse Graphical PDMPs](tutorials/04-sticky-and-sparse-pdmp.md)** — Continuous-time Sticky Zig-Zag with exact Dirac point-mass sparsity at zero and factorized graphical Zig-Zag on latent AR(1) state-space models.
5. **[Plain Julia Without Compromise](tutorials/05-zero-overhead-julia.md)** — Staging-time submodel inlining, overflow-proof link canonicalization, zero-overhead lifted lambdas, and compile-time `BoxedCaptureError` safety.
