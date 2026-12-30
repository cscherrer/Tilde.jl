```@meta
CurrentModule = Tilde
```

# Getting Started

## Defining and Evaluating Models

A Tilde `@model` defines a parameterized family of measures. Applying a `Model` to arguments constructs a `ModelClosure` (itself a `MeasureBase.AbstractMeasure`), and conditioning with `|` constructs a `ModelPosterior`:

```julia
using Tilde
using LinearAlgebra: normalize

coin = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
    return k
end

mc = coin(2.0, 3.0, 10)          # ModelClosure <: AbstractMeasure
trace_draw = rand(mc)            # (p = ..., k = ...)
obs_draw = predict(mc)           # return value k
post = mc | (k = 7,)             # ModelPosterior conditioned on k = 7
ℓ = logdensityof(post, (p = 0.6,))
```

## Core Measure, Inference & Predictive Operations

Because every applied or transformed model is a measure, querying, conditioning, forecasting, and criticism compose as ordinary function calls:

| Operation | Meaning |
|---|---|
| `rand(mc)` / `predict(mc)` | Sample a full latent `NamedTuple` trace (`rand`) or the model's `return` value (`predict`) |
| `sample(rng, post, N)` | Draw `N` typed posterior `NamedTuple` samples (exact i.i.d. when conjugate/Gaussian, automatic continuous/mixed MCMC otherwise) |
| `return_measure(mc)` | First-class measure of the model's `return` value (analytically collapsing internal latents when possible) |
| `marginal_measure(mc, :k)` | Exact marginal distribution of site `:k` (e.g. `BetaBinomial(10, 2.0, 3.0)`) |
| `normalized_posterior(post)` / `normalize(post)` | Normalized posterior measure over unobserved latents |
| `posterior_measure(post)` | Unnormalized posterior measure retaining exact marginal-likelihood evidence |
| `marginal_posterior(post, :p)` | Exact marginal posterior of a single latent site or nested path (e.g. `Beta(9.0, 6.0)`) |
| `posterior_predictive(post; kwargs...)` | Posterior predictive measure over replicated data $y_{\text{rep}}$ (or `(; θ, y_rep)` with `joint = true`) |
| `log_evidence(post)` / `massof(post)` | Exact log marginal likelihood and total mass (including `Inf` for improper measures) |
| `normalize_and_mass(post)` | Factor `post` into `(normalized_posterior(post), massof(post))` |
| `compile_logdensity(post)` / `recondition(cld, obs)` | Multi-stage `0`-byte sufficient-statistic log-density evaluator |
| `logdensity_rel(μ, ν, x)` | Compile-time simplified Radon–Nikodym relative log-density $\log \frac{d\mu}{d\nu}(x)$ (`0` bytes allocated) |

## Continuous-Time PDMPs & Gradient-Based Samplers

Loading `ZigZagBoomerang` and `ForwardDiff` activates `TildeZigZagBoomerangExt` and [`pdmp_functions`](@ref)`(post)`, providing zero-allocation unconstrained log-densities, gradients `∇neglogp!`, directional derivatives `dneglogp`, and single-coordinate partials `∂neglogp(x, i)` for Bouncy Particle, Sticky Zig-Zag, and sparse graphical Zig-Zag samplers.
