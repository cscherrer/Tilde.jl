```@meta
CurrentModule = Tilde
```

# Getting Started

## Installation

Tilde needs Julia 1.14, which is a release candidate for now. With [juliaup](https://github.com/JuliaLang/juliaup), run `juliaup add rc`, start `julia +rc`, and install Tilde from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/cscherrer/Tilde.jl")
```

`Pkg.add("Tilde")` installs the 2022 release, which is very different and doesn't load on Julia 1.14.

## Defining and Evaluating Models

A Tilde `@model` defines a parameterized family of measures. Applying a `Model` to arguments constructs a `ModelClosure` (itself a `MeasureBase.AbstractMeasure`), and conditioning with `|` constructs a `ModelPosterior`:

```julia
using Tilde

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
| `return_measure(cm)` / `trace_measure(cm)` | First-class measure of the model's `return` value or latent trace (`ModelClosure` or `ModelPosterior`) |
| `marginal(μ, sites...)` | Marginal over one or more sites/coordinates of any measure (`ModelClosure`, `ModelPosterior`, circuit, or product measure) |
| `predictive(x, ...)` | Simulator `Model` (`predictive(m, :p)`), prior predictive measure (`predictive(mc)`), or posterior predictive measure (`predictive(post; kwargs...)`) |
| `normalize(μ)` | Normalize a conditioned model `post` (or weighted measure) into a probability measure |
| `log_evidence(μ)` / `massof(μ)` | Exact log marginal likelihood and total mass (including `Inf` for improper measures) |
| `normalize_and_mass(μ)` | Factor `μ` into `(normalize(μ), massof(μ))` |
| `compile_logdensity(post)` / `recondition(cld, obs)` | Multi-stage `0`-byte sufficient-statistic log-density evaluator |
| `logdensity_rel(μ, ν, x)` | Compile-time simplified Radon–Nikodym relative log-density $\log \frac{d\mu}{d\nu}(x)$ (`0` bytes allocated) |

## Continuous-Time PDMPs & Gradient-Based Samplers

Loading `ZigZagBoomerang` and `ForwardDiff` activates `TildeZigZagBoomerangExt` and [`pdmp_functions`](@ref)`(post)`, providing zero-allocation unconstrained log-densities, gradients `∇neglogp!`, directional derivatives `dneglogp`, and single-coordinate partials `∂neglogp(x, i)` for Bouncy Particle, Sticky Zig-Zag, and sparse graphical Zig-Zag samplers.
