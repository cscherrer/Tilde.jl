```@meta
CurrentModule = Tilde
```

# Getting Started

## Defining and Evaluating Models

A Tilde `@model` defines a parameterized family of measures. Applying a `Model` to arguments constructs a `ModelClosure` (itself a `MeasureBase.AbstractMeasure` over its latent space), and conditioning with `|` constructs a `ModelPosterior`:

```julia
using Tilde
using LinearAlgebra: normalize

coin = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
    return p
end

mc = coin(2.0, 3.0, 10)          # ModelClosure
draw = rand(mc)                  # (p = ..., k = ...)
post = mc | (k = 7,)             # ModelPosterior conditioned on k = 7
ℓ = logdensityof(post, (p = 0.6,))
```

## Symbolic & Measure-Algebraic Queries

When a model lies in the algebraic measure fragment, Tilde lowers it to `MeasureTheory.Symbolic` (`model_semantics(m)`) and exposes exact measure-theoretic operations:

| Operation | Meaning |
|---|---|
| `model_semantics(m)` | Lower `@model` into `ModelSemantics(trace_measure, return_map, site_maps, ...)` |
| `return_measure(mc)` | Pushforward measure of the model's `return` value (collapsing internal latents by default) |
| `marginal_measure(mc, :k)` | Exact marginal distribution of site `:k` (e.g. `BetaBinomial(10, 2.0, 3.0)`) |
| `posterior_measure(post)` | Unnormalized posterior measure retaining exact marginal-likelihood evidence |
| `normalized_posterior(post)` / `normalize(post)` | Normalized posterior measure (`rand(normalize(post))` draws exact posterior samples) |
| `log_evidence(post)` / `massof(post)` | Exact log marginal likelihood and total mass (including `Inf` for improper measures) |
| `normalize_and_mass(post)` | Tuple `(normalized_posterior(post), massof(post))` |
| `logdensity_rel(μ, ν, x)` | Compile-time simplified relative log-density $\log \frac{d\mu}{d\nu}(x)$ (`0` bytes allocated) |

## Continuous-Time PDMPs & Gradient-Based Samplers

Loading `ZigZagBoomerang` and `ForwardDiff` activates the `TildeZigZagBoomerangExt` extension and `pdmp_functions(post)`, providing zero-allocation unconstrained log-densities, gradients `∇neglogp!`, directional derivatives `dneglogp`, and single-coordinate partials `∂neglogp(x, i)` for Bouncy Particle, Sticky Zig-Zag, and sparse graphical Zig-Zag samplers.
