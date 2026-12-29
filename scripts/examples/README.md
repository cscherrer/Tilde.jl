# Tilde examples

Self-contained runnable examples exercising Tilde with MeasureTheory 0.20,
Pathfinder, and ZigZagBoomerang on Julia 1.14. Each file defines a function and
calls it at the bottom so it can be `include`d interactively from the REPL.

Run from the repo root using the `benchmarks/` environment:

```sh
julia +rc --project=benchmarks scripts/examples/radon_bps.jl
julia +rc --project=benchmarks scripts/examples/sticky_zigzag_lr.jl
julia +rc --project=benchmarks scripts/examples/ar1_zigzag.jl
julia +rc --project=benchmarks scripts/examples/composable_horseshoe.jl
```

| Script | Model & inference exercised |
|---|---|
| `radon_bps.jl` | 175D hierarchical non-centered Radon regression (`radon.csv`, 85 counties, 919 homes; `HalfNormal`, `Normal()^85`), zero-alloc `pdmp_functions` + Pathfinder + `BouncyParticle`, checked against closed-form 5D Rao-Blackwellized marginal posterior. |
| `sticky_zigzag_lr.jl` | Moritz Schauer's Sticky Zig-Zag sparse logistic regression (Discourse 87681; `d = 23`, 3 active features), zero-alloc `F.∂neglogp` + Pathfinder diagonal precision + `stickyzz` spike-and-slab variable selection. |
| `ar1_zigzag.jl` | Latent Gaussian AR(1) state-space smoothing (`T = 50`) with array-argument latent sites and sparse tridiagonal `ZigZag` (`spdmp`), checked against exact `SymTridiagonal` Kalman smoother mean and marginal SDs. |
| `composable_horseshoe.jl` | Higher-order composable `@model (coef_prior, X)` comparing `horseshoe_prior` (`HalfCauchy`) vs `ridge_prior` submodels (`return` values, `rand(m^4)` batching, Pathfinder, `predict`). |
