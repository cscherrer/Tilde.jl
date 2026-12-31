# Tilde

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://cscherrer.github.io/Tilde.jl/dev/)
[![Build Status](https://github.com/cscherrer/Tilde.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/cscherrer/Tilde.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/cscherrer/Tilde.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/cscherrer/Tilde.jl)

Tilde is a probabilistic programming language in Julia. Models are first-class values: you can sample them, condition them, take their marginals, or pass them to other models. Tilde finds exact answers where it can, and compiles log densities with e-graphs, using [Metatheory.jl](https://github.com/JuliaSymbolics/Metatheory.jl).

It builds on [MeasureTheory.jl](https://github.com/JuliaMath/MeasureTheory.jl) and [MeasureBase.jl](https://github.com/JuliaMath/MeasureBase.jl), and is the successor to [Soss.jl](https://github.com/cscherrer/Soss.jl). It is under active development, and the API may change.

## Installation

Tilde needs Julia 1.14, which is a release candidate for now. With [juliaup](https://github.com/JuliaLang/juliaup), run `juliaup add rc`, start `julia +rc`, and install Tilde from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/cscherrer/Tilde.jl")
```

`Pkg.add("Tilde")` installs the 2022 release, which is very different and doesn't load on Julia 1.14.

## Sampling and conditioning

```julia
using Tilde

coin = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
    return k
end

m = coin(2, 3, 10)
rand(m)                          # a draw of every variable, such as (p = 0.504, k = 6)
predict(m)                       # a draw of the return value, such as 2
marginal(m, :k)                  # BetaBinomial(n = 10, α = 2, β = 3)

post = m | (k = 7,)              # condition on data
marginal(post, :p)               # Beta(α = 9, β = 6)
log_evidence(post)               # -2.5267
predictive(post)                 # BetaBinomial(n = 10, α = 9, β = 6)
logdensityof(post, (p = 0.6,))   # -1.3957
```

## Fitting a model to data

```julia
line = @model x begin
    α ~ Normal(0, 5)
    β ~ Normal(0, 5)
    σ ~ Exponential(1)
    for i in eachindex(x)
        y[i] ~ Normal(α + β * x[i], σ)
    end
end

x = randn(10_000)
y = 1 .+ 2 .* x .+ 0.5 .* randn(10_000)
post = line(x) | (; y)

draws = sample(post, 1000)       # a Vector of (α = …, β = …, σ = …)
```

`compile_logdensity` reduces the data to sufficient statistics where it can. Here, that takes each evaluation from about 64 μs to 6 ns:

```julia
ℓ = compile_logdensity(post)
ℓ((α = 1.0, β = 2.0, σ = 0.5))   # same as logdensityof(post, (α = 1.0, β = 2.0, σ = 0.5))
```

## Models inside models

A model can take another model as an argument, and Tilde simplifies the result:

```julia
noisy = @model prior begin
    μ ~ prior
    y ~ Normal(μ, 1.0)
    return y
end

return_measure(noisy(Normal(0.0, 1.0)))         # Normal(μ = 0.0, σ = 1.41421)
return_measure(noisy(noisy(Normal(0.0, 1.0))))  # Normal(μ = 0.0, σ = 1.73205)
```

## Learn more

- [Getting started](https://cscherrer.github.io/Tilde.jl/dev/getting-started/)
- [Complete analyses](https://cscherrer.github.io/Tilde.jl/dev/#Standard-Walkthroughs), from linear regression to change-point detection
- [Closure under composition](https://cscherrer.github.io/Tilde.jl/dev/composability/): how models combine, and what you can do with the result
- [How the compiler works](https://cscherrer.github.io/Tilde.jl/dev/compiler-ir/)
- [Introducing Tilde](https://informativeprior.com/blog/2022/03-21-tilde/), a 2022 post on the original design; much of the implementation has changed since
