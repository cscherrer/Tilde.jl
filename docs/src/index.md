# Tilde

Tilde is a probabilistic programming language in Julia. Models are first-class values: you can
sample them, condition them, take their marginals, or pass them to other models. Tilde finds exact
answers where it can, and compiles log densities with e-graphs, using
[Metatheory.jl](https://github.com/JuliaSymbolics/Metatheory.jl).

Here is a coin with an unknown bias `p`, flipped `n` times:

```@example home
using Tilde

coin = @model n begin
    p ~ Beta(2, 2)
    heads ~ Binomial(n, p)
    return heads
end
nothing # hide
```

Say 7 of 10 flips come up heads. Condition on that with `|`, and ask about the bias:

```@example home
post = coin(10) | (heads = 7,)
marginal(post, :p)
```

Or ask about the next 5 flips:

```@example home
predictive(post; n = 5)
```

Neither answer used sampling. Tilde worked out both distributions from the model.

Models can also take other models as arguments. This one adds measurement error to anything:

```@example home
measure = @model (signal, σ) begin
    x ~ signal
    y ~ Normal(x, σ)
    return y
end

twice = measure(measure(Normal(0.0, 1.0), 0.4), 0.5)
return_measure(twice)
```

When there is no exact answer, [`sample`](@ref) draws from the posterior, and
[`compile_logdensity`](@ref) gives you a fast log density for a sampler of your own.

## Where to go next

**Start with** [Getting started](tutorials/getting-started.md), which fits a line to some data. Then
[Writing models](tutorials/writing-models.md) covers what you can put inside `@model`.

**To see whole analyses**, with data, plots, and model checking:

- [Robust regression](tutorials/robust-regression.md): two bad readings, and a model that shrugs them off
- [Logistic regression](tutorials/logistic-regression.md): what the Challenger data said about a cold launch
- [Eight schools](tutorials/eight-schools.md): how much should eight noisy estimates share?
- [Change points](tutorials/change-points.md): finding the year that coal mining got safer

**To build models from parts**, read [Composing models](composing.md). It leads to pages on
[models inside models](tutorials/models-inside-models.md),
[measurement models](tutorials/measurement-models.md),
[random functions and distributions](tutorials/random-functions.md),
[changing a model](tutorials/changing-a-model.md), and
[sequences and time](tutorials/sequences-and-time.md).

**For exact results and speed:**

- [Exact answers](tutorials/exact-answers.md): marginals, evidence, and integrating variables out
- [Fast log densities](tutorials/fast-log-densities.md): a million data points in a few nanoseconds
- [Importance sampling](tutorials/importance-sampling.md): cancel what two models share
- [Finding the variables that matter](tutorials/sparse-regression.md): coefficients that are exactly zero
- [Sampling without all the data](tutorials/subsampling.md): correct posteriors from 500 rows at a time

[How Tilde works](how-it-works.md) follows a model through the compiler, and the
[API reference](api.md) lists every function.
