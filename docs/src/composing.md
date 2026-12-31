# Composing models

In most programming languages, you build big things from small ones. A function can take a function,
return a function, or be wrapped in another function, and the result is still just a function.

Models work the same way in Tilde. Anything you do to a model gives you another model, or a
distribution. You can sample it, condition it, or use it inside something else.

```@example composing
using Tilde

sensor = @model (signal, σ) begin
    x ~ signal
    y ~ Normal(x, σ)
    return y
end

rough = round_to(sensor(Normal(20.0, 2.0), 0.5), 1.0)
logdensityof(rough, 21.0)
```

Here a model takes a distribution as its argument, and a function takes that model and returns a
version that rounds its output. The probability of reading 21 is exact.

## The same ideas, with probability

| In a program | In a model | Read more |
|:--|:--|:--|
| Pass a function to a function | Pass a distribution or a model to a model | [Models inside models](tutorials/models-inside-models.md) |
| Wrap a function to change its output | [`contaminate`](@ref), [`round_to`](@ref), [`censor`](@ref) | [Measurement models](tutorials/measurement-models.md) |
| Return a function | A random line, curve, or coin | [Random functions](tutorials/random-functions.md) |
| Refactor a function | [`prior`](@ref), [`predictive`](@ref), [`intervene`](@ref) | [Changing a model](tutorials/changing-a-model.md) |
| `foldl` and `accumulate` | Learn from one observation at a time | [Sequences and time](tutorials/sequences-and-time.md) |
| Precompute what doesn't change | [`collapse`](@ref), [`compile_logdensity`](@ref) | [Exact answers](tutorials/exact-answers.md), [Fast log densities](tutorials/fast-log-densities.md) |

You can read these in any order.

## Does it cost anything?

Usually not. Tilde inlines models into each other before it compiles them, much as a compiler does for
small functions. A regression made of three models compiles to the same few sums as one written by hand.
[Fast log densities](tutorials/fast-log-densities.md) has the measurements.
