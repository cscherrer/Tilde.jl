# # Getting started
#
# ## Installation
#
# Tilde needs Julia 1.14, which is a release candidate for now. With
# [juliaup](https://github.com/JuliaLang/juliaup), `juliaup add rc` installs it and `julia +rc`
# starts it. Then add Tilde from GitHub:
#
# ```julia
# using Pkg
# Pkg.add(url = "https://github.com/cscherrer/Tilde.jl")
# ```
#
# Leave out the `url` and you get version 0.2 from 2022, which doesn't work on Julia 1.14.
#
# ## Write a model
#
# Suppose we want to fit a line to some data. In a model, `~` says how a variable is distributed:

using Tilde
using Random: Xoshiro
using Statistics: mean
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

line = @model x begin
    α ~ Normal(0, 5)
    β ~ Normal(0, 5)
    σ ~ Exponential(1)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end;

# `For` gives `y` one element for each element of `x`. The model takes `x` as an argument, so it
# doesn't depend on any particular data.
#
# Give it an `x` and you can draw from it. `rand` returns every variable, and `predict` returns only
# what the model returns:

rand(Xoshiro(1), line([1.0, 2.0, 3.0]))

#-

predict(Xoshiro(1), line([1.0, 2.0, 3.0]))

# ## Condition on data
#
# Use `|` to say what you observed:

x = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
y = [2.1, 2.4, 3.6, 3.7, 4.9, 4.8, 6.1, 6.3]

post = line(x) | (; y);

# [`sample`](@ref) draws from the posterior. Each draw is a `NamedTuple`:

draws = sample(Xoshiro(1), post, 2_000)
draws[1]

# So summaries are ordinary Julia:

mean(d.β for d in draws)

# ## Predict something new
#
# [`predictive`](@ref) gives the distribution of new data. Pass new arguments to predict somewhere
# else, here at `x = 5` and `x = 6`:

new_y = predictive(post, draws; x = [5.0, 6.0])
mean(rand(Xoshiro(2), new_y, 2_000))

#-

let #hide
    xs = range(0, 6.5; length = 80) #hide
    fig = Figure(size = (720, 340)) #hide
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "y") #hide
    band_and_median!(ax, xs, [d.α .+ d.β .* xs for d in draws]; color = BLUE, label = "fitted line, 90% band") #hide
    preds = rand(Xoshiro(3), new_y, 2_000) #hide
    for (j, xj) in enumerate([5.0, 6.0]) #hide
        lo, hi = quantile([p[j] for p in preds], [0.05, 0.95]) #hide
        rangebars!(ax, [xj], [lo], [hi]; color = ORANGE, linewidth = 2.5, whiskerwidth = 9, label = "new y, 90% interval") #hide
    end #hide
    scatter!(ax, x, y; color = INK, label = "data") #hide
    legend_below!(fig, ax; unique = true) #hide
    fig #hide
end #hide

# ## Exact answers
#
# Some models don't need sampling. When Tilde can solve one, [`marginal`](@ref) returns the
# distribution itself:

coin = @model n begin
    p ~ Beta(2, 2)
    heads ~ Binomial(n, p)
    return heads
end

marginal(coin(10) | (heads = 7,), :p)

# See [Exact answers](exact-answers.md) for what it can solve.
#
# ## Bring your own sampler
#
# A conditioned model is also a log density:

θ = (α = 1.5, β = 1.2, σ = 0.3)
logdensityof(post, θ)

# If you need to evaluate it many times, compile it first. The compiled version summarizes the data
# once, so evaluating it takes the same time however much data there is:

ℓ = compile_logdensity(post)
ℓ(θ)

# [Fast log densities](fast-log-densities.md) shows how this works.
#
# ## What you can ask
#
# | Write                       | Get                                           |
# |:----------------------------|:----------------------------------------------|
# | `rand(m(x))`                | one draw of every variable                    |
# | `predict(m(x))`             | one draw of the return value                  |
# | `post = m(x) \| (; y)`      | the model, given data                         |
# | `sample(post, n)`           | `n` draws from the posterior                  |
# | `marginal(post, :p)`        | the distribution of one variable              |
# | `predictive(post; x = new)` | the distribution of new data                  |
# | `log_evidence(post)`        | the log probability of the data               |
# | `logdensityof(post, θ)`     | the log density at `θ`                        |
# | `compile_logdensity(post)`  | a fast version of that log density            |
#
# Next, [Writing models](writing-models.md) covers what can go inside `@model`.
