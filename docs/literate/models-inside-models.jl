# # Models inside models
#
# A model can use another model anywhere it could use a distribution. So you can build small models,
# test them on their own, and put them together.

using Tilde
using Random: Xoshiro
using Statistics: mean, quantile
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

# ## Models as arguments
#
# This model measures something with a noisy sensor. It doesn't say what's being measured or how the
# sensor works. Those are arguments:

reading = @model (truth, sensor) begin
    x ~ truth
    y ~ sensor(x)
    return y
end

once = reading(Normal(0, 1), x -> Normal(x, 0.5));

# `once` is a distribution over readings, so it can be the `truth` for another sensor. This one reads
# the first one's display:

twice = reading(once, y -> Normal(y, 0.4));

# Tilde works through both layers and finds the distribution of the final reading:

return_measure(twice)

# Suppose the second sensor shows 1.2. What was the original value? It's the `x` inside the inner
# model, which is itself called `x` in the outer one:

marginal(twice | (y = 1.2,), (:x, :x))

# The truth doesn't have to be a bell curve. Suppose there are two kinds of part, and you can't tell which
# one you have:

two_kinds = mixture([0.5, 0.5], [Normal(-1.0, 0.3), Normal(1.0, 0.3)])
blurry = reading(two_kinds, x -> Normal(x, 0.8));

# After a reading of 0.4, how likely is it to be the second kind?

parts = sample(Xoshiro(1), blurry | (y = 0.4,), 10_000)
round(mean(d.x > 0 for d in parts); digits = 2)

#-

@assert abs(mean(d.x > 0 for d in parts) - 0.75) < 0.03 #hide

# ## One likelihood, many priors
#
# Here's a regression that takes its parameters as arguments:

regression = @model (x, α, β, σ) begin
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end;

# [`parameterize`](@ref) supplies those arguments from anything that produces them. That could be a
# prior:

prior_params = @model begin
    α ~ Normal(0, 2)
    β ~ Normal(0, 2)
    σ ~ Exponential(1)
    return (; α, β, σ)
end

bayesian = parameterize(regression, prior_params)

# Or it could be a single point, if you already know the answer:

known = parameterize(regression, Dirac((α = 1.0, β = 2.0, σ = 0.5)));

# Nothing about `regression` had to change.
#
# ## When `x` is noisy too
#
# Ordinary regression assumes you know `x` exactly. If `x` was measured with error, the fitted slope
# comes out too shallow, and collecting more data won't fix it.
#
# Here's some data like that. The true slope is 2, and each `x` was measured with a standard error of
# 0.6:

rng = Xoshiro(3)
x_true = randn(rng, 40)
x_measured = x_true .+ 0.6 .* randn(rng, 40)
y = 1 .+ 2 .* x_true .+ 0.3 .* randn(rng, 40);

# First, the ordinary regression:

naive = sample(Xoshiro(1), bayesian(x_measured) | (; y), 4_000)
quantile([d.θ.β for d in naive], [0.05, 0.5, 0.95])

#-

@assert quantile([d.θ.β for d in naive], 0.95) < 2 #hide

# It's quite sure of the wrong answer. To fix that, put the measurement in the model.
# [`errors_in_variables`](@ref) comes with Tilde, and it's as short as the models above:

errors_in_variables

# Give it a distribution for the true `x`, a sensor, and the same regression as before:

model = errors_in_variables(
    xprior = Normal(0, 1)^40,
    measurement = x -> For(xi -> Normal(xi, 0.6), x),
    response = bayesian,
);

# We observed `xobs`, and the `y` inside the regression:

draws = sample(Xoshiro(1), model | (xobs = x_measured, y = (; y)), 4_000)
quantile([d.y.θ.β for d in draws], [0.05, 0.5, 0.95])

#-

@assert abs(quantile([d.y.θ.β for d in draws], 0.5) - 2) < 0.2 #hide

# Now the interval includes the true slope. It's also wider, as it should be, because we know less
# than the first model claimed.

let #hide
    xs = range(-2.6, 2.9; length = 100) #hide
    fig = Figure(size = (720, 420)) #hide
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "y") #hide
    errorbars!(ax, x_measured, y, fill(0.6, 40); direction = :x, color = "#c4c4c4", linewidth = 1.2) #hide
    scatter!(ax, x_measured, y; color = INK, label = "data") #hide
    band_and_median!(ax, xs, [d.θ.α .+ d.θ.β .* xs for d in naive]; color = ORANGE, label = "ordinary regression") #hide
    band_and_median!(ax, xs, [d.y.θ.α .+ d.y.θ.β .* xs for d in draws]; color = BLUE, label = "errors in variables") #hide
    lines!(ax, xs, 1 .+ 2 .* xs; color = GRAY, linestyle = :dash, linewidth = 1.8, label = "true line") #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide

# The horizontal bars show one standard error in each `x`.
#
# ## From a forecast to a decision
#
# A forecast is a distribution, so it can go into a model too. Yesterday 5 of 20 visitors bought a
# muffin. Tomorrow we expect 200 visitors. How many should we bake?

buyers = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
    return k
end

forecast = predictive(buyers(2, 6, 20) | (k = 5,); n = 200)

# A muffin costs 1 to bake and sells for 5:

stall = @model (demand, baked) begin
    d ~ demand
    sold = min(baked, d)
    return 5 * sold - baked
end

profit(demand, baked) = expectation(identity, return_measure(stall(demand, baked)));

# The best number is

best = argmax(n -> profit(forecast, n), 0:200)

# What if we just used the 25% from yesterday, as if we knew it exactly?

overconfident = argmax(n -> profit(Binomial(200, 0.25), n), 0:200)

#-

@assert best > overconfident #hide

# We'd bake too few. Running out costs more than throwing some away, so it pays to allow for a better
# day than yesterday. That only shows up if the uncertainty makes it all the way to the decision.
