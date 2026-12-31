# # Robust regression
#
# We're calibrating a sensor. It should respond in a straight line, but two of the readings were hit
# by voltage spikes. This page fits a line, finds out that the fit is bad, and fixes the model.

using Tilde
using Random: Xoshiro
using Statistics: mean, median
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

x = collect(range(-2.0, 2.0; length = 20))
y = 2.0 .+ 1.5 .* x .+ 0.2 .* randn(Xoshiro(10), 20)
y[17] += 6.5
y[19] += 7.0;

# The true line has slope 1.5, and the ordinary noise has standard deviation 0.2.
#
# ## A first model

line = @model x begin
    α ~ Normal(0, 5)
    β ~ Normal(0, 5)
    σ ~ Exponential(1)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end

post = line(x) | (; y)
draws = sample(Xoshiro(1), post, 2_000);

# The slope comes out too steep, and the noise ten times too large:

(β = mean(d.β for d in draws), σ = mean(d.σ for d in draws))

#-

@assert mean(d.β for d in draws) > 2 && 1.5 < mean(d.σ for d in draws) < 2.5 #hide

# ## Does the model describe the data?
#
# Suppose we didn't know the right answer. We can still ask the fitted model for new data sets, and
# see whether they look like the real one. [`predictive`](@ref) is the distribution of those data
# sets.
#
# What's odd about our data is the spikes. Most readings are close to their neighbors, and then one
# jumps. So compare the biggest jump with a typical one:

jumps(y) = abs.(diff(y))
spikiness(y) = maximum(jumps(y)) / median(jumps(y))

spikiness(y)

# How often does the model produce data as spiky as this? [`prob_of`](@ref) gives the probability:

prob_of(yrep -> spikiness(yrep) >= spikiness(y), predictive(post, draws); rng = Xoshiro(2))

#-

@assert prob_of(yrep -> spikiness(yrep) >= spikiness(y), predictive(post, draws); rng = Xoshiro(2)) < 0.005 #hide

# Practically never. This model can't explain what we saw.
#
# ## Allow for outliers
#
# A Student t distribution has heavier tails, so a wild reading doesn't surprise it as much. Change
# the likelihood, and let the data choose how heavy the tails are:

robust = @model x begin
    α ~ Normal(0, 5)
    β ~ Normal(0, 5)
    σ ~ Exponential(1)
    ν ~ Exponential(5)
    y ~ For(x) do xi
        StudentT(ν, α + β * xi, σ)
    end
    return y
end

robust_post = robust(x) | (; y)
robust_draws = sample(Xoshiro(1), robust_post, 2_000)

(β = mean(d.β for d in robust_draws), σ = mean(d.σ for d in robust_draws))

#-

@assert abs(mean(d.β for d in robust_draws) - 1.5) < 0.1 && mean(d.σ for d in robust_draws) < 0.4 #hide

# Now the slope is close to 1.5, and the spikes barely matter:

let #hide
    xs = range(-2.2, 2.2; length = 100) #hide
    curves(draws) = [d.α .+ d.β .* xs for d in draws] #hide
    fig = Figure(size = (720, 380)) #hide
    ax = Axis(fig[1, 1]; xlabel = "input voltage", ylabel = "reading") #hide
    band_and_median!(ax, xs, curves(draws); color = ORANGE, label = "Normal") #hide
    band_and_median!(ax, xs, curves(robust_draws); color = BLUE, label = "Student t") #hide
    lines!(ax, xs, 2.0 .+ 1.5 .* xs; color = GRAY, linestyle = :dash, linewidth = 1.5, label = "true line") #hide
    scatter!(ax, x, y; color = INK, label = "data") #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide

# The bands cover 90% of the posterior. The new model also passes the check that the first one
# failed:

new_data = predictive(robust_post, robust_draws)
prob_of(yrep -> spikiness(yrep) >= spikiness(y), new_data; rng = Xoshiro(2))

#-

@assert 0.05 < prob_of(yrep -> spikiness(yrep) >= spikiness(y), new_data; rng = Xoshiro(2)) < 0.5 #hide

# ## Predict
#
# To predict readings at new voltages, pass a new `x`:

new_y = predictive(robust_post, robust_draws; x = [-1.5, 0.0, 1.5])
yreps = stack(rand(Xoshiro(3), new_y, 2_000))
[median(yj) for yj in eachrow(yreps)]
