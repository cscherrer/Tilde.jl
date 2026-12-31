# # Messy measurements
#
# Real data gets rounded, cut off, mistyped, and lost. Tilde has a function for each of these. They
# all take a distribution and return a distribution, so you can chain them in the order that things
# happen.

using Tilde
using Random: Xoshiro
using Statistics: mean, quantile
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

# ## A bathroom scale
#
# This scale has a standard error of 2 kg. One reading in 20 is garbage. The display shows whole
# numbers, stops at 100, and sometimes nobody writes the number down:

scale(weight) = Normal(weight, 2) |>
    contaminate(Normal(weight, 40), 0.05) |>
    round_to(1) |>
    censor(0, 100) |>
    missing_at_random(0.1)

rand(Xoshiro(2), scale(97)^12)

# The result has a probability for everything that can happen. The chance of no reading at all:

exp(logdensityof(scale(97), missing))

# The chance of seeing the maximum, 100, for somebody who weighs 97 kg:

exp(logdensityof(scale(97), 100))

# A scale that shows whole numbers can't show 97.5:

exp(logdensityof(scale(97), 97.5))

# These add up to 1, as they should:

sum(exp(logdensityof(scale(97), y)) for y in [missing; 0:100])

#-

@assert sum(exp(logdensityof(scale(97), y)) for y in [missing; 0:100]) ≈ 1 #hide

# ## Finding the weight
#
# Somebody steps on the scale eight times:

readings = [99, 100, missing, 98, 100, 12, 100, 100];

# How much do they weigh? Put the scale in a model:

weighing = @model n begin
    weight ~ Normal(75, 20)
    y ~ scale(weight)^n
end

draws = sample(Xoshiro(1), weighing(8) | (y = readings,), 4_000)
quantile([d.weight for d in draws], [0.05, 0.5, 0.95])

# The model knows that 100 means "100 or more", and that 12 was a glitch. An average of the numbers
# knows neither:

mean(skipmissing(readings))

#-

@assert 98.5 < quantile([d.weight for d in draws], 0.5) < 102 #hide

# ## Censored or truncated?
#
# These are easy to mix up. With [`censor`](@ref), a value past the limit is recorded as the limit.
# With [`truncated`](@ref), it's never recorded.

censored = censor(Normal(0, 1), -1, 1)
cut_off = truncated(Normal(0, 1), -1, 1);

# So a censored distribution has a lump of probability at each limit:

exp(logdensityof(censored, 1.0))

let #hide
    xs = range(-1, 1; length = 200) #hide
    all_xs = range(-3, 3; length = 300) #hide
    fig = Figure(size = (720, 330)) #hide
    ax1 = Axis(fig[1, 1]; title = "censored", ylabel = "density") #hide
    ax2 = Axis(fig[1, 2]; title = "truncated") #hide
    for ax in (ax1, ax2) #hide
        lines!(ax, all_xs, density(Normal(0, 1), all_xs); color = GRAY, linestyle = :dash, linewidth = 1.5, label = "before") #hide
    end #hide
    lines!(ax1, xs, [exp(logdensityof(Normal(0, 1), x)) for x in xs]; color = BLUE, label = "after") #hide
    lump = exp(logdensityof(censored, 1.0)) #hide
    stem!(ax1, [-1.0, 1.0], [lump, lump]; color = BLUE, stemcolor = BLUE, trunkwidth = 0, stemwidth = 3, markersize = 12) #hide
    text!(ax1, 1.15, 0.29; text = "each spike has\nprobability 0.16", fontsize = 13, align = (:left, :center), color = "#555555") #hide
    lines!(ax2, xs, density(cut_off, xs); color = BLUE, label = "after") #hide
    linkyaxes!(ax1, ax2); hideydecorations!(ax2; grid = false) #hide
    legend_below!(fig, ax2; col = 1:2) #hide
    fig #hide
end #hide

# ## Too many zeros
#
# Here are the fish caught by 24 groups of visitors at a lake:

caught = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 2, 5, 3, 4, 3, 5, 2, 4, 0, 0, 4, 3];

# Try a Poisson model:

poisson = @model n begin
    λ ~ Exponential(3)
    y ~ Poisson(λ)^n
    return y
end

post = poisson(24) | (y = caught,)
sampled = sample(Xoshiro(1), post, 4_000);

# Half of the groups caught nothing. How often would this model give that many zeros?

zeros_in(y) = count(==(0), y)

prob_of(y -> zeros_in(y) >= zeros_in(caught), predictive(post, sampled); rng = Xoshiro(2))

#-

@assert prob_of(y -> zeros_in(y) >= zeros_in(caught), predictive(post, sampled); rng = Xoshiro(2)) < 0.02 #hide

# Almost never. Maybe some groups weren't fishing. [`zero_inflate`](@ref) adds that possibility, with
# an unknown chance `p`:

some_not_fishing = @model n begin
    λ ~ Exponential(3)
    p ~ Beta(1, 1)
    y ~ zero_inflate(Poisson(λ), p)^n
    return y
end

post = some_not_fishing(24) | (y = caught,)
sampled = sample(Xoshiro(1), post, 4_000)

prob_of(y -> zeros_in(y) >= zeros_in(caught), predictive(post, sampled); rng = Xoshiro(2))

# That fits. It also changes what we'd say about the groups that did fish. They caught about this many
# on average, nearly twice the overall average:

mean(d.λ for d in sampled)

#-

@assert 3 < mean(d.λ for d in sampled) < 3.7 && 0.3 < prob_of(y -> zeros_in(y) >= zeros_in(caught), predictive(post, sampled); rng = Xoshiro(2)) < 0.8 #hide
nothing #hide
