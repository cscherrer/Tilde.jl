# # Logistic regression
#
# On the morning of January 28, 1986, it was 31°F at the launch pad. The space shuttle *Challenger*
# broke apart 73 seconds after launch, when rubber O-rings failed to seal a joint in the cold.
#
# There had been 23 earlier flights with O-ring data. What did they say about launching at 31°F?

using Tilde
using Random: Xoshiro
using Statistics: mean, quantile
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

temperature = [53, 57, 58, 63, 66, 67, 67, 67, 68, 69, 70, 70,
               70, 70, 72, 73, 75, 75, 76, 76, 78, 79, 81]
damaged = Bool[1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
               1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0];

# `damaged` says whether any O-ring showed damage. The coldest of these flights was at 53°F.
#
# ## The model
#
# Each flight is a coin flip, and the log odds of damage change linearly with temperature. Measuring
# temperature from 70°F in steps of 10 degrees makes the priors easier to choose:

scaled(t) = (t - 70) / 10

oring = @model z begin
    α ~ Normal(0, 2)
    β ~ Normal(0, 3)
    y ~ For(z) do zi
        Bernoulli(logitp = α + β * zi)
    end
    return y
end

post = oring(scaled.(temperature)) | (y = damaged,)
draws = sample(Xoshiro(1), post, 4_000);

# How sure are we that cold makes damage more likely? Count the draws where the slope is negative:

mean(d.β < 0 for d in draws)

#-

@assert mean(d.β < 0 for d in draws) > 0.98 #hide

# ## Launching at 31°F
#
# Each draw gives one possible curve, so apply the same calculation to all of them:

risk(d, t) = 1 / (1 + exp(-(d.α + d.β * scaled(t))))

quantile([risk(d, 31) for d in draws], [0.05, 0.5, 0.95])

#-

@assert quantile([risk(d, 31) for d in draws], 0.05) > 0.9 #hide

# Compare that with a mild day, at 75°F:

quantile([risk(d, 75) for d in draws], [0.05, 0.5, 0.95])

#-

let #hide
    ts = range(28, 84; length = 150) #hide
    fig = Figure(size = (720, 380)) #hide
    ax = Axis(fig[1, 1]; xlabel = "temperature at launch (°F)", ylabel = "probability of damage") #hide
    band_and_median!(ax, ts, [risk.(Ref(d), ts) for d in draws]; color = BLUE, label = "posterior, 90% band") #hide
    vlines!(ax, [31]; color = GRAY, linestyle = :dash, linewidth = 1.5) #hide
    text!(ax, 31.8, 0.12; text = "launch day, 31°F", color = "#555555", fontsize = 14) #hide
    count_at = Dict{Tuple{Int,Bool},Int}() #hide
    offsets = [(count_at[(t, d)] = get(count_at, (t, d), 0) + 1) for (t, d) in zip(temperature, damaged)] #hide
    ys = [d ? 1.0 - 0.035 * (k - 1) : 0.0 + 0.035 * (k - 1) for (d, k) in zip(damaged, offsets)] #hide
    scatter!(ax, temperature, ys; color = INK, label = "earlier flights") #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide

# The model has to extrapolate 22 degrees below the coldest flight it has seen, which is a lot to ask
# of a straight line. Still, 95% of the posterior puts the risk at 31°F above 90%.
#
# ## Check the model
#
# Does it reproduce what we did see? Simulate the 23 flights many times over, and count the damaged
# ones below 65°F. In the real data, all 4 were damaged:

cold = temperature .< 65
yrep = rand(Xoshiro(2), predictive(post, draws), 4_000)

mean(count(y[cold]) == 4 for y in yrep)

# That happens often enough that the data is no surprise.
