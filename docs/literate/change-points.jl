# # Change points
#
# Here is the number of coal-mining disasters in the UK for each year from 1851 to 1962. At some
# point mines got safer. When?

using Tilde
using Random: Xoshiro
using Statistics: mean, quantile
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

years = 1851:1962
disasters = [
    4, 5, 4, 1, 0, 4, 3, 4, 0, 6, 3, 3, 4, 0, 2, 6, 3, 3, 5, 4, 5, 3, 1, 4, 4, 1, 5, 5,
    3, 4, 2, 5, 2, 2, 3, 4, 2, 1, 3, 2, 2, 1, 1, 1, 1, 3, 0, 0, 1, 0, 1, 1, 0, 0, 3, 1,
    0, 3, 2, 2, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0, 1, 1, 0, 2, 3, 3, 1, 1,
    2, 1, 1, 1, 1, 2, 4, 2, 0, 0, 0, 1, 4, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1,
];

# ## The model
#
# There is one rate of disasters early on and another later, and the switch could come in any year.
# `switch` is a whole number, and it goes in the model like anything else:

coal = @model n begin
    switch ~ Categorical(fill(1 / n, n))
    early ~ Exponential(1)
    late ~ Exponential(1)
    y ~ For(1:n) do t
        Poisson(t <= switch ? early : late)
    end
    return y
end

post = coal(length(disasters)) | (y = disasters,)
draws = sample(Xoshiro(1), post, 2_000);

# Samplers that rely on gradients can't handle a discrete variable, so you'd have to sum over it by
# hand first. [`sample`](@ref) draws `switch` directly.
#
# ## When did it change?

quantile([years[d.switch] for d in draws], [0.05, 0.5, 0.95])

# The rate fell by about 70%:

(early = mean(d.early for d in draws), late = mean(d.late for d in draws))

#-

@assert 0.25 < mean(d.late for d in draws) / mean(d.early for d in draws) < 0.36 #hide

# Each draw has one sudden change. Averaging over all of them gives the rate for each year, and it
# falls gradually, because we aren't sure which year it was:

rate = [mean(t <= d.switch ? d.early : d.late for d in draws) for t in eachindex(years)];

let #hide
    fig = Figure(size = (720, 420)) #hide
    ax = Axis(fig[1, 1]; ylabel = "disasters in a year") #hide
    barplot!(ax, years, disasters; color = "#c9c9c9", strokewidth = 0, gap = 0.25, label = "data") #hide
    lines!(ax, years, rate; color = BLUE, linewidth = 2.6, label = "average rate") #hide
    axislegend(ax; position = :rt) #hide
    ax2 = Axis(fig[2, 1]; xlabel = "year", ylabel = "P(last early year)") #hide
    barplot!(ax2, years, [mean(d.switch == t for d in draws) for t in eachindex(years)]; color = BLUE, strokewidth = 0, gap = 0.15) #hide
    linkxaxes!(ax, ax2); hidexdecorations!(ax; grid = false); rowsize!(fig.layout, 2, Relative(0.35)) #hide
    fig #hide
end #hide

# ## Check the model
#
# Two constant rates is a crude story. Does it leave anything out? One thing to check is the longest
# run of years without a disaster:

function longest_calm(y)
    best = run = 0
    for yt in y
        run = yt == 0 ? run + 1 : 0
        best = max(best, run)
    end
    return best
end
longest_calm(disasters)

#-

at_least_as_calm(yrep) = longest_calm(yrep) >= longest_calm(disasters)
prob_of(at_least_as_calm, predictive(post, draws); rng = Xoshiro(2))

# The model produces runs that long quite often, so on this measure it's good enough.
