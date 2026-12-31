# # Eight schools
#
# Eight schools each tried a coaching program for the SAT and measured how much it helped. This
# example comes from Rubin (1981). Each estimate `y` has a known standard error `σ`, and the errors
# are large:

using Tilde
using Random: Xoshiro
using Statistics: mean, median, quantile
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
σ = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

# Did coaching really help 28 points at the first school, and hurt at the third? We could take each
# estimate at face value, or decide the program works the same everywhere and use one average. A
# hierarchical model finds the right place in between, by learning how much schools differ.
#
# ## The model
#
# `μ` is the average effect, `τ` is how much schools vary, and `θ` holds the effect at each school:

schools = @model σ begin
    μ ~ Normal(0, 10)
    τ ~ HalfCauchy(5)
    z ~ Normal(0, 1)^length(σ)
    θ = μ .+ τ .* z
    y ~ For(eachindex(σ)) do j
        Normal(θ[j], σ[j])
    end
    return y
end

post = schools(σ) | (; y)
draws = sample(Xoshiro(1), post, 4_000);

# Drawing `z` and scaling it is the same as drawing each `θ[j]` from `Normal(μ, τ)`. It's easier to
# sample, though. When `τ` is near 0 the effects are squeezed together, and working with `z` keeps
# that from slowing the sampler down.
#
# ## Pulling the estimates together

θ = stack(d.μ .+ d.τ .* d.z for d in draws)
[round(median(θj); digits = 1) for θj in eachrow(θ)]

#-

let #hide
    fig = Figure(size = (720, 380)) #hide
    ax = Axis(fig[1, 1]; xlabel = "points gained from coaching", ylabel = "school", yticks = (1:8, string.('A':'H')), yreversed = true, ygridvisible = false) #hide
    q(p) = [quantile(θ[j, :], p) for j in 1:8] #hide
    vlines!(ax, [median(d.μ for d in draws)]; color = GRAY, linestyle = :dash, linewidth = 1.5, label = "average effect") #hide
    rangebars!(ax, (1:8) .- 0.16, y .- 1.645 .* σ, y .+ 1.645 .* σ; direction = :x, color = ORANGE, linewidth = 2.5) #hide
    scatter!(ax, y, (1:8) .- 0.16; color = ORANGE, label = "each school alone") #hide
    rangebars!(ax, (1:8) .+ 0.16, q(0.05), q(0.95); direction = :x, color = BLUE, linewidth = 2.5) #hide
    scatter!(ax, q(0.5), (1:8) .+ 0.16; color = BLUE, label = "all schools together") #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide

# Bars cover 90%. School A's estimate drops from 28 to about 8, because the other seven schools make
# an effect that large hard to believe. Every interval gets narrower too, since each school now
# learns from the rest.

@assert 7.3 < median(θ[1, :]) < 8.3 #hide
@assert all(quantile(θ[j, :], 0.95) - quantile(θ[j, :], 0.05) < 2 * 1.645 * σ[j] for j in 1:8) #hide

# ## Is 28 surprising?
#
# School A still looks unusual. If the model is right, how often would the best of eight schools
# score 28 or more?

prob_of(yrep -> maximum(yrep) >= 28, predictive(post, draws); rng = Xoshiro(2))

#-

@assert 0.2 < prob_of(yrep -> maximum(yrep) >= 28, predictive(post, draws); rng = Xoshiro(2)) < 0.6 #hide

# Often. With errors this large, somebody is likely to get lucky.
