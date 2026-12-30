# # Importance Sampling via Radon–Nikodym Derivatives
#
# Importance sampling is fundamentally an application of the Radon–Nikodym
# derivative: to estimate expectations under a target measure $\mu$ using draws
# from a proposal measure $\nu$ ($\mu \ll \nu$), each draw $x_i \sim \nu$ carries
# log-weight
#
# $$\log w(x_i) = \log \frac{d\mu}{d\nu}(x_i) = \text{logdensity\_rel}(\mu, \nu, x_i).$$
#
# Computing $\log p_\mu(x) - \log p_\nu(x)$ naively wastes work on every factor
# shared between $\mu$ and $\nu$, and fails outright when shared nuisance
# coordinates carry improper reference measures such as `Lebesgue()`.

using Tilde
using CairoMakie #hide
import MeasureTheory.Symbolic as MTS
using Random: Xoshiro
using Statistics: mean

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Symbolic Cancellation of Shared (Even Improper!) Priors
#
# Suppose our target posterior has an improper flat intercept `α ~ Lebesgue()`, a
# weakly informative slope `β ~ Normal(0.0, 10.0)`, and an observation
# `y ~ Normal(α + β, 1.0)`. Comparing against a proposal sharing `α ~ Lebesgue()`,
# `MeasureTheory.Symbolic` cancels the improper factor symbolically at compile time:

target_model = @model y_obs begin
    α ~ Lebesgue()
    β ~ Normal(0.0, 10.0)
    y ~ Normal(α + β, 1.0)
end;

proposal_model = @model begin
    α ~ Lebesgue()
    β ~ Normal(2.0, 1.2)
end;

target_post = target_model(2.5) | (y = 2.5,)
proposal_mc = proposal_model()
symbolic_logdensity_rel(target_post, proposal_mc, MTS.variable(:tr))

# Tilde compiles `logdensity_rel(target_post, proposal_mc, x)` via `@generated`
# into `0`-byte machine code whose surface is completely finite across $(\alpha, \beta)$
# even though both measures have infinite total mass:

_rel_alloc(μ, ν, x) = @allocated logdensity_rel(μ, ν, x); #hide
probe = (α = 0.5, β = 2.0)
logdensity_rel(target_post, proposal_mc, probe)
(
    value = round(logdensity_rel(target_post, proposal_mc, probe); digits = 4),
    allocated_bytes = _rel_alloc(target_post, proposal_mc, probe),
)

let #hide
    fig = Figure(size = (720, 355), figure_padding = 15) #hide
    αg = collect(range(-2.5, 4.5; length = 100)) #hide
    βg = collect(range(-1.0, 4.5; length = 100)) #hide
    wmat = [exp(logdensity_rel(target_post, proposal_mc, (α = a, β = b))) for a in αg, b in βg] #hide
    ax = Axis(fig[1, 1]; title = "Finite Radon–Nikodym Weight dμ/dν(α, β) Despite Improper α ~ Lebesgue()", titlesize = 12.5, xlabel = "Improper intercept α", ylabel = "Slope β") #hide
    cf = contourf!(ax, αg, βg, wmat; levels = 14, colormap = :viridis) #hide
    lines!(ax, [-2.0, 3.5], 2.5 .- [-2.0, 3.5]; color = :white, linestyle = :dash, linewidth = 2.2, label = "Likelihood ridge α + β = 2.5") #hide
    Colorbar(fig[1, 2], cf; label = "dμ / dν") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (18, 9)) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Self-Normalized Importance Sampling with Heavy-Tailed Nuisance Priors
#
# When `α ~ Cauchy(0.0, 2.0)` is shared between target and proposal, Tilde never
# evaluates the heavy-tailed Cauchy log-density when weighting `4,000` draws:

is_target = @model begin
    α ~ Cauchy(0.0, 2.0)
    β ~ Normal(0.0, 3.0)
    y ~ Normal(0.2 * α + β, 0.5)
end;

is_proposal = @model begin
    α ~ Cauchy(0.0, 2.0)
    β ~ Normal(1.3, 1.4)
end;

post_is = is_target() | (y = 1.5,)
prop_is = is_proposal()

draws  = [rand(Xoshiro(2026 + k), prop_is) for k in 1:4_000]
log_ws = [logdensity_rel(post_is, prop_is, d) for d in draws]
ws     = exp.(log_ws .- maximum(log_ws))
ws   ./= sum(ws);

(
    posterior_mean_β = round(sum(w * d.β for (w, d) in zip(ws, draws)); digits = 3),
    effective_sample_size = round(1.0 / sum(abs2, ws); digits = 1),
    alloc_per_weight_bytes = _rel_alloc(post_is, prop_is, draws[1]),
)

# Comparing the unweighted proposal draws against the Radon–Nikodym reweighted
# posterior of $\beta$, and inspecting weight stability across extreme Cauchy $\alpha$ tails:

let #hide
    fig = Figure(size = (880, 375), figure_padding = 15) #hide
    βs = [d.β for d in draws] #hide
    αs = [d.α for d in draws] #hide
    βg = range(-2.5, 4.8; length = 220) #hide
    ax1 = Axis(fig[1, 1]; title = "Proposal vs Importance-Weighted Posterior of β", titlesize = 12.5, xlabel = "Slope β", ylabel = "Density", limits = ((-2.5, 4.8), (0.0, 0.72))) #hide
    hist!(ax1, βs; weights = ws, bins = -2.5:0.2:4.8, normalization = :pdf, color = (:steelblue, 0.68), label = "Weighted target posterior") #hide
    lines!(ax1, βg, [exp(logdensityof(Normal(1.3, 1.4), b)) for b in βg]; color = :darkorange, linestyle = :dash, linewidth = 2.5, label = "Proposal Normal(1.3, 1.4)") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 12) #hide
    keep = findall(a -> abs(a) <= 25.0, αs)[1:min(600, end)] #hide
    ax2 = Axis(fig[1, 2]; title = "Bounded Weights Across Heavy Cauchy α Tails", titlesize = 12.5, xlabel = "Shared Cauchy nuisance α", ylabel = "Normalized weight × N") #hide
    scatter!(ax2, αs[keep], ws[keep] .* length(ws); color = (:teal, 0.45), markersize = 6, label = "ESS = $(round(Int, 1.0 / sum(abs2, ws))) / 4000") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9)) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
