# # Exact Evidence-Preserving Inference & Trace-Aware Collapse
#
# Conventional symbolic updaters discard normalizing constants and return only a
# posterior distribution family. In `MeasureTheory.Symbolic` + `Tilde`,
# conditioning is an **exact measure disintegration** that preserves marginal
# evidence alongside the normalized posterior, while query-directed extraction
# chooses whether to collapse or retain latent trace variables.

using Tilde
using CairoMakie #hide
import MeasureTheory.Symbolic as MTS
using Random: Xoshiro

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Evidence-Preserving Beta–Binomial Disintegration & Exact Bayes Factors
#
# Conditioning `p ~ Beta(a, b); k ~ Binomial(n, p)` on `k` establishes the exact
# unnormalized measure identity
#
# $$\mu_k(dp) = \operatorname{BetaBinomial}(n, a, b)(\{k\})\,\operatorname{Beta}(a + k, b + n - k)(dp).$$
#
# A single `ModelPosterior` simultaneously answers prior-predictive, normalized
# [`marginal`](@ref), evidence-weighted unnormalized (`normalize = false`), and
# exact [`log_evidence`](@ref) Bayes-factor queries:

coin_model = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
end;

skeptical_prior = coin_model(20.0, 20.0, 20)
diffuse_prior   = coin_model(1.0, 1.0, 20)

post_skeptical = skeptical_prior | (k = 17,)
post_diffuse   = diffuse_prior   | (k = 17,)

log_bf = log_evidence(post_diffuse) - log_evidence(post_skeptical)
unnorm = marginal(post_diffuse, :p; normalize = false)

(
    prior_predictive_diffuse = marginal(diffuse_prior, :k),
    posterior_diffuse = marginal(post_diffuse, :p),
    bayes_factor_diffuse_vs_skeptical = round(exp(log_bf); digits = 3),
    unnorm_vs_joint_diff = abs(
        logdensityof(unnorm, 0.8) -
        (logdensityof(Beta(1.0, 1.0), 0.8) + logdensityof(Binomial(20, 0.8), 17)),
    ),
)

# Plotting the two prior predictive `BetaBinomial` PMFs (showing why observing
# $k = 17$ favors `diffuse_prior` by a factor of $\approx 4.9\times$) alongside
# the normalized and evidence-weighted posteriors:

let #hide
    fig = Figure(size = (880, 390), figure_padding = 15) #hide
    ks = collect(0:20) #hide
    pk_diff = marginal(diffuse_prior, :k) #hide
    pk_skep = marginal(skeptical_prior, :k) #hide
    ax1 = Axis(fig[1, 1]; title = "Prior Predictive Evidence at k = 17 (BF ≈ $(round(exp(log_bf); digits = 2)))", titlesize = 12.5, xlabel = "Observed heads k (out of 20)", ylabel = "Prior predictive P(k)") #hide
    barplot!(ax1, ks .- 0.18, [exp(logdensityof(pk_skep, k)) for k in ks]; width = 0.34, color = :darkorange, label = "Skeptical Beta(20, 20)") #hide
    barplot!(ax1, ks .+ 0.18, [exp(logdensityof(pk_diff, k)) for k in ks]; width = 0.34, color = :steelblue, label = "Diffuse Beta(1, 1)") #hide
    vlines!(ax1, [17.0]; color = :crimson, linestyle = :dash, linewidth = 2.2, label = "Observed k = 17") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    pg = range(0.005, 0.995; length = 260) #hide
    p_diff = marginal(post_diffuse, :p) #hide
    p_skep = marginal(post_skeptical, :p) #hide
    ax2 = Axis(fig[1, 2]; title = "Normalized vs Evidence-Weighted Posteriors", titlesize = 12.5, xlabel = "Coin bias p", ylabel = "Density") #hide
    lines!(ax2, pg, [exp(logdensityof(p_diff, p)) for p in pg]; color = :steelblue, linewidth = 2.5, label = "Diffuse Beta(18, 4)") #hide
    lines!(ax2, pg, [exp(logdensityof(p_skep, p)) for p in pg]; color = :darkorange, linewidth = 2.5, label = "Skeptical Beta(37, 23)") #hide
    lines!(ax2, pg, [20.0 * exp(logdensityof(unnorm, p)) for p in pg]; color = :crimson, linestyle = :dot, linewidth = 2.4, label = "20 × unnormalized μ₁₇") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Trace-Sensitive Gaussian Marginalization
#
# Consider a two-stage Gaussian hierarchy returning only `y`:

hier_gauss = @model (m, s, t) begin
    x ~ Normal(m, s)
    y ~ Normal(x, t)
    return y
end;

mc = hier_gauss(1.5, 2.0, 3.0)

# A **return-value query** (`required_sites = :none`) eliminates `x` to
# $\mathcal{N}(1.5, \sqrt{2^2 + 3^2})$, whereas a **trace query** preserves the
# full 2D `(x, y)` joint measure and gives closed-form access to $P(X \mid Y = 2.2)$:

d_collapsed     = return_measure(mc)
plan_trace      = query_plan(mc, ExecutionContext(required_sites = (:x, :y), query_kind = :trace))
recon_x_given_y = marginal(mc | (y = 2.2,), :x)

(collapsed_y = d_collapsed, recon_x_given_y)

# Visualizing the joint `(x, y)` trace cloud sliced at $y = 2.2$ alongside the
# three exact 1D Gaussian marginals/conditionals:

let #hide
    fig = Figure(size = (880, 390), figure_padding = 15) #hide
    tr_batch = rand(Xoshiro(7), mc^320) #hide
    ax1 = Axis(fig[1, 1]; title = "Full Joint Trace Draws (x, y) & Conditioning Slice", titlesize = 12.5, xlabel = "Latent x", ylabel = "Observation y") #hide
    scatter!(ax1, tr_batch.x, tr_batch.y; color = (:steelblue, 0.42), markersize = 6.5, label = "rand(mc^320) trace") #hide
    hlines!(ax1, [2.2]; color = :crimson, linestyle = :dash, linewidth = 2.4, label = "Slice y = 2.2") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 12) #hide
    ug = range(-7.5, 10.5; length = 260) #hide
    ax2 = Axis(fig[1, 2]; title = "Prior x, Collapsed Return y & Posterior x | y = 2.2", titlesize = 12.5, xlabel = "Value", ylabel = "Exact density") #hide
    lines!(ax2, ug, [exp(logdensityof(Normal(1.5, 2.0), u)) for u in ug]; color = :gray45, linestyle = :dash, linewidth = 2.1, label = "Prior x ~ N(1.5, 2)") #hide
    lines!(ax2, ug, [exp(logdensityof(d_collapsed, u)) for u in ug]; color = :darkorange, linewidth = 2.4, label = "Collapsed y ~ N(1.5, √13)") #hide
    lines!(ax2, ug, [exp(logdensityof(recon_x_given_y, u)) for u in ug]; color = :crimson, linewidth = 2.6, label = "Disintegrated x | y=2.2") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
