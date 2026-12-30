# # Models as Ordinary Building Blocks
#
# In ordinary Julia code, passing a function to another function — or wrapping a
# function in a decorator pipeline — requires no special ceremony. Because every
# applied Tilde `@model` is a `ModelClosure <: MeasureBase.AbstractMeasure`,
# models participate in the exact same operations as built-in distributions.

using Tilde
using CairoMakie #hide
using LinearAlgebra: cholesky, Symmetric
using Random: Xoshiro
using Statistics: mean #hide

CairoMakie.activate!(type = "svg"); #hide

# ## 1. A Higher-Order Function That Adds Measurement Error to Any Model
#
# Consider the simplest higher-order probabilistic program, [`observe`](@ref):
#
# ```julia
# observe = @model (prior, sensor) begin
#     x ~ prior
#     y ~ sensor(x)
#     return y
# end
# ```
#
# We can apply `observe` to an elementary distribution, to a multi-component
# mixture, to a physical submodel, or **to itself** (`observe(prior = observe(...))`):

m_gaussian = observe(prior = Normal(0.0, 1.0), sensor = x -> Normal(x, 0.1))

prior_mixture = mixture([0.35, 0.65], [Normal(-2.0, 0.4), Normal(2.0, 0.4)])
m_mixture = observe(prior = prior_mixture, sensor = x -> Normal(x, 0.35))

m_nested = observe(
    prior = observe(prior = Normal(0.0, 1.0), sensor = x -> Normal(x, 0.4)),
    sensor = x -> Normal(x, 0.5),
);

# `MeasureTheory.Symbolic` collapses `return_measure(m_nested)` analytically to
# $\mathcal{N}(0, \sqrt{1 + 0.4^2 + 0.5^2})$, yet `m_nested` retains its full
# internal trace when conditioned on `y = 1.2`:

post_nested = m_nested | (y = 1.2,)
(
    collapsed_return = return_measure(m_nested),
    posterior_latent = marginal(post_nested, (:x, :x)),
    posterior_sensor1 = marginal(post_nested, (:x, :y)),
)

# Plotting `observe` across Gaussian and bimodal mixture priors alongside the
# exact posteriors of both internal latents inside `m_nested | (y = 1.2,)`:

let #hide
    fig = Figure(size = (880, 395), figure_padding = 15) #hide
    xg = range(-3.8, 3.8; length = 300) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "observe(prior, sensor) Across Priors & Self-Application", #hide
        titlesize = 13, #hide
        xlabel = "Observation y", #hide
        ylabel = "Density", #hide
    ) #hide
    mix_draws = [predict(Xoshiro(100 + k), m_mixture) for k in 1:2_500] #hide
    hist!(ax1, mix_draws; bins = 42, normalization = :pdf, color = (:teal, 0.35), label = "observe(mixture, sensor)") #hide
    lines!(ax1, xg, [exp(logdensityof(prior_mixture, x)) for x in xg]; color = :teal, linestyle = :dot, linewidth = 2.0, label = "Clean mixture prior") #hide
    d_nest = return_measure(m_nested) #hide
    lines!(ax1, xg, [exp(logdensityof(Normal(0.0, 1.0), x)) for x in xg]; color = :steelblue, linestyle = :dash, linewidth = 2.0, label = "Base Normal(0, 1)") #hide
    lines!(ax1, xg, [exp(logdensityof(d_nest, x)) for x in xg]; color = :darkorange, linewidth = 2.5, label = "Nested observe law") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Internal Trace Posteriors of m_nested | (y = 1.2)", #hide
        titlesize = 13, #hide
        xlabel = "Latent value", #hide
        ylabel = "Posterior density", #hide
    ) #hide
    xg2 = range(-2.2, 2.8; length = 260) #hide
    p_x0 = marginal(post_nested, (:x, :x)) #hide
    p_y1 = marginal(post_nested, (:x, :y)) #hide
    lines!(ax2, xg2, [exp(logdensityof(Normal(0.0, 1.0), x)) for x in xg2]; color = (:black, 0.45), linestyle = :dash, linewidth = 1.8, label = "Prior x₀ ~ N(0, 1)") #hide
    lines!(ax2, xg2, [exp(logdensityof(p_x0, x)) for x in xg2]; color = :steelblue, linewidth = 2.5, label = "Origin (:x, :x) | y") #hide
    lines!(ax2, xg2, [exp(logdensityof(p_y1, x)) for x in xg2]; color = :darkorange, linewidth = 2.5, label = "Sensor 1 (:x, :y) | y") #hide
    vlines!(ax2, [1.2]; color = :crimson, linestyle = :dot, linewidth = 2.2, label = "Observed y = 1.2") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Distribution Decorators and Mixed Measure Spaces
#
# Tilde's curried distribution decorators — [`contaminate`](@ref),
# [`zero_inflate`](@ref), [`round_to`](@ref), [`censor`](@ref), [`truncated`](@ref),
# [`missing_at_random`](@ref), [`add_noise`](@ref), and [`quantize`](@ref) —
# compose via `|>` to build realistic sensor models combining continuous interiors,
# quantized grid values, censoring boundary atoms, and `missing` dropouts:

sensor =
    Normal(50.0, 25.0) |>
    contaminate(Normal(50.0, 160.0), 0.08) |>
    round_to(0.1) |>
    censor(0.0, 100.0) |>
    missing_at_random(0.05)

draws = rand(Xoshiro(7), sensor, 2_000)
non_missing = Float64[x for x in draws if !ismissing(x)];

(
    logp_missing = round(logdensityof(sensor, missing); digits = 3),
    logp_interior_50 = round(logdensityof(sensor, 50.0); digits = 3),
    logp_ceiling_atom_100 = round(logdensityof(sensor, 100.0); digits = 3),
    logp_off_grid_50_03 = logdensityof(sensor, 50.03),
)

# Order of composition matters (`censor(round_to(...))` $\neq$ `round_to(censor(...))`),
# and [`censor`](@ref) (pushforward clamping, creating boundary Dirac atoms) differs
# structurally from [`truncated`](@ref) (restriction followed by renormalization):

μ_base = Normal(0.0, 1.0)
μ_cens = censor(μ_base, -1.0, 1.0)
μ_trun = truncated(μ_base, -1.0, 1.0);

let #hide
    fig = Figure(size = (880, 400), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Censoring (pushforward) vs Truncation (restriction)", #hide
        titlesize = 13, #hide
        xlabel = "x", #hide
        ylabel = "Density / boundary atom mass", #hide
    ) #hide
    ylims!(ax1, -0.02, 0.68) #hide
    xg = range(-2.6, 2.6; length = 300) #hide
    xi = range(-1.0, 1.0; length = 200) #hide
    lines!(ax1, xg, [exp(logdensityof(μ_base, x)) for x in xg]; linestyle = :dash, linewidth = 2, label = "Base Normal(0, 1)") #hide
    lines!(ax1, xi, [exp(logdensityof(μ_trun, x)) for x in xi]; linewidth = 2.5, label = "truncated(-1, 1)") #hide
    lines!(ax1, xi, [exp(logdensityof(μ_base, x)) for x in xi]; linewidth = 2.5, label = "censor(-1, 1) interior") #hide
    tail_mass = exp(logdensityof(μ_cens, 1.0)) #hide
    stem!(ax1, [-1.0, 1.0], [tail_mass, tail_mass]; stemwidth = 3, trunkwidth = 0, markersize = 10, label = "censor atoms at ±1") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "5-Stage Sensor Pipeline (5% missing, atoms at 0 & 100)", #hide
        titlesize = 13, #hide
        xlabel = "Sensor reading", #hide
        ylabel = "Count (2,000 draws)", #hide
    ) #hide
    hist!(ax2, non_missing; bins = 40, color = (:steelblue, 0.75), label = "Non-missing readings (95%)") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9)) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Separation of Concerns: Generic Errors-in-Variables
#
# Suppose you have written an ordinary regression model assuming clean covariates `x`:

regression = @model (x, α, β, σ) begin
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end;

# When covariate measurements `xobs` carry instrument noise, [`errors_in_variables`](@ref)
# wraps *any* response model without modifying `regression` — protecting inference
# against the classic attenuation bias of naive regression on noisy predictors:

eiv = errors_in_variables(
    xprior = Normal(0.0, 1.2)^18,
    measurement = x -> For(x) do xi
        Normal(xi, 0.75)
    end,
    response = x -> regression(x = x, α = 1.0, β = 2.0, σ = 0.35),
)

trace_eiv = rand(Xoshiro(9), eiv)
y_eiv     = trace_eiv.y.y
post_eiv  = eiv | (xobs = trace_eiv.xobs, y = y_eiv)
round(logdensityof(post_eiv, (x = trace_eiv.x,)); digits = 2)

# Plotting the latent covariates `x` against noisy `xobs` illustrates how covariate
# noise flattens the apparent slope when `xobs` is treated naively as exact:

let #hide
    xt = trace_eiv.x #hide
    xo = trace_eiv.xobs #hide
    yo = y_eiv #hide
    mx, my = mean(xo), mean(yo) #hide
    β_ols = sum((xo .- mx) .* (yo .- my)) / sum((xo .- mx) .^ 2) #hide
    α_ols = my - β_ols * mx #hide
    xg = [-2.8, 2.8] #hide
    fig = Figure(size = (760, 380), figure_padding = 15) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "Errors-in-Variables: Latent Covariates x vs Noisy Measurements xobs", #hide
        titlesize = 13, #hide
        xlabel = "Covariate value", #hide
        ylabel = "Response y", #hide
    ) #hide
    for i in eachindex(xt, xo, yo) #hide
        lines!(ax, [xt[i], xo[i]], [yo[i], yo[i]]; color = (:gray40, 0.55), linewidth = 1.5) #hide
    end #hide
    lines!(ax, xg, 1.0 .+ 2.0 .* xg; color = :steelblue, linewidth = 2.6, label = "True response slope (β = 2.0)") #hide
    lines!(ax, xg, α_ols .+ β_ols .* xg; color = :crimson, linestyle = :dash, linewidth = 2.4, label = "Naive OLS on noisy xobs (β̂ = $(round(β_ols; digits = 2)))") #hide
    scatter!(ax, xt, yo; color = :steelblue, markersize = 9, label = "Latent true (xᵢ, yᵢ)") #hide
    scatter!(ax, xo, yo; color = :darkorange, marker = :xcross, markersize = 10, label = "Observed noisy (xobsᵢ, yᵢ)") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 14, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 4. Erasing the Boundary Between Parameters and Hyperparameters
#
# Notice that `regression` never decided whether `(α, β, σ)` were fixed numbers
# or random variables. [`parameterize`](@ref) lifts `regression` over any parameter
# measure — independent priors, nested hierarchical hyperpriors, correlated
# `MvNormal` priors, or a `Dirac` point mass (which collapses back to fixed parameters!):

indep_prior = @model begin
    α ~ Normal(0.0, 1.5)
    β ~ Normal(0.0, 1.5)
    σ ~ Exponential(0.5)
    return (; α, β, σ)
end;

Σ_ab = cholesky(Symmetric([2.25 1.95; 1.95 2.25]))
correlated_prior = @model Σ begin
    ab ~ MvNormal(μ = [0.0, 0.0], Σ = Σ)
    σ ~ Exponential(0.5)
    return (; α = ab[1], β = ab[2], σ)
end;

point_prior = Dirac((α = 1.0, β = 2.0, σ = 0.5))

m_indep = parameterize(regression, indep_prior)
m_corr  = parameterize(regression, correlated_prior(Σ_ab))
m_fixed = parameterize(regression, point_prior);

xs = [-1.0, 0.0, 1.0, 2.0]
ys = [0.9, 1.1, 2.8, 5.1]
(
    collapsed_dirac_logd = logdensityof(return_measure(m_fixed(xs)), ys),
    direct_fixed_logd    = logdensityof(return_measure(regression(xs, 1.0, 2.0, 0.5)), ys),
)

# Comparing prior predictive regression lines across the three parameter measures —
# notice how positive correlation ($\rho \approx 0.87$) focuses `m_corr`'s lines
# through a shared pivot at negative $x$, while `Dirac` collapses to a single line:

let #hide
    xg = collect(range(-2.0, 2.0; length = 40)) #hide
    d_ind = rand(Xoshiro(11), indep_prior()^45) #hide
    d_cor = rand(Xoshiro(12), correlated_prior(Σ_ab)^45) #hide
    fig = Figure(size = (900, 345), figure_padding = 14) #hide
    ax1 = Axis(fig[1, 1]; title = "Independent Prior", titlesize = 12.5, xlabel = "x", ylabel = "α + β x", limits = ((-2, 2), (-6, 6))) #hide
    for k in 1:45 #hide
        lines!(ax1, xg, d_ind.α[k] .+ d_ind.β[k] .* xg; color = (:steelblue, 0.28), linewidth = 1.3, label = k == 1 ? "45 draws" : nothing) #hide
    end #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (14, 8)) #hide
    ax2 = Axis(fig[1, 2]; title = "Correlated MvNormal Prior (ρ = 0.87)", titlesize = 12.5, xlabel = "x", limits = ((-2, 2), (-6, 6))) #hide
    for k in 1:45 #hide
        lines!(ax2, xg, d_cor.ab[1, k] .+ d_cor.ab[2, k] .* xg; color = (:teal, 0.28), linewidth = 1.3, label = k == 1 ? "45 draws" : nothing) #hide
    end #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (14, 8)) #hide
    ax3 = Axis(fig[1, 3]; title = "Dirac Point-Mass Collapse", titlesize = 12.5, xlabel = "x", limits = ((-2, 2), (-6, 6))) #hide
    band!(ax3, xg, 1.0 .+ 2.0 .* xg .- 1.0, 1.0 .+ 2.0 .* xg .+ 1.0; color = (:darkorange, 0.25), label = "±2σ noise") #hide
    lines!(ax3, xg, 1.0 .+ 2.0 .* xg; color = :darkorange, linewidth = 2.8, label = "α=1, β=2") #hide
    Legend(fig[2, 3], ax3; orientation = :horizontal, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (14, 8), colgap = 10) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
