# # Hierarchical Partial Pooling: The Eight Schools
#
# Rubin's (1981) **Eight Schools** problem is the classic benchmark of
# hierarchical Bayesian modeling: eight parallel coaching programs report
# estimated SAT-V treatment effects $y_j$ with large standard errors $\sigma_j$.
#
# - **No pooling** treats each school in isolation, trusting noisy extremes like $+28$ and $-3$.
# - **Complete pooling** forces all eight schools to share one identical effect ($\tau = 0$).
# - **Hierarchical partial pooling** learns the between-school spread $\tau$ from the data,
#   shrinking noisy estimates toward the population mean $\mu$ proportionally to their uncertainty.

using Tilde
using CairoMakie
using Random: Xoshiro
using Statistics: mean, median, quantile

CairoMakie.activate!(type = "svg")

# ## 1. The Eight Schools Dataset

schools = ["A", "B", "C", "D", "E", "F", "G", "H"];
y_schools = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
σ_schools = [15.0, 10.0, 16.0, 11.0,  9.0, 11.0, 10.0, 18.0];

# For comparison, the precision-weighted **complete-pooling** estimate is:

inv_var = 1.0 ./ (σ_schools .^ 2);
pooled_mean = sum(y_schools .* inv_var) / sum(inv_var)
pooled_se   = sqrt(1.0 / sum(inv_var))
(complete_pooling_mean = round(pooled_mean; digits = 2), complete_pooling_se = round(pooled_se; digits = 2))

# ## 2. Non-Centered Hierarchical `@model`
#
# Writing the non-centered parameterization ($\theta_j = \mu + \tau z_j$ with
# $z_j \sim \mathcal{N}(0, 1)$) decouples the geometry of `(μ, τ, z)` when
# $\tau$ is small — and because posterior draws in Tilde are ordinary Julia
# `NamedTuple`s, vector-valued parameters like `d.z` remain native `Vector{Float64}`s
# rather than getting flattened into string keys `"z[1]"`, `"z[2]"`:

eight_schools = @model σ begin
    μ ~ Normal(0.0, 10.0)
    τ ~ HalfCauchy(5.0)
    z ~ Normal(0.0, 1.0)^length(σ)
    θ = μ .+ τ .* z
    y ~ For(eachindex(σ)) do j
        Normal(θ[j], σ[j])
    end
    return y
end

# ## 3. Posterior Sampling and Shrinkage Summaries
#
# Condition on `(y = y_schools,)` and draw `2,500` posterior samples:

post_schools = eight_schools(σ_schools) | (y = y_schools,)
draws_schools = sample(Xoshiro(4), post_schools, 2_500);

θ_draws = [d.μ .+ d.τ .* d.z for d in draws_schools];
θ_medians = [median(θ[j] for θ in θ_draws) for j in 1:8];
θ_lo80    = [quantile([θ[j] for θ in θ_draws], 0.10) for j in 1:8];
θ_hi80    = [quantile([θ[j] for θ in θ_draws], 0.90) for j in 1:8];

(
    population_μ_median_80ci = round.(quantile([d.μ for d in draws_schools], [0.10, 0.50, 0.90]); digits = 2),
    heterogeneity_τ_median_80ci = round.(quantile([d.τ for d in draws_schools], [0.10, 0.50, 0.90]); digits = 2),
    raw_vs_shrunk_school_A = (raw = y_schools[1], posterior_median = round(θ_medians[1]; digits = 2)),
    raw_vs_shrunk_school_C = (raw = y_schools[3], posterior_median = round(θ_medians[3]; digits = 2)),
)

# School A's noisy $+28 \pm 15$ estimate shrinks smoothly toward $+8$, while
# School C's $-3 \pm 16$ shrinks upward toward $+6$.

# ## 4. Posterior Predictive Check (`y_rep`)
#
# Is School A's observed $+28$ unexpectedly extreme under the partially pooled
# model? Querying [`posterior_predictive`](@ref) shows that a maximum observed
# school estimate $\ge 28$ occurs routinely once sampling standard errors
# $\sigma_j \in [9, 18]$ are taken into account:

y_rep_schools = posterior_predictive(post_schools, draws_schools)

(
    pval_max_school_ge_28 = round(
        prob_of(yr -> maximum(yr) >= maximum(y_schools), y_rep_schools; rng = Xoshiro(14), n_draws = 2_000);
        digits = 3,
    ),
    pval_min_school_le_minus3 = round(
        prob_of(yr -> minimum(yr) <= minimum(y_schools), y_rep_schools; rng = Xoshiro(15), n_draws = 2_000);
        digits = 3,
    ),
)

# Visualizing the partial-pooling forest plot alongside conditional shrinkage
# profiles $\mathbb{E}[\theta_j \mid \tau, y]$ as a function of $\tau$:

let
    fig = Figure(size = (880, 360), figure_padding = 16)

    ax1 = Axis(
        fig[1, 1];
        title = "No Pooling vs Hierarchical Partial Pooling (±80% CI)",
        titlesize = 13,
        xlabel = "Estimated coaching effect (SAT-V points)",
        ylabel = "School",
        yticks = (1:8, schools),
    )
    vlines!(ax1, [median(d.μ for d in draws_schools)]; color = (:black, 0.5), linestyle = :dash, linewidth = 1.8, label = "Posterior median μ")
    ys_idx = collect(1:8)
    z80 = 1.28155
    rangebars!(ax1, ys_idx .+ 0.16, y_schools .- z80 .* σ_schools, y_schools .+ z80 .* σ_schools; direction = :x, color = (:darkorange, 0.7), whiskerwidth = 6, linewidth = 1.8)
    scatter!(ax1, y_schools, ys_idx .+ 0.16; color = :darkorange, markersize = 8, label = "No pooling (yⱼ ± 80% SE)")
    rangebars!(ax1, ys_idx .- 0.16, θ_lo80, θ_hi80; direction = :x, color = :steelblue, whiskerwidth = 6, linewidth = 2.4)
    scatter!(ax1, θ_medians, ys_idx .- 0.16; color = :steelblue, markersize = 9, label = "Partial pooling (posterior)")
    axislegend(ax1; position = :rb, labelsize = 9.5)

    ax2 = Axis(
        fig[1, 2];
        title = "Conditional Shrinkage Profile E[θⱼ | τ, y] vs τ",
        titlesize = 13,
        xlabel = "Between-school standard deviation τ",
        ylabel = "Conditional posterior mean E[θⱼ | τ, y]",
    )
    τ_grid = collect(range(0.01, 25.0; length = 120))
    for j in 1:8
        curve = Float64[]
        for τv in τ_grid
            w = 1.0 ./ (σ_schools .^ 2 .+ τv^2)
            μ_hat = sum(w .* y_schools) / sum(w)
            shrink = τv^2 / (τv^2 + σ_schools[j]^2)
            push!(curve, (1.0 - shrink) * μ_hat + shrink * y_schools[j])
        end
        is_a = (j == 1)
        lines!(ax2, τ_grid, curve; linewidth = is_a ? 2.6 : 1.6, color = is_a ? :crimson : (:steelblue, 0.7), label = is_a ? "School A (y₁ = 28)" : nothing)
    end
    vlines!(ax2, [median(d.τ for d in draws_schools)]; color = :black, linestyle = :dot, linewidth = 2.0, label = "Posterior median τ")
    axislegend(ax2; position = :rb, labelsize = 10)

    fig
end
