# # Discrete Change-Point Detection: UK Coal-Mining Disasters
#
# Change-point models combine **discrete** latent parameters (the unknown year
# $\tau$ when a regime shift occurred) with **continuous** parameters (the
# event rates before and after $\tau$). Many gradient-only probabilistic
# programming systems force users to manually marginalize out $\tau$ using
# `log_sum_exp` loops.
#
# In Tilde, you write the generative model directly with [`Categorical`](@ref),
# and [`sample`](@ref) automatically pairs exact full-conditional Categorical
# Gibbs updates on $\tau$ with continuous slice updates on the Poisson rates.

using Tilde
using CairoMakie
using Tilde: Categorical
using Random: Xoshiro
using Statistics: mean, median, quantile

CairoMakie.activate!(type = "svg")

# ## 1. Historical Annual Disaster Counts (1851–1962)
#
# Jarrett's (1979) dataset records the annual count of UK coal-mining disasters
# involving ten or more fatalities across $T = 112$ years:

years = collect(1851:1962);
disasters = [
    4, 5, 4, 1, 0, 4, 3, 4, 0, 6, 3, 3, 4, 0, 2, 6, 3, 3, 5, 4, 5, 3, 1, 4, 4, 1, 5, 5,
    3, 4, 2, 5, 2, 2, 3, 4, 2, 1, 3, 2, 2, 1, 1, 1, 1, 3, 0, 0, 1, 0, 1, 1, 0, 0, 3, 1,
    0, 3, 2, 2, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0, 1, 1, 0, 2, 3, 3, 1, 1,
    2, 1, 1, 1, 1, 2, 4, 2, 0, 0, 0, 1, 4, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1,
];

# ## 2. The Switchpoint `@model`
#
# Place a uniform discrete prior over the $T$ candidate switchpoint years and
# exponential priors on the pre- and post-regulation annual rates:

changepoint = @model T begin
    τ ~ Categorical(fill(1.0 / T, T))
    early ~ Exponential(1.0)
    late  ~ Exponential(1.0)
    y ~ For(1:T) do t
        Poisson(t <= τ ? early : late)
    end
    return y
end

# ## 3. Posterior Sampling Over Discrete and Continuous Parameters
#
# Condition on `(y = disasters,)` and draw `1,500` posterior samples:

post_cp = changepoint(length(years)) | (y = disasters,)
draws_cp = sample(Xoshiro(5), post_cp, 1_500; burnin = 400);

switch_years = [years[d.τ] for d in draws_cp];

(
    switch_year_median_90ci = round.(Int, quantile(switch_years, [0.05, 0.50, 0.95])),
    early_rate_mean_90ci = round.(quantile([d.early for d in draws_cp], [0.05, 0.50, 0.95]); digits = 2),
    late_rate_mean_90ci  = round.(quantile([d.late for d in draws_cp], [0.05, 0.50, 0.95]); digits = 2),
    relative_rate_reduction_pct = round(100 * mean(1.0 - d.late / d.early for d in draws_cp); digits = 1),
)

# The posterior pinpoints the regime shift around **1890** (with 90% credible
# interval `[1886, 1896]`), capturing an $\approx 70\%$ drop in annual disaster
# frequency from $\approx 3.1$/year to $\approx 0.9$/year following late-1880s
# UK mine safety legislation.

# ## 4. Posterior Predictive Check (`y_rep`)
#
# Replicating the 112-year count series via [`posterior_predictive`](@ref)
# confirms that the two-regime Poisson model accurately reproduces both the
# pre-1890 and post-1890 cumulative disaster totals:

y_rep_cp = posterior_predictive(post_cp, draws_cp)

pre_1890_sum(y)  = sum(@view y[1:40])
post_1890_sum(y) = sum(@view y[41:end])

(
    obs_pre_1890_total = pre_1890_sum(disasters),
    ppc_pre_1890_pval = round(
        prob_of(yr -> pre_1890_sum(yr) >= pre_1890_sum(disasters), y_rep_cp; rng = Xoshiro(21), n_draws = 1_500);
        digits = 3,
    ),
    obs_post_1890_total = post_1890_sum(disasters),
    ppc_post_1890_pval = round(
        prob_of(yr -> post_1890_sum(yr) >= post_1890_sum(disasters), y_rep_cp; rng = Xoshiro(22), n_draws = 1_500);
        digits = 3,
    ),
)

# Plotting the posterior expected rate trajectory $\mathbb{E}[\lambda_t \mid y]$
# (smoothed naturally across switchpoint uncertainty!) alongside the posterior
# probability mass function over the switchpoint year $\tau$:

let
    T_len = length(years)
    rate_mat = [t <= d.τ ? d.early : d.late for d in draws_cp, t in 1:T_len]
    r_lo   = [quantile(view(rate_mat, :, t), 0.05) for t in 1:T_len]
    r_mean = [mean(view(rate_mat, :, t)) for t in 1:T_len]
    r_hi   = [quantile(view(rate_mat, :, t), 0.95) for t in 1:T_len]

    yr_counts = [count(==(y), switch_years) / length(switch_years) for y in years]

    fig = Figure(size = (880, 360), figure_padding = 16)

    ax1 = Axis(
        fig[1, 1];
        title = "UK Coal-Mining Disasters (1851–1962) & Posterior Rate",
        titlesize = 13,
        xlabel = "Year",
        ylabel = "Disasters per year",
    )
    scatter!(ax1, years, disasters; color = (:black, 0.65), markersize = 6, label = "Observed count")
    band!(ax1, years, r_lo, r_hi; color = (:steelblue, 0.28), label = "90% rate credible band")
    lines!(ax1, years, r_mean; color = :steelblue, linewidth = 2.8, label = "Posterior mean rate E[λₜ | y]")
    axislegend(ax1; position = :rt, labelsize = 10)

    ax2 = Axis(
        fig[1, 2];
        title = "Posterior Distribution of Switchpoint Year τ",
        titlesize = 13,
        xlabel = "Candidate switchpoint year",
        ylabel = "Posterior probability P(τ = year | y)",
        limits = ((1880, 1904), (-0.01, maximum(yr_counts) * 1.18)),
    )
    barplot!(ax2, years, yr_counts; color = :crimson, width = 0.8, label = "P(τ | y)")
    vlines!(ax2, [median(switch_years)]; color = :black, linestyle = :dash, linewidth = 2.0, label = "Median = $(round(Int, median(switch_years)))")
    axislegend(ax2; position = :rt, labelsize = 10)

    fig
end
