# # Linear and Robust Student-$t$ Regression
#
# This walkthrough demonstrates a complete Bayesian regression workflow in Tilde
# from start to finish:
#
# 1. **Define** a model with `@model`,
# 2. **Simulate** prior predictive datasets to sanity-check priors before seeing data,
# 3. **Condition** with `|` and draw posterior samples with [`sample`](@ref),
# 4. **Criticize** the fit with [`posterior_predictive`](@ref) (`y_rep`), and
# 5. **Upgrade** the likelihood to heavy-tailed `StudentT` noise in one line when
#    posterior predictive checks expose outliers.

using Tilde
using CairoMakie
using Random: Xoshiro
using Statistics: mean, median, quantile

CairoMakie.activate!(type = "svg")

# ## 1. Sensor Calibration Data with Glitches
#
# Suppose we calibrate a temperature sensor across $N = 20$ input voltages
# $x \in [-2, 2]$. Most readings follow $y \approx 2.0 + 1.5 x$ with noise
# $\sigma \approx 0.2$, except two transient voltage spikes:

x_obs = collect(range(-2.0, 2.0; length = 20));
y_obs = 2.0 .+ 1.5 .* x_obs .+ 0.2 .* randn(Xoshiro(10), 20);
y_obs[17] += 6.5
y_obs[19] += 7.0;

# ## 2. Gaussian Linear Regression & Prior Predictive Check
#
# In Tilde, a regression model is written directly in terms of its generative distributions:

linear_reg = @model x begin
    α ~ Normal(0.0, 5.0)
    β ~ Normal(0.0, 5.0)
    σ ~ Exponential(1.0)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end

# Before conditioning on `y_obs`, `linear_reg(x_obs)` is already a probability
# measure — so prior predictive checks are just `predict` calls:

prior_datasets = [predict(Xoshiro(k), linear_reg(x_obs)) for k in 1:200];
(
    prior_90pct_range = round.(quantile(reduce(vcat, prior_datasets), [0.05, 0.95]); digits = 2),
    observed_range = round.(extrema(y_obs); digits = 2),
)

# ## 3. Conditioning and Sampling the Posterior
#
# Conditioning with `|` constructs a `ModelPosterior`, and [`sample`](@ref)
# draws a typed `Vector` of posterior `NamedTuple`s (automatically handling
# positivity constraints such as $\sigma > 0$ via `MeasureTheory.as` and
# compiling the likelihood via [`compile_logdensity`](@ref)):

post_normal = linear_reg(x_obs) | (y = y_obs,)
draws_normal = sample(Xoshiro(1), post_normal, 1_500);

(
    num_draws = length(draws_normal),
    draw_type = eltype(draws_normal),
    α_mean = round(mean(d.α for d in draws_normal); digits = 3),
    β_mean = round(mean(d.β for d in draws_normal); digits = 3),
    β_90pct_ci = round.(quantile([d.β for d in draws_normal], [0.05, 0.95]); digits = 3),
    σ_mean = round(mean(d.σ for d in draws_normal); digits = 3),
)

# Notice how the two positive outliers pulled the estimated slope $\hat{\beta}$
# upward from the true slope `1.5` and inflated $\hat{\sigma}$ from `0.2` to `> 2.0`!

# ## 4. Posterior Predictive Criticism (`y_rep`)
#
# Passing `post_normal` and `draws_normal` to [`posterior_predictive`](@ref)
# gives the first-class measure over replicated datasets $y_{\text{rep}}$. Checking
# the maximum absolute deviation from the median immediately flags tail misspecification:

y_rep_normal = posterior_predictive(post_normal, draws_normal)

max_deviation(y) = maximum(abs.(y .- median(y)))

pval_outlier_normal = prob_of(
    yr -> max_deviation(yr) >= max_deviation(y_obs),
    y_rep_normal;
    rng = Xoshiro(11),
    n_draws = 1_500,
)

# ## 5. One-Line Upgrade to Robust Student-$t$ Regression
#
# Replacing `Normal(α + β * xi, σ)` with `StudentT(ν, α + β * xi, σ)` (putting an
# exponential prior on $\nu - 2 > 0$ so variance remains finite) accommodates heavy-tailed
# glitches without distorting the underlying calibration line:

robust_reg = @model x begin
    α ~ Normal(0.0, 5.0)
    β ~ Normal(0.0, 5.0)
    σ ~ Exponential(1.0)
    ν_minus_2 ~ Exponential(0.2)
    ν = 2.0 + ν_minus_2
    y ~ For(x) do xi
        StudentT(ν, α + β * xi, σ)
    end
    return y
end

post_robust = robust_reg(x_obs) | (y = y_obs,)
draws_robust = sample(Xoshiro(2), post_robust, 1_500);
y_rep_robust = posterior_predictive(post_robust, draws_robust)

pval_outlier_robust = prob_of(
    yr -> max_deviation(yr) >= max_deviation(y_obs),
    y_rep_robust;
    rng = Xoshiro(12),
    n_draws = 1_500,
)

# Out-of-sample prediction at new voltages `x_new` is a keyword override on
# `posterior_predictive`:

x_new = [-1.5, 0.0, 1.5]
y_new_robust = posterior_predictive(post_robust, draws_robust; x = x_new)
y_new_draws = rand(Xoshiro(20), y_new_robust, 500);

(
    true_slope = 1.5,
    normal_β_mean = round(mean(d.β for d in draws_normal); digits = 3),
    robust_β_mean = round(mean(d.β for d in draws_robust); digits = 3),
    robust_β_90pct_ci = round.(quantile([d.β for d in draws_robust], [0.05, 0.95]); digits = 3),
    robust_σ_median = round(median(d.σ for d in draws_robust); digits = 3),
    normal_max_dev_pval = round(pval_outlier_normal; digits = 3),
    robust_max_dev_pval = round(pval_outlier_robust; digits = 3),
    forecast_medians_at_x_new = round.([median(r[j] for r in y_new_draws) for j in eachindex(x_new)]; digits = 3),
)

# Plotting the fitted regression lines, 90% credible ribbons, and slope posteriors
# side by side makes the robustness gain immediately clear:

let
    xg = collect(range(-2.2, 2.2; length = 120))
    line_band(draws) = begin
        mat = [d.α + d.β * x for d in draws, x in xg]
        lo  = [quantile(view(mat, :, j), 0.05) for j in eachindex(xg)]
        med = [quantile(view(mat, :, j), 0.50) for j in eachindex(xg)]
        hi  = [quantile(view(mat, :, j), 0.95) for j in eachindex(xg)]
        (lo, med, hi)
    end

    lo_n, med_n, hi_n = line_band(draws_normal)
    lo_r, med_r, hi_r = line_band(draws_robust)

    fig = Figure(size = (880, 350), figure_padding = 16)

    ax1 = Axis(
        fig[1, 1];
        title = "Posterior Regression Fit & 90% Credible Band",
        titlesize = 13,
        xlabel = "Input voltage x",
        ylabel = "Sensor reading y",
    )
    band!(ax1, xg, lo_n, hi_n; color = (:darkorange, 0.20))
    lines!(ax1, xg, med_n; color = :darkorange, linewidth = 2.4, linestyle = :dash, label = "Normal likelihood (pulled)")
    band!(ax1, xg, lo_r, hi_r; color = (:steelblue, 0.28))
    lines!(ax1, xg, med_r; color = :steelblue, linewidth = 2.6, label = "Robust StudentT likelihood")
    lines!(ax1, xg, 2.0 .+ 1.5 .* xg; color = :black, linestyle = :dot, linewidth = 1.8, label = "True relationship")
    inlier_idx = [i for i in eachindex(x_obs) if !(i in (17, 19))]
    scatter!(ax1, x_obs[inlier_idx], y_obs[inlier_idx]; color = :black, markersize = 7, label = "Clean readings")
    scatter!(ax1, x_obs[[17, 19]], y_obs[[17, 19]]; color = :crimson, marker = :xcross, markersize = 12, label = "Outliers")
    axislegend(ax1; position = :lt, labelsize = 10)

    ax2 = Axis(
        fig[1, 2];
        title = "Posterior Slope β: Normal vs Robust StudentT",
        titlesize = 13,
        xlabel = "Slope β",
        ylabel = "Posterior draws",
    )
    hist!(ax2, [d.β for d in draws_normal]; bins = 28, color = (:darkorange, 0.6), label = "Normal β")
    hist!(ax2, [d.β for d in draws_robust]; bins = 28, color = (:steelblue, 0.65), label = "Robust StudentT β")
    vlines!(ax2, [1.5]; color = :black, linestyle = :dash, linewidth = 2.4, label = "True β = 1.5")
    axislegend(ax2; position = :rt, labelsize = 10)

    fig
end
