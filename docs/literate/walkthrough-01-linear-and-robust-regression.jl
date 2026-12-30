# # Linear and Robust Student-$t$ Regression
#
# This walkthrough traces a complete Bayesian regression workflow in Tilde from
# raw data to robust inference:
#
# 1. **Inspect** sensor calibration data containing transient voltage glitches,
# 2. **Simulate** the prior predictive distribution before conditioning,
# 3. **Condition** with `|`, draw posterior samples with [`sample`](@ref), and
#    diagnose outlier sensitivity via [`predictive`](@ref) (`y_rep`), and
# 4. **Upgrade** the likelihood to heavy-tailed `StudentT` noise in one line.

using Tilde
using CairoMakie #hide
using Random: Xoshiro
using Statistics: mean, median, quantile

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Sensor Calibration Data with Glitches
#
# Suppose we calibrate a temperature sensor across $N = 20$ input voltages
# $x \in [-2, 2]$. Most readings follow $y \approx 2.0 + 1.5 x$ with noise
# $\sigma \approx 0.2$, except two transient voltage spikes at indices `17` and `19`:

x_obs = collect(range(-2.0, 2.0; length = 20))
y_obs = 2.0 .+ 1.5 .* x_obs .+ 0.2 .* randn(Xoshiro(10), 20)
y_obs[17] += 6.5
y_obs[19] += 7.0;

# Plotting the raw observations immediately shows eighteen clean calibration points
# and two large positive spikes:

let #hide
    fig = Figure(size = (720, 350), figure_padding = 14) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 1: Raw Sensor Calibration Readings (N = 20)", #hide
        titlesize = 13, #hide
        xlabel = "Input voltage x", #hide
        ylabel = "Sensor reading y", #hide
    ) #hide
    inliers = [i for i in eachindex(x_obs) if !(i in (17, 19))] #hide
    lines!(ax, [-2.2, 2.2], 2.0 .+ 1.5 .* [-2.2, 2.2]; color = (:black, 0.45), linestyle = :dot, linewidth = 1.8, label = "Underlying calibration trend") #hide
    scatter!(ax, x_obs[inliers], y_obs[inliers]; color = :steelblue, markersize = 9, label = "Clean readings (18)") #hide
    scatter!(ax, x_obs[[17, 19]], y_obs[[17, 19]]; color = :crimson, marker = :xcross, markersize = 13, label = "Transient voltage spikes (2)") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 12) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Gaussian Linear Regression & Prior Predictive Check
#
# Start with a standard Gaussian linear regression `@model`:

linear_reg = @model x begin
    α ~ Normal(0.0, 5.0)
    β ~ Normal(0.0, 5.0)
    σ ~ Exponential(1.0)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end;

# Because `linear_reg(x_obs)` is already a probability measure over its latents
# and observations, `rand(rng, linear_reg(x_obs)^80)` draws 80 prior predictive
# realizations in one line so we can check that our weakly informative priors
# easily span the scale of the data:

prior_sim = rand(Xoshiro(1), linear_reg(x_obs)^80);
(
    prior_y_90pct = round.(quantile(vec(prior_sim.y), [0.05, 0.95]); digits = 2),
    observed_y_range = round.(extrema(y_obs); digits = 2),
)

# Visualizing 60 prior regression lines $\alpha + \beta x$ against the observed readings:

let #hide
    fig = Figure(size = (720, 350), figure_padding = 14) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 2: Prior Predictive Regression Lines (α, β ~ Normal(0, 5))", #hide
        titlesize = 13, #hide
        xlabel = "Input voltage x", #hide
        ylabel = "Sensor reading y", #hide
        limits = ((-2.2, 2.2), (-18.0, 18.0)), #hide
    ) #hide
    xg = [-2.2, 2.2] #hide
    for k in 1:60 #hide
        lines!(ax, xg, prior_sim.α[k] .+ prior_sim.β[k] .* xg; color = (:steelblue, 0.22), linewidth = 1.3, label = k == 1 ? "Prior lines α + β x" : nothing) #hide
    end #hide
    scatter!(ax, x_obs, y_obs; color = :black, markersize = 7, label = "Observed y_obs") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 10, tellwidth = false, patchsize = (16, 9), colgap = 14) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Conditioning, Sampling & Posterior Predictive Criticism (`y_rep`)
#
# Condition with `|` and draw posterior `NamedTuple`s via [`sample`](@ref)
# (which automatically transforms $\sigma > 0$ via `MeasureTheory.as` and compiles
# the log-density via [`compile_logdensity`](@ref)):

post_normal = linear_reg(x_obs) | (y = y_obs,)
draws_normal = sample(Xoshiro(1), post_normal, 1_500);

(
    β_mean = round(mean(d.β for d in draws_normal); digits = 3),
    σ_mean = round(mean(d.σ for d in draws_normal); digits = 3),
)

# The two voltage spikes pull the slope $\hat{\beta}$ upward from `1.5` and
# inflate $\hat{\sigma}$ from `0.2` to above `2.0`. Passing `post_normal` and
# `draws_normal` to [`predictive`](@ref) builds the replicated-data
# measure $y_{\text{rep}}$, where checking maximum deviation from the median
# immediately exposes the Gaussian tail failure:

y_rep_normal = predictive(post_normal, draws_normal)
max_deviation(y) = maximum(abs.(y .- median(y)))

pval_normal = prob_of(
    yr -> max_deviation(yr) >= max_deviation(y_obs),
    y_rep_normal;
    rng = Xoshiro(11),
    n_draws = 1_500,
)
round(pval_normal; digits = 3)

# Plotting the distorted Gaussian fit alongside its failed posterior predictive
# check makes the diagnosis unmistakable:

let #hide
    xg = collect(range(-2.2, 2.2; length = 120)) #hide
    mat = [d.α + d.β * x for d in draws_normal, x in xg] #hide
    lo_n  = [quantile(view(mat, :, j), 0.05) for j in eachindex(xg)] #hide
    med_n = [quantile(view(mat, :, j), 0.50) for j in eachindex(xg)] #hide
    hi_n  = [quantile(view(mat, :, j), 0.95) for j in eachindex(xg)] #hide
    rep_devs_n = [max_deviation(r) for r in rand(Xoshiro(31), y_rep_normal, 1_000)] #hide
    fig = Figure(size = (880, 390), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 3a: Gaussian Fit Pulled by Two Outliers", #hide
        titlesize = 13, #hide
        xlabel = "Input voltage x", #hide
        ylabel = "Sensor reading y", #hide
    ) #hide
    band!(ax1, xg, lo_n, hi_n; color = (:darkorange, 0.25), label = "Normal 90% band") #hide
    lines!(ax1, xg, med_n; color = :darkorange, linewidth = 2.6, label = "Normal median") #hide
    lines!(ax1, xg, 2.0 .+ 1.5 .* xg; color = :black, linestyle = :dot, linewidth = 1.8, label = "True calibration line") #hide
    scatter!(ax1, x_obs, y_obs; color = :black, markersize = 7) #hide
    scatter!(ax1, x_obs[[17, 19]], y_obs[[17, 19]]; color = :crimson, marker = :xcross, markersize = 12, label = "Spikes") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 3b: Normal PPC on Max Deviation (p = $(round(pval_normal; digits = 3)))", #hide
        titlesize = 13, #hide
        xlabel = "max |y_rep - median(y_rep)|", #hide
        ylabel = "Replicated datasets", #hide
    ) #hide
    hist!(ax2, rep_devs_n; bins = 26, color = (:darkorange, 0.65), label = "Normal y_rep") #hide
    vlines!(ax2, [max_deviation(y_obs)]; color = :crimson, linestyle = :dash, linewidth = 2.5, label = "Observed max dev") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 12) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 4. One-Line Upgrade to Robust Student-$t$ Regression
#
# Replacing `Normal(α + β * xi, σ)` with `StudentT(ν, α + β * xi, σ)` (with
# $\nu = 2 + \nu_{-2}$ so variance stays finite) accommodates heavy-tailed spikes
# without distorting the calibration line:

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
end;

post_robust = robust_reg(x_obs) | (y = y_obs,)
draws_robust = sample(Xoshiro(2), post_robust, 1_500);
y_rep_robust = predictive(post_robust, draws_robust);

# Out-of-sample prediction at new voltages `x_new` is a keyword override on
# `predictive`:

x_new = [-1.5, 0.0, 1.5]
y_new_draws = rand(Xoshiro(20), predictive(post_robust, draws_robust; x = x_new), 600);

(
    robust_β_mean = round(mean(d.β for d in draws_robust); digits = 3),
    robust_σ_median = round(median(d.σ for d in draws_robust); digits = 3),
    robust_ppc_pval = round(
        prob_of(yr -> max_deviation(yr) >= max_deviation(y_obs), y_rep_robust; rng = Xoshiro(12), n_draws = 1_500);
        digits = 3,
    ),
)

# Comparing the Normal and robust `StudentT` fits, slope posteriors, and
# out-of-sample predictive intervals side by side:

let #hide
    xg = collect(range(-2.2, 2.2; length = 120)) #hide
    line_band(draws) = begin #hide
        mat = [d.α + d.β * x for d in draws, x in xg] #hide
        ([quantile(view(mat, :, j), 0.05) for j in eachindex(xg)], #hide
         [quantile(view(mat, :, j), 0.50) for j in eachindex(xg)], #hide
         [quantile(view(mat, :, j), 0.95) for j in eachindex(xg)]) #hide
    end #hide
    _, med_n, _ = line_band(draws_normal) #hide
    lo_r, med_r, hi_r = line_band(draws_robust) #hide
    f_med = [median(r[j] for r in y_new_draws) for j in eachindex(x_new)] #hide
    f_lo  = [quantile([r[j] for r in y_new_draws], 0.10) for j in eachindex(x_new)] #hide
    f_hi  = [quantile([r[j] for r in y_new_draws], 0.90) for j in eachindex(x_new)] #hide
    fig = Figure(size = (880, 410), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 4a: Robust StudentT Fit & Out-of-Sample Forecasts", #hide
        titlesize = 13, #hide
        xlabel = "Input voltage x", #hide
        ylabel = "Sensor reading y", #hide
    ) #hide
    lines!(ax1, xg, med_n; color = :darkorange, linewidth = 2.2, linestyle = :dash, label = "Normal median (pulled)") #hide
    band!(ax1, xg, lo_r, hi_r; color = (:steelblue, 0.30), label = "StudentT 90% band") #hide
    lines!(ax1, xg, med_r; color = :steelblue, linewidth = 2.6, label = "StudentT median") #hide
    lines!(ax1, xg, 2.0 .+ 1.5 .* xg; color = :black, linestyle = :dot, linewidth = 1.8, label = "True line (β = 1.5)") #hide
    inlier_idx = [i for i in eachindex(x_obs) if !(i in (17, 19))] #hide
    scatter!(ax1, x_obs[inlier_idx], y_obs[inlier_idx]; color = :black, markersize = 7) #hide
    scatter!(ax1, x_obs[[17, 19]], y_obs[[17, 19]]; color = :crimson, marker = :xcross, markersize = 12) #hide
    rangebars!(ax1, x_new, f_lo, f_hi; color = :teal, whiskerwidth = 8, linewidth = 2.2) #hide
    scatter!(ax1, x_new, f_med; color = :teal, marker = :diamond, markersize = 10, label = "Forecast y_new (±80% PI)") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 3, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 4b: Posterior Slope β Recovery", #hide
        titlesize = 13, #hide
        xlabel = "Slope β", #hide
        ylabel = "Posterior draws", #hide
    ) #hide
    hist!(ax2, [d.β for d in draws_normal]; bins = 28, color = (:darkorange, 0.60), label = "Normal β (biased)") #hide
    hist!(ax2, [d.β for d in draws_robust]; bins = 28, color = (:steelblue, 0.70), label = "Robust StudentT β") #hide
    vlines!(ax2, [1.5]; color = :black, linestyle = :dash, linewidth = 2.4, label = "True β = 1.5") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
