# # Bayesian Logistic Regression
#
# This walkthrough fits a binary logistic regression model from start to finish on
# the classic **1986 Space Shuttle Challenger O-ring thermal-distress dataset**
# ($N = 23$ pre-accident flights), propagating full parameter uncertainty into the
# $31^\circ\text{F}$ launch-morning forecast and checking regime calibration via
# [`predictive`](@ref).

using Tilde
using CairoMakie #hide
using Random: Xoshiro
using Statistics: mean, median, quantile

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Pre-Launch Thermal Distress Data
#
# For each of the 23 flights prior to January 1986, `temps_F` records the ambient
# joint temperature ($^\circ\text{F}$) and `distress` records whether at least one
# primary O-ring suffered thermal erosion or blow-by:

temps_F = Float64[
    53, 57, 58, 63, 66, 67, 67, 67, 68, 69, 70, 70,
    70, 70, 72, 73, 75, 75, 76, 76, 78, 79, 81,
]
distress = Bool[
    1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0,
]

standardize_temp(t) = (t .- 70.0) ./ 7.0
z_obs = standardize_temp(temps_F);

# Plotting the 23 observed launches immediately highlights both the clustering of
# failures below $65^\circ\text{F}$ and the massive $22^\circ\text{F}$ extrapolation
# gap down to the $31^\circ\text{F}$ launch-morning forecast:

let #hide
    fig = Figure(size = (740, 330), figure_padding = 14) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 1: Observed Pre-1986 Flights & the 31°F Extrapolation Gap", #hide
        titlesize = 13, #hide
        xlabel = "Ambient launch temperature (°F)", #hide
        ylabel = "Thermal distress (0 / 1)", #hide
        yticks = ([0.0, 1.0], ["0 (None)", "1 (Distress)"]), #hide
        limits = ((29, 84), (-0.18, 1.22)), #hide
    ) #hide
    vspan!(ax, 29.0, 53.0; color = (:crimson, 0.10)) #hide
    vlines!(ax, [31.0]; color = :crimson, linestyle = :dash, linewidth = 2.4, label = "31°F launch morning (unobserved)") #hide
    scatter!(ax, temps_F[.!distress], zeros(count(!, distress)); color = :steelblue, markersize = 10, label = "No distress (16 flights)") #hide
    scatter!(ax, temps_F[distress], ones(count(identity, distress)); color = :darkorange, marker = :utriangle, markersize = 12, label = "Thermal distress (7 flights)") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 12) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Logistic `@model` with Overflow-Safe `logitp` & Prior Check
#
# Passing `logitp = α + β * zi` directly to `Bernoulli` avoids floating-point
# underflow/overflow from evaluating `1 / (1 + exp(-η))` manually:

logistic_reg = @model z begin
    α ~ Normal(0.0, 2.5)
    β ~ Normal(0.0, 2.5)
    y ~ For(z) do zi
        Bernoulli(logitp = α + β * zi)
    end
    return y
end;

prior_sim = rand(Xoshiro(1), logistic_reg(z_obs)^300);
logistic_prob(η) = inv(1.0 + exp(-η));

# Simulating 300 draws from `logistic_reg(z_obs)` confirms that weakly informative
# $\mathcal{N}(0, 2.5)$ priors allow smooth increasing and decreasing dose-response
# curves without collapsing all mass onto `0` or `23` total failures:

let #hide
    tg = collect(range(30.0, 83.0; length = 120)) #hide
    zg = standardize_temp(tg) #hide
    prior_totals = vec(sum(prior_sim.y; dims = 1)) #hide
    counts_by_k = [count(==(k), prior_totals) / length(prior_totals) for k in 0:23] #hide
    fig = Figure(size = (880, 365), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 2a: Prior Dose–Response Curves (50 Draws)", #hide
        titlesize = 13, #hide
        xlabel = "Ambient temperature (°F)", #hide
        ylabel = "Prior P(distress)", #hide
    ) #hide
    for k in 1:50 #hide
        lines!(ax1, tg, [logistic_prob(prior_sim.α[k] + prior_sim.β[k] * z) for z in zg]; color = (:steelblue, 0.25), linewidth = 1.3, label = k == 1 ? "Prior logistic(α + β z)" : nothing) #hide
    end #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9)) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 2b: Prior Predictive Total Failures (Out of 23)", #hide
        titlesize = 13, #hide
        xlabel = "Total failures across 23 flights", #hide
        ylabel = "Prior probability", #hide
    ) #hide
    barplot!(ax2, collect(0:23), counts_by_k; color = (:steelblue, 0.70), label = "Prior y_sim totals") #hide
    vlines!(ax2, [count(identity, distress)]; color = :crimson, linestyle = :dash, linewidth = 2.4, label = "Observed = 7") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 12) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Conditioning & Joint Parameter Posterior $(\alpha, \beta)$
#
# Condition on `(y = distress,)` and draw `2,000` posterior samples:

post_logit = logistic_reg(z_obs) | (y = distress,)
draws_logit = sample(Xoshiro(2), post_logit, 2_000);

(
    β_median_90ci = round.(quantile([d.β for d in draws_logit], [0.05, 0.50, 0.95]); digits = 3),
    prob_cooling_increases_risk = round(count(d -> d.β < 0.0, draws_logit) / length(draws_logit); digits = 4),
)

# Over $99\%$ of the joint posterior mass lies strictly below $\beta = 0$
# (colder temperatures increase O-ring failure log-odds):

let #hide
    αs = [d.α for d in draws_logit] #hide
    βs = [d.β for d in draws_logit] #hide
    fig = Figure(size = (880, 375), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 3a: Joint Posterior Draws of (α, β)", #hide
        titlesize = 13, #hide
        xlabel = "Intercept α (log-odds at 70°F)", #hide
        ylabel = "Slope β (per +7°F)", #hide
    ) #hide
    hlines!(ax1, [0.0]; color = :black, linestyle = :dash, linewidth = 1.8, label = "β = 0 (no temp effect)") #hide
    scatter!(ax1, αs, βs; color = (:steelblue, 0.30), markersize = 6, label = "Posterior draws") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 12) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 3b: Marginal Posterior of Temperature Slope β", #hide
        titlesize = 13, #hide
        xlabel = "Slope β (log-odds change per +7°F)", #hide
        ylabel = "Posterior draws", #hide
    ) #hide
    hist!(ax2, βs; bins = 30, color = (:steelblue, 0.72), label = "P(β < 0 | y) > 0.99") #hide
    vlines!(ax2, [0.0]; color = :crimson, linestyle = :dash, linewidth = 2.2, label = "β = 0") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 12) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 4. $31^\circ\text{F}$ Launch Forecast & Posterior Predictive Calibration
#
# Evaluating `logistic_prob(d.α + d.β * standardize_temp(31.0))` across posterior
# draws propagates full parameter uncertainty into the $31^\circ\text{F}$ launch
# forecast, while [`predictive`](@ref) checks model calibration across
# cold ($\le 65^\circ\text{F}$), moderate ($66\text{--}72^\circ\text{F}$), and
# warm ($\ge 73^\circ\text{F}$) launches:

p_31_draws = [logistic_prob(d.α + d.β * standardize_temp(31.0)) for d in draws_logit]
p_75_draws = [logistic_prob(d.α + d.β * standardize_temp(75.0)) for d in draws_logit]
y_rep_logit = predictive(post_logit, draws_logit);

(
    p_distress_at_31F_90ci = round.(quantile(p_31_draws, [0.05, 0.50, 0.95]); digits = 4),
    p_distress_at_75F_90ci = round.(quantile(p_75_draws, [0.05, 0.50, 0.95]); digits = 4),
)

# Plotting the posterior dose–response curve alongside replicated failure rates
# across the three temperature regimes:

let #hide
    tg = collect(range(30.0, 83.0; length = 160)) #hide
    zg = standardize_temp(tg) #hide
    pmat = [logistic_prob(d.α + d.β * z) for d in draws_logit, z in zg] #hide
    q05 = [quantile(view(pmat, :, j), 0.05) for j in eachindex(tg)] #hide
    q25 = [quantile(view(pmat, :, j), 0.25) for j in eachindex(tg)] #hide
    q50 = [quantile(view(pmat, :, j), 0.50) for j in eachindex(tg)] #hide
    q75 = [quantile(view(pmat, :, j), 0.75) for j in eachindex(tg)] #hide
    q95 = [quantile(view(pmat, :, j), 0.95) for j in eachindex(tg)] #hide
    masks = [temps_F .<= 65.0, (temps_F .> 65.0) .& (temps_F .<= 72.0), temps_F .> 72.0] #hide
    reps = rand(Xoshiro(41), y_rep_logit, 1_200) #hide
    obs_rates = [mean(distress[m]) for m in masks] #hide
    rep_lo  = [quantile([mean(r[m]) for r in reps], 0.05) for m in masks] #hide
    rep_med = [quantile([mean(r[m]) for r in reps], 0.50) for m in masks] #hide
    rep_hi  = [quantile([mean(r[m]) for r in reps], 0.95) for m in masks] #hide
    fig = Figure(size = (880, 410), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 4a: Posterior Dose–Response & 31°F Launch Risk", #hide
        titlesize = 13, #hide
        xlabel = "Ambient temperature (°F)", #hide
        ylabel = "P(O-ring thermal distress)", #hide
        limits = ((29, 84), (-0.05, 1.06)), #hide
    ) #hide
    band!(ax1, tg, q05, q95; color = (:steelblue, 0.20), label = "90% credible band") #hide
    band!(ax1, tg, q25, q75; color = (:steelblue, 0.36), label = "50% credible band") #hide
    lines!(ax1, tg, q50; color = :steelblue, linewidth = 2.6, label = "Posterior median") #hide
    vlines!(ax1, [31.0]; color = :crimson, linestyle = :dash, linewidth = 2.2, label = "31°F forecast (>0.99)") #hide
    scatter!(ax1, temps_F, Float64.(distress); color = :black, markersize = 8, label = "Observed flights") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 3, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 4b: Regime PPC (y_rep 90% PI vs Observed Rate)", #hide
        titlesize = 13, #hide
        xlabel = "Launch temperature bin", #hide
        ylabel = "Fraction of flights with distress", #hide
        xticks = (1:3, ["Cold (≤65°F)", "Mild (66–72°F)", "Warm (≥73°F)"]), #hide
        limits = ((0.5, 3.5), (-0.05, 1.08)), #hide
    ) #hide
    rangebars!(ax2, 1:3, rep_lo, rep_hi; color = :steelblue, whiskerwidth = 10, linewidth = 2.6) #hide
    scatter!(ax2, 1:3, rep_med; color = :steelblue, markersize = 10, label = "y_rep median & 90% PI") #hide
    scatter!(ax2, 1:3, obs_rates; color = :crimson, marker = :diamond, markersize = 12, label = "Observed failure rate") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
