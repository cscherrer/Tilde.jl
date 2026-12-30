# # Bayesian Logistic Regression
#
# This walkthrough fits a binary logistic regression model from start to finish
# on the classic **1986 Space Shuttle Challenger O-ring thermal-distress dataset**
# ($N = 23$ pre-accident flights), propagating full parameter uncertainty into
# the $31^\circ\text{F}$ launch-morning risk forecast and checking calibration
# via [`posterior_predictive`](@ref).

using Tilde
using CairoMakie
using Random: Xoshiro
using Statistics: mean, median, quantile

CairoMakie.activate!(type = "svg")

# ## 1. Pre-Launch Thermal Distress Data
#
# For each of the 23 flights prior to January 1986, `temps_F` records the ambient
# joint temperature ($^\circ\text{F}$) at launch and `distress` records whether
# at least one primary O-ring suffered thermal erosion or blow-by:

temps_F = Float64[
    53, 57, 58, 63, 66, 67, 67, 67, 68, 69, 70, 70,
    70, 70, 72, 73, 75, 75, 76, 76, 78, 79, 81,
];
distress = Bool[
    1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0,
];

temp_center = 70.0
temp_scale  = 7.0
standardize_temp(t) = (t .- temp_center) ./ temp_scale
z_obs = standardize_temp(temps_F);

# ## 2. Logistic Regression with Overflow-Safe `logitp`
#
# Passing `logitp = α + β * zi` directly to `Bernoulli` avoids numerical
# underflow/overflow from evaluating `1 / (1 + exp(-η))` in floating point:

logistic_reg = @model z begin
    α ~ Normal(0.0, 2.5)
    β ~ Normal(0.0, 2.5)
    y ~ For(z) do zi
        Bernoulli(logitp = α + β * zi)
    end
    return y
end

# A quick prior predictive check confirms our weakly informative $\mathcal{N}(0, 2.5)$
# priors span balanced failure rates across the 23 flights:

prior_totals = [count(identity, predict(Xoshiro(k), logistic_reg(z_obs))) for k in 1:400];
(
    prior_total_failures_iqr = quantile(prior_totals, [0.25, 0.50, 0.75]),
    observed_total_failures = count(identity, distress),
)

# ## 3. Posterior Sampling and Parameter Summaries
#
# Condition on `(y = distress,)` and draw `2,000` posterior samples:

post_logit = logistic_reg(z_obs) | (y = distress,)
draws_logit = sample(Xoshiro(2), post_logit, 2_000);

logistic_prob(η) = inv(1.0 + exp(-η))

prob_negative_slope = count(d -> d.β < 0.0, draws_logit) / length(draws_logit)

(
    α_median_90ci = round.(quantile([d.α for d in draws_logit], [0.05, 0.50, 0.95]); digits = 3),
    β_median_90ci = round.(quantile([d.β for d in draws_logit], [0.05, 0.50, 0.95]); digits = 3),
    prob_cooling_increases_risk = round(prob_negative_slope; digits = 4),
)

# Over $99\%$ of the posterior mass lies on $\beta < 0$: colder launch temperatures
# sharply increase O-ring distress risk.

# ## 4. Forecasting Risk at $31^\circ\text{F}$ and Posterior Predictive Checks
#
# On the morning of the Challenger launch, the ambient temperature was $31^\circ\text{F}$
# — $22^\circ\text{F}$ colder than any previous flight. Evaluating the posterior
# probability curve and [`posterior_predictive`](@ref) at `[31.0, 60.0, 75.0]`
# propagates full parameter uncertainty into the extrapolation:

forecast_temps = [31.0, 60.0, 75.0]
p_31_draws = [logistic_prob(d.α + d.β * standardize_temp(31.0)) for d in draws_logit];
p_75_draws = [logistic_prob(d.α + d.β * standardize_temp(75.0)) for d in draws_logit];

y_rep_logit = posterior_predictive(post_logit, draws_logit)
cold_mask = temps_F .<= 65.0
cold_failures(y) = count(identity, y[cold_mask])

(
    p_distress_at_31F_90ci = round.(quantile(p_31_draws, [0.05, 0.50, 0.95]); digits = 4),
    p_distress_at_75F_90ci = round.(quantile(p_75_draws, [0.05, 0.50, 0.95]); digits = 4),
    ppc_total_failures_pval = round(
        prob_of(yr -> count(identity, yr) >= count(identity, distress), y_rep_logit; rng = Xoshiro(31), n_draws = 1_500);
        digits = 3,
    ),
    ppc_cold_flights_pval = round(
        prob_of(yr -> cold_failures(yr) >= cold_failures(distress), y_rep_logit; rng = Xoshiro(32), n_draws = 1_500);
        digits = 3,
    ),
)

# Plotting the posterior dose–response curve (median, 50% band, and 90% band)
# from $30^\circ\text{F}$ to $83^\circ\text{F}$ alongside the posterior risk
# distributions at $31^\circ\text{F}$, $60^\circ\text{F}$, and $75^\circ\text{F}$:

let
    tg = collect(range(30.0, 83.0; length = 160))
    zg = standardize_temp(tg)
    pmat = [logistic_prob(d.α + d.β * z) for d in draws_logit, z in zg]
    q05 = [quantile(view(pmat, :, j), 0.05) for j in eachindex(tg)]
    q25 = [quantile(view(pmat, :, j), 0.25) for j in eachindex(tg)]
    q50 = [quantile(view(pmat, :, j), 0.50) for j in eachindex(tg)]
    q75 = [quantile(view(pmat, :, j), 0.75) for j in eachindex(tg)]
    q95 = [quantile(view(pmat, :, j), 0.95) for j in eachindex(tg)]

    fig = Figure(size = (880, 350), figure_padding = 16)

    ax1 = Axis(
        fig[1, 1];
        title = "O-Ring Distress Probability vs Launch Temperature",
        titlesize = 13,
        xlabel = "Ambient temperature (°F)",
        ylabel = "P(O-ring thermal distress)",
        limits = ((29, 84), (-0.05, 1.06)),
    )
    band!(ax1, tg, q05, q95; color = (:steelblue, 0.20), label = "90% credible band")
    band!(ax1, tg, q25, q75; color = (:steelblue, 0.35), label = "50% credible band")
    lines!(ax1, tg, q50; color = :steelblue, linewidth = 2.6, label = "Posterior median")
    vlines!(ax1, [31.0]; color = :crimson, linestyle = :dash, linewidth = 2.2, label = "31°F launch forecast")
    scatter!(ax1, temps_F, Float64.(distress); color = :black, markersize = 8, label = "Observed flights (23)")
    axislegend(ax1; position = :lb, labelsize = 9.5)

    ax2 = Axis(
        fig[1, 2];
        title = "Posterior Distress Probability by Temperature",
        titlesize = 13,
        xlabel = "Predicted failure probability",
        ylabel = "Posterior draws",
    )
    p_60_draws = [logistic_prob(d.α + d.β * standardize_temp(60.0)) for d in draws_logit]
    hist!(ax2, p_75_draws; bins = 0.0:0.04:1.0, color = (:teal, 0.60), label = "75°F (warm)")
    hist!(ax2, p_60_draws; bins = 0.0:0.04:1.0, color = (:darkorange, 0.60), label = "60°F (cool)")
    hist!(ax2, p_31_draws; bins = 0.0:0.04:1.0, color = (:crimson, 0.70), label = "31°F (launch day)")
    axislegend(ax2; position = :ct, labelsize = 10)

    fig
end
