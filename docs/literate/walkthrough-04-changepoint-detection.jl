# # Discrete Change-Point Detection: UK Coal-Mining Disasters
#
# Change-point models combine **discrete** latent parameters (the unknown year
# $\tau$ when a regime shift occurred) with **continuous** parameters (the
# event rates before and after $\tau$). Whereas gradient-only systems require
# manually marginalizing out $\tau$ via `log_sum_exp` loops, Tilde lets you write
# the generative model directly with [`Categorical`](@ref), and [`sample`](@ref)
# automatically pairs exact Categorical Gibbs updates on $\tau$ with continuous
# slice updates on the Poisson rates.

using Tilde
using CairoMakie #hide
using Tilde: Categorical
using Random: Xoshiro
using Statistics: mean, median, quantile

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Historical Annual Disaster Counts (1851–1962)
#
# Jarrett's (1979) dataset records the annual count of UK coal-mining disasters
# involving ten or more fatalities across $T = 112$ years:

years = collect(1851:1962)
disasters = [
    4, 5, 4, 1, 0, 4, 3, 4, 0, 6, 3, 3, 4, 0, 2, 6, 3, 3, 5, 4, 5, 3, 1, 4, 4, 1, 5, 5,
    3, 4, 2, 5, 2, 2, 3, 4, 2, 1, 3, 2, 2, 1, 1, 1, 1, 3, 0, 0, 1, 0, 1, 1, 0, 0, 3, 1,
    0, 3, 2, 2, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0, 1, 1, 0, 2, 3, 3, 1, 1,
    2, 1, 1, 1, 1, 2, 4, 2, 0, 0, 0, 1, 4, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1,
];

# Plotting the raw annual counts alongside the cumulative disaster curve immediately
# reveals a sharp break in slope near the late 1880s:

let #hide
    fig = Figure(size = (880, 355), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 1a: Annual UK Coal-Mining Disasters (1851–1962)", #hide
        titlesize = 13, #hide
        xlabel = "Year", #hide
        ylabel = "Disasters per year", #hide
    ) #hide
    barplot!(ax1, years, disasters; color = (:steelblue, 0.78), width = 0.85, label = "Annual count") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9)) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 1b: Cumulative Disasters (Slope = Annual Rate)", #hide
        titlesize = 13, #hide
        xlabel = "Year", #hide
        ylabel = "Cumulative disasters", #hide
    ) #hide
    lines!(ax2, years, cumsum(disasters); color = :crimson, linewidth = 2.6, label = "Observed cumulative count") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9)) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Mixed Discrete/Continuous `@model` & Parameter Posteriors
#
# Place a uniform discrete prior over the $T$ candidate switchpoint indices and
# exponential priors on the pre- and post-change annual rates:

changepoint = @model T begin
    τ ~ Categorical(fill(1.0 / T, T))
    early ~ Exponential(1.0)
    late  ~ Exponential(1.0)
    y ~ For(1:T) do t
        Poisson(t <= τ ? early : late)
    end
    return y
end;

post_cp = changepoint(length(years)) | (y = disasters,)
draws_cp = sample(Xoshiro(5), post_cp, 1_500; burnin = 400)
switch_years = [years[d.τ] for d in draws_cp];

(
    switch_year_90ci = round.(Int, quantile(switch_years, [0.05, 0.50, 0.95])),
    early_vs_late_mean = (
        early = round(mean(d.early for d in draws_cp); digits = 2),
        late  = round(mean(d.late for d in draws_cp); digits = 2),
    ),
)

# Plotting the discrete posterior $P(\tau \mid y)$ alongside the pre- and
# post-change Poisson rate posteriors shows a $\approx 70\%$ drop in disaster
# frequency localized tightly around **1890**:

let #hide
    yr_probs = [count(==(y), switch_years) / length(switch_years) for y in years] #hide
    fig = Figure(size = (880, 380), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 2a: Posterior Switchpoint Year P(τ = year | y)", #hide
        titlesize = 13, #hide
        xlabel = "Candidate switchpoint year", #hide
        ylabel = "Posterior probability", #hide
        limits = ((1880, 1903), (-0.01, maximum(yr_probs) * 1.18)), #hide
    ) #hide
    barplot!(ax1, years, yr_probs; color = :crimson, width = 0.8, label = "P(τ | y)") #hide
    vlines!(ax1, [median(switch_years)]; color = :black, linestyle = :dash, linewidth = 2.0, label = "Median = $(round(Int, median(switch_years)))") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 12) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 2b: Pre- vs Post-Change Annual Rate Posteriors", #hide
        titlesize = 13, #hide
        xlabel = "Poisson disaster rate λ (events / year)", #hide
        ylabel = "Posterior draws", #hide
    ) #hide
    hist!(ax2, [d.late for d in draws_cp]; bins = 24, color = (:teal, 0.72), label = "Post-switch (late ≈ 0.9/yr)") #hide
    hist!(ax2, [d.early for d in draws_cp]; bins = 24, color = (:darkorange, 0.72), label = "Pre-switch (early ≈ 3.1/yr)") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Smoothed Posterior Rate Trajectory Across Switchpoint Uncertainty
#
# Although each individual draw `(τ, early, late)` defines a sharp step function,
# averaging `t <= d.τ ? d.early : d.late` across posterior draws yields a smooth
# posterior rate trajectory $\mathbb{E}[\lambda_t \mid y]$ reflecting uncertainty
# over the exact transition year:

T_len = length(years)
rate_mat = [t <= d.τ ? d.early : d.late for d in draws_cp, t in 1:T_len]
rate_mean = [mean(view(rate_mat, :, t)) for t in 1:T_len];

let #hide
    r_lo = [quantile(view(rate_mat, :, t), 0.05) for t in 1:T_len] #hide
    r_hi = [quantile(view(rate_mat, :, t), 0.95) for t in 1:T_len] #hide
    fig = Figure(size = (780, 355), figure_padding = 14) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 3: Posterior Expected Rate Trajectory E[λₜ | y] & 90% Band", #hide
        titlesize = 13, #hide
        xlabel = "Year", #hide
        ylabel = "Disasters per year", #hide
    ) #hide
    scatter!(ax, years, disasters; color = (:black, 0.60), markersize = 6.5, label = "Observed annual count") #hide
    band!(ax, years, r_lo, r_hi; color = (:steelblue, 0.30), label = "90% credible band") #hide
    lines!(ax, years, rate_mean; color = :steelblue, linewidth = 2.8, label = "Posterior mean rate E[λₜ | y]") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 10, tellwidth = false, patchsize = (16, 9), colgap = 14) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 4. Posterior Predictive Check (`y_rep`)
#
# Replicating 112-year count trajectories via [`predictive`](@ref)
# verifies that the two-regime Poisson model accurately captures both the
# cumulative count envelope and the pre-/post-1890 regime totals:

y_rep_cp = predictive(post_cp, draws_cp)
pre_1890_sum(y)  = sum(@view y[1:40])
post_1890_sum(y) = sum(@view y[41:end])

(
    ppc_pre_1890_pval = round(
        prob_of(yr -> pre_1890_sum(yr) >= pre_1890_sum(disasters), y_rep_cp; rng = Xoshiro(21), n_draws = 1_500);
        digits = 3,
    ),
    ppc_post_1890_pval = round(
        prob_of(yr -> post_1890_sum(yr) >= post_1890_sum(disasters), y_rep_cp; rng = Xoshiro(22), n_draws = 1_500);
        digits = 3,
    ),
)

# Plotting the 90% posterior predictive cumulative-count envelope alongside the
# replicated regime totals:

let #hide
    reps = rand(Xoshiro(33), y_rep_cp, 1_000) #hide
    cum_mat = stack(cumsum.(reps)) #hide
    c_lo  = [quantile(view(cum_mat, t, :), 0.05) for t in 1:T_len] #hide
    c_med = [quantile(view(cum_mat, t, :), 0.50) for t in 1:T_len] #hide
    c_hi  = [quantile(view(cum_mat, t, :), 0.95) for t in 1:T_len] #hide
    fig = Figure(size = (880, 390), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 4a: Replicated Cumulative Disaster Envelope (90% PI)", #hide
        titlesize = 13, #hide
        xlabel = "Year", #hide
        ylabel = "Cumulative disasters", #hide
    ) #hide
    band!(ax1, years, c_lo, c_hi; color = (:steelblue, 0.28), label = "y_rep 90% envelope") #hide
    lines!(ax1, years, c_med; color = :steelblue, linestyle = :dash, linewidth = 2.0, label = "y_rep median") #hide
    lines!(ax1, years, cumsum(disasters); color = :crimson, linewidth = 2.5, label = "Observed cumulative") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 4b: Regime Totals PPC (Pre-1890 vs Post-1890)", #hide
        titlesize = 13, #hide
        xlabel = "Total disasters in regime", #hide
        ylabel = "Replicated datasets", #hide
    ) #hide
    hist!(ax2, [post_1890_sum(r) for r in reps]; bins = 22, color = (:teal, 0.65), label = "Post-1890 y_rep") #hide
    vlines!(ax2, [post_1890_sum(disasters)]; color = :teal, linestyle = :dash, linewidth = 2.4, label = "Obs post = $(post_1890_sum(disasters))") #hide
    hist!(ax2, [pre_1890_sum(r) for r in reps]; bins = 22, color = (:darkorange, 0.65), label = "Pre-1890 y_rep") #hide
    vlines!(ax2, [pre_1890_sum(disasters)]; color = :crimson, linestyle = :dash, linewidth = 2.4, label = "Obs pre = $(pre_1890_sum(disasters))") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
