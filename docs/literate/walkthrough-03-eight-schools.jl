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
using CairoMakie #hide
using Random: Xoshiro
using Statistics: mean, median, quantile

CairoMakie.activate!(type = "svg"); #hide

# ## 1. The Eight Schools Dataset & Pooling Extremes
#
# Notice how wide the within-school sampling standard errors $\sigma_j \in [9, 18]$
# are compared against the precision-weighted complete-pooling average:

schools   = ["A", "B", "C", "D", "E", "F", "G", "H"]
y_schools = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
σ_schools = [15.0, 10.0, 16.0, 11.0,  9.0, 11.0, 10.0, 18.0]

inv_var = 1.0 ./ (σ_schools .^ 2)
pooled_mean = sum(y_schools .* inv_var) / sum(inv_var)
round(pooled_mean; digits = 2)

# Plotting the raw school estimates $y_j \pm 1\,\text{SE}$ against the dashed
# complete-pooling line shows why neither extreme is satisfactory on its own:

let #hide
    fig = Figure(size = (720, 340), figure_padding = 14) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 1: Raw School Estimates (yⱼ ± 1 SE) vs Complete Pooling", #hide
        titlesize = 13, #hide
        xlabel = "Estimated SAT-V coaching effect (points)", #hide
        ylabel = "School", #hide
        yticks = (1:8, schools), #hide
    ) #hide
    vlines!(ax, [pooled_mean]; color = :teal, linestyle = :dash, linewidth = 2.2, label = "Complete pooling (μ̂ = $(round(pooled_mean; digits = 2)))") #hide
    vlines!(ax, [0.0]; color = (:black, 0.35), linestyle = :dot, linewidth = 1.5) #hide
    rangebars!(ax, 1:8, y_schools .- σ_schools, y_schools .+ σ_schools; direction = :x, color = :darkorange, whiskerwidth = 7, linewidth = 2.2) #hide
    scatter!(ax, y_schools, 1:8; color = :darkorange, markersize = 10, label = "No pooling (yⱼ ± σⱼ)") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 10, tellwidth = false, patchsize = (16, 9), colgap = 14) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Non-Centered Hierarchical `@model` & Funnel Geometry
#
# Writing the non-centered parameterization ($\theta_j = \mu + \tau z_j$ with
# $z_j \sim \mathcal{N}(0, 1)$) decouples `(μ, τ, z)` when $\tau \to 0$. Because
# Tilde draws are native Julia `NamedTuple`s, vector latents like `d.z` stay intact
# as `Vector{Float64}`s instead of getting flattened into `"z[1]"`, `"z[2]"` keys:

eight_schools = @model σ begin
    μ ~ Normal(0.0, 10.0)
    τ ~ HalfCauchy(5.0)
    z ~ Normal(0.0, 1.0)^length(σ)
    θ = μ .+ τ .* z
    y ~ For(eachindex(σ)) do j
        Normal(θ[j], σ[j])
    end
    return y
end;

post_schools = eight_schools(σ_schools) | (y = y_schools,)
draws_schools = sample(Xoshiro(4), post_schools, 2_500);

(
    μ_median_80ci = round.(quantile([d.μ for d in draws_schools], [0.10, 0.50, 0.90]); digits = 2),
    τ_median_80ci = round.(quantile([d.τ for d in draws_schools], [0.10, 0.50, 0.90]); digits = 2),
)

# Inspecting the joint draws of $(\mu, \tau)$ and the funnel geometry
# $(\theta_1, \log_{10} \tau)$ confirms smooth exploration all the way down into
# the narrow neck at small $\tau$:

let #hide
    μs = [d.μ for d in draws_schools] #hide
    τs = [d.τ for d in draws_schools] #hide
    θ1s = [d.μ + d.τ * d.z[1] for d in draws_schools] #hide
    fig = Figure(size = (880, 365), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 2a: Hyperparameter Posterior Draws (μ, τ)", #hide
        titlesize = 13, #hide
        xlabel = "Population mean μ", #hide
        ylabel = "Between-school SD τ", #hide
        limits = ((-12, 26), (0, 26)), #hide
    ) #hide
    scatter!(ax1, μs, τs; color = (:steelblue, 0.28), markersize = 6, label = "(μ, τ) draws") #hide
    vlines!(ax1, [median(μs)]; color = :black, linestyle = :dash, linewidth = 1.8, label = "Median μ = $(round(median(μs); digits = 1))") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 12) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 2b: Smooth Non-Centered Exploration of Neal's Funnel", #hide
        titlesize = 13, #hide
        xlabel = "School A effect θ₁ = μ + τ z₁", #hide
        ylabel = "log₁₀(τ)", #hide
        limits = ((-18, 42), (-2.4, 1.6)), #hide
    ) #hide
    scatter!(ax2, θ1s, log10.(τs); color = (:teal, 0.28), markersize = 6, label = "(θ₁, log₁₀ τ) draws") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9)) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Partial-Pooling Shrinkage Across Schools
#
# Reconstructing `θ = d.μ .+ d.τ .* d.z` across posterior draws shows noisy
# extremes like School A ($+28 \pm 15$) and School C ($-3 \pm 16$) shrinking
# smoothly toward the shared population mean $\approx +8$:

θ_draws   = [d.μ .+ d.τ .* d.z for d in draws_schools]
θ_medians = [median(θ[j] for θ in θ_draws) for j in 1:8]
θ_lo80    = [quantile([θ[j] for θ in θ_draws], 0.10) for j in 1:8]
θ_hi80    = [quantile([θ[j] for θ in θ_draws], 0.90) for j in 1:8];

(
    school_A = (raw = y_schools[1], shrunk_median = round(θ_medians[1]; digits = 2)),
    school_C = (raw = y_schools[3], shrunk_median = round(θ_medians[3]; digits = 2)),
)

# Plotting the partial-pooling forest plot alongside conditional shrinkage curves
# $\mathbb{E}[\theta_j \mid \tau, y]$ as $\tau$ varies from complete pooling ($\tau = 0$)
# toward no pooling ($\tau \to \infty$):

let #hide
    fig = Figure(size = (880, 395), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 3a: No Pooling vs Partial Pooling (±80% Intervals)", #hide
        titlesize = 13, #hide
        xlabel = "Coaching effect (SAT-V points)", #hide
        ylabel = "School", #hide
        yticks = (1:8, schools), #hide
    ) #hide
    vlines!(ax1, [median(d.μ for d in draws_schools)]; color = (:black, 0.5), linestyle = :dash, linewidth = 1.8, label = "Posterior median μ") #hide
    ys_idx = collect(1:8) #hide
    z80 = 1.28155 #hide
    rangebars!(ax1, ys_idx .+ 0.16, y_schools .- z80 .* σ_schools, y_schools .+ z80 .* σ_schools; direction = :x, color = (:darkorange, 0.7), whiskerwidth = 6, linewidth = 1.8) #hide
    scatter!(ax1, y_schools, ys_idx .+ 0.16; color = :darkorange, markersize = 8, label = "No pooling (yⱼ ± 80% SE)") #hide
    rangebars!(ax1, ys_idx .- 0.16, θ_lo80, θ_hi80; direction = :x, color = :steelblue, whiskerwidth = 6, linewidth = 2.4) #hide
    scatter!(ax1, θ_medians, ys_idx .- 0.16; color = :steelblue, markersize = 9, label = "Partial pooling (posterior)") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 3b: Conditional Shrinkage Profile E[θⱼ | τ, y]", #hide
        titlesize = 13, #hide
        xlabel = "Between-school standard deviation τ", #hide
        ylabel = "Conditional mean E[θⱼ | τ, y]", #hide
    ) #hide
    τ_grid = collect(range(0.01, 25.0; length = 120)) #hide
    for j in 1:8 #hide
        curve = Float64[] #hide
        for τv in τ_grid #hide
            w = 1.0 ./ (σ_schools .^ 2 .+ τv^2) #hide
            μ_hat = sum(w .* y_schools) / sum(w) #hide
            shrink = τv^2 / (τv^2 + σ_schools[j]^2) #hide
            push!(curve, (1.0 - shrink) * μ_hat + shrink * y_schools[j]) #hide
        end #hide
        is_a = (j == 1) #hide
        lines!(ax2, τ_grid, curve; linewidth = is_a ? 2.6 : 1.6, color = is_a ? :crimson : (:steelblue, 0.7), label = is_a ? "School A (y₁ = 28)" : (j == 2 ? "Schools B–H" : nothing)) #hide
    end #hide
    vlines!(ax2, [median(d.τ for d in draws_schools)]; color = :black, linestyle = :dot, linewidth = 2.0, label = "Posterior median τ") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 4. Posterior Predictive Check (`y_rep`)
#
# Is School A's observed $+28$ unexpectedly extreme under partial pooling?
# Replicating datasets via [`predictive`](@ref) shows that once
# sampling noise $\sigma_j \in [9, 18]$ is included, replicated maxima $\ge 28$
# occur routinely:

y_rep_schools = predictive(post_schools, draws_schools)

(
    pval_max_ge_28 = round(
        prob_of(yr -> maximum(yr) >= maximum(y_schools), y_rep_schools; rng = Xoshiro(14), n_draws = 2_000);
        digits = 3,
    ),
    pval_min_le_minus3 = round(
        prob_of(yr -> minimum(yr) <= minimum(y_schools), y_rep_schools; rng = Xoshiro(15), n_draws = 2_000);
        digits = 3,
    ),
)

# Plotting school-by-school 90% `y_rep` predictive intervals alongside the
# replicated maximum distribution $\max_j y_{\text{rep}, j}$:

let #hide
    reps = rand(Xoshiro(44), y_rep_schools, 1_500) #hide
    rep_lo  = [quantile([r[j] for r in reps], 0.05) for j in 1:8] #hide
    rep_med = [quantile([r[j] for r in reps], 0.50) for j in 1:8] #hide
    rep_hi  = [quantile([r[j] for r in reps], 0.95) for j in 1:8] #hide
    max_reps = [maximum(r) for r in reps] #hide
    fig = Figure(size = (880, 375), figure_padding = 15) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "Step 4a: School-Level 90% Posterior Predictive Intervals", #hide
        titlesize = 13, #hide
        xlabel = "School", #hide
        ylabel = "Observed vs replicated y_rep", #hide
        xticks = (1:8, schools), #hide
    ) #hide
    rangebars!(ax1, 1:8, rep_lo, rep_hi; color = (:steelblue, 0.75), whiskerwidth = 9, linewidth = 2.4) #hide
    scatter!(ax1, 1:8, rep_med; color = :steelblue, markersize = 9, label = "y_rep median & 90% PI") #hide
    scatter!(ax1, 1:8, y_schools; color = :crimson, marker = :diamond, markersize = 11, label = "Observed yⱼ") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 12) #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Step 4b: PPC on Largest School Estimate max(y_rep)", #hide
        titlesize = 13, #hide
        xlabel = "maxⱼ y_rep[j]", #hide
        ylabel = "Replicated datasets", #hide
    ) #hide
    hist!(ax2, max_reps; bins = 28, color = (:steelblue, 0.70), label = "max(y_rep) draws") #hide
    vlines!(ax2, [maximum(y_schools)]; color = :crimson, linestyle = :dash, linewidth = 2.4, label = "Observed max = 28") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9), colgap = 12) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
