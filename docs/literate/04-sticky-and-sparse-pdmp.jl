# # Exact Spike-and-Slab & Sparse Graphical PDMPs
#
# Discrete-time HMC/NUTS cannot place exact Dirac point mass at zero (requiring
# continuous horseshoe/lasso relaxations) and must compute full $O(d)$ gradients
# at every leapfrog step. Because Tilde emits `0`-byte single-coordinate partial
# derivatives `∂neglogp(x, i)` via [`pdmp_functions`](@ref), it drives continuous-time
# Piecewise-Deterministic Markov Processes (`ZigZagBoomerang.jl`) natively.

using Tilde
using CairoMakie #hide
using ForwardDiff
using ZigZagBoomerang
const ZZB = ZigZagBoomerang
using ZigZagBoomerang:
    StickyBarriers, StructuredTarget, StickyUpperBounds, StickyFlow, EndTime, stickyzz
using LinearAlgebra
using SparseArrays
using Random: Xoshiro
using Statistics: mean, std, cor, quantile #hide

CairoMakie.activate!(type = "svg"); #hide
_partial_alloc(F, x, i) = @allocated F.∂neglogp(x, i); #hide

# ## 1. Sticky Zig-Zag: Exact Dirac Sparsity on Logistic Regression
#
# In Sticky Zig-Zag, each coordinate freezes at exact `0.0` for an exponentially
# distributed holding time controlled by rate `κ`, sampling directly from a
# spike-and-slab posterior $\bigotimes_j (w\,\mathcal{N}(0,1) + (1-w)\,\delta_0)$:

sparse_lr = @model (Xt, y) begin
    d, n = size(Xt)
    θ ~ Normal()^d
    for j in 1:n
        y[j] ~ Bernoulli(logitp = dot(view(Xt, :, j), θ))
    end
end;

rng = Xoshiro(11)
n_obs, d_cov = 800, 12
X = hcat(ones(n_obs), randn(rng, n_obs, d_cov - 1))
Xt = Matrix(X')
β_true = [-0.8, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, -0.9, 0.0, 0.0, 0.0, 0.0]
y_obs = [rand(rng, Bernoulli(logitp = dot(view(Xt, :, j), β_true))) for j in 1:n_obs];

post_lr = sparse_lr(Xt, y_obs) | (y = y_obs,)
F_lr = pdmp_functions(post_lr)
x0 = zeros(F_lr.dim)
F_lr.∂neglogp(x0, 1)

Γ = sparse(1.0I, d_cov, d_cov)
v0 = rand(rng, (-1.0, 1.0), d_cov)
barriers = [StickyBarriers((0.0, 0.0), (:sticky, :sticky), (0.04, 0.04)) for _ in 1:d_cov]
target = StructuredTarget([i => 1:d_cov for i in 1:d_cov], F_lr.∂neglogp)
flow = StickyFlow(ZigZag(Γ, zeros(d_cov)))
bounds = StickyUpperBounds(target.G, [i => [i] for i in 1:d_cov], Γ, fill(0.2, d_cov); adapt = true, strong = false, multiplier = 1.7)

trace_lr, _, _, _ = stickyzz((zeros(d_cov), copy(x0), copy(v0)), target, flow, bounds, barriers, EndTime(180.0); progress = false)
ts_lr, xs_lr = ZZB.sep(ZZB.discretize(trace_lr, 0.5))
kept_lr = @view xs_lr[40:end]

active_idx = findall(!iszero, β_true)
incl_probs = [mean(x -> !iszero(x[j]), kept_lr) for j in 1:d_cov];

(
    partial_alloc_bytes = _partial_alloc(F_lr, x0, 1),
    active_inclusion_probs = round.(incl_probs[active_idx]; digits = 3),
    inactive_mean_inclusion_prob = round(mean(incl_probs[findall(iszero, β_true)]); digits = 3),
)

# Plotting the continuous-time Sticky Zig-Zag trajectories (notice inactive
# coordinates $\theta_2, \theta_5$ freezing **flat on exact zero**!) alongside
# posterior inclusion probabilities $P(\theta_j \neq 0 \mid y)$ across all 12 features:

let #hide
    fig = Figure(size = (880, 395), figure_padding = 15) #hide
    win = findall(t -> 105.0 <= t <= 180.0, ts_lr) #hide
    ax1 = Axis(fig[1, 1]; title = "Sticky Zig-Zag Paths: Active vs Frozen-at-Zero Coordinates", titlesize = 12, xlabel = "Continuous PDMP time t (post-warmup)", ylabel = "Coordinate value θⱼ(t)") #hide
    hlines!(ax1, [0.0]; color = (:black, 0.35), linestyle = :dot) #hide
    lines!(ax1, ts_lr[win], [xs_lr[k][4] for k in win]; color = :steelblue, linewidth = 2.2, label = "θ₄ (true = 1.1)") #hide
    lines!(ax1, ts_lr[win], [xs_lr[k][8] for k in win]; color = :teal, linewidth = 2.0, label = "θ₈ (true = -0.9)") #hide
    lines!(ax1, ts_lr[win], [xs_lr[k][2] for k in win]; color = :crimson, linewidth = 2.2, label = "θ₂ (sticks at 0.0)") #hide
    lines!(ax1, ts_lr[win], [xs_lr[k][5] for k in win]; color = :darkorange, linestyle = :dash, linewidth = 1.9, label = "θ₅ (sticks at 0.0)") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis(fig[1, 2]; title = "Spike-and-Slab Inclusion Probabilities P(θⱼ ≠ 0 | y)", titlesize = 12, xlabel = "Feature index j", ylabel = "Posterior inclusion probability", xticks = 1:12, limits = ((0.3, 12.7), (-0.06, 1.12))) #hide
    clrs = [iszero(b) ? :darkorange : :steelblue for b in β_true] #hide
    barplot!(ax2, 1:12, incl_probs; color = clrs) #hide
    scatter!(ax2, active_idx, ones(length(active_idx)); color = :steelblue, markersize = 10, label = "True active (1, 4, 8)") #hide
    scatter!(ax2, findall(iszero, β_true), zeros(count(iszero, β_true)); color = :darkorange, marker = :xcross, markersize = 10, label = "True zero features") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Factorized Graphical Zig-Zag on a Latent AR(1) State-Space Model
#
# Next we smooth a 30-step latent Gaussian AR(1) trajectory using array-argument
# latent sites and compare `ZigZagBoomerang.spdmp` against the exact tridiagonal
# Kalman smoother:

ar1_smoother = @model (x, y, ρ, σ, σ_obs) begin
    T = length(y)
    x[1] ~ Normal(σ = σ / sqrt(1 - ρ^2))
    y[1] ~ Normal(μ = x[1], σ = σ_obs)
    for t in 2:T
        x[t] ~ Normal(μ = ρ * x[t - 1], σ = σ)
        y[t] ~ Normal(μ = x[t], σ = σ_obs)
    end
end;

T_steps, ρ, σ, σ_obs = 30, 0.85, 0.5, 0.4
sim = rand(rng, ar1_smoother(zeros(T_steps), zeros(T_steps), ρ, σ, σ_obs))

inv_σ2, inv_obs2 = 1 / σ^2, 1 / σ_obs^2
diag_q = fill((1 + ρ^2) * inv_σ2 + inv_obs2, T_steps)
diag_q[1] = diag_q[end] = inv_σ2 + inv_obs2
Q = SymTridiagonal(diag_q, fill(-ρ * inv_σ2, T_steps - 1))
μ_kalman = Q \ (sim.y .* inv_obs2)

post_ar = ar1_smoother(zeros(T_steps), sim.y, ρ, σ, σ_obs) | (y = sim.y,)
F_ar = pdmp_functions(post_ar)
F_ar.∂neglogp(μ_kalman, 1)

trace_ar, _, _ = ZZB.spdmp(
    F_ar.∂neglogp, 0.0, copy(μ_kalman), rand(rng, (-1.0, 1.0), T_steps),
    500.0, fill(0.5, T_steps), ZigZag(sparse(Q), μ_kalman); adapt = true,
)
_, xs_ar = ZZB.sep(ZZB.discretize(trace_ar, 1.0));

(
    partial_alloc_bytes = _partial_alloc(F_ar, μ_kalman, 1),
    correlation_with_kalman_mean = round(cor(mean(xs_ar), μ_kalman); digits = 4),
    max_abs_mean_error = round(maximum(abs, mean(xs_ar) .- μ_kalman); digits = 3),
)

# Plotting the Graphical Zig-Zag posterior mean and 90% credible ribbon against
# the exact tridiagonal Kalman smoother and raw noisy observations:

let #hide
    fig = Figure(size = (780, 380), figure_padding = 15) #hide
    ts = collect(1:T_steps) #hide
    zz_mean = mean(xs_ar) #hide
    zz_lo = [quantile([x[t] for x in xs_ar], 0.05) for t in 1:T_steps] #hide
    zz_hi = [quantile([x[t] for x in xs_ar], 0.95) for t in 1:T_steps] #hide
    ax = Axis(fig[1, 1]; title = "Graphical Zig-Zag State-Space Smoother vs Exact Tridiagonal Kalman Smoother", titlesize = 12.5, xlabel = "Time step t", ylabel = "State / observation") #hide
    band!(ax, ts, zz_lo, zz_hi; color = (:steelblue, 0.26), label = "Graphical Zig-Zag 90% band") #hide
    lines!(ax, ts, zz_mean; color = :steelblue, linewidth = 2.8, label = "Graphical Zig-Zag mean") #hide
    lines!(ax, ts, μ_kalman; color = :crimson, linestyle = :dash, linewidth = 2.2, label = "Exact Kalman smoother mean") #hide
    lines!(ax, ts, sim.x; color = (:black, 0.55), linestyle = :dot, linewidth = 1.8, label = "True latent xₜ") #hide
    scatter!(ax, ts, sim.y; color = :darkorange, markersize = 7.5, label = "Noisy observations yₜ") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 14, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
