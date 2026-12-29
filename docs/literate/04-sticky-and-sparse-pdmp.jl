# # Exact Spike-and-Slab & Sparse Graphical PDMPs
#
# Discrete-time HMC/NUTS cannot place exact Dirac point mass at zero (requiring
# continuous horseshoe/lasso relaxations) and must compute full $O(d)$ gradients
# at every leapfrog step. Because Tilde emits `0`-byte single-coordinate partial
# derivatives `∂neglogp(x, i)` via `pdmp_functions`, it drives continuous-time
# Piecewise-Deterministic Markov Processes (`ZigZagBoomerang.jl`) natively.

using Tilde
using ForwardDiff
using ZigZagBoomerang
const ZZB = ZigZagBoomerang
using ZigZagBoomerang:
    StickyBarriers, StructuredTarget, StickyUpperBounds, StickyFlow, EndTime, stickyzz
using LinearAlgebra
using SparseArrays
using Random: Xoshiro
using Statistics: mean, std, cor

_partial_alloc(F, x, i) = @allocated F.∂neglogp(x, i)

# ## 1. Sticky Zig-Zag: Exact Dirac Sparsity on Logistic Regression
#
# In Sticky Zig-Zag, each coordinate freezes at `0.0` for an exponentially
# distributed holding time controlled by rate `κ`, sampling directly from a
# spike-and-slab posterior $\bigotimes_j (w\,\mathcal{N}(0,1) + (1-w)\,\delta_0)$:

sparse_lr = @model (Xt, y) begin
    d, n = size(Xt)
    θ ~ Normal()^d
    for j in 1:n
        y[j] ~ Bernoulli(logitp = dot(view(Xt, :, j), θ))
    end
end

rng = Xoshiro(11)
n_obs, d_cov = 800, 12
X = hcat(ones(n_obs), randn(rng, n_obs, d_cov - 1))
Xt = Matrix(X')
β_true = [-0.8, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, -0.9, 0.0, 0.0, 0.0, 0.0]
y_obs = [rand(rng, Bernoulli(logitp = dot(view(Xt, :, j), β_true))) for j in 1:n_obs]

post_lr = sparse_lr(Xt, y_obs) | (y = y_obs,)
F_lr = pdmp_functions(post_lr)
x0 = zeros(F_lr.dim)
F_lr.∂neglogp(x0, 1)
@assert _partial_alloc(F_lr, x0, 1) == 0

Γ = sparse(1.0I, d_cov, d_cov)
v0 = rand(rng, (-1.0, 1.0), d_cov)
barriers = [StickyBarriers((0.0, 0.0), (:sticky, :sticky), (0.04, 0.04)) for _ in 1:d_cov]
target = StructuredTarget([i => 1:d_cov for i in 1:d_cov], F_lr.∂neglogp)
flow = StickyFlow(ZigZag(Γ, zeros(d_cov)))
G1 = [i => [i] for i in 1:d_cov]
bounds = StickyUpperBounds(target.G, G1, Γ, fill(0.2, d_cov); adapt = true, strong = false, multiplier = 1.7)

trace_lr, _, _, acc_lr = stickyzz((zeros(d_cov), copy(x0), copy(v0)), target, flow, bounds, barriers, EndTime(180.0); progress = false)
_, xs_lr = ZZB.sep(ZZB.discretize(trace_lr, 0.5))
kept_lr = @view xs_lr[40:end]

active_idx = findall(!iszero, β_true)
inactive_idx = findall(iszero, β_true)
incl_probs = [mean(x -> !iszero(x[j]), kept_lr) for j in 1:d_cov]

(
    partial_alloc_bytes = _partial_alloc(F_lr, x0, 1),
    active_inclusion_probs = round.(incl_probs[active_idx]; digits = 3),
    inactive_mean_inclusion_prob = round(mean(incl_probs[inactive_idx]); digits = 3),
    active_posterior_means = round.(mean(kept_lr)[active_idx]; digits = 3),
    active_truth = β_true[active_idx],
)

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
end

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
@assert _partial_alloc(F_ar, μ_kalman, 1) == 0

trace_ar, _, _ = ZZB.spdmp(
    F_ar.∂neglogp,
    0.0,
    copy(μ_kalman),
    rand(rng, (-1.0, 1.0), T_steps),
    500.0,
    fill(0.5, T_steps),
    ZigZag(sparse(Q), μ_kalman);
    adapt = true,
)
_, xs_ar = ZZB.sep(ZZB.discretize(trace_ar, 1.0))

(
    partial_alloc_bytes = _partial_alloc(F_ar, μ_kalman, 1),
    correlation_with_kalman_mean = round(cor(mean(xs_ar), μ_kalman); digits = 4),
    max_abs_mean_error = round(maximum(abs, mean(xs_ar) .- μ_kalman); digits = 3),
)
