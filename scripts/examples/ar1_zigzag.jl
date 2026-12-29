# Latent Gaussian AR(1) state-space smoothing using array-argument latent sites
# and sparse factorized Zig-Zag (`ZigZagBoomerang.spdmp`), validated against the
# closed-form tridiagonal precision (Kalman smoother) posterior.
#
# Run with:
#   julia +rc --project=benchmarks scripts/examples/ar1_zigzag.jl

using Tilde
using ForwardDiff
using ZigZagBoomerang
const ZZB = ZigZagBoomerang
using LinearAlgebra
using SparseArrays
using Random: Xoshiro
using Statistics: mean, std, cor

ar1_statespace = @model (x, y, ρ, σ, σ_obs) begin
    T = length(y)
    x[1] ~ Normal(σ = σ / sqrt(1 - ρ^2))
    y[1] ~ Normal(μ = x[1], σ = σ_obs)
    for t in 2:T
        x[t] ~ Normal(μ = ρ * x[t - 1], σ = σ)
        y[t] ~ Normal(μ = x[t], σ = σ_obs)
    end
end

function exact_ar1_smoother(y, ρ, σ, σ_obs)
    T = length(y)
    inv_σ2 = 1.0 / σ^2
    inv_obs2 = 1.0 / σ_obs^2
    d0 = fill((1 + ρ^2) * inv_σ2 + inv_obs2, T)
    d0[1] = inv_σ2 + inv_obs2
    d0[end] = inv_σ2 + inv_obs2
    off = fill(-ρ * inv_σ2, T - 1)
    Q = SymTridiagonal(d0, off)
    μ_exact = Q \ (y .* inv_obs2)
    sd_exact = sqrt.(diag(inv(Matrix(Q))))
    return μ_exact, sd_exact, sparse(Q)
end

_partial_alloc(F, x, i) = @allocated F.∂neglogp(x, i)

function ar1_zigzag_demo(; T_steps = 50, horizon = 1_000.0, ρ = 0.85, σ = 0.5, σ_obs = 0.4, seed = 7)
    rng = Xoshiro(seed)

    # Forward-simulate (x, y) from the Tilde generative model
    sim = rand(rng, ar1_statespace(zeros(T_steps), zeros(T_steps), ρ, σ, σ_obs))
    μ_exact, sd_exact, Q_sparse = exact_ar1_smoother(sim.y, ρ, σ, σ_obs)

    post = ar1_statespace(zeros(T_steps), sim.y, ρ, σ, σ_obs) | (y = sim.y,)
    F = Tilde.pdmp_functions(post)

    x0 = copy(μ_exact)
    θ0 = rand(rng, (-1.0, 1.0), T_steps)
    F.∂neglogp(x0, 1)
    @assert _partial_alloc(F, x0, 1) == 0

    Z = ZigZag(Q_sparse, μ_exact)
    ZZB.spdmp(F.∂neglogp, 0.0, copy(x0), copy(θ0), 5.0, fill(0.5, T_steps), Z; adapt = true)
    elapsed = @elapsed trace, _, (acc, num) = ZZB.spdmp(
        F.∂neglogp,
        0.0,
        copy(x0),
        copy(θ0),
        horizon,
        fill(0.5, T_steps),
        Z;
        adapt = true,
    )

    _, xs = ZZB.sep(ZZB.discretize(trace, 1.0))
    μ_zz = mean(xs)
    sd_zz = std(xs)

    return (;
        T_steps,
        partial_alloc_bytes = _partial_alloc(F, x0, 1),
        elapsed,
        acceptance = sum(acc) / sum(num),
        mean_max_err = maximum(abs, μ_zz .- μ_exact),
        mean_cor = cor(μ_zz, μ_exact),
        sd_max_err = maximum(abs, sd_zz .- sd_exact),
        smoother_vs_truth_cor = cor(μ_zz, sim.x),
        raw_obs_vs_truth_cor = cor(sim.y, sim.x),
    )
end

result = ar1_zigzag_demo()
display(result)
