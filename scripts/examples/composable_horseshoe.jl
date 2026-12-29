# First-class composable submodels: a linear regression model parameterized by
# an arbitrary coefficient-prior `@model` (`horseshoe_prior` vs `ridge_prior`),
# exercising submodel `return` values, batched `rand(m^N)`, conditioning through
# submodels, Pathfinder variational/MAP fitting, and `predict(post, pars)`.
#
# Run with:
#   julia +rc --project=benchmarks scripts/examples/composable_horseshoe.jl

using Tilde
using ForwardDiff
using ZigZagBoomerang
using Pathfinder: pathfinder
using LinearAlgebra: dot
using Random: Xoshiro

horseshoe_prior = @model d begin
    τ ~ HalfCauchy()
    λ ~ HalfCauchy()^d
    z ~ Normal()^d
    return [τ * λ[j] * z[j] for j in 1:d]
end

ridge_prior = @model d begin
    τ ~ HalfNormal(2.0)
    z ~ Normal()^d
    return [τ * z[j] for j in 1:d]
end

composable_regression = @model (coef_prior, X) begin
    n, d = size(X)
    α ~ Normal(σ = 5.0)
    β ~ coef_prior(d = d)
    σ ~ HalfNormal(2.0)
    y ~ For(n) do i
        μ_i = α + dot(view(X, i, :), β)
        Normal(μ = μ_i, σ = σ)
    end
    return (; α, β, σ)
end

function fit_prior_choice(rng, prior_model, X, y)
    m = composable_regression(prior_model, X)
    batch = rand(rng, m^4)
    @assert size(batch.y) == (size(X, 1), 4)

    post = m | (; y)
    F = Tilde.pdmp_functions(post)
    pf = pathfinder(F.ℓ; rng, dim = F.dim, init_scale = 1)

    pars_map = TV.transform(F.transform, pf.optim_solution)
    pred_map = predict(post, pars_map)

    # Posterior mean across Pathfinder draws via `predict`
    pf_draws = [predict(post, TV.transform(F.transform, pf.draws[:, k])) for k in axes(pf.draws, 2)]
    β_pf_mean = sum(d.β for d in pf_draws) ./ length(pf_draws)
    return (; map = pred_map, pf_β_mean = β_pf_mean, dim = F.dim)
end

function composable_horseshoe_demo(; n = 70, d = 8, seed = 42)
    rng = Xoshiro(seed)
    X = randn(rng, n, d)
    α_true = 1.25
    β_true = vcat([2.5, -1.8], zeros(d - 2))
    σ_true = 0.5
    y = α_true .+ X * β_true .+ σ_true .* randn(rng, n)

    hs = fit_prior_choice(rng, horseshoe_prior, X, y)
    rg = fit_prior_choice(rng, ridge_prior, X, y)

    noise_err(β) = maximum(abs, @view β[3:end])
    return (;
        truth = (; α = α_true, β = β_true, σ = σ_true),
        horseshoe = (;
            dim = hs.dim,
            map_β = round.(hs.map.β; digits = 3),
            pf_mean_β = round.(hs.pf_β_mean; digits = 3),
            max_noise_coef = round(noise_err(hs.map.β); digits = 3),
        ),
        ridge = (;
            dim = rg.dim,
            map_β = round.(rg.map.β; digits = 3),
            pf_mean_β = round.(rg.pf_β_mean; digits = 3),
            max_noise_coef = round(noise_err(rg.map.β); digits = 3),
        ),
    )
end

result = composable_horseshoe_demo()
display(result)
