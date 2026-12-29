# Sticky Zig-Zag (Dirac spike-and-slab continuous-time PDMP) for sparse Bayesian
# logistic regression, updating Moritz Schauer's Sep 2022 Tilde example
# (Julia Discourse topic 87681) to Tilde P1's zero-allocation `pdmp_functions`.
#
# Run with:
#   julia +rc --project=benchmarks scripts/examples/sticky_zigzag_lr.jl

using Tilde
using ForwardDiff
using ZigZagBoomerang
const ZZB = ZigZagBoomerang
using ZigZagBoomerang:
    StickyBarriers, StructuredTarget, StickyUpperBounds, StickyFlow, EndTime, stickyzz
using Pathfinder: pathfinder, PDMats
using LinearAlgebra
using SparseArrays
using Random: Xoshiro
using Statistics: mean

sticky_lr_model = @model (Xt, y) begin
    d, n = size(Xt)
    θ ~ Normal()^d
    for j in 1:n
        logitp = dot(view(Xt, :, j), θ)
        y[j] ~ Bernoulli(logitp = logitp)
    end
end

_partial_alloc(F, x, i) = @allocated F.∂neglogp(x, i)

function sticky_zigzag_demo(; n = 2_000, d = 23, T = 500.0, κ = 0.05, seed = 1)
    rng = Xoshiro(seed)
    X = hcat(ones(n), randn(rng, n, d - 1))
    Xt = Matrix(X')
    β_true = vcat([-0.8], zeros(3), [1.0], zeros(5), [0.9], zeros(d - 11))
    active_true = findall(!iszero, β_true)
    inactive_true = findall(iszero, β_true)

    # Simulate observations from the Tilde generative model conditioned on θ = β_true
    y = [rand(rng, Bernoulli(logitp = dot(view(Xt, :, j), β_true))) for j in 1:n]

    post = sticky_lr_model(Xt, y) | (; y)
    F = Tilde.pdmp_functions(post)

    # Verify zero-allocation coordinate partial derivatives
    x_probe = zeros(F.dim)
    F.∂neglogp(x_probe, 1)
    @assert _partial_alloc(F, x_probe, 1) == 0

    pf = pathfinder(F.ℓ; rng, dim = F.dim, init_scale = 1)
    M = PDMats.PDiagMat(Vector(diag(pf.fit_distribution.Σ)))
    Γ = sparse(inv(M))
    x0 = copy(pf.fit_distribution.μ)
    v0 = PDMats.unwhiten(M, randn(rng, F.dim))

    make_run(horizon) = begin
        barriers = [StickyBarriers((0.0, 0.0), (:sticky, :sticky), (κ, κ)) for _ in 1:d]
        u0 = (zeros(d), copy(x0), copy(v0))
        target = StructuredTarget([i => 1:d for i in 1:d], F.∂neglogp)
        flow = StickyFlow(ZigZag(Γ, copy(x0)))
        G = target.G
        G1 = [i => rowvals(Γ)[nzrange(Γ, i)] for i in axes(Γ, 1)]
        bounds = StickyUpperBounds(
            G,
            G1,
            Γ,
            fill(0.05, d);
            adapt = true,
            strong = false,
            multiplier = 1.7,
        )
        stickyzz(u0, target, flow, bounds, barriers, EndTime(horizon); progress = false)
    end

    make_run(5.0) # warm up before timing
    elapsed = @elapsed trace, _, _, acc = make_run(T)

    _, xs = ZZB.sep(ZZB.discretize(trace, T / 500))
    kept = @view xs[51:end]
    μ_hat = mean(kept)
    inclusion_prob = [mean(x -> !iszero(x[j]), kept) for j in 1:d]

    return (;
        n,
        d,
        partial_alloc_bytes = _partial_alloc(F, x_probe, 1),
        elapsed,
        acceptance = acc.acc / acc.num,
        active_indices = active_true,
        active_true = β_true[active_true],
        active_mean = round.(μ_hat[active_true]; digits = 3),
        active_inclusion_prob = round.(inclusion_prob[active_true]; digits = 3),
        inactive_max_abs_mean = round(maximum(abs, μ_hat[inactive_true]); digits = 3),
        inactive_mean_inclusion_prob = round(mean(inclusion_prob[inactive_true]); digits = 3),
    )
end

result = sticky_zigzag_demo()
display(result)
