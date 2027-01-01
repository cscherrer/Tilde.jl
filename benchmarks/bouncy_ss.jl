# Subsampled bouncy particle sampler for logistic regression with a categorical
# covariate. Stochastic gradients come from a second model that visits a random
# subset of the observations, with a control variate at the MAP estimate. Run
# from this directory:
#
#     julia --project=. bouncy_ss.jl
using Tilde
using Tilde: TV, as
using MeasureTheory.MeasureBase: MeasureBase, AbstractMeasure, GenContext, insupportof, rand_impl
using ForwardDiff
using ForwardDiff: Dual
using Optim: optimize, minimizer, ConjugateGradient
using ZigZagBoomerang
const ZZB = ZigZagBoomerang
using ZigZagBoomerang.PDMats
using LinearAlgebra: dot, norm, normalize!
using Random: Random, Xoshiro
using Statistics: mean, cor

include("common.jl")

# `n` draws from a range, generated while iterating
struct LazyRand{T,R}
    sampler::T
    n::Int
    rng::R
end
Base.iterate(iter::LazyRand, n = iter.n) =
    n > 0 ? (rand(iter.rng, iter.sampler), n - 1) : nothing
Base.length(iter::LazyRand) = iter.n
lazyrand(rng, r::UnitRange, n) = LazyRand(Random.SamplerRangeNDL(r), n, rng)

# `base` with its log-density multiplied by `w`
struct Reweighted{M,W} <: AbstractMeasure
    base::M
    w::W
end
# Calls the inner hook: `logdensityof` here would recurse into the same generic
# functions, inference gives up, and every observation is dispatched dynamically
MeasureBase.logdensityof_impl(μ::Reweighted, x) =
    μ.w * MeasureBase.logdensityof_impl(μ.base, x)
MeasureBase.insupportof(μ::Reweighted, x) = insupportof(μ.base, x)
MeasureBase.rand_impl(ctx::GenContext, μ::Reweighted) = rand_impl(ctx, μ.base)

# The model we are interested in
const full_model = @model N, C, A, y begin
    α ~ Normal()
    cc ~ Normal()^C
    for i in 1:N
        v = α + cc[A[i]]
        y[i] ~ Bernoulli(logitp = v)
    end
end

# Same prior, but a random subset of `K` observations, each with weight `N / K`.
# This gives unbiased gradient estimates of the full model.
const ss_model = @model N, C, A, K, seed, y begin
    α ~ Normal()
    cc ~ Normal()^C
    for i in lazyrand(ZZB.Rng(seed), 1:N, K)
        v = α + cc[A[i]]
        y[i] ~ Reweighted(Bernoulli(logitp = v), N / K)
    end
end

# Data generated from the full model. `A` holds the covariate of each observation.
function ss_data(; N = 100_000, C = 400, rng = Xoshiro(1))
    A = rand(rng, 1:C, N)
    truth = rand(rng, full_model(N, C, A, zeros(Int, N)))
    return (; N, C, A, y = truth.y, truth)
end

struct CurvatureTag end

# The full negative log-density in the transformed space, and stochastic
# versions of its gradient and of its first and second directional derivatives.
# `MAP` and `∇MAP` (the full gradient there) define the control variate.
function make_grads(data, K, MAP, ∇MAP)
    (; N, C, A, y) = data
    post = full_model(N, C, A, y) | (; y)
    as_post = as(post)
    full_obj(θ) = -logdensityof(post, TV.transform(as_post, θ))
    ss_obj(θ, seed) = -logdensityof(
        ss_model(N, C, A, K, seed, y) | (; y),
        TV.transform(as_post, θ),
    )

    # Note: the second directional derivative estimates `v' (H_ss(x) - H_ss(MAP)) v`
    # and omits the constant `v' H(MAP) v` curvature term at `MAP` (inherited from the
    # pre-P1 subsampling script; P4 replaces this with an IR-derived estimator).
    function dneglogp(t, x, v, args...) # two directional derivatives
        seed = hash(t)
        f(s) = ss_obj(x + s * v, seed) - ss_obj(MAP + s * v, seed)
        u = ForwardDiff.derivative(f, Dual{CurvatureTag}(0.0, 1.0))
        ForwardDiff.value(u) + dot(∇MAP, v), ForwardDiff.partials(u, 1)
    end

    y2 = copy(MAP)
    function ∇neglogp!(g, t, x, args...)
        seed = hash(t) # the same subset at `x` and at `MAP`
        f(θ) = ss_obj(θ, seed)
        ForwardDiff.gradient!(g, f, x)
        ForwardDiff.gradient!(y2, f, MAP)
        g .-= y2 .- ∇MAP
        return g
    end

    return (; as_post, full_obj, dneglogp, ∇neglogp!)
end

function find_map(data, K)
    d = data.C + 1
    full_obj = make_grads(data, K, zeros(d), zeros(d)).full_obj
    ∇full!(g, θ) = ForwardDiff.gradient!(g, full_obj, θ)
    MAP = minimizer(optimize(full_obj, ∇full!, zeros(d), ConjugateGradient()))
    ∇MAP = ∇full!(zeros(d), MAP)
    norm(∇MAP) > 1e-4 &&
        @warn "not quite a MAP (the control variate is still unbiased)" norm(∇MAP)
    return MAP, ∇MAP
end

function bouncy_ss_demo(; n = 1000, K = 500, N = 100_000, C = 400, seed = 1)
    rng = Xoshiro(seed)
    data = ss_data(; N, C, rng)
    d = C + 1
    MAP, ∇MAP = find_map(data, K)
    F = make_grads(data, K, MAP, ∇MAP)

    # Diagonal mass matrix, with a guess of the posterior variance from the CLT
    M = PDMats.PDiagMat([i == 1 ? 9 / N : 4 * (C / N) for i in 1:d])
    v0 = PDMats.unwhiten(M, normalize!(randn(rng, d)))

    Z = BouncyParticle(
        missing, # graphical structure
        MAP, # MAP estimate, unused
        1.0, # momentum refreshment rate and sample saving rate
        0.9, # momentum correlation between refreshments
        M, # metric (momentum covariance)
        missing, # legacy
    )

    # A function, so each run starts from the same state
    make_sampler(zzb_seed) = ZZB.NotFactSampler(
        Z,
        (F.dneglogp, F.∇neglogp!),
        ZZB.LocalBound(10.0), # initial guess for the bound
        0.0 => (copy(MAP), copy(v0)),
        ZZB.Rng(zzb_seed),
        (),
        (;
            adapt = true, # adapt the bound
            subsample = true, # keep only samples at refreshment times
        ),
    )
    zzb_seed = (rand(rng, UInt64), rand(rng, UInt64))

    params(x) = TV.transform(F.as_post, x)

    collect_samples(params, make_sampler(zzb_seed), 10) # compile before timing
    elapsed = @elapsed begin
        samples, info = collect_samples(params, make_sampler(zzb_seed), n)
    end
    draws = [[s.α; s.cc] for s in samples]
    μ̂ = mean(draws)

    esses = [ess(getindex.(draws, i)) for i in 1:d]
    println("samples:            ", n)
    println("sampling time:      ", round(elapsed; digits = 2), " s")
    println("trajectory time:    ", round(info.time; digits = 1))
    println("acceptance rate:    ", round(info.acceptance; digits = 3))
    println("adapted bound:      ", round(info.bound; digits = 1))
    println("ESS (min, mean):    ", round.(Int, (minimum(esses), mean(esses))))
    println("min ESS per second: ", round(minimum(esses) / elapsed; digits = 2))
    println("cor(μ̂, truth):      ", cor(μ̂, [data.truth.α; data.truth.cc]))

    return (; samples, μ̂, elapsed)
end

if abspath(PROGRAM_FILE) == @__FILE__
    bouncy_ss_demo()
end
