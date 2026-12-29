# Bouncy particle sampler for Bayesian logistic regression on `lr.data`, using
# `Tilde.pdmp_functions` (ZigZagBoomerang extension). Run from this directory:
#
#     julia --project=. bouncy.jl
#
# The sampler is initialized with Pathfinder, which also gives the metric.
using Tilde
using ForwardDiff
using ZigZagBoomerang
const ZZB = ZigZagBoomerang
using Pathfinder: pathfinder, PDMats
using DelimitedFiles: readdlm
using LinearAlgebra: dot
using Random: Xoshiro
using Statistics: mean, var, cor

model_lr = @model (At, y, σ) begin
    d, n = size(At)
    θ ~ Normal(σ = σ)^d
    for j in 1:n
        logitp = dot(view(At, :, j), θ)
        y[j] ~ Bernoulli(logitp = logitp)
    end
end

# Posterior mean of `θ`, estimated from a long run (n = 100000)
const μ̂_reference = [
    3.406,
    -0.5918,
    0.0352,
    -0.3874,
    0.004481,
    -0.2346,
    -0.1495,
    -0.2184,
    0.01219,
    0.1731,
    -0.00976,
    -0.3224,
    0.2168,
    0.08002,
    -0.2829,
    -1.581,
    0.6666,
    -0.9984,
    1.081,
    1.405,
    0.327,
    -0.1357,
    -0.6446,
    -0.06583,
    -0.04994,
]

# The design matrix is returned transposed, one observation per column
function readlrdata(fname = joinpath(@__DIR__, "lr.data"))
    z = readdlm(fname)
    At = permutedims([ones(size(z, 1)) z[:, 1:(end-1)]])
    y = z[:, end] .== 2
    return At, y
end

function collect_samples(F, sampler, n)
    samples = Vector{Vector{Float64}}(undef, n)
    ϕ = iterate(sampler)
    for i in 1:(n-1)
        event, state = ϕ
        samples[i] = TV.transform(F.transform, event[2]).θ
        ϕ = iterate(sampler, state)
    end
    event, state = ϕ
    samples[n] = TV.transform(F.transform, event[2]).θ
    (acc, num), c = state[3], state[4]
    return samples, (; acceptance = acc / num, bound = c.c, time = event[1])
end

# Effective sample size of one coordinate, by the method of batch means
function ess(x; nbatches = isqrt(length(x)))
    len = length(x) ÷ nbatches
    means = [mean(view(x, (1:len).+(k-1)*len)) for k in 1:nbatches]
    return min(length(x), length(x) * var(x) / (len * var(means)))
end

# At `n = 2000` the Monte Carlo error in the widest coordinates (posterior
# standard deviation about 1) depends on the seed, so the default is longer.
function bouncy_demo(; n = 20_000, seed = 1)
    rng = Xoshiro(seed)
    At, y = readlrdata()
    post = model_lr(At, y, 100.0) | (; y)
    F = Tilde.pdmp_functions(post)

    pf = pathfinder(F.ℓ; rng, dim = F.dim, init_scale = 1)
    M = pf.fit_distribution.Σ
    x0 = pf.fit_distribution.μ
    v0 = PDMats.unwhiten(M, randn(rng, F.dim))

    Z = BouncyParticle(
        missing, # graphical structure
        pf.optim_solution, # MAP estimate, unused
        2.0, # momentum refreshment rate and sample saving rate
        0.95, # momentum correlation between refreshments
        M, # metric (momentum covariance)
        missing, # legacy
    )

    # A function, so each run starts from the same state
    make_sampler(zzb_seed) = ZZB.NotFactSampler(
        Z,
        (F.dneglogp, F.∇neglogp!),
        ZZB.LocalBound(4.0), # initial guess for the bound
        0.0 => (x0, v0),
        ZZB.Rng(zzb_seed),
        (),
        (;
            adapt = true, # adapt the bound
            subsample = true, # keep only samples at refreshment times
        ),
    )
    zzb_seed = (rand(rng, UInt64), rand(rng, UInt64))

    collect_samples(F, make_sampler(zzb_seed), 10) # compile before timing
    elapsed = @elapsed begin
        samples, info = collect_samples(F, make_sampler(zzb_seed), n)
    end
    μ̂ = mean(samples)

    esses = [ess(getindex.(samples, i)) for i in 1:F.dim]
    println("samples:            ", n)
    println("sampling time:      ", round(elapsed; digits = 2), " s")
    println("trajectory time:    ", round(info.time; digits = 1))
    println("acceptance rate:    ", round(info.acceptance; digits = 3))
    println("adapted bound:      ", round(info.bound; digits = 1))
    println("ESS (min, mean):    ", round.(Int, (minimum(esses), mean(esses))))
    println("min ESS per second: ", round(minimum(esses) / elapsed; digits = 1))
    println("cor(μ̂, reference):  ", cor(μ̂, μ̂_reference))
    println("max |μ̂ - reference|: ", maximum(abs, μ̂ .- μ̂_reference))

    return (; samples, μ̂, elapsed)
end

result = bouncy_demo();
