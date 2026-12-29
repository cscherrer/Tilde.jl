# Hierarchical non-centered Radon regression (85 Minnesota counties, 919 homes,
# 175 latent dimensions) sampled with Pathfinder + ZigZagBoomerang BouncyParticle
# via `Tilde.pdmp_functions`, and checked against the closed-form 5D
# Rao-Blackwellized marginal posterior (integrating out all 170 county random
# effects analytically).
#
# Run with:
#   julia +rc --project=benchmarks scripts/examples/radon_bps.jl

using Tilde
using ForwardDiff
using ZigZagBoomerang
const ZZB = ZigZagBoomerang
using Pathfinder: pathfinder, PDMats
using LinearAlgebra
using Random: Xoshiro
using Statistics: mean, std

include(joinpath(@__DIR__, "..", "..", "benchmarks", "common.jl"))

radon_hierarchical = @model (county_idx, flr, y, num_counties) begin
    n = length(county_idx)
    μa ~ Normal(σ = 10.0)
    σa ~ HalfNormal()
    a_raw ~ Normal()^num_counties

    μb ~ Normal(μ = 0.0, σ = 2.0)
    σb ~ HalfNormal()
    b_raw ~ Normal()^num_counties

    ε ~ HalfNormal(1.5)

    for j in 1:n
        @inbounds i = county_idx[j]
        @inbounds yhat_j = (σa * a_raw[i] + μa) + (σb * b_raw[i] + μb) * flr[j]
        y[j] ~ Normal(μ = yhat_j, σ = ε)
    end
end

function read_radon_csv(path = joinpath(@__DIR__, "radon.csv"))
    lines = readlines(path)
    header = split(lines[1], ',')
    idx_floor = findfirst(==("floor"), header)
    idx_county = findfirst(==("county_code"), header)
    idx_radon = findfirst(==("log_radon"), header)
    rows = @view lines[2:end]
    flr = [parse(Float64, split(l, ',')[idx_floor]) for l in rows]
    county_idx = [parse(Int, split(l, ',')[idx_county]) + 1 for l in rows]
    y = [parse(Float64, split(l, ',')[idx_radon]) for l in rows]
    return (; county_idx, flr, y, num_counties = maximum(county_idx))
end

# Exact 5D log-posterior of (μa, log_σa, μb, log_σb, log_ε) after integrating
# out (a_raw, b_raw) ~ Normal(0, I_170) analytically county by county.
function exact_radon_marginal_logpost(county_idx, flr, y, num_counties)
    obs_by_county = [Int[] for _ in 1:num_counties]
    for (j, c) in enumerate(county_idx)
        push!(obs_by_county[c], j)
    end
    half_log2π = 0.5 * log(2π)
    half_log2_over_π = 0.5 * log(2 / π)

    return function (θ)
        μa, log_σa, μb, log_σb, log_ε = θ
        σa, σb, ε = exp(log_σa), exp(log_σb), exp(log_ε)
        ε2 = ε^2

        ℓ = (-half_log2π - log(10.0) - 0.5 * (μa / 10.0)^2) +
            (half_log2_over_π - 0.5 * σa^2 + log_σa) +
            (-half_log2π - log(2.0) - 0.5 * (μb / 2.0)^2) +
            (half_log2_over_π - 0.5 * σb^2 + log_σb) +
            (half_log2_over_π - log(1.5) - 0.5 * (ε / 1.5)^2 + log_ε)

        for c in 1:num_counties
            js = obs_by_county[c]
            nc = length(js)
            nc == 0 && continue
            s_1 = Float64(nc)
            s_f = s_ff = r_1 = r_f = r_rr = 0.0
            for j in js
                fj = flr[j]
                rj = y[j] - (μa + μb * fj)
                s_f += fj
                s_ff += fj * fj
                r_1 += rj
                r_f += rj * fj
                r_rr += rj * rj
            end
            P11 = 1.0 + (σa^2 / ε2) * s_1
            P12 = (σa * σb / ε2) * s_f
            P22 = 1.0 + (σb^2 / ε2) * s_ff
            detP = P11 * P22 - P12^2
            b1 = (σa / ε2) * r_1
            b2 = (σb / ε2) * r_f
            quad_b = (P22 * b1^2 - 2 * P12 * b1 * b2 + P11 * b2^2) / detP
            ℓ += -nc * (half_log2π + log_ε) - 0.5 * log(detP) - 0.5 * (r_rr / ε2 - quad_b)
        end
        return ℓ
    end
end

# Check that integrating Tilde's 175D `F.ℓ` over the 170 Gaussian county latents
# equals `exact_radon_marginal_logpost` to machine precision.
function verify_marginal_identity(F, ℓ5, θ5)
    idx_hyper = (1, 2, 88, 89, 175)
    idx_lat = setdiff(1:175, idx_hyper)
    function f_lat(z)
        x = Vector{eltype(z)}(undef, 175)
        for (k, i) in enumerate(idx_hyper)
            x[i] = θ5[k]
        end
        for (k, i) in enumerate(idx_lat)
            x[i] = z[k]
        end
        return F.ℓ(x)
    end
    z0 = zeros(170)
    g0 = ForwardDiff.gradient(f_lat, z0)
    P = Symmetric(-ForwardDiff.hessian(f_lat, z0))
    z_star = P \ g0
    ℓ_tilde = f_lat(z_star) + 0.5 * 170 * log(2π) - 0.5 * logdet(P)
    return abs(ℓ_tilde - ℓ5(θ5))
end

_alloc_call(f, args...) = @allocated f(args...)

function radon_bps_demo(; n = 12_000, burn = 2_000, seed = 1)
    rng = Xoshiro(seed)
    data = read_radon_csv()
    post = radon_hierarchical(data.county_idx, data.flr, data.y, data.num_counties) | (y = data.y,)
    F = Tilde.pdmp_functions(post)

    # Warm up and verify zero-allocation density + PDMP derivatives in 175D
    x_probe = zeros(F.dim)
    v_probe = ones(F.dim)
    F.ℓ(x_probe)
    F.∂neglogp(x_probe, 1)
    F.dneglogp(0.0, x_probe, v_probe)
    allocs = (
        ℓ = _alloc_call(F.ℓ, x_probe),
        ∂neglogp = _alloc_call(F.∂neglogp, x_probe, 1),
        dneglogp = _alloc_call(F.dneglogp, 0.0, x_probe, v_probe),
    )
    @assert allocs == (ℓ = 0, ∂neglogp = 0, dneglogp = 0) "Unexpected allocations: $allocs"

    ℓ5 = exact_radon_marginal_logpost(data.county_idx, data.flr, data.y, data.num_counties)
    marg_err = verify_marginal_identity(F, ℓ5, [1.49, log(0.32), -0.65, log(0.25), log(0.72)])
    @assert marg_err < 1e-11 "175D log-density failed marginal identity check: $marg_err"

    pf = pathfinder(F.ℓ; rng, dim = F.dim, init_scale = 1)
    M = PDMats.PDiagMat(Vector(diag(pf.fit_distribution.Σ)))
    x0 = copy(pf.fit_distribution.μ)
    v0 = PDMats.unwhiten(M, randn(rng, F.dim))

    Z = BouncyParticle(missing, pf.optim_solution, 1.0, 0.0, M, missing)
    zzb_seed = (rand(rng, UInt64), rand(rng, UInt64))
    make_sampler() = ZZB.NotFactSampler(
        Z,
        (F.dneglogp, F.∇neglogp!),
        ZZB.LocalBound(4.0),
        0.0 => (x0, v0),
        ZZB.Rng(zzb_seed),
        (),
        (; adapt = true, subsample = true),
    )
    hyper(x) = begin
        p = TV.transform(F.transform, x)
        [p.μa, p.σa, p.μb, p.σb, p.ε]
    end

    collect_samples(hyper, make_sampler(), 10)
    elapsed = @elapsed samples, info = collect_samples(hyper, make_sampler(), n)
    kept = @view samples[(burn + 1):end]
    μ_hat = mean(kept)
    sd_hat = std(kept)
    esses = [ess(getindex.(kept, i)) for i in 1:5]

    return (;
        dim = F.dim,
        allocs,
        marginal_logdensity_err = marg_err,
        elapsed,
        acceptance = info.acceptance,
        hyper_names = (:μa, :σa, :μb, :σb, :ε),
        hyper_mean = NamedTuple{(:μa, :σa, :μb, :σb, :ε)}(Tuple(μ_hat)),
        hyper_sd = NamedTuple{(:μa, :σa, :μb, :σb, :ε)}(Tuple(sd_hat)),
        hyper_ess = NamedTuple{(:μa, :σa, :μb, :σb, :ε)}(Tuple(round.(Int, esses))),
    )
end

result = radon_bps_demo()
display(result)
