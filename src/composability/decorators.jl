# Composable distribution & model decorators (curried and direct forms):
# `contaminate`, `zero_inflate`, `round_to`, `censor`, `truncated`,
# `missing_at_random`, `add_noise`, `quantize`.

import LinearAlgebra

const .. = MeasureBase.IntervalSets.:(..)

###############################################################################
# ForwardDiff-safe tail & interval log-probability helpers for `round_to`,
# `quantize`, and `censor`

@inline function _stdnorm_logcdf(z)
    Tf = float(typeof(z))
    inv_sqrt2 = Tf(0.7071067811865475)
    if z < -6
        u = -z * inv_sqrt2
        return Tf(log(0.5)) - u * u + log(MeasureTheory.SpecialFunctions.erfcx(u))
    elseif z <= 0
        return log(Tf(0.5) * MeasureTheory.SpecialFunctions.erfc(-z * inv_sqrt2))
    else
        return log1p(-Tf(0.5) * MeasureTheory.SpecialFunctions.erfc(z * inv_sqrt2))
    end
end

@inline _stdnorm_logccdf(z) = _stdnorm_logcdf(-z)

function _normal_μ_σ(d::MeasureTheory.Normal)
    p = MeasureBase.paramsof(d)
    μ = haskey(p, :μ) ? p.μ : 0.0
    σ = haskey(p, :σ) ? p.σ :
        haskey(p, :logσ) ? exp(p.logσ) :
        haskey(p, :σ²) ? sqrt(p.σ²) :
        haskey(p, :τ) ? inv(sqrt(p.τ)) : 1.0
    return (μ, σ)
end

function _exp_rate(d::MeasureTheory.Exponential)
    p = MeasureBase.paramsof(d)
    return haskey(p, :λ) ? p.λ : haskey(p, :logλ) ? exp(p.logλ) : 1.0
end

function _log_cdf_le(d::MeasureTheory.Normal, x::Real)
    μ, σ = _normal_μ_σ(d)
    return _stdnorm_logcdf((x - μ) / σ)
end

function _log_ccdf_ge(d::MeasureTheory.Normal, x::Real)
    μ, σ = _normal_μ_σ(d)
    return _stdnorm_logccdf((x - μ) / σ)
end

function _log_cdf_le(d::MeasureTheory.Exponential, x::Real)
    λ = _exp_rate(d)
    T = float(promote_type(typeof(λ), typeof(x)))
    x <= 0 && return T(-Inf)
    return MeasureTheory.LogExpFunctions.log1mexp(-λ * x)
end

function _log_ccdf_ge(d::MeasureTheory.Exponential, x::Real)
    λ = _exp_rate(d)
    T = float(promote_type(typeof(λ), typeof(x)))
    x <= 0 && return zero(T)
    return -λ * x
end

function _log_cdf_le(d::MeasureTheory.Uniform, x::Real)
    p = MeasureBase.paramsof(d)
    a = haskey(p, :a) ? p.a : 0.0
    b = haskey(p, :b) ? p.b : 1.0
    T = float(promote_type(typeof(a), typeof(b), typeof(x)))
    x < a && return T(-Inf)
    x >= b && return zero(T)
    return log((x - a) / (b - a))
end

function _log_ccdf_ge(d::MeasureTheory.Uniform, x::Real)
    p = MeasureBase.paramsof(d)
    a = haskey(p, :a) ? p.a : 0.0
    b = haskey(p, :b) ? p.b : 1.0
    T = float(promote_type(typeof(a), typeof(b), typeof(x)))
    x <= a && return zero(T)
    x > b && return T(-Inf)
    return log((b - x) / (b - a))
end

function _log_cdf_le(d::MeasureTheory.Laplace, x::Real)
    p = MeasureBase.paramsof(d)
    μ = haskey(p, :μ) ? p.μ : 0.0
    σ = haskey(p, :σ) ? p.σ : 1.0
    z = (x - μ) / σ
    return z <= 0 ? (log(0.5) + z) : log1p(-0.5 * exp(-z))
end

function _log_ccdf_ge(d::MeasureTheory.Laplace, x::Real)
    p = MeasureBase.paramsof(d)
    μ = haskey(p, :μ) ? p.μ : 0.0
    σ = haskey(p, :σ) ? p.σ : 1.0
    z = (x - μ) / σ
    return z >= 0 ? (log(0.5) - z) : log1p(-0.5 * exp(z))
end

function _log_cdf_le(d::MeasureTheory.Cauchy, x::Real)
    p = MeasureBase.paramsof(d)
    μ = haskey(p, :μ) ? p.μ : 0.0
    σ = haskey(p, :σ) ? p.σ : 1.0
    return log(0.5 + atan((x - μ) / σ) / π)
end

function _log_ccdf_ge(d::MeasureTheory.Cauchy, x::Real)
    p = MeasureBase.paramsof(d)
    μ = haskey(p, :μ) ? p.μ : 0.0
    σ = haskey(p, :σ) ? p.σ : 1.0
    return log(0.5 - atan((x - μ) / σ) / π)
end

_log_cdf_le(d::MeasureBase.Dirac, x::Real) = (d.x isa Real && d.x <= x) ? 0.0 : -Inf
_log_ccdf_ge(d::MeasureBase.Dirac, x::Real) = (d.x isa Real && d.x >= x) ? 0.0 : -Inf

function _log_cdf_le(d::MeasureTheory.Poisson, x::Real)
    x < 0 && return -Inf
    kmax = floor(Int, Float64(x))
    acc = DensityInterface.logdensityof(d, 0)
    for k in 1:kmax
        acc = MeasureTheory.LogExpFunctions.logaddexp(acc, DensityInterface.logdensityof(d, k))
    end
    return acc
end

function _log_ccdf_ge(d::MeasureTheory.Poisson, x::Real)
    x <= 0 && return 0.0
    l_lt = _log_cdf_le(d, ceil(Int, Float64(x)) - 1)
    l_lt >= 0 && return -Inf
    return MeasureTheory.LogExpFunctions.log1mexp(l_lt)
end

function _log_cdf_le(d::AbstractMeasure, x::Real)
    atoms = _finite_weighted_atoms(d)
    if atoms !== nothing
        tot = sum(w for (v, w) in atoms if v isa Real && v <= x; init = 0.0)
        return tot > 0.0 ? log(tot) : -Inf
    end
    throw(ArgumentError("Analytical CDF not implemented for $(typeof(d))"))
end

function _log_ccdf_ge(d::AbstractMeasure, x::Real)
    atoms = _finite_weighted_atoms(d)
    if atoms !== nothing
        tot = sum(w for (v, w) in atoms if v isa Real && v >= x; init = 0.0)
        return tot > 0.0 ? log(tot) : -Inf
    end
    throw(ArgumentError("Analytical CCDF not implemented for $(typeof(d))"))
end

function _log_interval_prob(d::AbstractMeasure, lo::Real, hi::Real)
    hi < lo && return -Inf
    if d isa MeasureBase.Dirac
        return (d.x isa Real && lo <= d.x <= hi) ? 0.0 : -Inf
    end
    atoms = _finite_weighted_atoms(d)
    if atoms !== nothing
        tot = sum(w for (v, w) in atoms if v isa Real && lo <= v <= hi; init = 0.0)
        return tot > 0.0 ? log(tot) : -Inf
    end
    # Use right-tail difference in the positive tail to avoid catastrophic cancellation
    l_hi = _log_cdf_le(d, hi)
    l_lo = _log_cdf_le(d, lo)
    if l_hi > -0.1 && l_lo > -0.1
        c_lo = _log_ccdf_ge(d, lo)
        c_hi = _log_ccdf_ge(d, hi)
        c_lo <= c_hi && return -Inf
        return MeasureTheory.LogExpFunctions.logsubexp(c_lo, c_hi)
    end
    l_hi <= l_lo && return -Inf
    return MeasureTheory.LogExpFunctions.logsubexp(l_hi, l_lo)
end

###############################################################################
# 1. `contaminate` and `zero_inflate`

"""
    contaminate(μ, ν, ε)
    contaminate(ν, ε)

Wrap measure or model `μ` with `ε`-probability outlier/contamination mechanism `ν`,
returning the first-class convex mixture `(1 - ε) * μ + ε * ν`. Supports direct
`rand`, exact `logdensityof` (including mixed continuous + discrete point-mass laws
and `ForwardDiff` differentiation), conditioning inside `@model`, and curried `|>`
pipelines via `contaminate(ν, ε)`.
"""
function contaminate(μ, ν, ε::Real)
    0 <= ε <= 1 || throw(ArgumentError("contaminate probability ε must be in [0, 1], got $ε"))
    return CircuitMixture([one(ε) - ε, ε], [_coerce_measure(μ), _coerce_measure(ν)])
end
contaminate(ν, ε::Real) = μ -> contaminate(μ, ν, ε)

"""
    zero_inflate(μ, p)
    zero_inflate(p)

Inflate measure or model `μ` with a point mass `Dirac(0)` of probability `p`.
Works seamlessly on both discrete measures (`zero_inflate(Poisson(λ), p)`) and
continuous measures (`zero_inflate(Exponential(λ), p)`), supporting exact
`rand`, `insupportof`, `logdensityof`, and `@model` conditioning.
"""
zero_inflate(μ, p::Real) = contaminate(μ, Dirac(0), p)
zero_inflate(p::Real) = μ -> zero_inflate(μ, p)

###############################################################################
# 2. `RoundToMeasure` (`round_to`) and `BinQuantizedMeasure` (`quantize`)

struct RoundToMeasure{M<:AbstractMeasure,T<:Real} <: AbstractMeasure
    base::M
    resolution::T
end

MeasureBase.massof(r::RoundToMeasure) = MeasureBase.massof(r.base)
MeasureBase.basemeasure(::RoundToMeasure) = MeasureBase.CountingBase()

function _on_round_grid(x::Real, h::Real)::Bool
    isfinite(x) || return false
    if h == 1 && h isa Integer
        return isinteger(x)
    end
    q = Float64(x) / Float64(h)
    return abs(q - round(q)) <= 1e-9 * max(1.0, abs(q))
end

function MeasureBase.insupportof(r::RoundToMeasure, x)
    (x isa Real && _on_round_grid(x, r.resolution)) || return false
    h = r.resolution
    lp = try
        _log_interval_prob(r.base, x - 0.5 * h, x + 0.5 * h)
    catch
        return true
    end
    return isfinite(lp)
end

_has_atom_at(r::RoundToMeasure, x) = MeasureBase.insupportof(r, x) == true

function _round_to_logd(r::RoundToMeasure, x)
    (x isa Real && _on_round_grid(x, r.resolution)) || return -Inf
    h = r.resolution
    return _log_interval_prob(r.base, x - 0.5 * h, x + 0.5 * h)
end

MeasureBase.logdensity_def(r::RoundToMeasure, x) = _round_to_logd(r, x)
MeasureBase.logdensityof_impl(r::RoundToMeasure, x) = _round_to_logd(r, x)

function _log_cdf_le(r::RoundToMeasure, x::Real)
    h = r.resolution
    k = floor(Float64(x) / Float64(h) + 1e-12)
    return _log_cdf_le(r.base, (k + 0.5) * h)
end

function _log_ccdf_ge(r::RoundToMeasure, x::Real)
    h = r.resolution
    k = ceil(Float64(x) / Float64(h) - 1e-12)
    return _log_ccdf_ge(r.base, (k - 0.5) * h)
end

@inline function _apply_round(x::Real, h::Real)
    h == 1 && h isa Integer && return round(Int, x)
    return round(x / h) * h
end

@inline MeasureBase.rand_impl(ctx::MeasureBase.GenContext, r::RoundToMeasure) =
    _apply_round(rand(ctx, r.base), r.resolution)
Base.rand(rng::Random.AbstractRNG, ::Type{T}, r::RoundToMeasure) where {T} =
    _apply_round(rand(rng, T, r.base), r.resolution)
Base.rand(rng::Random.AbstractRNG, r::RoundToMeasure) = rand(rng, Float64, r)
Base.rand(r::RoundToMeasure) = rand(Random.default_rng(), Float64, r)
Base.rand(rng::Random.AbstractRNG, r::RoundToMeasure, n::Integer) = [rand(rng, r) for _ in 1:n]
Base.rand(r::RoundToMeasure, n::Integer) = rand(Random.default_rng(), r, n)

function Base.show(io::IO, r::RoundToMeasure)
    print(io, "round_to(", r.base, ", ", r.resolution, ")")
end

"""
    round_to(μ, resolution)
    round_to(resolution)

Push measure or model `μ` forward through grid rounding `x -> round(x / resolution) * resolution`
(preserving `Int` draws when `resolution == 1` is an integer), supporting exact
`rand`, `insupportof`, and interval-integrated `logdensityof` over `CountingBase()`.
"""
function round_to(μ::AbstractMeasure, resolution::Real)
    resolution > 0 || throw(ArgumentError("round_to resolution must be positive, got $resolution"))
    src = μ isa ModelClosure ? return_measure(μ) : μ
    return RoundToMeasure(src, resolution)
end
round_to(resolution::Real) = μ -> round_to(μ, resolution)

###############################################################################
# 3. `CensoredMeasure` (`censor`) and `truncated`

struct CensoredMeasure{M<:AbstractMeasure,Tlo<:Real,Thi<:Real} <: AbstractMeasure
    base::M
    lo::Tlo
    hi::Thi
end

MeasureBase.massof(c::CensoredMeasure) = MeasureBase.massof(c.base)
MeasureBase.basemeasure(c::CensoredMeasure) =
    MeasureBase.superpose(MeasureBase.superpose(Dirac(c.lo), Dirac(c.hi)), MeasureBase.basemeasure(c.base))

function MeasureBase.insupportof(c::CensoredMeasure, x)
    (x isa Real && c.lo <= x <= c.hi) || return false
    if c.lo == c.hi
        return x == c.lo
    elseif x == c.lo
        return (try isfinite(_log_cdf_le(c.base, c.lo)) catch; true end)
    elseif x == c.hi
        return (try isfinite(_log_ccdf_ge(c.base, c.hi)) catch; true end)
    end
    return MeasureBase.insupportof(c.base, x) == true
end

function _has_atom_at(c::CensoredMeasure, x)
    (x isa Real && c.lo <= x <= c.hi) || return false
    (x == c.lo || x == c.hi) && return MeasureBase.insupportof(c, x)
    return _has_atom_at(c.base, x)
end

function _censor_logd(c::CensoredMeasure, x)
    (x isa Real && c.lo <= x <= c.hi) || return -Inf
    if c.lo == c.hi
        m = Static.dynamic(MeasureBase.massof(c.base))
        return m isa Real && m > 0 ? log(float(m)) : 0.0
    elseif x == c.lo
        return _log_cdf_le(c.base, c.lo)
    elseif x == c.hi
        return _log_ccdf_ge(c.base, c.hi)
    end
    return DensityInterface.logdensityof(c.base, x)
end

MeasureBase.logdensity_def(c::CensoredMeasure, x) = _censor_logd(c, x)
MeasureBase.logdensityof_impl(c::CensoredMeasure, x) = _censor_logd(c, x)

function _log_cdf_le(c::CensoredMeasure, x::Real)
    x < c.lo && return -Inf
    x >= c.hi && return 0.0
    return _log_cdf_le(c.base, x)
end

function _log_ccdf_ge(c::CensoredMeasure, x::Real)
    x <= c.lo && return 0.0
    x > c.hi && return -Inf
    return _log_ccdf_ge(c.base, x)
end

@inline MeasureBase.rand_impl(ctx::MeasureBase.GenContext, c::CensoredMeasure) =
    clamp(rand(ctx, c.base), c.lo, c.hi)
Base.rand(rng::Random.AbstractRNG, ::Type{T}, c::CensoredMeasure) where {T} =
    clamp(rand(rng, T, c.base), c.lo, c.hi)
Base.rand(rng::Random.AbstractRNG, c::CensoredMeasure) = rand(rng, Float64, c)
Base.rand(c::CensoredMeasure) = rand(Random.default_rng(), Float64, c)
Base.rand(rng::Random.AbstractRNG, c::CensoredMeasure, n::Integer) = [rand(rng, c) for _ in 1:n]
Base.rand(c::CensoredMeasure, n::Integer) = rand(Random.default_rng(), c, n)

function Base.show(io::IO, c::CensoredMeasure)
    print(io, "censor(", c.base, ", ", c.lo, ", ", c.hi, ")")
end

"""
    censor(μ, lo, hi)
    censor(lo, hi)

Push measure or model `μ` forward through `x -> clamp(x, lo, hi)`, creating a
mixed measure with interior behaviour inherited from `μ` on `(lo, hi)` and exact
tail-probability point-mass atoms at the censoring thresholds `lo` and `hi`.
"""
function censor(μ::AbstractMeasure, lo::Real, hi::Real)
    lo <= hi || throw(ArgumentError("censor requires lo <= hi, got ($lo, $hi)"))
    src = μ isa ModelClosure ? return_measure(μ) : μ
    return CensoredMeasure(src, lo, hi)
end
censor(lo::Real, hi::Real) = μ -> censor(μ, lo, hi)

"""
    truncated(μ, lo, hi)
    truncated(lo, hi)

Restrict scalar measure `μ` to the interval `lo .. hi` and renormalize
(`LinearAlgebra.normalize(truncate(μ, lo .. hi))`), contrasting directly with
pushforward [`censor`](@ref).
"""
function truncated(μ::AbstractMeasure, lo::Real, hi::Real)
    lo <= hi || throw(ArgumentError("truncated requires lo <= hi, got ($lo, $hi)"))
    src = μ isa ModelClosure ? return_measure(μ) : μ
    return LinearAlgebra.normalize(Base.truncate(src, lo .. hi))
end
truncated(lo::Real, hi::Real) = μ -> truncated(μ, lo, hi)

###############################################################################
# 4. `MissingAtRandom` (`missing_at_random`)

"""
    MissingAtRandom(base, p)

Mixed measure on `Union{Missing, T}` that yields `missing` with probability `p`
and draws from `base` with probability `1 - p`. Closed under self-composition
(`MissingAtRandom(MissingAtRandom(μ, p₁), p₂) == MissingAtRandom(μ, p₂ + (1 - p₂) p₁)`),
supporting `rand`, `massof`, `insupportof`, and `logdensityof`.
"""
struct MissingAtRandom{M<:AbstractMeasure,T<:Real} <: AbstractMeasure
    base::M
    p::T

    function MissingAtRandom(base::M, p::T) where {M<:AbstractMeasure,T<:Real}
        0 <= p <= 1 || throw(ArgumentError("missing_at_random probability p must be in [0, 1], got $p"))
        if base isa MissingAtRandom
            p_comb = p + (one(p) - p) * base.p
            B0 = typeof(base.base)
            return new{B0,typeof(p_comb)}(base.base, p_comb)
        end
        return new{M,T}(base, p)
    end
end

MeasureBase.massof(m::MissingAtRandom) =
    m.p + (1 - m.p) * MeasureBase.massof(m.base)

MeasureBase.basemeasure(m::MissingAtRandom) =
    MeasureBase.superpose(Dirac(missing), MeasureBase.basemeasure(m.base))

MeasureBase.insupportof(m::MissingAtRandom, ::Missing) =
    (m.p > 0) || (m.p < 1 && MeasureBase.insupportof(m.base, missing) == true)
MeasureBase.insupportof(m::MissingAtRandom, x) = (m.p < 1) && (MeasureBase.insupportof(m.base, x) == true)

_has_atom_at(m::MissingAtRandom, ::Missing) = MeasureBase.insupportof(m, missing)
_has_atom_at(m::MissingAtRandom, x) = (m.p < 1) && _has_atom_at(m.base, x)

function _mar_missing_logd(m::MissingAtRandom)
    base_has_miss = (m.p < 1) && (MeasureBase.insupportof(m.base, missing) == true)
    if m.p > 0 && base_has_miss
        return MeasureTheory.LogExpFunctions.logaddexp(
            log(float(m.p)),
            log1p(-float(m.p)) + DensityInterface.logdensityof(m.base, missing),
        )
    elseif m.p > 0
        return log(float(m.p))
    elseif base_has_miss
        return log1p(-float(m.p)) + DensityInterface.logdensityof(m.base, missing)
    end
    return -Inf
end

MeasureBase.logdensity_def(m::MissingAtRandom, ::Missing) = _mar_missing_logd(m)
function MeasureBase.logdensity_def(m::MissingAtRandom, x)
    m.p >= 1 && return -Inf
    return log1p(-float(m.p)) + MeasureBase.logdensity_def(m.base, x)
end

MeasureBase.logdensityof_impl(m::MissingAtRandom, ::Missing) = _mar_missing_logd(m)
function MeasureBase.logdensityof_impl(m::MissingAtRandom, x)
    m.p >= 1 && return -Inf
    return log1p(-float(m.p)) + DensityInterface.logdensityof(m.base, x)
end

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, m::MissingAtRandom)
    rng = MeasureBase.get_rng(ctx)
    rand(rng) < m.p && return missing
    return rand(ctx, m.base)
end

function Base.rand(rng::Random.AbstractRNG, ::Type{T}, m::MissingAtRandom) where {T}
    rand(rng) < m.p && return missing
    return rand(rng, T, m.base)
end
Base.rand(rng::Random.AbstractRNG, m::MissingAtRandom) = rand(rng, Float64, m)
Base.rand(m::MissingAtRandom) = rand(Random.default_rng(), Float64, m)
Base.rand(rng::Random.AbstractRNG, m::MissingAtRandom, n::Integer) = [rand(rng, m) for _ in 1:n]
Base.rand(m::MissingAtRandom, n::Integer) = rand(Random.default_rng(), m, n)

function Base.show(io::IO, m::MissingAtRandom)
    print(io, "MissingAtRandom(", m.base, ", ", m.p, ")")
end

"""
    missing_at_random(μ, p)
    missing_at_random(p)

Decorate measure or model `μ` with missing-completely-at-random dropout of
probability `p`, returning a [`MissingAtRandom`](@ref) measure over `Union{Missing, T}`.
"""
function missing_at_random(μ::AbstractMeasure, p::Real)
    src = μ isa ModelClosure ? return_measure(μ) : μ
    return MissingAtRandom(src, p)
end
missing_at_random(p::Real) = μ -> missing_at_random(μ, p)

###############################################################################
# 5. `add_noise` and `BinQuantizedMeasure` (`quantize`)

const _ADD_NOISE_MODEL = @model (μ, noise) begin
    x ~ μ
    ε ~ noise
    return x + ε
end

"""
    add_noise(μ, noise)
    add_noise(noise)

Convolve measure or model `μ` additively with independent noise `noise`
(`x ~ μ; ε ~ noise; return x + ε`). When `μ` and `noise` admit symbolic convolution
(e.g. Gaussians or `Dirac`), `return_measure` and `logdensityof` collapse analytically.
"""
add_noise(μ, noise) = _ADD_NOISE_MODEL(_coerce_measure(μ), _coerce_measure(noise))
add_noise(noise) = μ -> add_noise(μ, noise)

function _quantize_point(x::Real, edges::AbstractVector{<:Real})
    n = length(edges)
    x <= edges[1] && return float(edges[1])
    x >= edges[n] && return float(edges[n])
    idx = clamp(searchsortedlast(edges, x), 1, n - 1)
    return 0.5 * (float(edges[idx]) + float(edges[idx + 1]))
end

struct BinQuantizedMeasure{M<:AbstractMeasure} <: AbstractMeasure
    base::M
    edges::Vector{Float64}
    midpoints::Vector{Float64}
end

MeasureBase.massof(q::BinQuantizedMeasure) = MeasureBase.massof(q.base)
MeasureBase.basemeasure(::BinQuantizedMeasure) = MeasureBase.CountingBase()

function _quantize_slot(q::BinQuantizedMeasure, x::Real)::Int
    abs(x - q.edges[1]) <= 1e-12 && return 0
    abs(x - q.edges[end]) <= 1e-12 && return length(q.edges)
    for (k, m) in enumerate(q.midpoints)
        abs(x - m) <= 1e-12 && return k
    end
    return -1
end

function MeasureBase.insupportof(q::BinQuantizedMeasure, x)
    x isa Real || return false
    slot = _quantize_slot(q, x)
    slot < 0 && return false
    lp = try
        _bin_quant_logd(q, x)
    catch
        return true
    end
    return isfinite(lp)
end

_has_atom_at(q::BinQuantizedMeasure, x) = MeasureBase.insupportof(q, x) == true

function _bin_quant_logd(q::BinQuantizedMeasure, x)
    x isa Real || return -Inf
    slot = _quantize_slot(q, x)
    slot < 0 && return -Inf
    slot == 0 && return _log_cdf_le(q.base, q.edges[1])
    slot == length(q.edges) && return _log_ccdf_ge(q.base, q.edges[end])
    return _log_interval_prob(q.base, q.edges[slot], q.edges[slot + 1])
end

MeasureBase.logdensity_def(q::BinQuantizedMeasure, x) = _bin_quant_logd(q, x)
MeasureBase.logdensityof_impl(q::BinQuantizedMeasure, x) = _bin_quant_logd(q, x)

@inline MeasureBase.rand_impl(ctx::MeasureBase.GenContext, q::BinQuantizedMeasure) =
    _quantize_point(rand(ctx, q.base), q.edges)
Base.rand(rng::Random.AbstractRNG, ::Type{T}, q::BinQuantizedMeasure) where {T} =
    _quantize_point(rand(rng, T, q.base), q.edges)
Base.rand(rng::Random.AbstractRNG, q::BinQuantizedMeasure) = rand(rng, Float64, q)
Base.rand(q::BinQuantizedMeasure) = rand(Random.default_rng(), Float64, q)
Base.rand(rng::Random.AbstractRNG, q::BinQuantizedMeasure, n::Integer) = [rand(rng, q) for _ in 1:n]
Base.rand(q::BinQuantizedMeasure, n::Integer) = rand(Random.default_rng(), q, n)

function Base.show(io::IO, q::BinQuantizedMeasure)
    print(io, "quantize(", q.base, ", ", q.edges, ")")
end

"""
    quantize(μ, edges)
    quantize(edges)

Quantize scalar draws from `μ` against sorted bin boundaries `edges`, mapping interior
values to bin midpoints `0.5 * (edges[k] + edges[k + 1])` and clamping outside values
to `[first(edges), last(edges)]`, with exact `rand`, `insupportof`, and `logdensityof`.
"""
function quantize(μ::AbstractMeasure, edges::AbstractVector{<:Real})
    length(edges) >= 2 || throw(ArgumentError("quantize requires at least 2 bin edges"))
    issorted(edges) || throw(ArgumentError("quantize edges must be sorted in ascending order"))
    edges_vec = Float64[Float64(e) for e in edges]
    mids = Float64[0.5 * (edges_vec[k] + edges_vec[k + 1]) for k in 1:(length(edges_vec) - 1)]
    src = μ isa ModelClosure ? return_measure(μ) : μ
    return BinQuantizedMeasure(src, edges_vec, mids)
end
quantize(edges::AbstractVector{<:Real}) = μ -> quantize(μ, edges)

export MissingAtRandom
export contaminate, zero_inflate, round_to, censor, truncated, missing_at_random, add_noise, quantize
