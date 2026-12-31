# Composable distribution & model decorators (curried and direct forms):
# `round_to`, `add_noise`, `quantize`, and MeasureTheory's `contaminate`,
# `zero_inflate`, `censor`, `truncated`, and `missing_at_random` for models.

import LinearAlgebra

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

_log_cdf_le(w::MeasureBase.WeightedMeasure, x::Real) = w.logweight + _log_cdf_le(w.base, x)
_log_ccdf_ge(w::MeasureBase.WeightedMeasure, x::Real) = w.logweight + _log_ccdf_ge(w.base, x)
_log_cdf_le(s::MeasureBase.SuperpositionMeasure, x::Real) =
    mapreduce(c -> _log_cdf_le(c, x), MeasureTheory.LogExpFunctions.logaddexp, s.components)
_log_ccdf_ge(s::MeasureBase.SuperpositionMeasure, x::Real) =
    mapreduce(c -> _log_ccdf_ge(c, x), MeasureTheory.LogExpFunctions.logaddexp, s.components)

function _log_cdf_le(d::AbstractMeasure, x::Real)
    atoms = _finite_weighted_atoms(d)
    if atoms !== nothing
        tot = sum(w for (v, w) in atoms if v isa Real && v <= x; init = 0.0)
        return tot > 0.0 ? log(tot) : -Inf
    end
    l = MeasureBase.logsmf(d, x)
    l isa MeasureBase.NoSMF && throw(ArgumentError("Analytical CDF not implemented for $(typeof(d))"))
    return l
end

function _log_ccdf_ge(d::AbstractMeasure, x::Real)
    atoms = _finite_weighted_atoms(d)
    if atoms !== nothing
        tot = sum(w for (v, w) in atoms if v isa Real && v >= x; init = 0.0)
        return tot > 0.0 ? log(tot) : -Inf
    end
    l = MeasureBase.logcsmf(d, x) # of the open interval above `x`
    l isa MeasureBase.NoSMF && throw(ArgumentError("Analytical CCDF not implemented for $(typeof(d))"))
    _has_atom_at(d, x) || return l
    return MeasureTheory.LogExpFunctions.logaddexp(l, DensityInterface.logdensityof(d, x))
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
# 1. MeasureTheory's decorators, applied to models
#
# A decorator acts on the value a model returns, so a model stands for its return measure.

contaminate(μ::ModelClosure, ν::AbstractMeasure, ε::Real) = contaminate(return_measure(μ), ν, ε)
contaminate(μ::AbstractMeasure, ν::ModelClosure, ε::Real) = contaminate(μ, return_measure(ν), ε)
contaminate(μ::ModelClosure, ν::ModelClosure, ε::Real) =
    contaminate(return_measure(μ), return_measure(ν), ε)
contaminate(μ::Model, ν::AbstractMeasure, ε::Real) = contaminate(_coerce_measure(μ), ν, ε)
contaminate(μ::AbstractMeasure, ν::Model, ε::Real) = contaminate(μ, _coerce_measure(ν), ε)
contaminate(μ::Model, ν::Model, ε::Real) = contaminate(_coerce_measure(μ), _coerce_measure(ν), ε)
contaminate(ν::Model, ε::Real) = contaminate(_coerce_measure(ν), ε)

zero_inflate(μ::ModelClosure, p::Real) = zero_inflate(return_measure(μ), p)
missing_at_random(μ::ModelClosure, p::Real) = missing_at_random(return_measure(μ), p)
censor(μ::ModelClosure, lo::Real, hi::Real) = censor(return_measure(μ), lo, hi)
truncated(μ::ModelClosure, lo::Real, hi::Real) = truncated(return_measure(μ), lo, hi)

zero_inflate(μ::Model, p::Real) = zero_inflate(_coerce_measure(μ), p)
missing_at_random(μ::Model, p::Real) = missing_at_random(_coerce_measure(μ), p)
censor(μ::Model, lo::Real, hi::Real) = censor(_coerce_measure(μ), lo, hi)
truncated(μ::Model, lo::Real, hi::Real) = truncated(_coerce_measure(μ), lo, hi)

###############################################################################
# 2. `RoundToMeasure` (`round_to`) and `BinQuantizedMeasure` (`quantize`)

struct RoundToMeasure{M<:AbstractMeasure,T<:Real} <: AbstractMeasure
    base::M
    resolution::T
end

MeasureBase.massof(r::RoundToMeasure) = MeasureBase.massof(r.base)
MeasureBase.mspace_flatsize(::Type{<:RoundToMeasure}) = ()
MeasureBase.mspace_elsize(::RoundToMeasure) = ()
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

MeasureBase.logsmf(r::RoundToMeasure, x::Real) = _log_cdf_le(r, x)
MeasureBase.smf(r::RoundToMeasure, x::Real) = exp(_log_cdf_le(r, x))
function MeasureBase.logcsmf(r::RoundToMeasure, x::Real)
    h = r.resolution
    k = floor(Float64(x) / Float64(h) + 1e-12)
    return _log_ccdf_ge(r.base, (k + 0.5) * h)
end
MeasureBase.csmf(r::RoundToMeasure, x::Real) = exp(MeasureBase.logcsmf(r, x))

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

The distribution of a draw from `μ` after it's rounded to the nearest multiple of `resolution`. The
probability of each value is the total probability of everything that rounds to it. The second form
returns a function of `μ`.

```jldoctest
julia> scale = round_to(Normal(0.0, 1.0), 0.5);

julia> logdensityof(scale, 0.5)
-1.744877856955915

julia> logdensityof(scale, 0.3)
-Inf
```
"""
function round_to(μ::AbstractMeasure, resolution::Real)
    resolution > 0 || throw(ArgumentError("round_to resolution must be positive, got $resolution"))
    src = μ isa ModelClosure ? return_measure(μ) : μ
    return RoundToMeasure(src, resolution)
end
round_to(resolution::Real) = μ -> round_to(μ, resolution)

###############################################################################
# 3. `add_noise` and `BinQuantizedMeasure` (`quantize`)

const _ADD_NOISE_MODEL = @model (μ, noise) begin
    x ~ μ
    ε ~ noise
    return x + ε
end

"""
    add_noise(μ, noise)
    add_noise(noise)

The distribution of `x + ε`, where `x ~ μ` and `ε ~ noise`. The second form returns a function of `μ`.

```jldoctest
julia> return_measure(add_noise(Normal(0, 3), Normal(0, 4)))
Normal(μ = 0.0, σ = 5.0)
```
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
MeasureBase.mspace_flatsize(::Type{<:BinQuantizedMeasure}) = ()
MeasureBase.mspace_elsize(::BinQuantizedMeasure) = ()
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

# Tail masses add up the atoms: both end points and every bin midpoint
_bin_quant_logmass(keep, q::BinQuantizedMeasure) = mapreduce(
    a -> keep(a) ? Float64(_bin_quant_logd(q, a)) : -Inf,
    MeasureTheory.LogExpFunctions.logaddexp,
    Iterators.flatten((first(q.edges), q.midpoints, last(q.edges))),
)
MeasureBase.logsmf(q::BinQuantizedMeasure, x::Real) = _bin_quant_logmass(<=(x), q)
MeasureBase.logcsmf(q::BinQuantizedMeasure, x::Real) = _bin_quant_logmass(>(x), q)
MeasureBase.smf(q::BinQuantizedMeasure, x::Real) = exp(MeasureBase.logsmf(q, x))
MeasureBase.csmf(q::BinQuantizedMeasure, x::Real) = exp(MeasureBase.logcsmf(q, x))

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

Put draws from `μ` into bins. A value between two edges becomes the midpoint of its bin, and a value
outside becomes the nearest edge. The second form returns a function of `μ`.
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

export round_to, add_noise, quantize
