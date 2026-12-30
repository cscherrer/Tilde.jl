# Composable distribution & model decorators (curried and direct forms):
# `contaminate`, `zero_inflate`, `round_to`, `censor`, `truncated`,
# `missing_at_random`, `add_noise`, `quantize`, plus IntervalSets `..` reexport.

import LinearAlgebra

const .. = MeasureBase.IntervalSets.:(..)
export ..

const _CONTAMINATE_MODEL = @model (μ, ν, ε) begin
    bad ~ Bernoulli(ε)
    x ~ (bad ? ν : μ)
    return x
end

"""
    contaminate(μ, ν, ε)
    contaminate(ν, ε)

Wrap measure or model `μ` with `ε`-probability outlier/contamination mechanism `ν`:
draws `bad ~ Bernoulli(ε)` and returns `x ~ (bad ? ν : μ)`.
The two-argument form `contaminate(ν, ε)` returns a curried decorator `μ -> contaminate(μ, ν, ε)`
suitable for `|>` pipelines.
"""
contaminate(μ, ν, ε::Real) = _CONTAMINATE_MODEL(μ, ν, ε)
contaminate(ν, ε::Real) = μ -> contaminate(μ, ν, ε)

"""
    zero_inflate(μ, p)
    zero_inflate(p)

Inflate measure or model `μ` with a point mass `Dirac(0)` of probability `p`.
"""
zero_inflate(μ, p::Real) = contaminate(μ, Dirac(0), p)
zero_inflate(p::Real) = μ -> zero_inflate(μ, p)

"""
    round_to(μ, resolution)
    round_to(resolution)

Push measure or model `μ` forward through grid rounding `x -> round(x / resolution) * resolution`
(preserving integer type when `resolution` is an integer and `x` is real).
"""
function round_to(μ::AbstractMeasure, resolution::Real)
    resolution > 0 || throw(ArgumentError("round_to resolution must be positive, got $resolution"))
    src = μ isa ModelClosure ? return_measure(μ) : μ
    fn = resolution == 1 && resolution isa Integer ? (x -> round(Int, x)) :
         (x -> round(x / resolution) * resolution)
    return MappedMeasure(fn, src)
end
round_to(resolution::Real) = μ -> round_to(μ, resolution)

"""
    censor(μ, lo, hi)
    censor(lo, hi)

Push measure or model `μ` forward through `x -> clamp(x, lo, hi)`, creating a
mixed measure with interior behaviour inherited from `μ` and point-mass atoms
at the censoring thresholds `lo` and `hi`.
"""
function censor(μ::AbstractMeasure, lo::Real, hi::Real)
    lo <= hi || throw(ArgumentError("censor requires lo <= hi, got ($lo, $hi)"))
    src = μ isa ModelClosure ? return_measure(μ) : μ
    return MappedMeasure(x -> clamp(x, lo, hi), src)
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

"""
    MissingAtRandom(base, p)

Mixed measure on `Union{Missing, T}` that yields `missing` with probability `p`
and draws from `base` with probability `1 - p`. Supports `rand`, `massof`,
`insupportof`, and `logdensityof` (at both `missing` and observed values `x`).
"""
struct MissingAtRandom{M<:AbstractMeasure,T<:Real} <: AbstractMeasure
    base::M
    p::T

    function MissingAtRandom(base::M, p::T) where {M<:AbstractMeasure,T<:Real}
        0 <= p <= 1 || throw(ArgumentError("missing_at_random probability p must be in [0, 1], got $p"))
        return new{M,T}(base, p)
    end
end

MeasureBase.massof(m::MissingAtRandom) =
    m.p + (1 - m.p) * MeasureBase.massof(m.base)

MeasureBase.basemeasure(m::MissingAtRandom) =
    MeasureBase.superpose(Dirac(missing), MeasureBase.basemeasure(m.base))

MeasureBase.insupportof(m::MissingAtRandom, ::Missing) = m.p > 0
MeasureBase.insupportof(m::MissingAtRandom, x) = (m.p < 1) && MeasureBase.insupportof(m.base, x)

function MeasureBase.logdensity_def(m::MissingAtRandom, ::Missing)
    return log(float(m.p))
end

function MeasureBase.logdensity_def(m::MissingAtRandom, x)
    return log1p(-float(m.p)) + MeasureBase.logdensity_def(m.base, x)
end

function MeasureBase.logdensityof_impl(m::MissingAtRandom, ::Missing)
    return m.p > 0 ? log(float(m.p)) : -Inf
end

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

const _ADD_NOISE_MODEL = @model (μ, noise) begin
    x ~ μ
    ε ~ noise
    return x + ε
end

"""
    add_noise(μ, noise)
    add_noise(noise)

Convolve measure or model `μ` additively with independent noise `noise`
(`x ~ μ; ε ~ noise; return x + ε`). When both `μ` and `noise` are Gaussian,
`return_measure(add_noise(μ, noise))` collapses analytically to a single `Normal`.
"""
add_noise(μ, noise) = _ADD_NOISE_MODEL(μ, noise)
add_noise(noise) = μ -> add_noise(μ, noise)

function _quantize_point(x::Real, edges::AbstractVector{<:Real})
    n = length(edges)
    x <= edges[1] && return float(edges[1])
    x >= edges[n] && return float(edges[n])
    idx = clamp(searchsortedlast(edges, x), 1, n - 1)
    return 0.5 * (float(edges[idx]) + float(edges[idx + 1]))
end

"""
    quantize(μ, edges)
    quantize(edges)

Quantize scalar draws from `μ` against sorted bin boundaries `edges`, mapping interior
values to bin midpoints `0.5 * (edges[k] + edges[k + 1])` and clamping outside values
to `[first(edges), last(edges)]`.
"""
function quantize(μ::AbstractMeasure, edges::AbstractVector{<:Real})
    length(edges) >= 2 || throw(ArgumentError("quantize requires at least 2 bin edges"))
    issorted(edges) || throw(ArgumentError("quantize edges must be sorted in ascending order"))
    edges_vec = Float64[Float64(e) for e in edges]
    src = μ isa ModelClosure ? return_measure(μ) : μ
    return MappedMeasure(x -> _quantize_point(x, edges_vec), src)
end
quantize(edges::AbstractVector{<:Real}) = μ -> quantize(μ, edges)

export MissingAtRandom
export contaminate, zero_inflate, round_to, censor, truncated, missing_at_random, add_noise, quantize
