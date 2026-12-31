# Value-preserving pushforward measure (`MappedMeasure`) supporting arbitrary
# Julia codomains (functions, measures, `missing`, tuples, numbers), exact/MC
# decision queries (`expectation`, `prob_of`, `quantile_of`), and closed-form
# linear-Gaussian basis-function marginalization (dispatched via `marginal`).

"""
    MappedMeasure(f, origin)

The distribution of `f(x)`, where `x ~ origin`. The values can be anything: numbers, functions, or
other distributions.
"""
struct MappedMeasure{F,M<:AbstractMeasure} <: AbstractMeasure
    f::F
    origin::M
end

"""
    mapped_measure(f, origin)
    mapped_measure(f)

The distribution of `f(x)`, where `x ~ origin`. The second form returns a function of `origin`.
"""
mapped_measure(f, origin::AbstractMeasure) = f === identity ? origin : MappedMeasure(f, origin)
mapped_measure(f) = origin -> mapped_measure(f, origin)

MeasureBase.massof(m::MappedMeasure) = MeasureBase.massof(m.origin)

function MeasureBase.basemeasure(m::MappedMeasure)
    _finite_weighted_atoms(m) !== nothing && return MeasureBase.CountingBase()
    return MeasureBase.OpaqueRoot(m)
end

function MeasureBase.insupportof(m::MappedMeasure, x)
    atoms = _finite_weighted_atoms(m)
    atoms === nothing && return MeasureBase.NoFastInsupport()
    return any(a -> isequal(a[1], x) && a[2] > 0.0, atoms)
end

function _mapped_finite_logd(m::MappedMeasure, x)
    atoms = _finite_weighted_atoms(m)
    atoms === nothing && throw(
        ArgumentError(
            "MappedMeasure over continuous/infinite domain does not define an analytical density; " *
            "use `censor`, `round_to`, `quantize`, or `pushfwd` with an invertible transform",
        ),
    )
    tot = 0.0
    for (v, w) in atoms
        isequal(v, x) && (tot += w)
    end
    return tot > 0.0 ? log(tot) : -Inf
end

MeasureBase.logdensity_def(m::MappedMeasure, x) = _mapped_finite_logd(m, x)
MeasureBase.logdensityof_impl(m::MappedMeasure, x) = _mapped_finite_logd(m, x)

function _is_counting_rooted(b)::Bool
    b isa MeasureBase.CountingBase && return true
    b isa MeasureBase.Counting && return true
    if b isa MeasureBase.PowerMeasure
        return _is_counting_rooted(b.parent)
    end
    return false
end

_has_atom_at(d::MeasureBase.Dirac, x) = isequal(x, d.x)
function _has_atom_at(m::MappedMeasure, x)
    atoms = _finite_weighted_atoms(m)
    atoms === nothing && return false
    return any(a -> isequal(a[1], x) && a[2] > 0.0, atoms)
end
_has_atom_at(w::MeasureBase.WeightedMeasure, x) = isfinite(w.logweight) && _has_atom_at(w.base, x)
_has_atom_at(s::MeasureBase.SuperpositionMeasure, x) = any(c -> _has_atom_at(c, x), s.components)
_has_atom_at(c::CensoredMeasure, x) = x == c.lo || x == c.hi || _has_atom_at(c.parent, x)
_has_atom_at(m::MissingAtRandom, x) = ismissing(x) || _has_atom_at(m.base, x)
function _has_atom_at(μ::AbstractMeasure, x)
    return _is_counting_rooted(MeasureBase.basemeasure(μ)) && (MeasureBase.insupportof(μ, x) == true)
end

@inline function _convert_numeric_draw(::Type{T}, y) where {T<:Real}
    y isa AbstractFloat && return T(y)
    y isa AbstractArray{<:AbstractFloat} && return T.(y)
    return y
end

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, m::MappedMeasure)
    x = rand(ctx, m.origin)
    y = m.f(x)
    return _convert_numeric_draw(MeasureBase.get_precision(ctx), y)
end

function Base.rand(rng::Random.AbstractRNG, ::Type{T}, m::MappedMeasure) where {T}
    x = rand(rng, T, m.origin)
    y = m.f(x)
    return T <: Real ? _convert_numeric_draw(T, y) : y
end

Base.rand(rng::Random.AbstractRNG, m::MappedMeasure) = rand(rng, Float64, m)
Base.rand(m::MappedMeasure) = rand(Random.default_rng(), Float64, m)
Base.rand(rng::Random.AbstractRNG, m::MappedMeasure, n::Integer) = [rand(rng, m) for _ in 1:n]
Base.rand(m::MappedMeasure, n::Integer) = rand(Random.default_rng(), m, n)

function MeasureBase.testvalue(::Type{T}, m::MappedMeasure) where {T}
    return m.f(MeasureBase.testvalue(T, m.origin))
end

MeasureTheory.SymbolicCodegen.tosym(m::MappedMeasure) =
    MTS.SymPushforward(m.f isa MTS.SymTerm ? m.f : MTS.OpaqueMap(m.f), MTS.tosym(m.origin))

function Base.show(io::IO, m::MappedMeasure)
    print(io, "MappedMeasure(", m.f, ", ", m.origin, ")")
end

###############################################################################
# Exact finite-support & Monte-Carlo expectation / probability / quantile queries

function _finite_discrete_support(μ::AbstractMeasure)
    if μ isa MeasureTheory.Bernoulli
        return (false, true)
    elseif μ isa MeasureTheory.Binomial
        n = Int(MeasureBase.paramsof(μ).n)
        return 0:n
    elseif μ isa MeasureTheory.BetaBinomial
        n = Int(MeasureBase.paramsof(μ).n)
        return 0:n
    elseif μ isa MeasureBase.Dirac
        return (μ.x,)
    elseif μ isa MeasureTheory.Categorical
        return 1:length(first(MeasureBase.paramsof(μ)))
    end
    return nothing
end

function _finite_weighted_atoms(μ::AbstractMeasure)
    if μ isa MappedMeasure
        inner = _finite_weighted_atoms(μ.origin)
        inner === nothing && return nothing
        return Tuple{Any,Float64}[(μ.f(x), w) for (x, w) in inner]
    end
    supp = _finite_discrete_support(μ)
    supp === nothing && return nothing
    return Tuple{Any,Float64}[(x, exp(Float64(logdensityof(μ, x)))) for x in supp]
end

"""
    expectation(g, μ; rng = Random.Xoshiro(0), n_draws = 20_000)

The average of `g(x)`, where `x ~ μ`. This is exact if `μ` has finitely many values. Otherwise it's
an average over `n_draws` samples.

```jldoctest
julia> expectation(abs2, Binomial(4, 0.5))
5.0
```
"""
function expectation(
    g,
    μ::AbstractMeasure;
    rng::Random.AbstractRNG = Random.Xoshiro(0),
    n_draws::Int = 20_000,
)
    μ_eval = μ isa ModelClosure ? return_measure(μ) : μ
    atoms = _finite_weighted_atoms(μ_eval)
    if atoms !== nothing
        return sum(g(x) * w for (x, w) in atoms)
    end
    ms = Static.dynamic(MeasureBase.massof(μ_eval))
    scale = ms isa Real && isfinite(ms) ? Float64(ms) : 1.0
    acc = sum(g(rand(rng, μ_eval)) for _ in 1:n_draws) / n_draws
    return scale * acc
end

"""
    prob_of(pred, μ; rng = Random.Xoshiro(0), n_draws = 20_000)

The probability that `pred(x)` is true, where `x ~ μ`. This is exact if `μ` has finitely many values.
Otherwise it's estimated from `n_draws` samples.

```jldoctest
julia> prob_of(iseven, Dirac(4))
1.0
```
"""
function prob_of(
    pred,
    μ::AbstractMeasure;
    rng::Random.AbstractRNG = Random.Xoshiro(0),
    n_draws::Int = 20_000,
)
    return expectation(x -> pred(x) ? 1.0 : 0.0, μ; rng, n_draws)
end

"""
    quantile_of(μ, q; rng = Random.Xoshiro(0), n_draws = 20_000)

The `q` quantile of `μ`, for `q` between 0 and 1. This is exact if `μ` has finitely many values.
Otherwise it's estimated from `n_draws` samples.

```jldoctest
julia> quantile_of(Binomial(4, 0.5), 0.5)
2.0
```
"""
function quantile_of(
    μ::AbstractMeasure,
    q::Real;
    rng::Random.AbstractRNG = Random.Xoshiro(0),
    n_draws::Int = 20_000,
)
    0.0 <= q <= 1.0 || throw(ArgumentError("Quantile probability q must be in [0, 1], got $q"))
    μ_eval = μ isa ModelClosure ? return_measure(μ) : μ
    atoms = _finite_weighted_atoms(μ_eval)
    if atoms !== nothing
        sorted = sort(Tuple{Float64,Float64}[(Float64(x), w) for (x, w) in atoms]; by = first)
        tot = sum(last, sorted)
        cum = 0.0
        target = Float64(q) * tot
        for (val, w) in sorted
            cum += w
            cum + 1e-15 >= target && return val
        end
        return sorted[end][1]
    end
    draws = sort!(Float64[Float64(rand(rng, μ_eval)) for _ in 1:n_draws])
    idx = 1.0 + Float64(q) * (length(draws) - 1)
    lo = clamp(floor(Int, idx), 1, length(draws))
    hi = clamp(ceil(Int, idx), 1, length(draws))
    frac = idx - lo
    return (1.0 - frac) * draws[lo] + frac * draws[hi]
end

###############################################################################
# Posterior over submodel return values (e.g. random functions `f ~ random_line()`)

function _pack_nested_nt(rel_paths::Vector{Tuple{Vararg{Symbol}}}, vals::AbstractVector)
    order = Symbol[]
    leaves = Dict{Symbol,Any}()
    groups = Dict{Symbol,Tuple{Vector{Tuple{Vararg{Symbol}}},Vector{Any}}}()
    for (segs, v) in zip(rel_paths, vals)
        h = segs[1]
        !(h in order) && push!(order, h)
        if length(segs) == 1
            leaves[h] = v
        else
            g = get!(groups, h) do
                (Tuple{Vararg{Symbol}}[], Any[])
            end
            push!(g[1], segs[2:end])
            push!(g[2], v)
        end
    end
    fields = Any[haskey(leaves, k) ? leaves[k] : _pack_nested_nt(groups[k][1], groups[k][2]) for k in order]
    return NamedTuple{Tuple(order)}(Tuple(fields))
end

# The exact posterior of a random function, when the model is linear and Normal
function _try_exact_gaussian_function_posterior(
    post::ModelPosterior,
    sub_site::Symbol,
    sub_mc::ModelClosure,
)
    gp = _gaussian_dag_posterior(post)
    gp === nothing && return nothing
    # Every variable under `sub_site`, however deep (for example, inside `add_functions`)
    sub_paths = SitePath[
        p for p in gp.gm.sem.site_order if length(p.segments) >= 2 && p.segments[1] === sub_site
    ]
    isempty(sub_paths) && return nothing
    idxs = Int[get(gp.gm.name_to_idx, _stage_sym_of(gp.gm.sem, p), 0) for p in sub_paths]
    all(in(gp.lat_idxs), idxs) || return nothing

    rel_paths = Tuple{Vararg{Symbol}}[p.segments[2:end] for p in sub_paths]
    Σ = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(gp.Σ_cond[idxs, idxs]); check = false)
    LinearAlgebra.issuccess(Σ) || return nothing
    mv = MeasureTheory.MvNormal(; μ = gp.μ_cond[idxs], Σ)
    return MappedMeasure(
        vec -> begin
            nt = _pack_nested_nt(rel_paths, vec)
            predict(FixedRNG(), sub_mc, nt)
        end,
        mv,
    )
end

function marginal(μ::AbstractMeasure, site)
    if site isa Symbol && μ isa MeasureBase.ProductMeasure
        ms = MeasureBase.marginals(μ)
        if ms isa NamedTuple && haskey(ms, site)
            return getproperty(ms, site)
        end
    end
    return MappedMeasure(nt -> _extract_site_val(nt, site), μ)
end

export MappedMeasure, mapped_measure
export expectation, prob_of, quantile_of
