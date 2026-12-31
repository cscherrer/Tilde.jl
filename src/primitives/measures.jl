# export measures!

# """
#     measures!(meas, m::AbstractConditionalModel, pars)

# Traverse the model `m` using parameters `pars`, saving measures in `meas`.
# `meas` must have the same structure as `rand(m)`.

# EXAMPLE

#     julia> m = @model x begin
#         x[1] ~ Normal()
#         for j in 2:length(x)
#             x[j] ~ Normal(μ = x[j-1])
#         end
#     end;

#     julia> x = zeros(10);

#     julia> r = rand(m(x))
#     (x = [0.0278136, -2.08267, -3.52533, -3.88132, -3.60991, -4.90486, -4.81384, -5.05961, -3.75905, -3.42328],)

#     julia> meas = (x=Vector{Any}(undef, 10),) # similar to `r`
#     (x = Any[#undef, #undef, #undef, #undef, #undef, #undef, #undef, #undef, #undef, #undef],)

#     julia> measures!(meas, m(x), r)
#     (x = Any[Normal(), Normal(μ = 0.0278136,), Normal(μ = -2.08267,), Normal(μ = -3.52533,), 
#     Normal(μ = -3.88132,), Normal(μ = -3.60991,), Normal(μ = -4.90486,), Normal(μ = -4.81384,), 
#     Normal(μ = -5.05961,), Normal(μ = -3.75905,)],)

#     julia> meas.x
#     10-element Vector{Any}:
#      Normal()
#      Normal(μ = 0.0278136,)
#      Normal(μ = -2.08267,)
#      Normal(μ = -3.52533,)
#      Normal(μ = -3.88132,)
#      Normal(μ = -3.60991,)
#      Normal(μ = -4.90486,)
#      Normal(μ = -4.81384,)
#      Normal(μ = -5.05961,)
#      Normal(μ = -3.75905,)
# """

struct MeasuresConfig{P} <: AbstractConfig
    pars::P
end

@inline retfun(cfg::MeasuresConfig, r, ctx) = ctx

export measures

@inline function measures(m::AbstractConditionalModel, pars::NamedTuple{N,T}) where {N,T}
    function sim(x::AbstractArray)
        new_x = similar(x, Any)
        new_x .= x
    end
    sim(x) = x

    cfg = MeasuresConfig(pars)
    ctx = rmap(sim, pars)
    nt = runmodel(cfg, m, pars, ctx)

    f(x::AbstractArray) = productmeasure(narrow_array(x))
    f(x) = x

    rmap(f, nt)
end

# @inline function tilde(cfg::MeasuresConfig, z::Unobserved{Z}, d, ctx) where {Z}
#     x = rand(FixedRNG(), d)
#     ctx = merge(ctx, NamedTuple{Z}((d,)))
#     (x, ctx)
# end

@inline function tilde(cfg::MeasuresConfig, z_obs::Unobserved{Z}, lens, d, ctx) where {Z}
    ctx = set(ctx, PropertyLens{Z}() ⨟ Lens!!(lens), d)
    z = value(z_obs)
    zj = lens(z)
    xj = predict(FixedRNG(), d, zj)
    (xj, ctx)
end

@inline function tilde(cfg::MeasuresConfig, z_obs::Observed{Z}, lens, d, ctx) where {Z}
    z = value(z_obs)
    zj = lens(z)
    xj = predict(FixedRNG(), d, zj)

    ctx = set(ctx, PropertyLens{Z}() ⨟ Lens!!(lens), measures(d | zj))
    (xj, ctx)
end

as(mdl::AbstractConditionalModel) = _as_nested(measures(mdl))

# `measures` returns a `NamedTuple` of measures, nested for submodels. This is a
# separate function because adding these methods to `as` would be piracy.
_as_nested(m) = as(m)
_as_nested(nt::NamedTuple) = TV.as(map(_as_nested, nt))

# `as` doesn't know about wrapped `Distribution`s, including inside a power
_as_nested(m::MeasureBase.AsMeasure) = as(m.obj)
_as_nested(m::MeasureBase.PowerMeasure) =
    TV.as(Array, _as_nested(m.parent), length.(m.axes)...)

function measures(m::ModelClosure)
    m = copy(m)
    measures(m, testvalue(m))
end

# The observed variables need values too
function measures(m::ModelPosterior)
    m = copy(m)
    measures(m, _with_observations(testvalue(m), observations(m)))
end

# Like `merge`, but if only some sites of a submodel are observed, keep the others
@inline _with_observations(_, obs) = obs
@generated function _with_observations(latents::NamedTuple{L}, obs::NamedTuple{N}) where {L,N}
    merged = [n in L ? :(_with_observations(latents.$n, obs.$n)) : :(obs.$n) for n in N]
    return :(merge(latents, NamedTuple{$N}(($(merged...),))))
end

# The entries of `nt` with no observed value. What's left of a submodel may be empty, and then it's
# left out too.
_drop_observed(nt::NamedTuple, ::NamedTuple{()}) = nt
function _drop_observed(nt::NamedTuple, obs::NamedTuple)
    kept = Pair{Symbol,Any}[]
    for (k, v) in pairs(nt)
        if !haskey(obs, k)
            push!(kept, k => v)
        elseif v isa NamedTuple && obs[k] isa NamedTuple
            rest = _drop_observed(v, obs[k])
            isempty(rest) || push!(kept, k => rest)
        end
    end
    return (; kept...)
end

# Base.:|(m::AbstractMeasure, x) = Dirac(x)
measures(m::AbstractMeasure) = m

measures(m::MeasureBase.ConditionalMeasure) = Dirac(m.constraint)
