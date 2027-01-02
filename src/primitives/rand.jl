using MeasureTheory.MeasureBase: GenContext, get_rng, ConstantRNG, rand_impl
using MeasureTheory.MeasureBase: PowerMeasure, pwr_base, pwr_size, asnonstatic, SizeLike

# `ctx` carries the RNG and the precision
struct RandConfig{C<:GenContext} <: AbstractConfig
    ctx::C
end

@inline retfun(cfg::RandConfig, r, ctx) = ctx

export rand

"""
    rand([rng::AbstractRNG], [T::Type{<:AbstractFloat}], mc::ModelClosure)

Draw a sample from the model closure `mc`, as a `NamedTuple` of its latent
variables. `rng` is the random number generator, and `T` the floating-point
precision (`Float64` by default). These are MeasureBase's `rand` methods for
measures, which call `MeasureBase.rand_impl`.

`mc` must be a closure (a model with specified arguments). Calling `rand` on a
`ModelPosterior` (a closure with conditioning) throws. To ignore the
conditioning of `post::ModelPosterior`, use `rand(post.closure)`.

A model closure is considered to be a measure on its _latent space_. That is,
any return value in the model is ignored by `rand`. Use `predict` if you want
the return value instead of a point in the latent space.

As for any measure, a batch of `N` draws is `rand(mc^N)`, and `rand(mc, N)`
throws. The batch is a `NamedTuple` of batches: a scalar variable gives a
`Vector` of length `N`, and an array variable of size `s` an array of size
`(s..., N)`. An array variable whose size differs between draws gives a
`Vector` of arrays.
"""
@inline function MeasureBase.rand_impl(ctx::GenContext, mc::ModelClosure)
    _draw_latents(ctx, mc)
end

function MeasureBase.rand_impl(::GenContext, ::ModelPosterior)
    throw(ArgumentError("`rand` does not allow conditioning. Use `predict`, or `rand(post.closure)`"))
end

# Test values of posteriors are draws of their latent variables
function MeasureBase.testvalue(::Type{T}, post::ModelPosterior) where {T}
    _draw_latents(GenContext{T}(ConstantRNG()), post)
end

@inline _draw_site(ctx::GenContext, d) = _draw_site(ctx, get_rng(ctx), d)
@inline _draw_site(ctx::GenContext, _, d) = rand(ctx, d)
# There's no drawing from `Lebesgue()`, but it does have a test value
@inline _draw_site(::GenContext{T}, ::ConstantRNG, d) where {T<:AbstractFloat} =
    MeasureBase.testvalue(T, d)

@inline function _draw_latents(ctx::GenContext, m::AbstractConditionalModel)
    runmodel(RandConfig(ctx), m, NamedTuple(), NamedTuple())
end

# Batches are variates of powers, `rand(mc^N)`. MeasureBase would draw the
# variates of a power of a closure one by one into an array of `NamedTuple`s.
function MeasureBase.rand_impl(ctx::GenContext, μ::PowerMeasure{<:ModelClosure})
    MeasureBase.batched_rand_impl(ctx, pwr_base(μ), asnonstatic(pwr_size(μ)))
end

function MeasureBase.batched_rand_impl(ctx::GenContext, mc::ModelClosure, sz::SizeLike)
    _stack_draws(map(_ -> rand_impl(ctx, mc), CartesianIndices(asnonstatic(sz))))
end

# An empty batch size means a single variate
function MeasureBase.batched_rand_impl(ctx::GenContext, mc::ModelClosure, ::Tuple{})
    rand_impl(ctx, mc)
end

# An array of variates as one batch: a `NamedTuple` of batches, with array
# variates of size `s` giving an array of size `(s..., sz...)`. Array variates
# of differing sizes have no flat form and stay an array of variates.
_stack_draws(xs::AbstractArray) = xs
_stack_draws(xs::AbstractArray{<:AbstractArray}) = (!isempty(xs) && allequal(size, xs)) ? stack(xs) : xs
function _stack_draws(xs::AbstractArray{<:NamedTuple{K}}) where {K}
    NamedTuple{K}(map(k -> _stack_field(xs, k), map(Val, K)))
end

# The field name is in the type domain, so that each field's batch is inferred
_stack_field(xs, ::Val{k}) where {k} = _stack_draws(map(x -> getfield(x, k), xs))

###############################################################################
# tilde

@inline function tilde(cfg::RandConfig, z_obs::Unobserved{Z}, lens, d, ctx) where {Z}
    z = value(z_obs)
    zj = rand(cfg.ctx, d)
    new_z = set(z, Lens!!(lens), zj)
    ctx′ = mymerge(ctx, NamedTuple{(Z,)}((new_z,)))
    xj = predict(get_rng(cfg.ctx), d, zj)
    (xj, ctx′)
end

@inline function tilde(cfg::RandConfig, z_obs::Observed, lens, d, ctx)
    zj = lens(value(z_obs))
    xj = predict(get_rng(cfg.ctx), d, zj)
    # TODO: account for cases where `xj == missing`
    (xj, ctx)
end

###############################################################################
# Cases that throw errors

function Base.rand(::AbstractRNG, ::Type, m::AbstractModel, args...; kwargs...)
    @error "`rand` called on Model without arugments. Try `m(args)` or `m()` if the model has no arguments"
end
