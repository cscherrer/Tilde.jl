export logdensityof

import MeasureTheory

using Accessors

struct LogdensityConfig{F} <: AbstractConfig
    f::F
end

@inline retfun(cfg::LogdensityConfig{typeof(logdensityof)}, r, ctx) = ctx.ℓ
@inline retfun(cfg::LogdensityConfig{typeof(unsafe_logdensityof)}, r, ctx) = ctx.ℓ
@inline retfun(cfg::LogdensityConfig{typeof(logdensity_def)}, r, ctx) = ctx.ℓ

@inline function MeasureBase.logdensityof_impl(
    cm::AbstractConditionalModel{M,A,O},
    pars::NamedTuple{N,T};
) where {M,A,O,N,T}
    cfg = LogdensityConfig(logdensityof)
    runmodel(cfg, cm, pars, (ℓ = 0,))
end

@inline function tilde(
    cfg::LogdensityConfig{typeof(logdensityof)},
    z_obs::MaybeObserved{Z},
    lens,
    d,
    ctx::NamedTuple,
) where {Z}
    z = value(z_obs)
    zj = lens(z)
    xj = predict(FixedRNG(), d, zj)
    # Once a site is out of support the result is `-Inf`, and later sites must
    # not be evaluated: their parameters may depend on the offending value, and
    # e.g. the density of `Bernoulli(1.5)` at `false` throws.
    @reset ctx.ℓ = if _is_neg_inf(ctx.ℓ)
        # The type the sum would have had, so that precision stays inferable
        convert(Base.promote_op(_add_site, typeof(ctx.ℓ), typeof(d), typeof(zj)), ctx.ℓ)
    else
        _add_site(ctx.ℓ, d, zj)
    end
    (xj, ctx)
end

@inline _add_site(ℓ, d, x) = ℓ + logdensityof(d, x)

# `isinf` and `signbit` look only at the value, also for dual numbers
@inline _is_neg_inf(ℓ) = isinf(ℓ) && signbit(ℓ)
# The initial `ℓ = 0`. Folding this away keeps the first site type-stable.
@inline _is_neg_inf(::Integer) = false

@inline function MeasureBase.unsafe_logdensityof(
    cm::AbstractConditionalModel{M,A,O},
    pars::NamedTuple;
) where {M,A,O}
    cfg = LogdensityConfig(unsafe_logdensityof)
    runmodel(cfg, cm, pars, (ℓ = 0,))
end

@inline function tilde(
    cfg::LogdensityConfig{typeof(unsafe_logdensityof)},
    z_obs::MaybeObserved{Z},
    lens,
    d,
    ctx::NamedTuple,
) where {Z}
    z = value(z_obs)
    zj = lens(z)
    xj = predict(FixedRNG(), d, zj)
    # insupport(d, lens(x)) || return (x, ReturnNow(-Inf))
    @reset ctx.ℓ += unsafe_logdensityof(d, zj)
    (xj, ctx)
end

@inline function MeasureBase.logdensity_def(
    cm::AbstractConditionalModel{M,A,O},
    pars::NamedTuple;
) where {M,A,O}
    cfg = LogdensityConfig(logdensity_def)
    runmodel(cfg, cm, pars, (ℓ = 0.0,))
end

@inline function tilde(
    cfg::LogdensityConfig{typeof(logdensity_def)},
    z_obs::MaybeObserved{Z},
    lens,
    d,
    ctx::NamedTuple,
) where {Z}
    z = value(z_obs)
    zj = lens(z)
    xj = predict(FixedRNG(), d, zj)
    # insupport(d, lens(x)) || return (x, ReturnNow(-Inf))
    pred = predict(FixedRNG(), d, zj)
    @reset ctx.ℓ += logdensity_def(d, zj)
    (xj, ctx)
end
