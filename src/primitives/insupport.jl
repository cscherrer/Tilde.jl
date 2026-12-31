struct InsupportConfig <: AbstractConfig end

@inline retfun(cfg::InsupportConfig, r, ctx) = ctx.insupport

@inline function MeasureBase.insupportof(
    cm::AbstractConditionalModel{M,A,O},
    pars::NamedTuple{N,T};
) where {M,A,O,N,T}
    cfg = InsupportConfig()
    runmodel(cfg, cm, pars, (insupport = true,))
end

@inline function tilde(
    cfg::InsupportConfig,
    z_obs::MaybeObserved{Z},
    lens,
    d,
    ctx::NamedTuple,
) where {Z}
    z = value(z_obs)
    zj = lens(z)
    xj = predict(FixedRNG(), d, zj)
    # `&&` also skips the checks after the first site out of support
    @reset ctx.insupport = ctx.insupport && _site_insupport(insupportof(d, zj))
    (xj, ctx)
end

# Also converts static booleans. A measure without a fast support check counts
# as in support; its log-density still handles points outside.
@inline _site_insupport(ins) = ins == true
@inline _site_insupport(::MeasureBase.NoFastInsupport) = true

@inline function MeasureBase.insupportof(cm::AbstractConditionalModel, val)
    if cm isa ModelClosure && _single_identity_return_site(cm) === nothing
        rm = _collapsed_return_measure_or_nothing(cm)
        rm !== nothing && return MeasureBase.insupportof(rm, val)
    end
    return MeasureBase.insupportof(cm, _wrap_single_site_val(cm, val))
end
