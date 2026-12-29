export runmodel

@inline _copy_site_arg(::Union{LogdensityConfig,InsupportConfig}, x) = x
@inline _copy_site_arg(_, x) = rmap(_copy_arg, x)

# Staged code generation across IR Levels 1 -> 2 -> 3:
#   1. Retrieve macro-time `L1Model` from the model's defining module cache
#   2. Inline concrete non-recursive submodels with `SitePath` prefixing (`src/ir/inline.jl`)
#   3. Lower to Level 2 IR (`L2MapLoop` / `L2UnfoldLoop`, site sources, liveness & dead-write elimination)
#   4. Emit specialized closure-free Level 3 Julia code (`src/ir/level3.jl`)
@generated function runmodel(
    _cfg,
    _mc::_MC,
    _pars::NamedTuple{_N,_T},
    _ctx,
) where {_MC,_N,_T}
    argsT = argvalstype(_MC)
    obsT = obstype(_MC)

    # A closure passed as an argument may keep a variable in a `Core.Box`
    # (spec §5.4). This depends only on the types, so it costs nothing at run time.
    boxed = boxed_argument_error(argsT)
    boxed === nothing || return :(throw($boxed))

    parsT = NamedTuple{_N,_T}
    _m = type2model(_MC)
    root_id = typeof(_m).parameters[3]::UInt64
    ir1 = model_ir(_m)::L1Model
    ir1_inlined = inline_submodels(ir1, argsT, obsT, parsT; root_id)
    l2 = lower_to_l2(ir1_inlined, argsT, obsT, parsT, _cfg)
    return emit_l3(l2, _cfg)
end
