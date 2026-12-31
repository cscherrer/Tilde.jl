# Mapping between Tilde's `Base.JuliaLowering` `BindingId`s and
# `MeasureTheory.Symbolic` mathematical `Variable`s, plus `ModelSemantics`
# separating `trace_measure`, `return_map`, and `site_maps` (P3 design §3.1–3.2).

import MeasureTheory.Symbolic as MTS

struct LoweringContext
    mod::Module
    bindings::Dict{BindingId,BindingMeta}
    variables::Dict{BindingId,MTS.Variable}
    env::Dict{BindingId,Any}
    trace_var::MTS.Variable
    arg_vars::Dict{Symbol,MTS.Variable}
    site_order::Vector{SitePath}
    site_maps::Dict{SitePath,MTS.Lambda}
    stages::Vector{Pair{Symbol,Any}}
    used_stage_syms::Set{Symbol}
    pending_init_site::Base.RefValue{Any}
    residual_stmts::Vector{L1Stmt}
    in_generated::Bool
end

function LoweringContext(ir::L1Model; in_generated::Bool = false)
    vars = Dict{BindingId,MTS.Variable}()
    env = Dict{BindingId,Any}()
    arg_vars = Dict{Symbol,MTS.Variable}()
    for aid in ir.args
        aname = ir.bindings[aid].name
        v = MTS.variable(aname)
        vars[aid] = v
        env[aid] = v
        arg_vars[aname] = v
    end
    return LoweringContext(
        ir.mod,
        ir.bindings,
        vars,
        env,
        MTS.variable(:tr),
        arg_vars,
        SitePath[],
        Dict{SitePath,MTS.Lambda}(),
        Pair{Symbol,Any}[],
        Set{Symbol}(),
        Ref{Any}(nothing),
        L1Stmt[],
        in_generated,
    )
end

function _child_lowering_ctx(ctx::LoweringContext, sub_env::Dict{BindingId,Any} = copy(ctx.env))
    return LoweringContext(
        ctx.mod,
        ctx.bindings,
        ctx.variables,
        sub_env,
        ctx.trace_var,
        ctx.arg_vars,
        ctx.site_order,
        ctx.site_maps,
        ctx.stages,
        ctx.used_stage_syms,
        ctx.pending_init_site,
        ctx.residual_stmts,
        ctx.in_generated,
    )
end

function _clean_binding_name(bindings::Dict{BindingId,BindingMeta}, bid::BindingId)::Symbol
    bm = get(bindings, bid, nothing)
    (bm === nothing || bm.name === Symbol("") || startswith(String(bm.name), "#")) &&
        return Symbol("v_", bid.id)
    return bm.name
end

function math_var!(ctx::LoweringContext, bid::BindingId)::MTS.Variable
    return get!(ctx.variables, bid) do
        MTS.variable(_clean_binding_name(ctx.bindings, bid))
    end
end

function _trace_field_expr(tr::MTS.Variable, path::SitePath)
    ex = Any[tr][1]
    for seg in path.segments
        ex = MTS.symfield(ex, seg)
    end
    return ex
end

"""
    ModelSemantics

Mathematical denotation of a Tilde model lowered into `MeasureTheory.Symbolic`:
- `trace_measure`: symbolic measure over the execution trace (`NamedTuple` of sites)
- `return_map`: `MeasureTheory.Symbolic.Lambda` mapping a trace point to the return value
- `site_maps`: projection `Lambda`s for each addressable `SitePath`
- `arg_vars`: mapping from model argument `Symbol` to `MeasureTheory.Symbolic.Variable`
- `site_order`: ordered `SitePath`s in the trace
- `has_residual`: `true` if imperative control flow (`while`, general loops, mutation) remains
- `residual_stmts`: unlowered imperative `L1Stmt`s
"""
struct ModelSemantics
    trace_measure::Any
    return_map::MTS.Lambda
    site_maps::Dict{SitePath,MTS.Lambda}
    arg_vars::Dict{Symbol,MTS.Variable}
    site_order::Vector{SitePath}
    has_residual::Bool
    residual_stmts::Vector{L1Stmt}
end

export ModelSemantics
