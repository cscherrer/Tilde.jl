# Multi-stage sufficient-statistic log-density compilation for Tilde models
# (`compile_logdensity`, `CompiledLogDensity`, `recondition`), targeting
# `MeasureTheory.Symbolic.compile_measure_logdensity`, `StagedRunner` and
# `bind_stages!`.

const MTCodegen = MeasureTheory.SymbolicCodegen

abstract type AbstractCompiledLogDensity end

"""
    is_staged(ℓ) -> Bool

Whether `ℓ`, a result of [`compile_logdensity`](@ref), evaluates from summaries of the data
that it computed ahead of time. If not, it evaluates the model's log-density directly, and
[`fallback_reason`](@ref) says why.
"""
function is_staged end

DensityInterface.DensityKind(::AbstractCompiledLogDensity) = DensityInterface.IsDensity()
@inline DensityInterface.logdensityof(cld::AbstractCompiledLogDensity, pars::NamedTuple) = cld(pars)

"""
    FallbackCompiledLogDensity

What [`compile_logdensity`](@ref) returns when it can't stage a model. It evaluates the
model's log-density directly. [`fallback_reason`](@ref) says why.
"""
struct FallbackCompiledLogDensity{CM<:AbstractConditionalModel} <: AbstractCompiledLogDensity
    cm::CM
    reason::String
end

FallbackCompiledLogDensity(cm::AbstractConditionalModel) =
    FallbackCompiledLogDensity(cm, "no reason was given")

@inline (f::FallbackCompiledLogDensity)(pars::NamedTuple) = DensityInterface.logdensityof(f.cm, pars)
is_staged(::FallbackCompiledLogDensity) = false
staged_plan(::FallbackCompiledLogDensity) = nothing
MeasureTheory.as(f::FallbackCompiledLogDensity) = as(f.cm)

function Base.show(io::IO, f::FallbackCompiledLogDensity)
    print(io, "FallbackCompiledLogDensity(", repr(f.reason), ")")
end

"""
    fallback_reason(ℓ) -> Union{Nothing,String}

Why [`compile_logdensity`](@ref) evaluates the model directly instead of staging it, or
`nothing` if `ℓ` is staged.
"""
fallback_reason(f::FallbackCompiledLogDensity) = f.reason

# Errors that must never turn into a quiet fallback
_rethrow_fatal(e) =
    e isa Union{InterruptException,OutOfMemoryError,StackOverflowError} && throw(e)

function _fallback(cm::AbstractConditionalModel, reason::AbstractString)
    @debug "compile_logdensity evaluates the model directly" reason
    return FallbackCompiledLogDensity(cm, String(reason))
end

_fallback(cm::AbstractConditionalModel, step::AbstractString, e) =
    _fallback(cm, string(step, " failed: ", sprint(showerror, e)))

struct StagedLogDensityWorkspace
    mod::Module
    plan::MTS.StagedPlan
    runner::MTS.StagedRunner
    arg_vars::Dict{Symbol,MTS.Variable}
    obs_paths::Dict{SitePath,MTS.Variable}
    lat_vars::Dict{Symbol,MTS.Variable}
    latent_keys::Tuple{Vararg{Symbol}}
    # Takes the (possibly nested) `NamedTuple` of parameters to the flat one the plan expects
    flatten::Any
end

"""
    CompiledLogDensity

The result of [`compile_logdensity`](@ref) for a model it could stage: a function of a
`NamedTuple` of parameters. Whatever depends only on the data was computed ahead of time by a
`MeasureTheory.Symbolic.StagedRunner`. Use [`recondition`](@ref) when the data changes.
"""
struct CompiledLogDensity{B<:MTS.BoundStagedCallable,F,CM<:AbstractConditionalModel} <:
       AbstractCompiledLogDensity
    bound::B
    flatten::F
    cm::CM
    workspace::StagedLogDensityWorkspace
end

@inline (cld::CompiledLogDensity)(pars::NamedTuple) = cld.bound(; cld.flatten(pars)...)

# Whether the bound data could be summarized. If not, for example when it is outside the
# support, `cld.bound` evaluates the definition. `fast` is internal to MeasureTheory.
_has_fast_path(b::MTS.BoundStagedCallable) = getfield(b, :fast) !== nothing

is_staged(cld::CompiledLogDensity) =
    MTCodegen.is_optimized(cld.workspace.plan) && _has_fast_path(cld.bound)
fallback_reason(::CompiledLogDensity) = nothing
staged_plan(cld::CompiledLogDensity) = cld.workspace.plan
staged_runner(cld::CompiledLogDensity) = cld.workspace.runner

# The values computed from the data before the parameters are known, for tests and
# diagnostics. `frozen_env` is internal to MeasureTheory.
staged_summaries(cld::CompiledLogDensity) = values(getfield(cld.bound, :frozen_env))
MeasureTheory.as(cld::CompiledLogDensity) = as(cld.cm)

function Base.show(io::IO, cld::CompiledLogDensity)
    print(io, "CompiledLogDensity(", cld.workspace.plan, ")")
end

function _infer_dim_hint!(dims::Dict{MTS.Variable,Any}, v::MTS.Variable, val)
    if val isa AbstractMatrix
        dims[v] = size(val)
    elseif val isa AbstractVector
        dims[v] = length(val)
    elseif val isa Integer
        dims[v] = Int(val)
    end
    return nothing
end

function _all_obs_leaves_match_sites(
    nt::NamedTuple,
    valid_sites::Set{SitePath},
    prefix::Tuple{Vararg{Symbol}} = (),
)::Bool
    for k in keys(nt)
        p = SitePath((prefix..., k))
        v = getproperty(nt, k)
        if p in valid_sites
            continue
        elseif v isa NamedTuple
            _all_obs_leaves_match_sites(v, valid_sites, p.segments) || return false
        else
            return false
        end
    end
    return true
end

function _infer_latent_power_dims!(
    dims::Dict{MTS.Variable,Any},
    m_sym,
    lat_vars::Dict{Symbol,MTS.Variable},
    arg_env::Dict{MTS.Variable,Any},
)
    if m_sym isa MTS.NamedProduct
        for (nm, fac) in zip(m_sym.names, m_sym.factors)
            if haskey(lat_vars, nm) && fac isa MTS.Power
                try
                    dval = MTS.eval_scalar(fac.dims, arg_env)
                    dval isa Integer && (dims[lat_vars[nm]] = Int(dval))
                catch
                end
            end
        end
    elseif m_sym isa MTS.Joint
        _infer_latent_power_dims!(dims, m_sym.base, lat_vars, arg_env)
        if m_sym.kernel isa MTS.Lambda
            _infer_latent_power_dims!(dims, m_sym.kernel.body, lat_vars, arg_env)
        end
    end
    return nothing
end

function _extract_path_val(nt::NamedTuple, p::SitePath)
    cur = nt
    for seg in p.segments
        (cur isa NamedTuple && haskey(cur, seg)) || return nothing
        cur = getproperty(cur, seg)
    end
    return Some(cur)
end

function _nested_getprop_expr(root_ex, segs::Tuple{Vararg{Symbol}})
    ex = root_ex
    for s in segs
        ex = :($Base.getproperty($ex, $(QuoteNode(s))))
    end
    return ex
end

function _pack_data_dict(
    cm::AbstractConditionalModel,
    arg_vars::Dict{Symbol,MTS.Variable},
    obs_paths::Dict{SitePath,MTS.Variable},
)::Dict{MTS.Variable,Any}
    out = Dict{MTS.Variable,Any}()
    av = argvals(cm)
    for (k, v) in arg_vars
        haskey(av, k) && (out[v] = getproperty(av, k))
    end
    obs = observations(cm)
    for (p, v) in obs_paths
        sv = _extract_path_val(obs, p)
        sv !== nothing && (out[v] = something(sv))
    end
    return out
end

# `(pars) -> (; a = pars.a, b_c = pars.b.c, ...)`, with the keys in the order of `names`
function _flatten_parameters_expr(names, lat_path_of::Dict{Symbol,SitePath})
    fields = [_nested_getprop_expr(:_pars, lat_path_of[k].segments) for k in names]
    return :((_pars) -> NamedTuple{$(Tuple(names))}(($(fields...),)))
end

# The latents in the order in which the plan takes its parameters, so that passing them needs
# no reordering. Latents that the log-density doesn't depend on go last; the plan accepts but
# ignores them. (`plan.define` is the plan's function for its definition.)
function _parameter_order(plan::MTS.StagedPlan, latent_keys)
    taken = Symbol[MTS.var_name(v) for v in plan.define.arguments[2]]
    return Symbol[filter(in(latent_keys), taken); filter(!in(taken), collect(latent_keys))]
end

# Keywords that older versions of `compile_logdensity` accepted
function _warn_removed_keywords(; stabilize, unroll_threshold)
    for (name, value) in ((:stabilize, stabilize), (:unroll_threshold, unroll_threshold))
        value === nothing || Base.depwarn(
            "`compile_logdensity(...; $name)` is deprecated and has no effect. MeasureTheory now decides this itself.",
            :compile_logdensity,
        )
    end
    return nothing
end

"""
    compile_logdensity(
        cm::AbstractConditionalModel;
        workload::MTS.Workload = MTS.Workload(),
        optimize::Bool = true,
        group_covariates::Bool = false,
    ) -> AbstractCompiledLogDensity

Compile the log-density of `cm` (`ModelPosterior` `m(args) | obs` or unconditioned
`ModelClosure` `m(args)`) into a function of a `NamedTuple` of parameters. Whatever depends
only on the model's arguments and the data is computed once, ahead of time, by
`MeasureTheory.Symbolic`.

The result is a [`CompiledLogDensity`](@ref) if the model can be staged, and a
[`FallbackCompiledLogDensity`](@ref) that evaluates the model directly otherwise. Check with
[`is_staged`](@ref), and see why with [`fallback_reason`](@ref). Data for which the
log-density is an error, such as an array of the wrong length, is an error here already.

`group_covariates = true` also groups rows that have the same inputs. The keywords
`stabilize` and `unroll_threshold` are deprecated and have no effect.
"""
function compile_logdensity(
    cm::AbstractConditionalModel;
    workload::MTS.Workload = MTS.Workload(),
    optimize::Bool = true,
    group_covariates::Bool = false,
    stabilize = nothing,
    unroll_threshold = nothing,
)
    _warn_removed_keywords(; stabilize, unroll_threshold)
    sem = model_semantics(cm)
    sem.has_residual && return _fallback(
        cm,
        "the model has statements that the symbolic lowering doesn't handle, such as `while` loops or array mutation",
    )

    valid_site_set = Set{SitePath}(sem.site_order)

    av = argvals(cm)
    obs = observations(cm)
    _all_obs_leaves_match_sites(obs, valid_site_set) ||
        return _fallback(cm, "an observation doesn't correspond to a `~` statement of the model")

    # Specialize higher-order callable/model/measure arguments while keeping
    # numeric/array arguments in `STAGE_MODEL_ARGS`!
    trace_m = sem.trace_measure
    arg_vars = Dict{Symbol,MTS.Variable}()
    for (k, v_sym) in sem.arg_vars
        if haskey(av, k)
            val = getproperty(av, k)
            if val isa Function || val isa AbstractModel || val isa AbstractMeasure
                trace_m = _subst_var_incl_symcall_op(trace_m, v_sym, val)
            else
                arg_vars[k] = v_sym
            end
        else
            arg_vars[k] = v_sym
        end
    end
    trace_m = _resolve_bound_callables(trace_m)
    for k in keys(av)
        val = getproperty(av, k)
        if !(val isa Function || val isa AbstractModel || val isa AbstractMeasure)
            haskey(arg_vars, k) || (arg_vars[k] = MTS.variable(k))
        end
    end

    stage_syms = Symbol[]
    obs_paths = Dict{SitePath,MTS.Variable}()
    obs_stage_vars = Dict{Symbol,MTS.Variable}()
    lat_vars = Dict{Symbol,MTS.Variable}()
    lat_path_of = Dict{Symbol,SitePath}()

    for p in sem.site_order
        st_sym = _stage_sym_of(sem, p)
        st_sym === nothing && return _fallback(cm, "the site `$p` has no symbolic variable")
        push!(stage_syms, st_sym)
        sv_obs = _extract_path_val(obs, p)
        if sv_obs !== nothing
            ov = MTS.variable(st_sym)
            obs_paths[p] = ov
            obs_stage_vars[st_sym] = ov
        else
            lv = MTS.variable(st_sym)
            lat_vars[st_sym] = lv
            lat_path_of[st_sym] = p
        end
    end

    latent_keys = Tuple(s for s in stage_syms if haskey(lat_vars, s))

    dims = Dict{MTS.Variable,Any}()
    arg_only_env = Dict{MTS.Variable,Any}()
    for (k, v) in arg_vars
        if haskey(av, k)
            val = getproperty(av, k)
            arg_only_env[v] = val
            _infer_dim_hint!(dims, v, val)
        end
    end
    for (p, v) in obs_paths
        sv_obs = _extract_path_val(obs, p)
        sv_obs !== nothing && _infer_dim_hint!(dims, v, something(sv_obs))
    end
    _infer_latent_power_dims!(dims, trace_m, lat_vars, arg_only_env)

    tr_pt = MTS.NamedTupleTerm(
        Tuple(stage_syms),
        Any[haskey(obs_stage_vars, s) ? obs_stage_vars[s] : lat_vars[s] for s in stage_syms],
    )
    senv = MTS.StageEnv(
        model_args = collect(values(arg_vars)),
        conditioned = collect(values(obs_paths)),
        eval_vars = collect(values(lat_vars)),
        dims = dims,
    )

    # A model that MeasureTheory can't stage shows up as an error here. Keep the error as the
    # reason, so that `fallback_reason` can tell it from a mismatch between the two packages.
    plan, runner = try
        p = MTS.compile_measure_logdensity(
            trace_m, tr_pt, senv; workload, optimize, group_covariates,
        )
        p, MTS.StagedRunner(p)
    catch e
        _rethrow_fatal(e)
        return _fallback(cm, "MeasureTheory.Symbolic.compile_measure_logdensity", e)
    end

    mod = getmodule(model(cm))
    order = _parameter_order(plan, latent_keys)
    flatten = lifted_function(mod, _flatten_parameters_expr(order, lat_path_of))
    ws = StagedLogDensityWorkspace(
        mod, plan, runner, arg_vars, obs_paths, lat_vars, latent_keys, flatten,
    )
    return try
        recondition(ws, cm)
    catch e
        _rethrow_fatal(e)
        # As for `logdensityof`, data of the wrong shape or type is an error.
        e isa Union{ArgumentError,DimensionMismatch,BoundsError} && rethrow()
        _fallback(cm, "MeasureTheory.Symbolic.bind_stages!", e)
    end
end

function recondition(ws::StagedLogDensityWorkspace, cm::AbstractConditionalModel)
    bound = MTS.bind_stages!(ws.runner, _pack_data_dict(cm, ws.arg_vars, ws.obs_paths))
    return CompiledLogDensity(bound, ws.flatten, cm, ws)
end

"""
    recondition(cld::CompiledLogDensity, new_cm::AbstractConditionalModel) -> CompiledLogDensity
    recondition(cld::CompiledLogDensity, new_obs::NamedTuple) -> CompiledLogDensity

Refresh `cld` for updated observations `new_obs` or a re-conditioned model `new_cm`,
without compiling anything. Summaries whose inputs haven't changed (e.g. `qr(X)` of the
model's arguments) are reused; the runner fingerprints the inputs to tell.

The result uses the data arrays without copying them. After changing one in place, call
`recondition` again.
"""
recondition(cld::CompiledLogDensity, new_cm::AbstractConditionalModel) =
    recondition(cld.workspace, new_cm)

function recondition(cld::CompiledLogDensity, new_obs::NamedTuple)
    base_cl = cld.cm isa ModelPosterior ? cld.cm.closure : cld.cm
    return recondition(cld.workspace, base_cl | new_obs)
end

recondition(f::FallbackCompiledLogDensity, new_cm::AbstractConditionalModel) =
    FallbackCompiledLogDensity(new_cm, f.reason)

export AbstractCompiledLogDensity, CompiledLogDensity, FallbackCompiledLogDensity
export compile_logdensity, recondition, is_staged, fallback_reason, staged_plan, staged_runner
