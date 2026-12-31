# Multi-stage sufficient-statistic log-density compilation for Tilde models
# (`compile_logdensity`, `CompiledLogDensity`, `recondition`), targeting
# `MeasureTheory.Symbolic.compile_measure_logdensity` + zero-allocation
# module-cached `RuntimeGeneratedFunctions`.

abstract type AbstractCompiledLogDensity end

DensityInterface.DensityKind(::AbstractCompiledLogDensity) = DensityInterface.IsDensity()
@inline DensityInterface.logdensityof(cld::AbstractCompiledLogDensity, pars::NamedTuple) = cld(pars)

struct FallbackCompiledLogDensity{CM<:AbstractConditionalModel} <: AbstractCompiledLogDensity
    cm::CM
end

@inline (f::FallbackCompiledLogDensity)(pars::NamedTuple) = DensityInterface.logdensityof(f.cm, pars)
is_staged(::FallbackCompiledLogDensity) = false
staged_plan(::FallbackCompiledLogDensity) = nothing
MeasureTheory.as(f::FallbackCompiledLogDensity) = as(f.cm)

mutable struct StagedLogDensityWorkspace
    const mod::Module
    const plan::MTS.StagedPlan
    const runner::MTS.StagedRunner
    const arg_vars::Dict{Symbol,MTS.Variable}
    const obs_paths::Dict{SitePath,MTS.Variable}
    const lat_vars::Dict{Symbol,MTS.Variable}
    const latent_keys::Tuple{Vararg{Symbol}}
    const summary_vars::Vector{MTS.Variable}
    const eval_rgf::Any
end

"""
    CompiledLogDensity

The result of [`compile_logdensity`](@ref). It's a function of a `NamedTuple` of parameters.

When it prints, `precomputed` is the number of values that it computed from the data ahead of time, and
`loops` is the number of loops over the data that it still needs for each evaluation.
"""
struct CompiledLogDensity{F,S<:Tuple,CM<:AbstractConditionalModel} <: AbstractCompiledLogDensity
    eval_rgf::F
    summaries::S
    cm::CM
    workspace::StagedLogDensityWorkspace
end

@inline (cld::CompiledLogDensity)(pars::NamedTuple) = cld.eval_rgf(cld.summaries, pars)
is_staged(::CompiledLogDensity) = true
staged_plan(cld::CompiledLogDensity) = cld.workspace.plan
staged_runner(cld::CompiledLogDensity) = cld.workspace.runner
MeasureTheory.as(cld::CompiledLogDensity) = as(cld.cm)

function Base.show(io::IO, cld::CompiledLogDensity)
    plan = cld.workspace.plan
    precomputed = length(plan.model_args_bindings) + length(plan.condition_bindings)
    loops = count(s -> s.stage == MTS.STAGE_EVAL, plan.schedules)
    print(io, "CompiledLogDensity(precomputed = ", precomputed, ", loops = ", loops, ")")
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

function _collect_required_summary_vars(
    plan::MTS.StagedPlan,
    lat_set::Set{MTS.Variable},
)::Vector{MTS.Variable}
    req = MTS.Variable[]
    seen = Set{MTS.Variable}()
    function add_v!(v::MTS.Variable)
        (v in lat_set || v in seen) && return
        push!(seen, v)
        push!(req, v)
    end
    plan.model_args_ok_var !== nothing && add_v!(plan.model_args_ok_var)
    plan.condition_ok_var !== nothing && add_v!(plan.condition_ok_var)
    for eg in plan.eval_guards
        for v in sort!(collect(MTS.freevars(eg)); by = MTS.var_id)
            add_v!(v)
        end
    end
    for v in sort!(collect(MTS.freevars(plan.eval_expr)); by = MTS.var_id)
        add_v!(v)
    end
    return req
end

"""
    compile_logdensity(post; group_covariates = false)

Compile the log density of a model into a fast function of its parameters. Anything that depends only
on the data is computed once, ahead of time. For a linear regression that's everything, so the time for
each evaluation doesn't depend on the amount of data.

Use [`recondition`](@ref) when the data changes, and [`explain_logdensity`](@ref) to see what the
compiler did.

`group_covariates = true` also groups rows that have the same inputs.

```jldoctest
julia> m = @model n begin
           μ ~ Normal(0, 1)
           y ~ Normal(μ, 1)^n
       end;

julia> post = m(3) | (y = [1.0, 2.0, 3.0],);

julia> ℓ = compile_logdensity(post);

julia> ℓ((μ = 1.5,)) ≈ logdensityof(post, (μ = 1.5,))
true
```
"""
function compile_logdensity(
    cm::AbstractConditionalModel;
    workload::MTS.Workload = MTS.Workload(),
    optimize::Bool = true,
    stabilize::Bool = true,
    group_covariates::Bool = false,
    unroll_threshold::Int = 16,
)
    sem = model_semantics(cm)
    sem.has_residual && return FallbackCompiledLogDensity(cm)

    valid_site_set = Set{SitePath}(sem.site_order)

    av = argvals(cm)
    obs = observations(cm)
    _all_obs_leaves_match_sites(obs, valid_site_set) || return FallbackCompiledLogDensity(cm)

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
        st_sym === nothing && return FallbackCompiledLogDensity(cm)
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

    plan = try
        MTS.compile_measure_logdensity(
            trace_m,
            tr_pt,
            senv;
            workload,
            optimize,
            stabilize,
            group_covariates,
            unroll_threshold,
        )
    catch
        return FallbackCompiledLogDensity(cm)
    end

    lat_set = Set{MTS.Variable}(values(lat_vars))
    summary_vars = _collect_required_summary_vars(plan, lat_set)

    summary_exprs = Dict{MTS.Variable,Any}(
        sv => :(@inbounds _summaries[$j]) for (j, sv) in enumerate(summary_vars)
    )
    eval_var_exprs = Dict{MTS.Variable,Any}(
        lat_vars[k] => _nested_getprop_expr(:_pars, lat_path_of[k].segments) for k in latent_keys
    )

    mod = getmodule(model(cm))
    eval_rgf = try
        body_ex = if plan.optimized
            MTS.emit_eval_stage_expr(plan, summary_exprs, eval_var_exprs; unroll_threshold)
        else
            MTS.emit_julia_expr(plan.eval_expr, merge(summary_exprs, eval_var_exprs); unroll_threshold)
        end
        fexpr = :((_summaries, _pars) -> begin
            $(Expr(:meta, :inline))
            $body_ex
        end)
        lifted_function(mod, fexpr)
    catch
        return FallbackCompiledLogDensity(cm)
    end

    runner = MTS.StagedRunner(plan)
    ws = StagedLogDensityWorkspace(
        mod, plan, runner, arg_vars, obs_paths, lat_vars, latent_keys, summary_vars, eval_rgf,
    )
    cld = try
        recondition(ws, cm)
    catch
        return FallbackCompiledLogDensity(cm)
    end
    any(s -> s isa MTS.AbstractMeasureSymTerm, cld.summaries) && return FallbackCompiledLogDensity(cm)
    return cld
end

function recondition(ws::StagedLogDensityWorkspace, cm::AbstractConditionalModel)
    data_dict = _pack_data_dict(cm, ws.arg_vars, ws.obs_paths)
    bound = MTS.bind_stages!(ws.runner, data_dict)
    summaries_tup = if ws.plan.optimized && !bound.stage1_support_ok
        # When stage-1 support failed, `ok_var` is `false`; populate dummy `0.0` slots for unused summaries
        Tuple(
            (sv === ws.plan.model_args_ok_var || sv === ws.plan.condition_ok_var) ? false :
            get(bound.frozen_env, sv, 0.0)
            for sv in ws.summary_vars
        )
    else
        Tuple(bound.frozen_env[sv] for sv in ws.summary_vars)
    end
    return CompiledLogDensity(ws.eval_rgf, summaries_tup, cm, ws)
end

"""
    recondition(ℓ, post)
    recondition(ℓ, data::NamedTuple)

Update a compiled log density for new data. This doesn't compile anything, and it reuses the work that
depended only on the model's arguments.
"""
recondition(cld::CompiledLogDensity, new_cm::AbstractConditionalModel) =
    recondition(cld.workspace, new_cm)

function recondition(cld::CompiledLogDensity, new_obs::NamedTuple)
    base_cl = cld.cm isa ModelPosterior ? cld.cm.closure : cld.cm
    return recondition(cld.workspace, base_cl | new_obs)
end

recondition(::FallbackCompiledLogDensity, new_cm::AbstractConditionalModel) =
    FallbackCompiledLogDensity(new_cm)

export AbstractCompiledLogDensity, CompiledLogDensity, FallbackCompiledLogDensity
export compile_logdensity, recondition, is_staged, staged_plan, staged_runner
