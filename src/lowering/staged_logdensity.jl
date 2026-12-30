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
    const obs_vars::Dict{SitePath,MTS.Variable}
    const lat_vars::Dict{SitePath,MTS.Variable}
    const latent_paths::Vector{SitePath}
    const summary_vars::Vector{MTS.Variable}
    const eval_rgf::Any
end

"""
    CompiledLogDensity

Zero-allocation multi-stage compiled log-density evaluator produced by
[`compile_logdensity`](@ref). Holds precomputed stage-1 (`STAGE_MODEL_ARGS` +
`STAGE_CONDITION`) summaries in a concretely typed `Tuple` `summaries` and evaluates
the `STAGE_EVAL` inner DAG via a zero-field `RuntimeGeneratedFunction` `eval_rgf`.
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

function _lookup_nested_nt(nt::NamedTuple, path::SitePath)
    cur = Any[nt][1]
    for seg in path.segments
        (cur isa NamedTuple && haskey(cur, seg)) || return (false, nothing)
        cur = getproperty(cur, seg)
    end
    return (true, cur)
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

function _build_nested_trace_point(
    paths::Vector{SitePath},
    path_vars::Dict{SitePath,MTS.Variable},
)::MTS.NamedTupleTerm
    top_names = Symbol[]
    grouped_paths = Dict{Symbol,Vector{SitePath}}()
    grouped_vars = Dict{Symbol,Dict{SitePath,MTS.Variable}}()
    direct_var = Dict{Symbol,MTS.Variable}()
    for p in paths
        s1 = p.segments[1]
        s1 in top_names || push!(top_names, s1)
        if length(p.segments) == 1
            direct_var[s1] = path_vars[p]
        else
            sub_p = SitePath(p.segments[2:end])
            push!(get!(Vector{SitePath}, grouped_paths, s1), sub_p)
            get!(Dict{SitePath,MTS.Variable}, grouped_vars, s1)[sub_p] = path_vars[p]
        end
    end
    vals = Any[
        haskey(direct_var, nm) ? direct_var[nm] :
        _build_nested_trace_point(grouped_paths[nm], grouped_vars[nm])
        for nm in top_names
    ]
    return MTS.NamedTupleTerm(Tuple(top_names), vals)
end

function _infer_latent_power_dims!(
    dims::Dict{MTS.Variable,Any},
    m_sym,
    lat_vars::Dict{SitePath,MTS.Variable},
    arg_env::Dict{MTS.Variable,Any},
    prefix::Tuple{Vararg{Symbol}} = (),
)
    if m_sym isa MTS.NamedProduct
        for (nm, fac) in zip(m_sym.names, m_sym.factors)
            p = SitePath((prefix..., nm))
            if fac isa MTS.NamedProduct
                _infer_latent_power_dims!(dims, fac, lat_vars, arg_env, p.segments)
            elseif haskey(lat_vars, p) && fac isa MTS.Power
                try
                    dval = MTS.eval_scalar(fac.dims, arg_env)
                    dval isa Integer && (dims[lat_vars[p]] = Int(dval))
                catch
                end
            end
        end
    elseif m_sym isa MTS.Joint
        _infer_latent_power_dims!(dims, m_sym.base, lat_vars, arg_env, prefix)
        if m_sym.kernel isa MTS.Lambda
            _infer_latent_power_dims!(dims, m_sym.kernel.body, lat_vars, arg_env, prefix)
        end
    end
    return nothing
end

function _pack_data_dict(
    cm::AbstractConditionalModel,
    arg_vars::Dict{Symbol,MTS.Variable},
    obs_vars::Dict{SitePath,MTS.Variable},
)::Dict{MTS.Variable,Any}
    out = Dict{MTS.Variable,Any}()
    av = argvals(cm)
    for (k, v) in arg_vars
        haskey(av, k) && (out[v] = getproperty(av, k))
    end
    obs = observations(cm)
    for (p, v) in obs_vars
        found, val = _lookup_nested_nt(obs, p)
        found && (out[v] = val)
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
    compile_logdensity(
        cm::AbstractConditionalModel;
        workload::MTS.Workload = MTS.Workload(),
        optimize::Bool = true,
        stabilize::Bool = true,
        group_covariates::Bool = false,
        unroll_threshold::Int = 16,
    ) -> AbstractCompiledLogDensity

Compile `cm` (`ModelPosterior` `m(args) | obs` or unconditioned `ModelClosure` `m(args)`)
into a multi-stage [`CompiledLogDensity`](@ref) using `MeasureTheory.Symbolic` variable
separation, single-pass product/guarded monoid reductions, centered Welford & 512-chunk
`SumLog` numerical stabilization, and module-cached `RuntimeGeneratedFunctions`.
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

    all_paths = sem.site_order
    valid_site_set = Set{SitePath}(all_paths)

    av = argvals(cm)
    obs = observations(cm)
    _all_obs_leaves_match_sites(obs, valid_site_set) || return FallbackCompiledLogDensity(cm)

    arg_vars = copy(sem.arg_vars)
    # Ensure every key in `argvals(cm)` has an entry even if unused in `sem.trace_measure`
    for k in keys(av)
        haskey(arg_vars, k) || (arg_vars[k] = MTS.variable(k))
    end

    obs_vars = Dict{SitePath,MTS.Variable}()
    lat_vars = Dict{SitePath,MTS.Variable}()
    path_vars = Dict{SitePath,MTS.Variable}()
    latent_paths = SitePath[]

    dims = Dict{MTS.Variable,Any}()
    arg_only_env = Dict{MTS.Variable,Any}()
    for (k, v) in arg_vars
        if haskey(av, k)
            val = getproperty(av, k)
            arg_only_env[v] = val
            _infer_dim_hint!(dims, v, val)
        end
    end

    for p in all_paths
        v_sym = length(p.segments) == 1 ? p.segments[1] : Symbol(join(p.segments, "__"))
        v = MTS.variable(v_sym)
        path_vars[p] = v
        is_obs, obs_val = _lookup_nested_nt(obs, p)
        if is_obs
            obs_vars[p] = v
            _infer_dim_hint!(dims, v, obs_val)
        else
            lat_vars[p] = v
            push!(latent_paths, p)
        end
    end
    _infer_latent_power_dims!(dims, sem.trace_measure, lat_vars, arg_only_env)

    tr_pt = _build_nested_trace_point(all_paths, path_vars)
    senv = MTS.StageEnv(
        model_args = collect(values(arg_vars)),
        conditioned = collect(values(obs_vars)),
        eval_vars = collect(values(lat_vars)),
        dims = dims,
    )

    plan = try
        MTS.compile_measure_logdensity(
            sem.trace_measure,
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
        lat_vars[p] => foldl((ex, seg) -> :($Base.getproperty($ex, $(QuoteNode(seg)))), p.segments; init = :_pars)
        for p in latent_paths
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
        mod, plan, runner, arg_vars, obs_vars, lat_vars, latent_paths, summary_vars, eval_rgf,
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
    data_dict = _pack_data_dict(cm, ws.arg_vars, ws.obs_vars)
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
    recondition(cld::CompiledLogDensity, new_cm::AbstractConditionalModel) -> CompiledLogDensity
    recondition(cld::CompiledLogDensity, new_obs::NamedTuple) -> CompiledLogDensity

Refresh `cld` for updated observations `new_obs` or a re-conditioned model `new_cm`
(including detecting in-place mutations to mutable input arrays via content-hash
fingerprinting), reusing `STAGE_MODEL_ARGS` summaries (e.g. `qr(X)`) without
recomputing them or recompiling `cld.eval_rgf`.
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
