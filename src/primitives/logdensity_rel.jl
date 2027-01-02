import MeasureTheory.MeasureBase: logdensity_rel, logdensity_rel_def

function _condition_sym_for_staging(
    μ_sym,
    obs_names::Tuple{Vararg{Symbol}},
    prefix::Symbol,
    var_exprs::Dict{MTS.Variable,Any},
    obs_sym::Symbol,
)
    isempty(obs_names) && return μ_sym
    if length(obs_names) == 1
        k = obs_names[1]
        ov = MTS.variable(Symbol(prefix, k))
        var_exprs[ov] = :($Base.getproperty($obs_sym, $(QuoteNode(k))))
        return MTS.Conditioned(μ_sym, k, ov)
    elseif μ_sym isa MTS.Joint && μ_sym.combinator === :merge &&
           μ_sym.kernel isa MTS.Lambda && μ_sym.kernel.body isa MTS.NamedProduct &&
           (μ_sym.kernel.body::MTS.NamedProduct).names == obs_names
        obs_nt_v = MTS.variable(prefix)
        var_exprs[obs_nt_v] = obs_sym
        return MTS.Conditioned(μ_sym, obs_names, obs_nt_v)
    else
        acc = μ_sym
        for k in obs_names
            ov = MTS.variable(Symbol(prefix, k))
            var_exprs[ov] = :($Base.getproperty($obs_sym, $(QuoteNode(k))))
            acc = MTS.Conditioned(acc, k, ov)
        end
        return acc
    end
end

function _fallback_logdensity_rel(
    μ::AbstractConditionalModel,
    ν::AbstractConditionalModel,
    x::NamedTuple,
)
    sem_μ = model_semantics(μ)
    sem_ν = model_semantics(ν)
    if !sem_μ.has_residual && !sem_ν.has_residual &&
       all(p -> length(p.segments) == 1, sem_μ.site_order) &&
       all(p -> length(p.segments) == 1, sem_ν.site_order)
        pt_var = MTS.variable(:tr)
        rel_sym = symbolic_logdensity_rel(μ, ν, pt_var)
        return MTS.materialize(rel_sym, Dict{MTS.Variable,Any}(pt_var => x))
    end
    m_μ = measures(μ, x)
    m_ν = measures(ν, x)
    all_keys = union(collect(Symbol, keys(m_μ)), collect(Symbol, keys(m_ν)))
    acc = 0.0
    for k in all_keys
        d_μ = getproperty(m_μ, k)
        d_ν = getproperty(m_ν, k)
        xk = haskey(x, k) ? getproperty(x, k) :
             (haskey(observations(μ), k) ? getproperty(observations(μ), k) : getproperty(observations(ν), k))
        if d_ν isa Dirac && haskey(observations(μ), k) && !haskey(observations(ν), k)
            acc += logdensityof(d_μ, xk)
        elseif d_μ isa Dirac && !haskey(observations(μ), k) && haskey(observations(ν), k)
            acc += logdensityof(d_μ.x == xk ? Dirac(xk) : ZeroMeasure(), xk)
        else
            acc += logdensity_rel(d_μ, d_ν, xk)
        end
    end
    return acc
end

@generated function _staged_logdensity_rel(
    _μ::T_μ,
    _ν::T_ν,
    _x::NamedTuple{XNames,XTypes},
) where {T_μ<:AbstractConditionalModel,T_ν<:AbstractConditionalModel,XNames,XTypes}
    m_μ = type2model(T_μ)
    m_ν = type2model(T_ν)
    id_μ = typeof(m_μ).parameters[3]::UInt64
    id_ν = typeof(m_ν).parameters[3]::UInt64

    ir_μ = inline_submodels(model_ir(m_μ)::L1Model, argvalstype(T_μ), obstype(T_μ), NamedTuple{(),Tuple{}}; root_id = id_μ)
    ir_ν = inline_submodels(model_ir(m_ν)::L1Model, argvalstype(T_ν), obstype(T_ν), NamedTuple{(),Tuple{}}; root_id = id_ν)

    sem_μ = lower_model_semantics(ir_μ; in_generated = true)
    sem_ν = lower_model_semantics(ir_ν; in_generated = true)

    if !sem_μ.has_residual && !sem_ν.has_residual &&
       all(p -> length(p.segments) == 1, sem_μ.site_order) &&
       all(p -> length(p.segments) == 1, sem_ν.site_order)
        var_exprs = Dict{MTS.Variable,Any}()
        args_μ_names = fieldnames(argvalstype(T_μ))
        for (k, v) in sem_μ.arg_vars
            k in args_μ_names && (var_exprs[v] = :($Base.getproperty(_args_μ, $(QuoteNode(k)))))
        end
        args_ν_names = fieldnames(argvalstype(T_ν))
        for (k, v) in sem_ν.arg_vars
            k in args_ν_names && (var_exprs[v] = :($Base.getproperty(_args_ν, $(QuoteNode(k)))))
        end

        μ_sym = _condition_sym_for_staging(
            sem_μ.trace_measure,
            fieldnames(obstype(T_μ)),
            :_obs_μ_,
            var_exprs,
            :_obs_μ,
        )
        ν_sym = _condition_sym_for_staging(
            sem_ν.trace_measure,
            fieldnames(obstype(T_ν)),
            :_obs_ν_,
            var_exprs,
            :_obs_ν,
        )

        pt_var = MTS.variable(:_x)
        var_exprs[pt_var] = :_x
        rel_plan = MTS.densityplan(MTS.LogDensityRel(MTS.simplify(μ_sym), MTS.simplify(ν_sym), pt_var))
        if _can_emit_symbolic_julia(rel_plan, var_exprs)
            body_ex = emit_symbolic_julia_expr(rel_plan, var_exprs)
            return quote
                $(Expr(:meta, :inline))
                _args_μ = $argvals(_μ)
                _obs_μ = $observations(_μ)
                _args_ν = $argvals(_ν)
                _obs_ν = $observations(_ν)
                return $body_ex
            end
        end
    end

    return quote
        return $_fallback_logdensity_rel(_μ, _ν, _x)
    end
end

@inline function MeasureBase.logdensity_rel_def(
    μ::AbstractConditionalModel,
    ν::AbstractConditionalModel,
    x::NamedTuple,
)
    return _staged_logdensity_rel(μ, ν, x)
end

@inline function MeasureBase.logdensity_rel(
    μ::AbstractConditionalModel,
    ν::AbstractConditionalModel,
    x::NamedTuple,
)
    val = _staged_logdensity_rel(μ, ν, x)
    insupportof(μ, x) || return oftype(float(val), -Inf)
    insupportof(ν, x) || return oftype(float(val), NaN)
    return val
end
