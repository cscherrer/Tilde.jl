import MeasureBase: logdensity_rel, logdensity_rel_def

function MeasureBase.logdensity_rel_def(
    μ::AbstractConditionalModel,
    ν::AbstractConditionalModel,
    x::NamedTuple,
)
    sem_μ = model_semantics(μ)
    sem_ν = model_semantics(ν)
    if !sem_μ.has_residual && !sem_ν.has_residual
        pt_var = MTS.variable(:tr)
        rel_sym = symbolic_logdensity_rel(μ, ν, pt_var)
        return MTS.materialize(rel_sym, Dict{MTS.Variable,Any}(pt_var => x))
    end
    # Residual control-flow fallback: site-wise relative log-density across `measures`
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
