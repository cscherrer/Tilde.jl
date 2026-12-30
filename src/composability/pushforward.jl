# Value-preserving pushforward measure (`MappedMeasure`) supporting arbitrary
# Julia codomains (functions, measures, `missing`, tuples, numbers), exact/MC
# decision queries (`expectation`, `prob_of`, `quantile_of`), and closed-form
# posterior pushforwards over random functions (`posterior_return`).

"""
    MappedMeasure(f, origin)

First-class pushforward measure `f_* origin` over arbitrary Julia values —
including functions (`x -> α + β*x`), probability measures (`Bernoulli(p)`),
`missing` outcomes, `NamedTuple`s, and numeric scalars/arrays.
"""
struct MappedMeasure{F,M<:AbstractMeasure} <: AbstractMeasure
    f::F
    origin::M
end

"""
    mapped_measure(f, origin)
    mapped_measure(f)

Construct a [`MappedMeasure`](@ref) pushing `origin` forward through `f` (or return
the curried decorator `origin -> MappedMeasure(f, origin)`).
"""
mapped_measure(f, origin::AbstractMeasure) = f === identity ? origin : MappedMeasure(f, origin)
mapped_measure(f) = origin -> mapped_measure(f, origin)

MeasureBase.massof(m::MappedMeasure) = MeasureBase.massof(m.origin)

function MeasureBase.basemeasure(m::MappedMeasure)
    _finite_weighted_atoms(m) !== nothing && return MeasureBase.CountingBase()
    return MeasureBase.OpaqueRoot(m)
end

function MeasureBase.insupportof(m::MappedMeasure, x)
    atoms = _finite_weighted_atoms(m)
    atoms === nothing && return MeasureBase.NoFastInsupport()
    return any(a -> isequal(a[1], x) && a[2] > 0.0, atoms)
end

function _mapped_finite_logd(m::MappedMeasure, x)
    atoms = _finite_weighted_atoms(m)
    atoms === nothing && throw(
        ArgumentError(
            "MappedMeasure over continuous/infinite domain does not define an analytical density; " *
            "use `censor`, `round_to`, `quantize`, or `pushfwd` with an invertible transform",
        ),
    )
    tot = 0.0
    for (v, w) in atoms
        isequal(v, x) && (tot += w)
    end
    return tot > 0.0 ? log(tot) : -Inf
end

MeasureBase.logdensity_def(m::MappedMeasure, x) = _mapped_finite_logd(m, x)
MeasureBase.logdensityof_impl(m::MappedMeasure, x) = _mapped_finite_logd(m, x)

function _is_counting_rooted(b)::Bool
    b isa MeasureBase.CountingBase && return true
    b isa MeasureBase.Counting && return true
    if b isa MeasureBase.PowerMeasure
        return _is_counting_rooted(b.parent)
    end
    return false
end

_has_atom_at(d::MeasureBase.Dirac, x) = isequal(x, d.x)
function _has_atom_at(m::MappedMeasure, x)
    atoms = _finite_weighted_atoms(m)
    atoms === nothing && return false
    return any(a -> isequal(a[1], x) && a[2] > 0.0, atoms)
end
function _has_atom_at(μ::AbstractMeasure, x)
    return _is_counting_rooted(MeasureBase.basemeasure(μ)) && (MeasureBase.insupportof(μ, x) == true)
end

@inline function _convert_numeric_draw(::Type{T}, y) where {T<:Real}
    y isa AbstractFloat && return T(y)
    y isa AbstractArray{<:AbstractFloat} && return T.(y)
    return y
end

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, m::MappedMeasure)
    x = rand(ctx, m.origin)
    y = m.f(x)
    return _convert_numeric_draw(MeasureBase.get_precision(ctx), y)
end

function Base.rand(rng::Random.AbstractRNG, ::Type{T}, m::MappedMeasure) where {T}
    x = rand(rng, T, m.origin)
    y = m.f(x)
    return T <: Real ? _convert_numeric_draw(T, y) : y
end

Base.rand(rng::Random.AbstractRNG, m::MappedMeasure) = rand(rng, Float64, m)
Base.rand(m::MappedMeasure) = rand(Random.default_rng(), Float64, m)
Base.rand(rng::Random.AbstractRNG, m::MappedMeasure, n::Integer) = [rand(rng, m) for _ in 1:n]
Base.rand(m::MappedMeasure, n::Integer) = rand(Random.default_rng(), m, n)

function MeasureBase.testvalue(::Type{T}, m::MappedMeasure) where {T}
    return m.f(MeasureBase.testvalue(T, m.origin))
end

MeasureTheory.SymbolicCodegen.tosym(m::MappedMeasure) =
    MTS.SymPushforward(m.f isa MTS.SymTerm ? m.f : MTS.OpaqueMap(m.f), MTS.tosym(m.origin))

function Base.show(io::IO, m::MappedMeasure)
    print(io, "MappedMeasure(", m.f, ", ", m.origin, ")")
end

###############################################################################
# Exact finite-support & Monte-Carlo expectation / probability / quantile queries

function _finite_discrete_support(μ::AbstractMeasure)
    if μ isa MeasureTheory.Bernoulli
        return (false, true)
    elseif μ isa MeasureTheory.Binomial
        n = Int(MeasureBase.paramsof(μ).n)
        return 0:n
    elseif μ isa MeasureTheory.BetaBinomial
        n = Int(MeasureBase.paramsof(μ).n)
        return 0:n
    elseif μ isa MeasureBase.Dirac
        return (μ.x,)
    elseif isdefined(Tilde, :CategoricalMeasure) && μ isa CategoricalMeasure
        return 1:length(μ.probs)
    end
    return nothing
end

function _finite_weighted_atoms(μ::AbstractMeasure)
    if μ isa MappedMeasure
        inner = _finite_weighted_atoms(μ.origin)
        inner === nothing && return nothing
        return Tuple{Any,Float64}[(μ.f(x), w) for (x, w) in inner]
    end
    supp = _finite_discrete_support(μ)
    supp === nothing && return nothing
    return Tuple{Any,Float64}[(x, exp(Float64(logdensityof(μ, x)))) for x in supp]
end

"""
    expectation(g, μ::AbstractMeasure; rng = Random.Xoshiro(0), n_draws::Int = 20_000)

Compute `∫ g(x) μ(dx)` — evaluating the exact finite sum when `μ` (or its origin
under [`MappedMeasure`](@ref)) has finite discrete support (`Bernoulli`, `Binomial`,
`BetaBinomial`, `Categorical`, `Dirac`), and falling back to Monte Carlo integration
otherwise.
"""
function expectation(
    g,
    μ::AbstractMeasure;
    rng::Random.AbstractRNG = Random.Xoshiro(0),
    n_draws::Int = 20_000,
)
    μ_eval = μ isa ModelClosure ? return_measure(μ) : μ
    atoms = _finite_weighted_atoms(μ_eval)
    if atoms !== nothing
        return sum(g(x) * w for (x, w) in atoms)
    end
    ms = Static.dynamic(MeasureBase.massof(μ_eval))
    scale = ms isa Real && isfinite(ms) ? Float64(ms) : 1.0
    acc = sum(g(rand(rng, μ_eval)) for _ in 1:n_draws) / n_draws
    return scale * acc
end

"""
    prob_of(pred, μ::AbstractMeasure; rng = Random.Xoshiro(0), n_draws::Int = 20_000)

Compute the measure `μ({x : pred(x)})` of the event defined by predicate `pred`
(exact on finite-support discrete measures and pushforwards thereof).
"""
function prob_of(
    pred,
    μ::AbstractMeasure;
    rng::Random.AbstractRNG = Random.Xoshiro(0),
    n_draws::Int = 20_000,
)
    return expectation(x -> pred(x) ? 1.0 : 0.0, μ; rng, n_draws)
end

"""
    quantile_of(μ::AbstractMeasure, q::Real; rng = Random.Xoshiro(0), n_draws::Int = 20_000)

Compute the `q`-quantile (`0 <= q <= 1`) of a real-valued probability measure `μ`
(exact on finite-support discrete measures and pushforwards thereof).
"""
function quantile_of(
    μ::AbstractMeasure,
    q::Real;
    rng::Random.AbstractRNG = Random.Xoshiro(0),
    n_draws::Int = 20_000,
)
    0.0 <= q <= 1.0 || throw(ArgumentError("Quantile probability q must be in [0, 1], got $q"))
    μ_eval = μ isa ModelClosure ? return_measure(μ) : μ
    atoms = _finite_weighted_atoms(μ_eval)
    if atoms !== nothing
        sorted = sort(Tuple{Float64,Float64}[(Float64(x), w) for (x, w) in atoms]; by = first)
        tot = sum(last, sorted)
        cum = 0.0
        target = Float64(q) * tot
        for (val, w) in sorted
            cum += w
            cum + 1e-15 >= target && return val
        end
        return sorted[end][1]
    end
    draws = sort!(Float64[Float64(rand(rng, μ_eval)) for _ in 1:n_draws])
    idx = 1.0 + Float64(q) * (length(draws) - 1)
    lo = clamp(floor(Int, idx), 1, length(draws))
    hi = clamp(ceil(Int, idx), 1, length(draws))
    frac = idx - lo
    return (1.0 - frac) * draws[lo] + frac * draws[hi]
end

###############################################################################
# Posterior over submodel return values (e.g. random functions `f ~ random_line()`)

function _pack_nested_nt(rel_paths::Vector{Tuple{Vararg{Symbol}}}, vals::AbstractVector)
    order = Symbol[]
    leaves = Dict{Symbol,Any}()
    groups = Dict{Symbol,Tuple{Vector{Tuple{Vararg{Symbol}}},Vector{Any}}}()
    for (segs, v) in zip(rel_paths, vals)
        h = segs[1]
        !(h in order) && push!(order, h)
        if length(segs) == 1
            leaves[h] = v
        else
            g = get!(groups, h) do
                (Tuple{Vararg{Symbol}}[], Any[])
            end
            push!(g[1], segs[2:end])
            push!(g[2], v)
        end
    end
    fields = Any[haskey(leaves, k) ? leaves[k] : _pack_nested_nt(groups[k][1], groups[k][2]) for k in order]
    return NamedTuple{Tuple(order)}(Tuple(fields))
end

# Try exact conjugate linear-Gaussian basis regression when `post` has independent
# 1D Gaussian priors on `sub_site`'s parameters `(θ₁, ..., θ_p)` and observations
# `y[i] ~ Normal(f(x[i]), σ)` where `f(x)` is affine in `θ`!
function _try_exact_gaussian_function_posterior(
    post::ModelPosterior,
    sub_site::Symbol,
    sub_mc::ModelClosure,
)
    sem = model_semantics(post)
    sem.has_residual && return nothing
    obs = observations(post)
    length(keys(obs)) == 1 || return nothing
    obs_key = only(keys(obs))
    y_vec = getproperty(obs, obs_key)
    y_vec isa AbstractVector{<:Real} || return nothing

    # Collect all leaf paths under `sub_site` (arbitrary composition depth >= 2, e.g. `add_functions`)
    sub_paths = SitePath[p for p in sem.site_order if length(p.segments) >= 2 && p.segments[1] === sub_site]
    isempty(sub_paths) && return nothing
    other_latents = SitePath[
        p for p in sem.site_order if p.segments[1] !== sub_site && !(length(p.segments) == 1 && p.segments[1] === obs_key)
    ]
    isempty(other_latents) || return nothing

    tr_m = _bind_model_args(sem.trace_measure, sem, post)
    flat = _flatten_merge_stages(tr_m)
    flat === nothing && return nothing
    stages, vars = flat
    stage_dict = Dict{Symbol,Any}(nm => fac for (nm, fac) in stages)

    p_dim = length(sub_paths)
    rel_paths = Tuple{Vararg{Symbol}}[p.segments[2:end] for p in sub_paths]
    μ0 = zeros(Float64, p_dim)
    σ0_sq = zeros(Float64, p_dim)
    param_var_to_col = Dict{MTS.Variable,Int}()

    for (col, sp) in enumerate(sub_paths)
        st_sym = _stage_sym_of(sem, sp)
        st_sym === nothing && return nothing
        d = get(stage_dict, st_sym, nothing)
        (d isa MTS.Dist && d.ctor === MeasureTheory.Normal) || return nothing
        kws = _dist_kw_map(d)
        m_k = get(kws, :μ, 0.0)
        s_k = haskey(kws, :σ) ? kws[:σ] : 1.0
        (m_k isa Real && s_k isa Real && s_k > 0) || return nothing
        # Ensure prior is independent of other parameters
        isempty(MTS.freevars(d)) || return nothing
        μ0[col] = Float64(m_k)
        σ0_sq[col] = Float64(s_k)^2
        param_var_to_col[vars[st_sym]] = col
    end

    obs_st = _stage_sym_of(sem, SitePath(obs_key))
    obs_st === nothing && return nothing
    lik_term = get(stage_dict, obs_st, nothing)
    (lik_term isa MTS.IndexedProduct && lik_term.kernel isa MTS.Lambda && length(lik_term.kernel.vars) == 1) ||
        return nothing
    iv = lik_term.kernel.vars[1]
    lik_body = lik_term.kernel.body
    (lik_body isa MTS.Dist && lik_body.ctor === MeasureTheory.Normal) || return nothing
    lkws = _dist_kw_map(lik_body)
    (haskey(lkws, :μ) && haskey(lkws, :σ) && lkws[:σ] isa Real && lkws[:σ] > 0) || return nothing
    σ_noise = Float64(lkws[:σ])
    μ_expr = lkws[:μ]

    n_obs = length(y_vec)
    lik_term.index_set == (1:n_obs) || return nothing

    # Evaluate basis matrix Φ (n × p) and offset c0 (n) by probing `μ_expr` at `θ = 0` and unit vectors `e_col`!
    c0_vec = zeros(Float64, n_obs)
    Φ = zeros(Float64, n_obs, p_dim)
    zero_env = Dict{MTS.Variable,Any}(v => 0.0 for v in keys(param_var_to_col))
    for i in 1:n_obs
        env0 = copy(zero_env)
        env0[iv] = i
        v0 = try
            Float64(MTS.materialize(μ_expr, env0))
        catch
            return nothing
        end
        c0_vec[i] = v0
        for (pv, col) in param_var_to_col
            env_e = copy(env0)
            env_e[pv] = 1.0
            ve = Float64(MTS.materialize(μ_expr, env_e))
            Φ[i, col] = ve - v0
        end
        # Verify exact linearity at a random test point so nonlinear functions aren't misclassified!
        env_chk = Dict{MTS.Variable,Any}(iv => i)
        pred_chk = c0_vec[i]
        for (pv, col) in param_var_to_col
            tval = 0.73 * col - 0.41
            env_chk[pv] = tval
            pred_chk += Φ[i, col] * tval
        end
        v_chk = Float64(MTS.materialize(μ_expr, env_chk))
        abs(v_chk - pred_chk) <= 1e-10 * (1.0 + abs(v_chk)) || return nothing
    end

    # Exact conjugate Gaussian linear posterior:
    #   Λ_post = Λ_0 + (1 / σ²) Φ'Φ
    #   η_post = Λ_0 μ_0 + (1 / σ²) Φ'(y - c0)
    inv_σ2 = 1.0 / (σ_noise^2)
    Λ0_diag = 1.0 ./ σ0_sq
    Λ_post = LinearAlgebra.Symmetric(LinearAlgebra.Diagonal(Λ0_diag) + inv_σ2 .* (Φ' * Φ))
    chol_Λ = LinearAlgebra.cholesky(Λ_post)
    Σ_post = Matrix(inv(chol_Λ))
    Σ_post = 0.5 .* (Σ_post .+ Σ_post')
    η_post = Λ0_diag .* μ0 .+ inv_σ2 .* (Φ' * (Float64.(y_vec) .- c0_vec))
    μ_post = chol_Λ \ η_post

    mv = MeasureTheory.MvNormal(μ = μ_post, Σ = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Σ_post)))
    return MappedMeasure(
        vec -> begin
            nt = _pack_nested_nt(rel_paths, vec)
            predict(FixedRNG(), sub_mc, nt)
        end,
        mv,
    )
end

"""
    posterior_return(post::ModelPosterior, site::Symbol)

Extract the posterior measure over the **return value** of submodel site `site`
(for example, the posterior measure over functions `f ~ random_line()` inside
`noisy_observations(functions = random_line(), x = x, σ = 0.2) | (y = y,)`).
"""
function posterior_return(post::ModelPosterior, site::Symbol)
    av = argvals(post)
    # Locate the submodel closure bound to `site` if passed as an argument or in `measures`
    sub_mc = nothing
    ir = model_ir(model(post))::L1Model
    for st in ir.body.stmts
        if st isa L1Site && st.path == SitePath(site)
            if st.measure isa L1Var
                aname = ir.bindings[(st.measure::L1Var).id].name
                if haskey(av, aname) && getproperty(av, aname) isa ModelClosure
                    sub_mc = getproperty(av, aname)::ModelClosure
                end
            elseif st.measure isa L1Lit && (st.measure::L1Lit).val isa ModelClosure
                sub_mc = (st.measure::L1Lit).val::ModelClosure
            end
        end
    end

    if sub_mc !== nothing
        exact_fn_post = _try_exact_gaussian_function_posterior(post, site, sub_mc)
        exact_fn_post !== nothing && return exact_fn_post
        norm_p = normalized_posterior(post)
        return MappedMeasure(tr -> predict(FixedRNG(), sub_mc, getproperty(tr, site)), norm_p)
    end
    return marginal_posterior(post, site)
end

export MappedMeasure, mapped_measure
export expectation, prob_of, quantile_of, posterior_return
