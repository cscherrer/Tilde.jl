# Query-directed extraction, trace-vs-return execution planning, concrete
# MeasureBase integration (`trace_measure`, `return_measure`, `marginal`,
# `LinearAlgebra.normalize`, `log_evidence`, `massof`, `normalize_and_mass`),
# link canonicalization on `L1Model`, and closure-free staged Julia code
# emission from `MeasureTheory.Symbolic` expressions.

import LinearAlgebra

"""
    ExecutionContext(;
        required_sites = :all,
        query_kind::Symbol = :return_value,
        collapse::Bool = (required_sites === :none || query_kind in (:return_value, :marginal)),
        theories = MeasureTheory.Symbolic.DEFAULT_THEORY_NAMES,
    )

Program-level trace and execution requirements passed by Tilde when extracting
a plan from `MeasureTheory.Symbolic`:
- `required_sites`: `:all` (retain full execution trace), `:none` (no latent trace sites required),
  or a `Tuple{Vararg{Symbol}}` of sites that must survive
- `query_kind`: `:return_value`, `:trace`, `:posterior`, `:marginal`, `:density`, or `:evidence`
- `collapse`: whether unobserved intermediate sites outside `required_sites` may be analytically marginalized
- `theories`: active `MeasureTheory.Symbolic` equational theories
"""
struct ExecutionContext
    required_sites::Any
    query_kind::Symbol
    collapse::Bool
    theories::Tuple{Vararg{Symbol}}

    function ExecutionContext(;
        required_sites = :all,
        query_kind::Symbol = :return_value,
        collapse::Bool = (required_sites === :none || query_kind in (:return_value, :marginal)),
        theories = MTS.DEFAULT_THEORY_NAMES,
    )
        return new(required_sites, query_kind, collapse, Tuple(theories))
    end
end

###############################################################################
# Multi-stage symbolic return collapse & exact affine-Gaussian DAG inference

function _flatten_merge_stages(m_sym)
    stages = Pair{Symbol,Any}[]
    vars = Dict{Symbol,MTS.Variable}()

    function subst_tr_fields(t, tr_v::MTS.Variable)
        if t isa MTS.GetField && t.obj === tr_v
            haskey(vars, t.field) && return vars[t.field]
            return t
        elseif t isa MTS.Lambda
            tr_v in t.vars && return t
            return MTS.Lambda(t.vars, subst_tr_fields(t.body, tr_v))
        elseif t isa MTS.SymTerm && TI.isexpr(t)
            return _map_sym_children(c -> subst_tr_fields(c, tr_v), t)
        end
        return t
    end

    function collect_stages(node)::Bool
        if node isa MTS.NamedProduct
            for (nm, fac) in zip(node.names, node.factors)
                push!(stages, nm => fac)
                vars[nm] = MTS.variable(nm)
            end
            return true
        elseif node isa MTS.Joint && node.combinator === :merge &&
               node.kernel isa MTS.Lambda && length(node.kernel.vars) == 1
            collect_stages(node.base) || return false
            tr_v = node.kernel.vars[1]
            kbody = subst_tr_fields(node.kernel.body, tr_v)
            tr_v in MTS.freevars(kbody) && return false
            return collect_stages(kbody)
        end
        return false
    end

    collect_stages(m_sym) || return nothing
    return (stages, vars)
end

function _map_sym_children(f, t)
    if t isa MTS.Dist
        return MTS.Dist(t.ctor, MTS.KwArg[MTS.KwArg(kw.key, f(kw.val)) for kw in t.kwargs], Any[f(a) for a in t.args])
    elseif t isa MTS.NamedProduct
        return MTS.NamedProduct(t.names, Any[f(x) for x in t.factors])
    elseif t isa MTS.Product
        return MTS.Product(Any[f(x) for x in t.factors])
    elseif t isa MTS.Power
        return MTS.Power(f(t.base), f(t.dims))
    elseif t isa MTS.IndexedProduct
        return MTS.IndexedProduct(f(t.index_set), f(t.kernel))
    elseif t isa MTS.Joint
        return MTS.Joint(f(t.base), f(t.kernel), t.combinator)
    elseif t isa MTS.SymBind
        return MTS.SymBind(f(t.base), f(t.kernel))
    elseif t isa MTS.SymPushforward
        return MTS.SymPushforward(f(t.map), f(t.base))
    elseif t isa MTS.LogWeight
        return MTS.LogWeight(f(t.logpotential), f(t.base))
    elseif t isa MTS.Weight
        return MTS.Weight(f(t.potential), f(t.base))
    elseif t isa MTS.Scale
        return MTS.Scale(f(t.factor), f(t.base))
    elseif t isa MTS.Superpose
        return MTS.Superpose(Any[f(c) for c in t.components])
    elseif t isa MTS.RestrictTerm
        return MTS.RestrictTerm(f(t.predicate), f(t.base))
    elseif t isa MTS.DiracTerm
        return MTS.DiracTerm(f(t.atom))
    elseif t isa MTS.HalfTerm
        return MTS.HalfTerm(f(t.base))
    elseif t isa MTS.IfTerm
        return MTS.IfTerm(f(t.cond), f(t.then_branch), f(t.else_branch))
    elseif t isa MTS.TupleTerm
        return MTS.TupleTerm(Any[f(e) for e in t.elems])
    elseif t isa MTS.NamedTupleTerm
        return MTS.NamedTupleTerm(t.names, Any[f(v) for v in t.vals])
    elseif t isa MTS.GetField
        return MTS.GetField(f(t.obj), t.field)
    elseif t isa MTS.GetIndex
        return MTS.GetIndex(f(t.arr), Any[f(i) for i in t.indices])
    elseif t isa MTS.SymCall
        return MTS.SymCall(f(t.op), Any[f(a) for a in t.args])
    elseif t isa MTS.Apply
        return MTS.Apply(f(t.fn), Any[f(a) for a in t.args])
    end
    return t
end

function _dist_kw_map(d::MTS.Dist)
    return Dict{Symbol,Any}(kw.key => kw.val for kw in d.kwargs)
end

function _collapse_single_bind(prior_d, xv::MTS.Variable, lik_d; theories = MTS.DEFAULT_THEORY_NAMES)
    # 0. Giry monad pushforward-bind law: `(f_* base) >>= k  ==>  base >>= (u -> k(f(u)))`
    if prior_d isa MTS.SymPushforward && prior_d.map isa MTS.Lambda && length(prior_d.map.vars) == 1
        uv = prior_d.map.vars[1]
        fu = prior_d.map.body
        composed_lik = _resolve_bound_callables(MTS.beta_reduce(MTS.substitute(lik_d, xv => fu)))
        return _collapse_single_bind(prior_d.base, uv, composed_lik; theories)
    end
    # 0b. 1-field `NamedProduct` projection: `(; k = d1) >>= (θ -> L(θ.k))  ==>  d1 >>= (u -> L(u))`
    if prior_d isa MTS.NamedProduct && length(prior_d.names) == 1
        k1 = prior_d.names[1]
        uv = MTS.variable(k1)
        lik_u = MTS._replace_field_access(lik_d, xv, k1, uv)
        if !(xv in MTS.freevars(lik_u))
            return _collapse_single_bind(prior_d.factors[1], uv, lik_u; theories)
        end
    end
    # 1. Beta(a, b) >>= (p -> Bernoulli(p))  ==>  Bernoulli(a / (a + b))
    if prior_d isa MTS.Dist && prior_d.ctor === MeasureTheory.Beta &&
       lik_d isa MTS.Dist && lik_d.ctor === MeasureTheory.Bernoulli
        pkws = _dist_kw_map(prior_d)
        lkws = _dist_kw_map(lik_d)
        if haskey(pkws, :α) && haskey(pkws, :β) && get(lkws, :p, nothing) === xv
            a, b = pkws[:α], pkws[:β]
            return MTS.tosym(MeasureTheory.Bernoulli(a / (a + b)))
        end
    end
    # 2. Exact finite-support sum-product over `Bernoulli(ε)` when branches are concrete measures
    if prior_d isa MTS.Dist && prior_d.ctor === MeasureTheory.Bernoulli
        bkws = _dist_kw_map(prior_d)
        if haskey(bkws, :p) && bkws[:p] isa Real && lik_d isa MTS.IfTerm
            ε = Float64(bkws[:p])
            d_false = _resolve_bound_callables(MTS.substitute(lik_d, xv => false))
            d_true = _resolve_bound_callables(MTS.substitute(lik_d, xv => true))
            if !(xv in MTS.freevars(d_false)) && !(xv in MTS.freevars(d_true))
                return MTS.Superpose(Any[
                    MTS.simplify(MTS.Scale(1.0 - ε, d_false); theories),
                    MTS.simplify(MTS.Scale(ε, d_true); theories),
                ])
            end
        end
    end
    # 2b. 1D Affine-Gaussian bind: `Normal(m0, s0) >>= (x -> Normal(a * x + c, s1))`
    if prior_d isa MTS.Dist && prior_d.ctor === MeasureTheory.Normal &&
       lik_d isa MTS.Dist && lik_d.ctor === MeasureTheory.Normal
        yv = MTS.variable(:_y_aff)
        gd = _parse_affine_gaussian_stages(Tuple{MTS.Variable,Any}[(xv, prior_d), (yv, lik_d)])
        if gd !== nothing && gd.Σ[2, 2] > 0
            return MTS.tosym(MeasureTheory.Normal(gd.μ[2], sqrt(gd.Σ[2, 2])))
        end
    end
    # 3. General `MeasureTheory.Symbolic` `SymBind` collapse (Normal-Normal, Beta-Binomial, etc.)
    return MTS.samplingplan(MTS.SymBind(prior_d, MTS.Lambda(xv, lik_d)); collapse = true, theories)
end

function _collapse_sum_pushforward(plan)
    if plan isa MTS.SymPushforward && plan.map isa MTS.Lambda && length(plan.map.vars) == 1
        xv = plan.map.vars[1]
        b = plan.map.body
        is_sum = b isa MTS.SymCall && b.op === Base.sum && length(b.args) == 1 && b.args[1] === xv
        if is_sum
            # `sum(x)` where `x ~ Bernoulli(p)^n` ==> `Binomial(n, p)`
            if plan.base isa MTS.Power && plan.base.base isa MTS.Dist &&
               (plan.base.base::MTS.Dist).ctor === MeasureTheory.Bernoulli
                lkws = _dist_kw_map(plan.base.base::MTS.Dist)
                haskey(lkws, :p) && return MTS.tosym(MeasureTheory.Binomial(plan.base.dims, lkws[:p]))
            elseif plan.base isa MTS.SymBind && plan.base.base isa MTS.Dist &&
                   (plan.base.base::MTS.Dist).ctor === MeasureTheory.Beta &&
                   plan.base.kernel isa MTS.Lambda && length(plan.base.kernel.vars) == 1
                pv = plan.base.kernel.vars[1]
                kb = plan.base.kernel.body
                pkws = _dist_kw_map(plan.base.base::MTS.Dist)
                if kb isa MTS.Power && kb.base isa MTS.Dist &&
                   (kb.base::MTS.Dist).ctor === MeasureTheory.Bernoulli &&
                   get(_dist_kw_map(kb.base::MTS.Dist), :p, nothing) === pv &&
                   haskey(pkws, :α) && haskey(pkws, :β) && !(pv in MTS.freevars(kb.dims))
                    return MTS.tosym(MeasureTheory.BetaBinomial(kb.dims, pkws[:α], pkws[:β]))
                end
            end
        end
    end
    return plan
end

function _simplify_nested_binds(t; theories = MTS.DEFAULT_THEORY_NAMES)
    if t isa MTS.SymBind && t.kernel isa MTS.Lambda && length(t.kernel.vars) == 1
        b = _simplify_nested_binds(t.base; theories)
        kv = t.kernel.vars[1]
        kb = _simplify_nested_binds(t.kernel.body; theories)
        return _collapse_single_bind(b, kv, kb; theories)
    elseif t isa MTS.IndexedProduct && t.kernel isa MTS.Lambda
        kb = _simplify_nested_binds(t.kernel.body; theories)
        return MTS.samplingplan(MTS.IndexedProduct(t.index_set, MTS.Lambda(t.kernel.vars, kb)); collapse = true, theories)
    elseif t isa MTS.Power
        return MTS.Power(_simplify_nested_binds(t.base; theories), t.dims)
    elseif t isa MTS.SymPushforward && t.map isa MTS.Lambda
        b = _simplify_nested_binds(t.base; theories)
        return _collapse_sum_pushforward(
            MTS.samplingplan(MTS.SymPushforward(t.map, b); collapse = true, theories),
        )
    end
    return t
end

function _collapse_multi_stage_return(sym_term; theories = MTS.DEFAULT_THEORY_NAMES)
    base_plan = _simplify_nested_binds(MTS.samplingplan(sym_term; collapse = true, theories); theories)
    base_plan = _collapse_sum_pushforward(base_plan)
    if !(sym_term isa MTS.SymPushforward && sym_term.map isa MTS.Lambda && length(sym_term.map.vars) == 1)
        return base_plan
    end
    flat = _flatten_merge_stages(sym_term.base)
    flat === nothing && return base_plan
    stages, vars = flat
    isempty(stages) && return base_plan

    tr_v = sym_term.map.vars[1]
    ret_body = sym_term.map.body
    for (nm, sv) in vars
        ret_body = MTS._replace_field_access(ret_body, tr_v, nm, sv)
    end
    tr_v in MTS.freevars(ret_body) && return base_plan

    # Step 1: Eliminate `DiracTerm` stages by forward value substitution
    active = Tuple{MTS.Variable,Any}[(vars[nm], fac) for (nm, fac) in stages]
    kept_after_dirac = Tuple{MTS.Variable,Any}[]
    for i in eachindex(active)
        vi, di = active[i]
        di_res = _resolve_bound_callables(di)
        if di_res isa MTS.DiracTerm
            atom = di_res.atom
            for j in (i + 1):length(active)
                vj, dj = active[j]
                active[j] = (vj, _resolve_bound_callables(MTS.substitute(dj, vi => atom)))
            end
            ret_body = _resolve_bound_callables(MTS.substitute(ret_body, vi => atom))
        else
            push!(kept_after_dirac, (vi, di_res))
        end
    end
    if isempty(kept_after_dirac)
        return MTS.DiracTerm(ret_body)
    end

    # Step 2: Eliminate unused stages (backward), preserving exact total mass!
    mass_factors = Any[]
    used_vars = Set{MTS.Variable}(MTS.freevars(ret_body))
    rev_kept = Tuple{MTS.Variable,Any}[]
    for i in length(kept_after_dirac):-1:1
        vi, di = kept_after_dirac[i]
        if vi in used_vars
            push!(rev_kept, (vi, di))
            union!(used_vars, MTS.freevars(di))
        else
            m_i = MTS.simplify(MTS.Mass(di); theories)
            !isempty(MTS.freevars(m_i)) && return base_plan
            !(m_i isa Number && m_i == 1) && push!(mass_factors, m_i)
        end
    end
    reverse!(rev_kept)

    with_mass(term) = isempty(mass_factors) ? term :
                      MTS.simplify(MTS.Scale(foldl((a, b) -> a * b, mass_factors), term); theories)

    isempty(rev_kept) && return with_mass(MTS.DiracTerm(ret_body))

    # Step 3: Check if remaining stages form a sequential Markov chain `v₁ -> v₂ -> ... -> vᵣ`
    is_chain = isempty(MTS.freevars(rev_kept[1][2])) ||
               isdisjoint(MTS.freevars(rev_kept[1][2]), Set(v for (v, _) in rev_kept))
    if is_chain
        prev_set = Set{MTS.Variable}()
        for i in 2:length(rev_kept)
            v_prev = rev_kept[i - 1][1]
            fvs = MTS.freevars(rev_kept[i][2])
            # `d_i` may depend on `v_{i-1}`, not on earlier `v_{< i-1}`
            if !isdisjoint(fvs, prev_set)
                is_chain = false
                break
            end
            push!(prev_set, v_prev)
        end
    end

    if is_chain
        acc = rev_kept[1][2]
        for i in 2:length(rev_kept)
            v_prev = rev_kept[i - 1][1]
            v_cur, d_cur = rev_kept[i]
            # Also ignore if earlier stages weren't referenced in `ret_body`
            if v_prev in MTS.freevars(ret_body)
                is_chain = false
                break
            end
            acc = _collapse_single_bind(acc, v_prev, d_cur; theories)
        end
        if is_chain
            v_last = rev_kept[end][1]
            acc = _simplify_nested_binds(acc; theories)
            res = if ret_body === v_last
                acc
            else
                _collapse_sum_pushforward(
                    MTS.samplingplan(MTS.SymPushforward(MTS.Lambda(v_last, ret_body), acc); collapse = true, theories),
                )
            end
            if !(res isa MTS.SymBind) && !(res isa MTS.SymPushforward)
                return with_mass(res)
            end
        end
    end

    # Step 4: Affine-Gaussian DAG return collapse (handles skip connections like `y ~ Normal(2x + u, 1)`)
    gdag = _parse_affine_gaussian_stages(rev_kept)
    if gdag !== nothing
        lin = _parse_affine_comb(ret_body, gdag.var_to_idx, length(rev_kept))
        if lin !== nothing
            c0, coeffs = lin
            m_ret = c0 + sum(coeffs[i] * gdag.μ[i] for i in eachindex(coeffs))
            v_ret = sum(coeffs[i] * gdag.Σ[i, j] * coeffs[j] for i in eachindex(coeffs), j in eachindex(coeffs))
            v_ret > 0 && return with_mass(MTS.tosym(MeasureTheory.Normal(m_ret, sqrt(v_ret))))
        end
    end

    return base_plan
end

# The value of `ex` at each index in `idxs`, or `nothing` if it depends on anything but the index `iv`
function _index_values(ex, iv, idxs)
    ex isa Real && return fill(Float64(ex), length(idxs))
    all(==(iv), MTS.freevars(ex)) || return nothing
    try
        iv === nothing && return fill(Float64(MTS.materialize(ex)), length(idxs))
        f = MTS.materialize(MTS.Lambda(iv, ex))
        return Float64[f(i) for i in idxs]
    catch
        return nothing
    end
end

# Write `ex` as `c + A * v`, with one row for each index in `idxs`. Here `v` holds `n` variables, and
# `var_to_idx` says where. Returns `nothing` if `ex` isn't linear in them. This goes by the structure
# of `ex`: checking its values at a few points would mistake `abs(β)` for `β`.
function _affine_rows(ex, var_to_idx::Dict{MTS.Variable,Int}, n::Int, iv = nothing, idxs = 1:1)
    m = length(idxs)
    if ex isa MTS.Variable && haskey(var_to_idx, ex)
        A = zeros(m, n)
        A[:, var_to_idx[ex]] .= 1.0
        return (zeros(m), A)
    end
    c = _index_values(ex, iv, idxs)
    c === nothing || return (c, zeros(m, n))
    ex isa MTS.SymCall && ex.op in (+, -, *, /) && !isempty(ex.args) || return nothing
    rows = Any[_affine_rows(a, var_to_idx, n, iv, idxs) for a in ex.args]
    any(isnothing, rows) && return nothing
    if ex.op === (+)
        return (sum(first, rows), sum(last, rows))
    elseif ex.op === (-)
        length(rows) == 1 && return (-rows[1][1], -rows[1][2])
        length(rows) == 2 && return (rows[1][1] - rows[2][1], rows[1][2] - rows[2][2])
        return nothing
    elseif ex.op === (/)
        length(rows) == 2 && iszero(rows[2][2]) || return nothing
        return (rows[1][1] ./ rows[2][1], rows[1][2] ./ rows[2][1])
    end
    c, A = rows[1]
    for (ck, Ak) in @view rows[2:end]
        c, A = if iszero(Ak)
            (c .* ck, A .* ck)
        elseif iszero(A)
            (c .* ck, c .* Ak)
        else
            return nothing
        end
    end
    return (c, A)
end

# `ex` as `c0 + ∑ a_i * v_i`
function _parse_affine_comb(ex, var_to_idx::Dict{MTS.Variable,Int}, n::Int)
    r = _affine_rows(ex, var_to_idx, n)
    r === nothing && return nothing
    return (only(r[1]), r[2][1, :])
end

# The standard deviation of a `Normal` at each index
function _normal_sds(kws, iv = nothing, idxs = 1:1)
    k = findfirst(k -> haskey(kws, k), (:σ, :σ², :logσ, :τ))
    k === nothing && return ones(length(idxs))
    v = _index_values(kws[(:σ, :σ², :logσ, :τ)[k]], iv, idxs)
    v === nothing && return nothing
    k == 3 && return exp.(v)
    all(>(0), v) || return nothing
    return k == 1 ? v : k == 2 ? sqrt.(v) : inv.(sqrt.(v))
end

function _parse_affine_gaussian_stages(var_stages::Vector{Tuple{MTS.Variable,Any}})
    n = length(var_stages)
    n == 0 && return nothing
    var_to_idx = Dict{MTS.Variable,Int}()
    μ = zeros(Float64, n)
    Σ = zeros(Float64, n, n)

    for j in 1:n
        vj, dj = var_stages[j]
        (dj isa MTS.Dist && dj.ctor === MeasureTheory.Normal) || return nothing
        kws = _dist_kw_map(dj)
        μ_ex = get(kws, :μ, 0.0)
        sds = _normal_sds(kws)
        sds === nothing && return nothing
        σ_val = only(sds)
        lin = _parse_affine_comb(μ_ex, var_to_idx, n)
        lin === nothing && return nothing
        cj, aj = lin
        μ[j] = cj + sum(aj[i] * μ[i] for i in 1:(j - 1); init = 0.0)
        for k in 1:(j - 1)
            cov_jk = sum(aj[i] * Σ[i, k] for i in 1:(j - 1); init = 0.0)
            Σ[j, k] = cov_jk
            Σ[k, j] = cov_jk
        end
        Σ[j, j] = σ_val^2 + sum(aj[i] * Σ[j, i] for i in 1:(j - 1); init = 0.0)
        var_to_idx[vj] = j
    end
    return (; var_to_idx, μ, Σ, vars = MTS.Variable[v for (v, _) in var_stages])
end

# `vectors` names the stages that are observed as a vector. They're likelihoods rather than part of the
# DAG, so they're returned separately, as `likelihoods`.
function _try_gaussian_dag_model(cm::AbstractConditionalModel, vectors = ())
    sem = model_semantics(cm)
    sem.has_residual && return nothing
    tr_m = _bind_model_args(sem.trace_measure, sem, cm)
    flat = _flatten_merge_stages(tr_m)
    flat === nothing && return nothing
    stages, vars = flat

    # Eliminate deterministic `DiracTerm` stages by forward substitution so
    # Dirac-parameterized models still admit exact Gaussian DAG posteriors.
    active = Tuple{Symbol,MTS.Variable,Any}[(nm, vars[nm], fac) for (nm, fac) in stages]
    kept = Tuple{Symbol,MTS.Variable,Any}[]
    dirac_vals = Dict{Symbol,Any}()
    likelihoods = Pair{Symbol,Any}[]
    for i in eachindex(active)
        nm_i, vi, di = active[i]
        di_res = _resolve_bound_callables(di)
        if nm_i in vectors
            push!(likelihoods, nm_i => di_res)
        elseif di_res isa MTS.DiracTerm
            atom = di_res.atom
            dirac_vals[nm_i] = atom
            for j in (i + 1):length(active)
                nm_j, vj, dj = active[j]
                active[j] = (nm_j, vj, _resolve_bound_callables(MTS.substitute(dj, vi => atom)))
            end
        else
            push!(kept, (nm_i, vi, di_res))
        end
    end
    isempty(kept) && return nothing

    var_stages = Tuple{MTS.Variable,Any}[(vi, di) for (_, vi, di) in kept]
    gdag = _parse_affine_gaussian_stages(var_stages)
    gdag === nothing && return nothing
    stage_names = Symbol[nm for (nm, _, _) in kept]
    name_to_idx = Dict{Symbol,Int}(nm => i for (i, nm) in enumerate(stage_names))
    return (; sem, gdag, stage_names, name_to_idx, vars, dirac_vals, likelihoods)
end

# A vector `y` of independent Normal values whose means are linear in the variables of the DAG:
# `y[i] ~ Normal(c[i] + A[i, :]' * v, s[i])`
function _linear_likelihood(lik, y::AbstractVector{<:Real}, var_to_idx, n)
    idxs = 1:length(y)
    iv, d = if lik isa MTS.IndexedProduct && lik.kernel isa MTS.Lambda && length(lik.kernel.vars) == 1
        lik.index_set == idxs || return nothing
        (lik.kernel.vars[1], lik.kernel.body)
    elseif lik isa MTS.Power
        lik.dims == length(y) || lik.dims == (length(y),) || return nothing
        (nothing, lik.base)
    else
        return nothing
    end
    d isa MTS.Dist && d.ctor === MeasureTheory.Normal || return nothing
    kws = _dist_kw_map(d)
    s = _normal_sds(kws, iv, idxs)
    s === nothing && return nothing
    lin = _affine_rows(get(kws, :μ, 0.0), var_to_idx, n, iv, idxs)
    lin === nothing && return nothing
    return (; c = lin[1], A = lin[2], s)
end

# Condition `v ~ MvNormal(μ, Σ)` on that `y`, updating `μ` and `Σ` in place. Only the entries `lat` of
# `v` are unknown. Returns the log density of `y`.
function _condition_on_rows!(μ, Σ, lat, (; c, A, s), y)
    r = (y .- c .- A * μ) ./ s
    prior = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Σ[lat, lat]); check = false)
    LinearAlgebra.issuccess(prior) || return nothing
    B = (A[:, lat] * prior.L) ./ s
    M = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(LinearAlgebra.I + B' * B))
    b = B' * r
    w = M \ b
    μ[lat] .+= prior.L * w
    half = M.L \ Matrix(prior.L')
    Σ[lat, lat] .= half' * half
    return -0.5 * (
        length(y) * log(2π) + 2 * sum(log, s; init = 0.0) + LinearAlgebra.logdet(M) +
        LinearAlgebra.dot(r, r) - LinearAlgebra.dot(b, w)
    )
end

function _gaussian_dag_posterior(cm::ModelPosterior)
    sem = model_semantics(cm)
    sem.has_residual && return nothing
    raw_obs_pairs = _collect_observed_stages(sem, observations(cm))
    isempty(raw_obs_pairs) && return nothing
    vectors = Dict{Symbol,Any}(k => v for (k, v) in raw_obs_pairs if v isa AbstractVector{<:Real})
    gm = _try_gaussian_dag_model(cm, keys(vectors))
    gm === nothing && return nothing
    obs_pairs = Pair{Symbol,Any}[]
    for (k, v) in raw_obs_pairs
        haskey(vectors, k) && continue
        if haskey(gm.dirac_vals, k)
            gm.dirac_vals[k] == v || return nothing
        else
            (v isa Real && haskey(gm.name_to_idx, k)) || return nothing
            push!(obs_pairs, k => v)
        end
    end
    isempty(obs_pairs) && isempty(gm.likelihoods) && return nothing

    obs_idxs = Int[gm.name_to_idx[kv.first] for kv in obs_pairs]
    obs_vals = Float64[Float64(kv.second) for kv in obs_pairs]
    n = length(gm.stage_names)
    obs_set = Set{Int}(obs_idxs)
    lat_idxs = Int[i for i in 1:n if !(i in obs_set)]

    μ_O = gm.gdag.μ[obs_idxs]
    Σ_OO = gm.gdag.Σ[obs_idxs, obs_idxs]
    chol_O = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Σ_OO); check = false)
    LinearAlgebra.issuccess(chol_O) || return nothing
    diff_O = obs_vals .- μ_O
    α_O = chol_O \ diff_O
    k_O = length(obs_idxs)
    log_det_O = 2.0 * sum(log, LinearAlgebra.diag(chol_O.U); init = 0.0)
    log_ev = -0.5 * (k_O * log(2π) + log_det_O + LinearAlgebra.dot(diff_O, α_O))

    μ_cond = copy(gm.gdag.μ)
    Σ_cond = zeros(Float64, n, n)
    for (idx, oi) in enumerate(obs_idxs)
        μ_cond[oi] = obs_vals[idx]
    end
    if !isempty(lat_idxs)
        Σ_LO = gm.gdag.Σ[lat_idxs, obs_idxs]
        μ_L = gm.gdag.μ[lat_idxs] .+ Σ_LO * α_O
        Σ_LL = gm.gdag.Σ[lat_idxs, lat_idxs] .- Σ_LO * (chol_O \ Matrix(Σ_LO'))
        Σ_LL = 0.5 .* (Σ_LL .+ Σ_LL')
        μ_cond[lat_idxs] .= μ_L
        Σ_cond[lat_idxs, lat_idxs] .= Σ_LL
    end
    for (nm, lik) in gm.likelihoods
        rows = _linear_likelihood(lik, vectors[nm], gm.gdag.var_to_idx, n)
        rows === nothing && return nothing
        ℓ = _condition_on_rows!(μ_cond, Σ_cond, lat_idxs, rows, vectors[nm])
        ℓ === nothing && return nothing
        log_ev += ℓ
    end
    return (; gm, obs_idxs, lat_idxs, log_ev, μ_cond, Σ_cond)
end

function _resolve_site_stage_sym(sem::ModelSemantics, site_or_path)::Union{Symbol,Nothing}
    p = site_or_path isa SitePath ? site_or_path :
        site_or_path isa Symbol ? SitePath(site_or_path) :
        site_or_path isa Tuple{Vararg{Symbol}} ? SitePath(site_or_path) : nothing
    p === nothing && return nothing
    return _stage_sym_of(sem, p)
end

"""
    query_plan(mc_or_post::AbstractConditionalModel, ectx::ExecutionContext = ExecutionContext())

Extract a `MeasureTheory.Symbolic` mathematical plan for `mc_or_post` respecting
`ectx.required_sites`, `ectx.query_kind`, and `ectx.collapse`.
"""
function query_plan(mc::ModelClosure, ectx::ExecutionContext = ExecutionContext())
    if ectx.query_kind === :return_value
        can_collapse = ectx.collapse && ectx.required_sites === :none
        can_collapse && return _collapse_multi_stage_return(return_measure_sym(mc); theories = ectx.theories)
        return MTS.samplingplan(return_measure_sym(mc); collapse = false, theories = ectx.theories)
    elseif ectx.query_kind === :trace
        can_collapse = ectx.collapse && ectx.required_sites === :none
        obj = can_collapse ? MTS.CollapsedSamplingObjective() : MTS.GenerativeTraceObjective()
        return MTS.optimize(trace_measure_sym(mc); theories = ectx.theories, objective = obj)
    elseif ectx.query_kind === :density
        return MTS.densityplan(trace_measure_sym(mc); theories = ectx.theories)
    else
        return MTS.simplify(trace_measure_sym(mc); theories = ectx.theories)
    end
end

function query_plan(post::ModelPosterior, ectx::ExecutionContext = ExecutionContext(query_kind = :posterior))
    unnorm = MTS.simplify(trace_measure_sym(post); theories = ectx.theories)
    if ectx.query_kind === :evidence
        return MTS.simplify(MTS.LogMass(unnorm); theories = ectx.theories)
    elseif ectx.query_kind === :density
        return MTS.densityplan(unnorm; theories = ectx.theories)
    end
    return unnorm
end

function _materialize_return_plan(plan)
    if plan isa MTS.SymPushforward
        if plan.map isa MTS.Lambda && length(plan.map.vars) == 1 && plan.map.body === plan.map.vars[1]
            return _materialize_return_plan(plan.base)
        end
        f_raw = MTS.materialize(plan.map)
        f = f_raw isa Function ? f_raw : (x -> f_raw(x))
        b = _materialize_return_plan(plan.base)
        f === identity && return b
        inv_f = MeasureTheory.InverseFunctions.inverse(f)
        if !(inv_f isa MeasureTheory.InverseFunctions.NoInverse)
            return MeasureBase.pushfwd(f, b, MeasureBase.AdaptRootMeasure())
        end
        return MappedMeasure(f, b)
    elseif plan isa MTS.IndexedProduct
        inds = MTS.materialize(plan.index_set)
        k_raw = MTS.materialize(plan.kernel)
        k_fn = k_raw isa Function ? k_raw : (i -> k_raw(i))
        return MeasureTheory.For(k_fn, inds)
    end
    return MTS.materialize(plan)
end

function _pack_paths_nested_nt(paths::AbstractVector{SitePath}, vals::AbstractVector)
    if all(p -> length(p.segments) == 1, paths)
        ks = Tuple(p.segments[1] for p in paths)
        return NamedTuple{ks}(Tuple(vals))
    end
    function build_lvl(items)
        order = Symbol[]
        groups = Dict{Symbol,Vector{Tuple{Tuple{Vararg{Symbol}},Any}}}()
        leaves = Dict{Symbol,Any}()
        for (segs, v) in items
            h = segs[1]
            !(h in order) && push!(order, h)
            if length(segs) == 1
                leaves[h] = v
            else
                push!(get!(Vector{Tuple{Tuple{Vararg{Symbol}},Any}}, groups, h), (segs[2:end], v))
            end
        end
        out_vals = Any[haskey(leaves, k) ? leaves[k] : build_lvl(groups[k]) for k in order]
        return NamedTuple{Tuple(order)}(Tuple(out_vals))
    end
    return build_lvl(Tuple{Tuple{Vararg{Symbol}},Any}[(paths[i].segments, vals[i]) for i in eachindex(paths)])
end

function _try_get_nested_path(nt, p::SitePath)
    cur = nt
    for s in p.segments
        (cur isa NamedTuple && haskey(cur, s)) || return (false, nothing)
        cur = getproperty(cur, s)
    end
    return (true, cur)
end

struct GaussianTraceBase{K} <: MeasureBase.PrimitiveMeasure
    paths::NTuple{K,SitePath}
end

MeasureBase.insupport(b::GaussianTraceBase, x) =
    x isa NamedTuple && all(p -> (r = _try_get_nested_path(x, p); r[1] && r[2] isa Real), b.paths)
MeasureBase.insupportof(b::GaussianTraceBase, x) = MeasureBase.insupport(b, x)
MeasureBase.logdensity_def(::GaussianTraceBase, x) = 0.0
MeasureBase.massof(::GaussianTraceBase) = Inf

"""
    GaussianTraceMeasure(paths, mv)

Bijective `NamedTuple` trace representation of a multivariate Gaussian posterior
or prior over flat or hierarchical `SitePath`s, supporting exact `rand`, `insupport`,
`basemeasure`, and `ForwardDiff`-compatible `logdensityof`.
"""
struct GaussianTraceMeasure{K,M<:MeasureTheory.MvNormal} <: MeasureBase.AbstractMeasure
    paths::NTuple{K,SitePath}
    mv::M
end

DensityInterface.DensityKind(::GaussianTraceMeasure) = DensityInterface.HasDensity()
MeasureBase.massof(::GaussianTraceMeasure) = 1.0
MeasureBase.basemeasure(d::GaussianTraceMeasure) = GaussianTraceBase(d.paths)

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, d::GaussianTraceMeasure)
    v = rand(ctx, d.mv)
    return _pack_paths_nested_nt(collect(SitePath, d.paths), v)
end

function Random.rand(rng::Random.AbstractRNG, ::Type{T}, d::GaussianTraceMeasure{K}) where {T,K}
    v = rand(rng, T, d.mv)
    return _pack_paths_nested_nt(collect(SitePath, d.paths), v)
end
Base.rand(rng::Random.AbstractRNG, d::GaussianTraceMeasure) = rand(rng, Float64, d)
Base.rand(d::GaussianTraceMeasure) = rand(Random.default_rng(), Float64, d)
Base.rand(rng::Random.AbstractRNG, d::GaussianTraceMeasure, n::Integer) = [rand(rng, d) for _ in 1:n]
Base.rand(d::GaussianTraceMeasure, n::Integer) = rand(Random.default_rng(), d, n)

function MeasureBase.insupport(d::GaussianTraceMeasure, x)
    x isa NamedTuple || return false
    for p in d.paths
        ok, v = _try_get_nested_path(x, p)
        (ok && v isa Real) || return false
    end
    return true
end
MeasureBase.insupportof(d::GaussianTraceMeasure, x) = MeasureBase.insupport(d, x)

function MeasureBase.logdensity_def(d::GaussianTraceMeasure{K}, x) where {K}
    MeasureBase.insupport(d, x) || return -Inf
    vals = ntuple(i -> _try_get_nested_path(x, d.paths[i])[2], Val(K))
    T = promote_type(Float64, map(typeof, vals)...)
    vec = T[vals[i] for i in 1:K]
    return DensityInterface.logdensityof(d.mv, vec)
end
MeasureBase.logdensityof_impl(d::GaussianTraceMeasure, x) = MeasureBase.logdensity_def(d, x)

function Base.show(io::IO, d::GaussianTraceMeasure)
    path_strs = join([join(p.segments, ".") for p in d.paths], ", ")
    print(io, "GaussianTraceMeasure((", path_strs, "), ", d.mv, ")")
end

function _stage_to_path_map(sem::ModelSemantics)::Dict{Symbol,SitePath}
    d = Dict{Symbol,SitePath}()
    for p in sem.site_order
        st = _stage_sym_of(sem, p)
        st !== nothing && (d[st] = p)
    end
    return d
end

function _to_flat_stage_nt(sem::ModelSemantics, lat_nt::NamedTuple, obs::NamedTuple)
    ks = Symbol[]
    vs = Any[]
    for p in sem.site_order
        st = _stage_sym_of(sem, p)
        st === nothing && continue
        ok_o, vo = _try_get_nested_path(obs, p)
        if ok_o
            push!(ks, st)
            push!(vs, vo)
        else
            ok_l, vl = _try_get_nested_path(lat_nt, p)
            if ok_l
                push!(ks, st)
                push!(vs, vl)
            elseif haskey(lat_nt, st)
                push!(ks, st)
                push!(vs, getproperty(lat_nt, st))
            end
        end
    end
    return NamedTuple{Tuple(ks)}(Tuple(vs))
end

"""
    return_measure(m; collapse = true)

The distribution of what a model returns, with everything else averaged out if there's a formula for
it. `m` can be conditioned on data or not.

```jldoctest
julia> two_steps = @model begin
           x ~ Normal(0, 3)
           y ~ Normal(x, 4)
           return y
       end;

julia> return_measure(two_steps())
Normal(μ = 0.0, σ = 5.0)
```
"""
return_measure(
    μ::AbstractMeasure;
    collapse::Bool = true,
    theories = MTS.DEFAULT_THEORY_NAMES,
) = μ

function return_measure(
    mc::ModelClosure;
    collapse::Bool = true,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    ectx = ExecutionContext(
        required_sites = collapse ? :none : :all,
        query_kind = :return_value,
        collapse = collapse,
        theories = theories,
    )
    plan = query_plan(mc, ectx)
    return _materialize_return_plan(plan)
end

function return_measure(
    post::ModelPosterior;
    collapse::Bool = true,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    sem = model_semantics(post)
    sem.has_residual &&
        throw(ArgumentError("Model contains residual imperative control flow and cannot be represented purely as a symbolic return measure"))
    if collapse
        gp = _gaussian_dag_posterior(post)
        if gp !== nothing
            ret_f = _bind_model_args(sem.return_map, sem, post)
            tr_v = ret_f.vars[1]
            ret_b = ret_f.body
            for (nm, dv) in gp.gm.dirac_vals
                haskey(gp.gm.vars, nm) && (ret_b = MTS._replace_field_access(ret_b, tr_v, nm, dv))
            end
            for (nm, sv) in gp.gm.vars
                ret_b = MTS._replace_field_access(ret_b, tr_v, nm, sv)
            end
            if !(tr_v in MTS.freevars(ret_b))
                lin = _parse_affine_comb(ret_b, gp.gm.gdag.var_to_idx, length(gp.gm.stage_names))
                if lin !== nothing
                    c0, coeffs = lin
                    m_r = c0 + sum(coeffs[i] * gp.μ_cond[i] for i in eachindex(coeffs))
                    v_r = sum(coeffs[i] * gp.Σ_cond[i, j] * coeffs[j] for i in eachindex(coeffs), j in eachindex(coeffs))
                    return v_r <= 0 ? MeasureBase.Dirac(m_r) : MeasureTheory.Normal(m_r, sqrt(v_r))
                end
            end
        end
    end
    norm_p = _normalize_posterior(post; theories)
    ret_f_sym = _bind_model_args(sem.return_map, sem, post)
    obs = observations(post)
    ret_fn = MTS.materialize(ret_f_sym)
    return MappedMeasure(lat_nt -> ret_fn(_to_flat_stage_nt(sem, lat_nt, obs)), norm_p)
end

_extract_site_val(nt, s::Symbol) = getproperty(nt, s)
_extract_site_val(nt, p::SitePath) = foldl(getproperty, p.segments; init = nt)
_extract_site_val(nt, segs::Tuple{Vararg{Symbol}}) = foldl(getproperty, segs; init = nt)

function _find_submodel_site_closure(cm::AbstractConditionalModel, site::Symbol)
    av = argvals(cm)
    ir = model_ir(model(cm))::L1Model
    for st in ir.body.stmts
        if st isa L1Site && st.path == SitePath(site)
            if st.measure isa L1Var
                aname = ir.bindings[(st.measure::L1Var).id].name
                if haskey(av, aname) && getproperty(av, aname) isa ModelClosure
                    return getproperty(av, aname)::ModelClosure
                end
            elseif st.measure isa L1Lit && (st.measure::L1Lit).val isa ModelClosure
                return (st.measure::L1Lit).val::ModelClosure
            end
        end
    end
    return nothing
end

function _try_replicated_normal_posterior(post::ModelPosterior, st_sym::Symbol)
    rep = _match_replicated_normal_group(model(post), st_sym)
    rep === nothing && return nothing
    obs = observations(post)
    haskey(obs, rep.out_sym) || return nothing
    y_obs = getproperty(obs, rep.out_sym)
    y_obs isa AbstractVector{<:Real} || return nothing
    av = argvals(post)
    env = Dict{MTS.Variable,Any}(v => getproperty(av, k) for (k, v) in rep.sem.arg_vars if haskey(av, k))
    μ_v = Float64(MTS.materialize(rep.μ_ex, env))
    τ_v = Float64(MTS.materialize(rep.τ_ex, env))
    σ_v = Float64(MTS.materialize(rep.σ_ex, env))
    prec0 = 1.0 / (τ_v * τ_v)
    prec_l = length(y_obs) / (σ_v * σ_v)
    prec_p = prec0 + prec_l
    mean_p = (prec0 * μ_v + sum(Float64, y_obs) / (σ_v * σ_v)) / prec_p
    return MeasureTheory.Normal(mean_p, 1.0 / sqrt(prec_p))
end

"""
    marginal(post, site)
    marginal(m, site)
    marginal(m, site1, site2, ...)

The distribution of one variable, averaged over all the others. For a posterior, that's the variable
given the data. For a model that isn't conditioned on anything, it's the variable under the prior.

A `site` is the name of a variable, like `:p`. For a variable inside a submodel, it's a tuple of names,
like `(:sensor, :σ)`. With more than one site, you get their joint distribution.

If there's a formula, you get a distribution that you can read. If there isn't one for a posterior, you
get a set of 1,500 draws.

Keyword arguments:

- `indices`: for a variable that's an array, the elements to keep, like `(1, 3)`
- `normalize = false`: weight the result by the probability of the data

```jldoctest
julia> coin = @model n begin
           p ~ Beta(2, 2)
           heads ~ Binomial(n, p)
       end;

julia> marginal(coin(10), :heads)
BetaBinomial(n = 10, α = 2, β = 2)

julia> marginal(coin(10) | (heads = 7,), :p)
Beta(α = 9, β = 5)
```
"""
function marginal(
    mc::ModelClosure,
    site;
    indices = nothing,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    if indices === nothing && site isa Symbol
        sub_mc = _find_submodel_site_closure(mc, site)
        if sub_mc !== nothing
            return hasreturn(sub_mc) isa HasReturn ? return_measure(sub_mc; theories) : sub_mc
        end
    end
    sem = model_semantics(mc)
    st_sym = _resolve_site_stage_sym(sem, site)
    target = st_sym === nothing ? site : st_sym
    if indices === nothing && st_sym !== nothing
        gm = _try_gaussian_dag_model(mc)
        if gm !== nothing
            haskey(gm.dirac_vals, st_sym) && return MeasureBase.Dirac(gm.dirac_vals[st_sym])
            if haskey(gm.name_to_idx, st_sym)
                idx = gm.name_to_idx[st_sym]
                return MeasureTheory.Normal(gm.gdag.μ[idx], sqrt(gm.gdag.Σ[idx, idx]))
            end
        end
    end
    m_sym = MTS.simplify(MTS.Marginal(trace_measure_sym(mc), target); theories)
    if indices !== nothing
        m_sym = MTS.simplify(MTS.Marginal(m_sym, indices); theories)
    end
    res = try
        _materialize_return_plan(m_sym)
    catch
        nothing
    end
    res !== nothing && return res
    return MappedMeasure(nt -> _extract_site_val(nt, site), mc)
end

function marginal(mc::ModelClosure, s1, s2, rest...)
    sites = (s1, s2, rest...)
    sem = model_semantics(mc)
    gm = _try_gaussian_dag_model(mc)
    if gm !== nothing
        st_syms = Symbol[]
        for s in sites
            ss = _resolve_site_stage_sym(sem, s)
            ss === nothing && break
            push!(st_syms, ss)
        end
        if length(st_syms) == length(sites) && all(s -> haskey(gm.name_to_idx, s), st_syms)
            idxs = Int[gm.name_to_idx[s] for s in st_syms]
            chol = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(gm.gdag.Σ[idxs, idxs]); check = false)
            if LinearAlgebra.issuccess(chol)
                return MeasureTheory.MvNormal(μ = gm.gdag.μ[idxs], Σ = chol)
            end
            uniq_idxs = unique(idxs)
            chol_u = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(gm.gdag.Σ[uniq_idxs, uniq_idxs]); check = false)
            if LinearAlgebra.issuccess(chol_u)
                mv_u = MeasureTheory.MvNormal(μ = gm.gdag.μ[uniq_idxs], Σ = chol_u)
                pos_map = Int[findfirst(==(i), uniq_idxs)::Int for i in idxs]
                return MappedMeasure(v -> Float64[v[p] for p in pos_map], mv_u)
            end
        end
    end
    return MappedMeasure(nt -> Tuple(_extract_site_val(nt, s) for s in sites), mc)
end

function marginal(
    post::ModelPosterior,
    site;
    normalize::Bool = true,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    sem = model_semantics(post)
    st_sym = _resolve_site_stage_sym(sem, site)
    target = st_sym === nothing ? site : st_sym

    if !normalize
        unnorm = MTS.simplify(trace_measure_sym(post); theories)
        if unnorm isa MTS.LogWeight && unnorm.base isa MTS.NamedProduct &&
           length((unnorm.base::MTS.NamedProduct).names) == 1 &&
           target === (unnorm.base::MTS.NamedProduct).names[1] && !(unnorm.logpotential isa MTS.Lambda)
            return MTS.materialize(MTS.LogWeight(unnorm.logpotential, (unnorm.base::MTS.NamedProduct).factors[1]))
        end
        return MTS.materialize(MTS.simplify(MTS.Marginal(unnorm, target); theories))
    end

    if site isa Symbol
        sub_mc = _find_submodel_site_closure(post, site)
        if sub_mc !== nothing && hasreturn(sub_mc) isa HasReturn
            exact_fn_post = _try_exact_gaussian_function_posterior(post, site, sub_mc)
            exact_fn_post !== nothing && return exact_fn_post
            id_ret = _single_identity_return_site(sub_mc)
            id_ret !== nothing && return marginal(post, (site, id_ret); theories)
            base_p = _posterior_or_draws(post; theories)
            return _map_draws(tr -> predict(FixedRNG(), sub_mc, getproperty(tr, site)), base_p)
        end
    end

    if st_sym !== nothing
        gp = _gaussian_dag_posterior(post)
        if gp !== nothing && haskey(gp.gm.name_to_idx, st_sym)
            idx = gp.gm.name_to_idx[st_sym]
            v = gp.Σ_cond[idx, idx]
            return v <= 0 ? MeasureBase.Dirac(gp.μ_cond[idx]) : MeasureTheory.Normal(gp.μ_cond[idx], sqrt(v))
        end
        rep_p = _try_replicated_normal_posterior(post, st_sym)
        rep_p !== nothing && return rep_p
    end

    sym_res = try
        unnorm = MTS.simplify(trace_measure_sym(post); theories)
        norm_sym = MTS.simplify(MTS.Normalize(unnorm); theories)
        if norm_sym isa MTS.NamedProduct && target isa Symbol && target in norm_sym.names
            pos = findfirst(==(target), norm_sym.names)::Int
            MTS.materialize(norm_sym.factors[pos])
        else
            marg_sym = MTS.simplify(MTS.Marginal(norm_sym, target); theories)
            _materialize_return_plan(marg_sym)
        end
    catch
        nothing
    end
    # Without a closed form, all that's left is an unevaluated term. That's an answer only if it's
    # part of a larger symbolic calculation.
    unevaluated = sym_res isa MTS.SymTerm && isempty(MTS.freevars(sym_res))
    sym_res === nothing || unevaluated || return sym_res

    draws = EmpiricalDrawsMeasure(sample(Random.Xoshiro(0), post, 1_500))
    return _map_draws(nt -> _extract_site_val(nt, site), draws)
end

function marginal(post::ModelPosterior, s1, s2, rest...)
    sites = (s1, s2, rest...)
    sem = model_semantics(post)
    gp = _gaussian_dag_posterior(post)
    if gp !== nothing
        st_syms = Symbol[]
        for s in sites
            ss = _resolve_site_stage_sym(sem, s)
            ss === nothing && break
            push!(st_syms, ss)
        end
        if length(st_syms) == length(sites) && all(s -> haskey(gp.gm.name_to_idx, s), st_syms)
            idxs = Int[gp.gm.name_to_idx[s] for s in st_syms]
            Σ_sub = gp.Σ_cond[idxs, idxs]
            chol = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Σ_sub); check = false)
            if LinearAlgebra.issuccess(chol)
                return MeasureTheory.MvNormal(μ = gp.μ_cond[idxs], Σ = chol)
            end
        end
    end
    base_p = _posterior_or_draws(post)
    return _map_draws(nt -> Tuple(_extract_site_val(nt, s) for s in sites), base_p)
end

# The exact posterior if it's one we can draw from, and otherwise some draws. A posterior without a
# closed form can still "normalize", but only to a density with an unknown constant.
function _posterior_or_draws(post::ModelPosterior; kwargs...)
    exact = _try_exact_posterior(() -> _normalize_posterior(post; kwargs...))
    exact === nothing || return exact
    return EmpiricalDrawsMeasure(sample(Random.Xoshiro(0), post, 1_500))
end

function _try_exact_posterior(normalized)
    try
        np = normalized()
        rand(FixedRNG(), np)
        return np
    catch
        return nothing
    end
end

function marginal(g::GaussianTraceMeasure, site)
    sp = site isa SitePath ? site : SitePath(site)
    idx = findfirst(==(sp), g.paths)
    if idx !== nothing
        ps = MeasureBase.paramsof(g.mv)
        Σ_mat = Matrix(ps.Σ)
        v = Σ_mat[idx, idx]
        return v <= 0 ? MeasureBase.Dirac(ps.μ[idx]) : MeasureTheory.Normal(ps.μ[idx], sqrt(v))
    end
    return MappedMeasure(nt -> _extract_site_val(nt, site), g)
end

"""
    trace_measure(m; unwrap_single = false)

The joint distribution of all the variables in a model that aren't observed. For a posterior, it isn't
normalized: its total mass is the probability of the data.
"""
trace_measure(μ::AbstractMeasure; kwargs...) = μ

function trace_measure(
    mc::ModelClosure;
    unwrap_single::Bool = false,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    tr = MTS.simplify(trace_measure_sym(mc); theories)
    if unwrap_single && tr isa MTS.NamedProduct && length(tr.names) == 1
        tr = tr.factors[1]
    end
    return MTS.materialize(tr)
end

function trace_measure(
    post::ModelPosterior;
    unwrap_single::Bool = false,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    unnorm = MTS.simplify(trace_measure_sym(post); theories)
    if unwrap_single && unnorm isa MTS.LogWeight && unnorm.base isa MTS.NamedProduct &&
       length((unnorm.base::MTS.NamedProduct).names) == 1 && !(unnorm.logpotential isa MTS.Lambda)
        unnorm = MTS.LogWeight(unnorm.logpotential, (unnorm.base::MTS.NamedProduct).factors[1])
    end
    return MTS.materialize(unnorm)
end

# A submodel in a global that isn't `const` can't be inlined, so an exact answer would leave out
# the variables that aren't observed.
function _check_partial_submodels(post::ModelPosterior, paths)
    isempty(_partly_observed(post)) && return nothing
    rest, obs = _unobserved_measures(post), observations(post)
    at(nt, p) = foldl((v, s) -> v isa NamedTuple && haskey(v, s) ? v[s] : nothing, p.segments; init = nt)
    for p in paths
        at(rest, p) isa NamedTuple && at(obs, p) isa NamedTuple || continue
        name = join(p.segments, ".")
        throw(ArgumentError(
            "There's no exact answer for `$name`, because the compiler can't see the submodel it comes from. " *
            "Declare that submodel `const`, or pass it as an argument.",
        ))
    end
    return nothing
end

function _normalize_posterior(
    post::ModelPosterior;
    unwrap_single::Bool = false,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    sem = model_semantics(post)
    st_to_path = _stage_to_path_map(sem)
    _check_partial_submodels(post, values(st_to_path))
    unnorm = MTS.simplify(trace_measure_sym(post); theories)
    norm_sym = MTS.simplify(MTS.Normalize(unnorm); theories)
    if norm_sym isa MTS.Normalize
        gp = _gaussian_dag_posterior(post)
        if gp !== nothing && length(gp.lat_idxs) == 1
            li = gp.lat_idxs[1]
            d1 = MeasureTheory.Normal(gp.μ_cond[li], sqrt(gp.Σ_cond[li, li]))
            unwrap_single && return d1
            nm = gp.gm.stage_names[li]
            p1 = get(st_to_path, nm, SitePath(nm))
            length(p1.segments) == 1 && return MeasureBase.productmeasure(NamedTuple{(p1.segments[1],)}((d1,)))
            mv1 = MeasureTheory.MvNormal(
                μ = Float64[gp.μ_cond[li]],
                Σ = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(fill(gp.Σ_cond[li, li], 1, 1))),
            )
            return GaussianTraceMeasure((p1,), mv1)
        elseif gp !== nothing && length(gp.lat_idxs) > 1
            μ_L = gp.μ_cond[gp.lat_idxs]
            Σ_L = gp.Σ_cond[gp.lat_idxs, gp.lat_idxs]
            mv = MeasureTheory.MvNormal(μ = μ_L, Σ = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Σ_L)))
            unwrap_single && return mv
            lat_paths = Tuple(get(st_to_path, gp.gm.stage_names[i], SitePath(gp.gm.stage_names[i])) for i in gp.lat_idxs)
            return GaussianTraceMeasure(lat_paths, mv)
        end
    end
    if unwrap_single && norm_sym isa MTS.NamedProduct && length(norm_sym.names) == 1
        norm_sym = norm_sym.factors[1]
    elseif !unwrap_single && norm_sym isa MTS.NamedProduct &&
           any(nm -> length(get(st_to_path, nm, SitePath(nm)).segments) > 1, norm_sym.names)
        flat_prod = MTS.materialize(norm_sym)
        paths = SitePath[get(st_to_path, nm, SitePath(nm)) for nm in norm_sym.names]
        names_tup = norm_sym.names
        return MappedMeasure(
            flat_nt -> _pack_paths_nested_nt(paths, Any[getproperty(flat_nt, k) for k in names_tup]),
            flat_prod,
        )
    end
    return MTS.materialize(norm_sym)
end

"""
    normalize(post; unwrap_single = false)

The exact posterior as a probability distribution. Draws from it are `NamedTuple`s. If there's only one
variable, `unwrap_single = true` gives you its distribution directly.

```jldoctest
julia> coin = @model n begin
           p ~ Beta(2, 2)
           heads ~ Binomial(n, p)
       end;

julia> normalize(coin(10) | (heads = 7,); unwrap_single = true)
Beta(α = 9, β = 5)
```
"""
LinearAlgebra.normalize(
    post::ModelPosterior;
    unwrap_single::Bool = false,
    theories = MTS.DEFAULT_THEORY_NAMES,
) = _normalize_posterior(post; unwrap_single, theories)

function LinearAlgebra.normalize(mc::ModelClosure)
    MeasureBase.massof(mc) == 1 && return mc
    return MTS.materialize(MTS.simplify(MTS.Normalize(trace_measure_sym(mc))))
end

function _bind_model_args_raw(term, sem::ModelSemantics, mc::AbstractConditionalModel)
    av = argvals(mc)
    out = term
    for (k, v_sym) in sem.arg_vars
        if haskey(av, k)
            out = _subst_var_incl_symcall_op(out, v_sym, getproperty(av, k))
        end
    end
    return out
end

function _statespace_scan_log_evidence(post::ModelPosterior)
    sem = model_semantics(post)
    sem.has_residual && return nothing
    obs_pairs = _collect_observed_stages(sem, observations(post))
    length(obs_pairs) == 1 || return nothing
    obs_sym, y_vec = obs_pairs[1]
    y_vec isa AbstractVector || return nothing
    n = length(y_vec)
    n >= 1 || return nothing

    # Inspect raw arg-substituted trace first so discrete closures like `s -> Normal(s == 1 ? ...)`
    # are not prematurely called on symbolic `SymTerm`s (`SymTerm == 1` is `false` in Julia!).
    tr_raw = _bind_model_args_raw(sem.trace_measure, sem, post)
    flat_raw = _flatten_merge_stages(tr_raw)
    flat_raw === nothing && return nothing
    stages_raw, vars_raw = flat_raw
    length(stages_raw) == 2 || return nothing

    (x_sym, x_fac_raw), (y_sym, y_fac_raw) = stages_raw[1], stages_raw[2]
    y_sym === obs_sym || return nothing
    x_var = vars_raw[x_sym]
    x_fac = _resolve_bound_callables(x_fac_raw)
    if !(x_fac isa MTS.Scan) && !(x_fac isa MTS.Power)
        x_mat = try
            MTS.materialize(x_fac_raw)
        catch
            nothing
        end
        x_mat isa AbstractMeasure && (x_fac = MTS.tosym(x_mat))
    end

    init_sym, step_lam = if x_fac isa MTS.Scan
        s_init = getfield(x_fac, 1)
        s_kern = getfield(x_fac, 2)
        s_dom = getfield(x_fac, 3)
        (s_dom == (2:n) && s_kern isa MTS.Lambda) || return nothing
        (s_init, s_kern::MTS.Lambda)
    elseif n == 1 && x_fac isa MTS.Power && x_fac.dims == 1
        (x_fac.base, nothing)
    else
        return nothing
    end

    # Match emission `IndexedProduct(1:n, t -> emit(x[t]))` on raw stage before invoking `observation`
    y_idx = y_fac_raw isa MTS.IndexedProduct ? _resolve_bound_callables(y_fac_raw.index_set) : nothing
    (y_fac_raw isa MTS.IndexedProduct && y_idx == (1:n) &&
     y_fac_raw.kernel isa MTS.Lambda && length(y_fac_raw.kernel.vars) == 1) || return nothing
    tv = y_fac_raw.kernel.vars[1]
    emit_body_raw = y_fac_raw.kernel.body

    init_m = try
        MTS.materialize(init_sym)
    catch
        return nothing
    end

    s_var = MTS.variable(:_s_cur)
    function _subst_xt(t)
        if t isa MTS.GetIndex && t.arr === x_var && length(t.indices) == 1 && t.indices[1] === tv
            return s_var
        elseif t isa MTS.SymTerm && TI.isexpr(t)
            return _map_sym_children(_subst_xt, t)
        end
        return t
    end
    emit_s_raw = _subst_xt(emit_body_raw)
    (x_var in MTS.freevars(emit_s_raw) || tv in MTS.freevars(emit_s_raw)) && return nothing

    # Case A: Finite-state discrete Markov chain (exact sum-product forward filtering)
    supp = _finite_discrete_support(init_m)
    if supp !== nothing
        states = collect(supp)
        K = length(states)
        em_dists = [MTS.materialize(_resolve_bound_callables(MTS.substitute(emit_s_raw, s_var => sj))) for sj in states]
        log_α = Vector{Float64}(undef, K)
        for (i, si) in enumerate(states)
            log_α[i] = Float64(DensityInterface.logdensityof(init_m, si)) +
                       Float64(DensityInterface.logdensityof(em_dists[i], y_vec[1]))
        end
        if n >= 2
            step_lam !== nothing || return nothing
            pv = if length(step_lam.vars) == 2
                step_lam.vars[2]
            elseif length(step_lam.vars) == 1
                step_lam.vars[1]
            else
                return nothing
            end
            t_step_var = length(step_lam.vars) == 2 ? step_lam.vars[1] : nothing
            log_α_next = Vector{Float64}(undef, K)
            for t in 2:n
                yt = y_vec[t]
                step_t_body = t_step_var === nothing ? step_lam.body : MTS.substitute(step_lam.body, t_step_var => t)
                log_T = Matrix{Float64}(undef, K, K)
                for (i, si) in enumerate(states)
                    tr_i = MTS.materialize(_resolve_bound_callables(_subst_var_incl_symcall_op(step_t_body, pv, si)))
                    for (j, sj) in enumerate(states)
                        log_T[i, j] = Float64(DensityInterface.logdensityof(tr_i, sj))
                    end
                end
                for j in 1:K
                    acc = -Inf
                    for i in 1:K
                        acc = MeasureTheory.LogExpFunctions.logaddexp(acc, log_α[i] + log_T[i, j])
                    end
                    log_α_next[j] = acc + Float64(DensityInterface.logdensityof(em_dists[j], yt))
                end
                copyto!(log_α, log_α_next)
            end
        end
        tot = -Inf
        for v in log_α
            tot = MeasureTheory.LogExpFunctions.logaddexp(tot, v)
        end
        return tot
    end

    # Case B: 1D Linear-Gaussian state-space model (exact Kalman filter innovation log-evidence)
    emit_s = _resolve_bound_callables(emit_s_raw)
    if init_m isa MeasureTheory.Normal && y_vec isa AbstractVector{<:Real} &&
       emit_s isa MTS.Dist && emit_s.ctor === MeasureTheory.Normal
        yv_tmp = MTS.variable(:_y_tmp)
        gd_em = _parse_affine_gaussian_stages(Tuple{MTS.Variable,Any}[(s_var, MTS.tosym(MeasureTheory.Normal(0.0, 1.0))), (yv_tmp, emit_s)])
        gd_em === nothing && return nothing
        c_o = gd_em.μ[2]
        b = gd_em.Σ[2, 1]
        r2 = gd_em.Σ[2, 2] - b * b
        r2 > 0 || return nothing

        a, c_t, q2 = 0.0, 0.0, 0.0
        if n >= 2
            step_lam !== nothing || return nothing
            pv = if length(step_lam.vars) == 2
                !(step_lam.vars[1] in MTS.freevars(step_lam.body)) || return nothing
                step_lam.vars[2]
            elseif length(step_lam.vars) == 1
                step_lam.vars[1]
            else
                return nothing
            end
            gd_tr = _parse_affine_gaussian_stages(Tuple{MTS.Variable,Any}[(pv, MTS.tosym(MeasureTheory.Normal(0.0, 1.0))), (yv_tmp, _resolve_bound_callables(step_lam.body))])
            gd_tr === nothing && return nothing
            c_t = gd_tr.μ[2]
            a = gd_tr.Σ[2, 1]
            q2 = gd_tr.Σ[2, 2] - a * a
            q2 >= 0 || return nothing
        end

        ip = MeasureBase.paramsof(init_m)
        m_pred = Float64(get(ip, :μ, 0.0))
        P_pred = Float64(get(ip, :σ, 1.0))^2
        ll = 0.0
        for t in 1:n
            yt = Float64(y_vec[t])
            S_t = b * b * P_pred + r2
            innov = yt - (b * m_pred + c_o)
            ll += -0.5 * (log(2π) + log(S_t) + (innov * innov) / S_t)
            K_t = (P_pred * b) / S_t
            m_filt = m_pred + K_t * innov
            P_filt = (1.0 - K_t * b) * P_pred
            if t < n
                m_pred = a * m_filt + c_t
                P_pred = a * a * P_filt + q2
            end
        end
        return ll
    end

    return nothing
end

"""
    log_evidence(post)

The log probability of the data under a model, averaged over the unobserved variables. Differences
between models are log Bayes factors.

```jldoctest
julia> coin = @model (a, b) begin
           p ~ Beta(a, b)
           heads ~ Binomial(10, p)
       end;

julia> round(log_evidence(coin(2, 2) | (heads = 7,)); digits = 3)
-2.19
```
"""
function log_evidence(post::ModelPosterior; theories = MTS.DEFAULT_THEORY_NAMES)
    ss_ev = _statespace_scan_log_evidence(post)
    ss_ev !== nothing && return ss_ev
    unnorm = try
        MTS.simplify(trace_measure_sym(post); theories)
    catch
        nothing
    end
    if unnorm !== nothing
        le_sym = MTS.simplify(MTS.LogMass(unnorm); theories)
        if !(le_sym isa MTS.LogMass || le_sym isa MTS.Mass)
            return MTS.materialize(le_sym)
        end
    end
    gp = _gaussian_dag_posterior(post)
    gp !== nothing && return gp.log_ev
    return MeasureBase.UnknownMass()
end

function log_evidence(μ::AbstractMeasure; kwargs...)
    ms = Static.dynamic(MeasureBase.massof(μ))
    ms isa MeasureBase.AbstractUnknownMass && return ms
    return log(Float64(ms))
end

function MeasureBase.massof(mc::ModelClosure)
    sem = model_semantics(mc)
    sem.has_residual && return MeasureBase.UnknownMass()
    tr = _bind_model_args(sem.trace_measure, sem, mc)
    m_sym = MTS.simplify(MTS.Mass(tr))
    m_sym isa MTS.Mass && return MeasureBase.UnknownMass()
    return MTS.materialize(m_sym)
end

function MeasureBase.massof(post::ModelPosterior)
    sem = model_semantics(post)
    sem.has_residual && return MeasureBase.UnknownMass()
    le = log_evidence(post)
    le isa MeasureBase.AbstractUnknownMass && return le
    return exp(le)
end

"""
    normalize_and_mass(post; unwrap_single = false)

Split a posterior into a probability distribution and the probability of the data, as
`(normalize(post), massof(post))`.
"""
function normalize_and_mass(
    post::ModelPosterior;
    unwrap_single::Bool = false,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    return (LinearAlgebra.normalize(post; unwrap_single, theories), MeasureBase.massof(post))
end

export ExecutionContext, query_plan, trace_measure, return_measure, marginal
export log_evidence

###############################################################################
# Closure-free Julia `Expr` emitter from `MeasureTheory.Symbolic` expressions

function _can_emit_symbolic_julia(t, var_exprs::Dict{MTS.Variable,Any})::Bool
    if t isa MTS.Variable
        return haskey(var_exprs, t)
    elseif t isa Number || t isa Bool || t isa Symbol || t isa GlobalRef
        return true
    elseif t isa MTS.SymCall
        (t.op isa Function || t.op isa Type || t.op isa GlobalRef || t.op isa Colon) || return false
        return all(a -> _can_emit_symbolic_julia(a, var_exprs), t.args)
    elseif t isa MTS.GetField
        return _can_emit_symbolic_julia(t.obj, var_exprs)
    elseif t isa MTS.GetIndex
        return _can_emit_symbolic_julia(t.arr, var_exprs) &&
               all(i -> _can_emit_symbolic_julia(i, var_exprs), t.indices)
    elseif t isa MTS.TupleTerm
        return all(e -> _can_emit_symbolic_julia(e, var_exprs), t.elems)
    elseif t isa MTS.NamedTupleTerm
        return all(v -> _can_emit_symbolic_julia(v, var_exprs), t.vals)
    elseif t isa MTS.IfTerm
        return _can_emit_symbolic_julia(t.cond, var_exprs) &&
               _can_emit_symbolic_julia(t.then_branch, var_exprs) &&
               _can_emit_symbolic_julia(t.else_branch, var_exprs)
    elseif t isa MTS.Apply
        reduced = MTS.beta_reduce(t)
        reduced === t && return false
        return _can_emit_symbolic_julia(reduced, var_exprs)
    elseif t isa MTS.Dist
        return all(kw -> _can_emit_symbolic_julia(kw.val, var_exprs), t.kwargs) &&
               all(a -> _can_emit_symbolic_julia(a, var_exprs), t.args)
    elseif t isa MTS.Power
        return _can_emit_symbolic_julia(t.base, var_exprs) &&
               _can_emit_symbolic_julia(t.dims, var_exprs)
    elseif t isa MTS.Product || t isa MTS.NamedProduct
        return all(f -> _can_emit_symbolic_julia(f, var_exprs), t.factors)
    elseif t isa MTS.DiracTerm
        return _can_emit_symbolic_julia(t.atom, var_exprs)
    elseif t isa MTS.LebesgueTerm || t isa MTS.CountingTerm
        return true
    elseif t isa MTS.LogDensity
        return _can_emit_symbolic_julia(t.measure, var_exprs) &&
               _can_emit_symbolic_julia(t.point, var_exprs)
    elseif t isa MTS.LogDensityRel
        return _can_emit_symbolic_julia(t.target, var_exprs) &&
               _can_emit_symbolic_julia(t.base, var_exprs) &&
               _can_emit_symbolic_julia(t.point, var_exprs)
    end
    return false
end

function emit_symbolic_julia_expr(raw_t, var_exprs::Dict{MTS.Variable,Any})
    t = MTS.beta_reduce(raw_t)
    if t isa MTS.Variable
        return var_exprs[t]
    elseif t isa GlobalRef
        return t
    elseif !(t isa MTS.SymTerm)
        return _quote_expr_value(t)
    elseif t isa MTS.SymCall
        op_ex = t.op isa GlobalRef ? t.op : _quote_expr_value(t.op)
        return Expr(:call, op_ex, Any[emit_symbolic_julia_expr(a, var_exprs) for a in t.args]...)
    elseif t isa MTS.GetField
        return :($Base.getproperty($(emit_symbolic_julia_expr(t.obj, var_exprs)), $(QuoteNode(t.field))))
    elseif t isa MTS.GetIndex
        return Expr(
            :call,
            GlobalRef(Base, :getindex),
            emit_symbolic_julia_expr(t.arr, var_exprs),
            Any[emit_symbolic_julia_expr(i, var_exprs) for i in t.indices]...,
        )
    elseif t isa MTS.TupleTerm
        return Expr(:tuple, Any[emit_symbolic_julia_expr(e, var_exprs) for e in t.elems]...)
    elseif t isa MTS.NamedTupleTerm
        v_tup = Expr(:tuple, Any[emit_symbolic_julia_expr(v, var_exprs) for v in t.vals]...)
        return :(NamedTuple{$(t.names)}($v_tup))
    elseif t isa MTS.IfTerm
        return Expr(
            :if,
            emit_symbolic_julia_expr(t.cond, var_exprs),
            emit_symbolic_julia_expr(t.then_branch, var_exprs),
            emit_symbolic_julia_expr(t.else_branch, var_exprs),
        )
    elseif t isa MTS.Dist
        pos_exs = Any[emit_symbolic_julia_expr(a, var_exprs) for a in t.args]
        if isempty(t.kwargs)
            return Expr(:call, t.ctor, pos_exs...)
        else
            kw_exs = Any[Expr(:kw, kw.key, emit_symbolic_julia_expr(kw.val, var_exprs)) for kw in t.kwargs]
            return Expr(:call, t.ctor, Expr(:parameters, kw_exs...), pos_exs...)
        end
    elseif t isa MTS.Power
        return :($MeasureBase.powermeasure($(emit_symbolic_julia_expr(t.base, var_exprs)), $(emit_symbolic_julia_expr(t.dims, var_exprs))))
    elseif t isa MTS.Product
        f_tup = Expr(:tuple, Any[emit_symbolic_julia_expr(f, var_exprs) for f in t.factors]...)
        return :($MeasureBase.productmeasure($f_tup))
    elseif t isa MTS.NamedProduct
        f_tup = Expr(:tuple, Any[emit_symbolic_julia_expr(f, var_exprs) for f in t.factors]...)
        return :($MeasureBase.productmeasure(NamedTuple{$(t.names)}($f_tup)))
    elseif t isa MTS.DiracTerm
        return :($MeasureBase.Dirac($(emit_symbolic_julia_expr(t.atom, var_exprs))))
    elseif t isa MTS.LebesgueTerm
        return :($MeasureBase.Lebesgue($(_quote_expr_value(t.domain))))
    elseif t isa MTS.CountingTerm
        return t.domain === MeasureBase.ℤ ? :($MeasureBase.CountingBase()) : :($MeasureBase.Counting($(_quote_expr_value(t.domain))))
    elseif t isa MTS.LogDensity
        return :($DensityInterface.logdensityof($(emit_symbolic_julia_expr(t.measure, var_exprs)), $(emit_symbolic_julia_expr(t.point, var_exprs))))
    elseif t isa MTS.LogDensityRel
        return :($MeasureBase.logdensity_rel($(emit_symbolic_julia_expr(t.target, var_exprs)), $(emit_symbolic_julia_expr(t.base, var_exprs)), $(emit_symbolic_julia_expr(t.point, var_exprs))))
    end
    error("Cannot emit symbolic term $(typeof(t)) to Julia Expr")
end

###############################################################################
# Macro-time MeasureTheory link canonicalization on `L1Model` (`Bernoulli(logistic(η))`
# -> `Bernoulli(logitp = η)`, `Normal(μ, exp(s))` -> `Normal(μ = μ, logσ = s)`, etc.)

const _LINK_OPPORTUNITY_NAMES = Set{Symbol}((:exp, :logistic, :inv, :/, :sqrt))

function _may_have_link_opportunity(ex::L1Expr)::Bool
    if ex isa L1Call
        _global_callee_name(ex.fn) in _LINK_OPPORTUNITY_NAMES && return true
        return _may_have_link_opportunity(ex.fn) || any(_may_have_link_opportunity, ex.args)
    elseif ex isa L1KwCall || ex isa L1Measure
        _global_callee_name(ex.fn) in _LINK_OPPORTUNITY_NAMES && return true
        return _may_have_link_opportunity(ex.fn) ||
               any(kv -> _may_have_link_opportunity(kv.second), ex.kwargs) ||
               any(_may_have_link_opportunity, ex.args)
    elseif ex isa L1Tuple
        return any(_may_have_link_opportunity, ex.args)
    elseif ex isa L1Lambda
        return _may_have_link_opportunity(ex.body)
    elseif ex isa L1BlockExpr
        return _may_have_link_opportunity(ex.result)
    end
    return false
end

function _sym_to_l1_expr(t, rev_vars::Dict{MTS.Variable,L1Expr}, mod::Module)::Union{L1Expr,Nothing}
    if t isa MTS.Variable
        return get(rev_vars, t, nothing)
    elseif !(t isa MTS.SymTerm)
        return L1Lit(t)
    elseif t isa MTS.SymCall
        fn_l1 = if t.op isa GlobalRef
            L1Global(t.op)
        elseif t.op isa Function || t.op isa Type || t.op isa Colon
            L1Lit(t.op)
        else
            return nothing
        end
        arg_l1s = L1Expr[]
        for a in t.args
            al = _sym_to_l1_expr(a, rev_vars, mod)
            al === nothing && return nothing
            push!(arg_l1s, al)
        end
        return L1Call(fn_l1, arg_l1s)
    elseif t isa MTS.GetIndex
        arr_l1 = _sym_to_l1_expr(t.arr, rev_vars, mod)
        arr_l1 === nothing && return nothing
        idx_l1s = L1Expr[arr_l1]
        for i in t.indices
            il = _sym_to_l1_expr(i, rev_vars, mod)
            il === nothing && return nothing
            push!(idx_l1s, il)
        end
        return L1Call(L1Global(GlobalRef(Base, :getindex)), idx_l1s)
    elseif t isa MTS.GetField
        obj_l1 = _sym_to_l1_expr(t.obj, rev_vars, mod)
        obj_l1 === nothing && return nothing
        return L1Call(L1Global(GlobalRef(Base, :getproperty)), L1Expr[obj_l1, L1Lit(t.field)])
    elseif t isa MTS.TupleTerm
        el_l1s = L1Expr[]
        for e in t.elems
            el = _sym_to_l1_expr(e, rev_vars, mod)
            el === nothing && return nothing
            push!(el_l1s, el)
        end
        return L1Tuple(el_l1s)
    elseif t isa MTS.IfTerm
        c_l1 = _sym_to_l1_expr(t.cond, rev_vars, mod)
        t_l1 = _sym_to_l1_expr(t.then_branch, rev_vars, mod)
        e_l1 = _sym_to_l1_expr(t.else_branch, rev_vars, mod)
        (c_l1 === nothing || t_l1 === nothing || e_l1 === nothing) && return nothing
        return L1Call(L1Global(GlobalRef(Tilde, :_l1_if_expr_)), L1Expr[c_l1, t_l1, e_l1])
    elseif t isa MTS.Dist
        t.ctor isa Type || return nothing
        cname = nameof(t.ctor)
        fn_l1 = isdefined(MeasureTheory, cname) && getfield(MeasureTheory, cname) === t.ctor ?
                L1Global(GlobalRef(MeasureTheory, cname)) : L1Lit(t.ctor)
        kws_l1 = Pair{Symbol,L1Expr}[]
        for kw in t.kwargs
            vl = _sym_to_l1_expr(kw.val, rev_vars, mod)
            vl === nothing && return nothing
            push!(kws_l1, kw.key => vl)
        end
        pos_l1 = L1Expr[]
        for a in t.args
            al = _sym_to_l1_expr(a, rev_vars, mod)
            al === nothing && return nothing
            push!(pos_l1, al)
        end
        return L1Measure(:leaf_call, fn_l1, kws_l1, pos_l1)
    elseif t isa MTS.Power
        b_l1 = _sym_to_l1_expr(t.base, rev_vars, mod)
        d_l1 = _sym_to_l1_expr(t.dims, rev_vars, mod)
        (b_l1 === nothing || d_l1 === nothing) && return nothing
        return L1Measure(:power, L1Global(GlobalRef(Base, :^)), Pair{Symbol,L1Expr}[], L1Expr[b_l1, d_l1])
    end
    return nothing
end

function _try_canonicalize_site_measure(meas::L1Expr, ir::L1Model)::L1Expr
    _may_have_link_opportunity(meas) || return meas
    # Handle `For(...) do i ... end` by canonicalizing the inner lambda body too!
    if meas isa L1Measure && meas.head === :for && !isempty(meas.args) && meas.args[1] isa L1Lambda
        lam = meas.args[1]::L1Lambda
        new_body = _try_canonicalize_site_measure(lam.body, ir)
        new_body == lam.body && return meas
        # Also rebuild fallback_rgf? Note: if `For` is emitted via `fallback_rgf`, `fallback_rgf` must match `new_body`!
        # So for `L1Lambda` inside `For`, only rewrite direct non-lambda sites here; `For` sites lower transparently in `ModelSemantics`!
        return meas
    end
    # Never cross an `L1Lambda` boundary (keeps `fallback_rgf` 100% consistent)
    _contains_l1_lambda(meas) && return meas

    ctx = LoweringContext(ir)
    rev_vars = Dict{MTS.Variable,L1Expr}()
    for bid in free_bindings(meas)
        v = math_var!(ctx, bid)
        ctx.env[bid] = v
        rev_vars[v] = L1Var(bid)
    end
    sym_m = try
        lower_l1_measure(meas, ctx)
    catch
        return meas
    end
    opt_m = try
        MTS.densityplan(sym_m; theories = (:algebra, :statistical))
    catch
        return meas
    end
    opt_m == sym_m && return meas
    lifted = _sym_to_l1_expr(opt_m, rev_vars, ir.mod)
    return lifted === nothing ? meas : lifted
end

function _contains_l1_lambda(ex::L1Expr)::Bool
    ex isa L1Lambda && return true
    if ex isa L1Call
        return _contains_l1_lambda(ex.fn) || any(_contains_l1_lambda, ex.args)
    elseif ex isa L1KwCall || ex isa L1Measure
        return _contains_l1_lambda(ex.fn) ||
               any(kv -> _contains_l1_lambda(kv.second), ex.kwargs) ||
               any(_contains_l1_lambda, ex.args)
    elseif ex isa L1Tuple
        return any(_contains_l1_lambda, ex.args)
    elseif ex isa L1ShortCircuit
        return _contains_l1_lambda(ex.lhs) || _contains_l1_lambda(ex.rhs)
    elseif ex isa L1BlockExpr
        return any(_stmt_contains_l1_lambda, ex.block.stmts) || _contains_l1_lambda(ex.result)
    end
    return false
end

function _stmt_contains_l1_lambda(s::L1Stmt)::Bool
    if s isa L1Assign
        return _contains_l1_lambda(s.rhs)
    elseif s isa L1Site
        return _contains_l1_lambda(s.measure)
    elseif s isa L1ExprStmt
        return _contains_l1_lambda(s.expr)
    end
    return true
end

function canonicalize_l1_measures(ir::L1Model)::L1Model
    changed = Ref(false)
    function walk_block(blk::L1Block)::L1Block
        out = Vector{L1Stmt}(undef, length(blk.stmts))
        for (i, s) in enumerate(blk.stmts)
            if s isa L1Site
                new_m = _try_canonicalize_site_measure(s.measure, ir)
                if new_m != s.measure
                    changed[] = true
                    out[i] = L1Site(s.path, s.target, s.optic, new_m, s.src)
                else
                    out[i] = s
                end
            elseif s isa L1For
                out[i] = L1For(s.ivar, s.state_var, s.domain, walk_block(s.body), s.inbounds, s.src)
            elseif s isa L1While
                out[i] = L1While(s.cond, walk_block(s.body), s.src)
            elseif s isa L1If
                out[i] = L1If(s.cond, walk_block(s.then_body), walk_block(s.else_body), s.src)
            else
                out[i] = s
            end
        end
        return L1Block(out)
    end
    new_body = walk_block(ir.body)
    changed[] || return ir
    return L1Model(
        ir.mod,
        copy(ir.args),
        copy(ir.sites),
        copy(ir.site_targets),
        copy(ir.bindings),
        new_body,
        ir.has_return,
    )
end
