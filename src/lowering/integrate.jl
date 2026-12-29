# Query-directed extraction, trace-vs-return execution planning, concrete
# MeasureBase integration (`return_measure`, `marginal_measure`, `posterior_measure`,
# `normalized_posterior`, `LinearAlgebra.normalize`, `log_evidence`, `massof`,
# `normalize_and_mass`), link canonicalization on `L1Model`, and closure-free
# staged Julia code emission from `MeasureTheory.Symbolic` expressions.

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

"""
    query_plan(mc_or_post::AbstractConditionalModel, ectx::ExecutionContext = ExecutionContext())

Extract a `MeasureTheory.Symbolic` mathematical plan for `mc_or_post` respecting
`ectx.required_sites`, `ectx.query_kind`, and `ectx.collapse`.
"""
function query_plan(mc::ModelClosure, ectx::ExecutionContext = ExecutionContext())
    if ectx.query_kind === :return_value
        can_collapse = ectx.collapse && ectx.required_sites === :none
        return MTS.samplingplan(return_measure_sym(mc); collapse = can_collapse, theories = ectx.theories)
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

"""
    return_measure(mc::ModelClosure; collapse::Bool = true, theories = MTS.DEFAULT_THEORY_NAMES)

Return a concrete `MeasureBase.AbstractMeasure` denoting the distribution of `mc`'s
return value (`Pushforward(return_map, trace_measure)`). When `collapse = true`
(default), unobserved intermediate latent variables are analytically marginalized
where `MeasureTheory.Symbolic` discovers a closed form (while preserving total mass!).
"""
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
    return MTS.materialize(plan)
end

"""
    marginal_measure(mc::ModelClosure, site::Symbol; indices = nothing, theories = MTS.DEFAULT_THEORY_NAMES)

Return the concrete marginal `MeasureBase.AbstractMeasure` of `site` (optionally
projected onto finite `indices`, e.g. `(1, 3)`) under `mc`.
"""
function marginal_measure(
    mc::ModelClosure,
    site::Symbol;
    indices = nothing,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    m_sym = MTS.simplify(MTS.Marginal(trace_measure_sym(mc), site); theories)
    if indices !== nothing
        m_sym = MTS.simplify(MTS.Marginal(m_sym, indices); theories)
    end
    return MTS.materialize(m_sym)
end

"""
    posterior_measure(post::ModelPosterior; unwrap_single::Bool = false, theories = MTS.DEFAULT_THEORY_NAMES)

Return the exact **unnormalized** posterior `MeasureBase.AbstractMeasure` of `post`,
preserving the marginal-likelihood evidence factor (`massof(posterior_measure(post))`
equals the marginal evidence!).
"""
function posterior_measure(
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

"""
    normalized_posterior(post::ModelPosterior; unwrap_single::Bool = false, theories = MTS.DEFAULT_THEORY_NAMES)

Return the normalized posterior probability measure of `post` (`NamedTuple`-valued by
default so `rand(normalized_posterior(post))` returns a Tilde latent `NamedTuple`,
or unwrapped scalar/array measure when `unwrap_single = true`).
"""
function normalized_posterior(
    post::ModelPosterior;
    unwrap_single::Bool = false,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    unnorm = MTS.simplify(trace_measure_sym(post); theories)
    norm_sym = MTS.simplify(MTS.Normalize(unnorm); theories)
    if unwrap_single && norm_sym isa MTS.NamedProduct && length(norm_sym.names) == 1
        norm_sym = norm_sym.factors[1]
    end
    return MTS.materialize(norm_sym)
end

LinearAlgebra.normalize(post::ModelPosterior) = normalized_posterior(post)

"""
    log_evidence(post::ModelPosterior; theories = MTS.DEFAULT_THEORY_NAMES)

Compute the exact symbolic log marginal likelihood (log evidence) of `post` when
discoverable by `MeasureTheory.Symbolic`.
"""
function log_evidence(post::ModelPosterior; theories = MTS.DEFAULT_THEORY_NAMES)
    unnorm = MTS.simplify(trace_measure_sym(post); theories)
    le_sym = MTS.simplify(MTS.LogMass(unnorm); theories)
    (le_sym isa MTS.LogMass || le_sym isa MTS.Mass) && return MeasureBase.UnknownMass()
    return MTS.materialize(le_sym)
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
    normalize_and_mass(post::ModelPosterior; unwrap_single::Bool = false, theories = MTS.DEFAULT_THEORY_NAMES)

Factor `post` into `(normalized_posterior(post; unwrap_single), massof(post))`,
separating posterior shape from accumulated marginal-likelihood evidence.
"""
function normalize_and_mass(
    post::ModelPosterior;
    unwrap_single::Bool = false,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    return (normalized_posterior(post; unwrap_single, theories), MeasureBase.massof(post))
end

export ExecutionContext, query_plan, return_measure, marginal_measure
export posterior_measure, normalized_posterior, log_evidence, normalize_and_mass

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
