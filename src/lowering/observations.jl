# Top-level semantic lowering (`L1Model` -> `ModelSemantics`), observation
# conditioning (`ModelPosterior` -> `MeasureTheory.Symbolic` queries), and
# symbolic relative log-density (`LogDensityRel`).

function _alloc_stage_sym!(used::Set{Symbol}, path::SitePath)::Symbol
    if length(path.segments) == 1 && !(path.segments[1] in used)
        s = path.segments[1]
        push!(used, s)
        return s
    end
    base = Symbol(join(path.segments, "__"))
    if !(base in used)
        push!(used, base)
        return base
    end
    k = 2
    while true
        cand = Symbol(base, "_", k)
        if !(cand in used)
            push!(used, cand)
            return cand
        end
        k += 1
    end
end

function _stage_sym_of(sem::ModelSemantics, path::SitePath)::Union{Symbol,Nothing}
    lam = get(sem.site_maps, path, nothing)
    if lam isa MTS.Lambda && lam.body isa MTS.GetField
        return (lam.body::MTS.GetField).field
    end
    return nothing
end

function _build_nested_trace_term(
    paths::Vector{SitePath},
    site_maps::Dict{SitePath,MTS.Lambda},
    trace_var::MTS.Variable,
)
    if all(p -> length(p.segments) == 1, paths)
        top_names = Tuple(p.segments[1] for p in paths)
        return MTS.NamedTupleTerm(top_names, Any[MTS.symfield(trace_var, k) for k in top_names])
    end

    function build_level(sub_paths::Vector{Tuple{SitePath,Tuple{Vararg{Symbol}}}})
        order = Symbol[]
        groups = Dict{Symbol,Vector{Tuple{SitePath,Tuple{Vararg{Symbol}}}}}()
        leaves = Dict{Symbol,SitePath}()
        for (orig_p, segs) in sub_paths
            head = segs[1]
            if !(head in order)
                push!(order, head)
            end
            if length(segs) == 1
                leaves[head] = orig_p
            else
                push!(get!(Vector{Tuple{SitePath,Tuple{Vararg{Symbol}}}}, groups, head), (orig_p, segs[2:end]))
            end
        end
        vals = Any[]
        for k in order
            if haskey(leaves, k)
                lam = site_maps[leaves[k]]
                st_sym = (lam.body::MTS.GetField).field
                push!(vals, MTS.symfield(trace_var, st_sym))
            else
                push!(vals, build_level(groups[k]))
            end
        end
        return MTS.NamedTupleTerm(Tuple(order), vals)
    end

    return build_level(Tuple{SitePath,Tuple{Vararg{Symbol}}}[(p, p.segments) for p in paths])
end

"""
    lower_model_semantics(ir::L1Model) -> ModelSemantics

Lower a Level-1 `L1Model` into a [`ModelSemantics`](@ref) separating the symbolic
`trace_measure`, `return_map`, and `site_maps`. Imperative constructs outside the
algebraic measure fragment (`while`, mutating `setindex!`, non-factorizable loops)
are preserved in `residual_stmts` (`has_residual = true`).
"""
function lower_model_semantics(ir::L1Model; in_generated::Bool = false)::ModelSemantics
    ctx = LoweringContext(ir; in_generated)
    used_stage_syms = ctx.used_stage_syms
    ret_expr = nothing
    saw_return = false

    for (idx, st) in enumerate(ir.body.stmts)
        if st isa L1Inbounds || st isa L1TypeDecl
            continue
        elseif st isa L1Assign
            if ctx.pending_init_site[] !== nothing
                push!(ctx.residual_stmts, st)
                continue
            end
            try
                ctx.env[st.lhs] = lower_l1_expr(st.rhs, ctx)
            catch
                push!(ctx.residual_stmts, st)
            end
        elseif st isa L1Site
            if st.optic isa L1IdentityOptic && ctx.pending_init_site[] === nothing
                sym_d = lower_l1_measure(st.measure, ctx)
                stage_sym = _alloc_stage_sym!(used_stage_syms, st.path)
                push!(ctx.stages, stage_sym => sym_d)
                push!(ctx.site_order, st.path)
                proj = MTS.symfield(ctx.trace_var, stage_sym)
                ctx.site_maps[st.path] = MTS.Lambda(ctx.trace_var, proj)
                ctx.env[st.target] = proj
            elseif st.optic isa L1IndexOptic &&
                   length((st.optic::L1IndexOptic).indices) == 1 &&
                   (st.optic::L1IndexOptic).indices[1] == L1Lit(1) &&
                   ctx.pending_init_site[] === nothing
                # Candidate `y[1] ~ init_dist` preceding an autoregressive `for i in 2:n` loop
                sym_init = lower_l1_measure(st.measure, ctx)
                ctx.pending_init_site[] = (
                    target = st.target,
                    path = st.path,
                    init = sym_init,
                    stmt = st,
                )
            else
                if ctx.pending_init_site[] !== nothing
                    push!(ctx.residual_stmts, ctx.pending_init_site[].stmt)
                    ctx.pending_init_site[] = nothing
                end
                push!(ctx.residual_stmts, st)
            end
        elseif st isa L1For
            if !_try_lower_for_stmt!(st, ctx)
                if ctx.pending_init_site[] !== nothing
                    push!(ctx.residual_stmts, ctx.pending_init_site[].stmt)
                    ctx.pending_init_site[] = nothing
                end
                push!(ctx.residual_stmts, st)
            end
        elseif st isa L1Return
            # Only pure tail `return` has a single deterministic `return_map`
            if idx == length(ir.body.stmts) && ctx.pending_init_site[] === nothing
                try
                    ret_expr = lower_l1_expr(st.val, ctx)
                    saw_return = true
                catch
                    push!(ctx.residual_stmts, st)
                end
            else
                push!(ctx.residual_stmts, st)
            end
        else
            if ctx.pending_init_site[] !== nothing
                push!(ctx.residual_stmts, ctx.pending_init_site[].stmt)
                ctx.pending_init_site[] = nothing
            end
            push!(ctx.residual_stmts, st)
        end
    end

    if ctx.pending_init_site[] !== nothing
        push!(ctx.residual_stmts, ctx.pending_init_site[].stmt)
        ctx.pending_init_site[] = nothing
    end

    trace_m = _combine_trace_stages(ctx.stages, ctx.trace_var)

    default_ret = if saw_return
        ret_expr
    else
        _build_nested_trace_term(ctx.site_order, ctx.site_maps, ctx.trace_var)
    end
    ret_map = MTS.Lambda(ctx.trace_var, default_ret)

    return ModelSemantics(
        trace_m,
        ret_map,
        copy(ctx.site_maps),
        copy(ctx.arg_vars),
        copy(ctx.site_order),
        !isempty(ctx.residual_stmts),
        copy(ctx.residual_stmts),
    )
end

"""
    model_semantics(m::AbstractModel) -> ModelSemantics
    model_semantics(mc::AbstractConditionalModel) -> ModelSemantics

Return the [`ModelSemantics`](@ref) of a Tilde `Model`, `ModelClosure`, or `ModelPosterior`
(after inlining any statically concrete non-recursive submodels on `mc`).
"""
model_semantics(m::AbstractModel) = lower_model_semantics(model_ir(m)::L1Model)

function model_semantics(mc::AbstractConditionalModel)
    m = model(mc)
    root_id = typeof(m).parameters[3]::UInt64
    ir1 = model_ir(m)::L1Model
    ir_inlined = inline_submodels(ir1, argvalstype(mc), obstype(mc), NamedTuple{(),Tuple{}}; root_id)
    return lower_model_semantics(ir_inlined)
end

export model_semantics

const _NON_KERNEL_STAGE_FNS = Set{Any}([
    Base.getindex, Base.getproperty, Core.getfield, Base.tuple, Core.tuple,
    Core.apply_type, Core.NamedTuple, Core.typeassert,
    Base.zeros, Base.ones, Base.view, Base.sum,
    MeasureTheory.LinearAlgebra.dot,
    MeasureTheory.LogExpFunctions.logistic,
    MeasureTheory.LogExpFunctions.log1pexp,
    MeasureTheory.SpecialFunctions.loggamma,
    MeasureTheory.SpecialFunctions.logbeta,
])

function _try_invoke_bound_callable(fn, args::Vector{Any})
    if fn isa Model
        sm = _symbolic_model_call_measure(fn, Pair{Symbol,Any}[], args)
        sm !== nothing && return sm
    elseif fn isa Function && !(fn in _PURE_FOLDABLE_FNS) && !(fn in _NON_KERNEL_STAGE_FNS) &&
           any(a -> a isa MTS.SymTerm, args)
        try
            res = fn(args...)
            if res isa ModelClosure
                return _collapse_multi_stage_return(return_measure_sym(res))
            elseif res isa AbstractMeasure || res isa MTS.SymTerm
                return MTS.tosym(res)
            end
        catch
        end
    end
    return nothing
end

function _resolve_bound_callables(t)
    if t isa ModelClosure
        return _collapse_multi_stage_return(return_measure_sym(t))
    elseif t isa AbstractMeasure
        return MTS.tosym(t)
    elseif !(t isa MTS.SymTerm)
        return t
    elseif t isa MTS.Lambda
        return MTS.Lambda(t.vars, _resolve_bound_callables(t.body))
    elseif t isa MTS.GetField
        obj = _resolve_bound_callables(t.obj)
        obj isa NamedTuple && haskey(obj, t.field) && return _resolve_bound_callables(getproperty(obj, t.field))
        if obj isa MTS.NamedTupleTerm
            pos = findfirst(==(t.field), obj.names)
            pos !== nothing && return _resolve_bound_callables(obj.vals[pos])
        end
        return MTS.GetField(obj, t.field)
    elseif t isa MTS.Apply
        fn = _resolve_bound_callables(t.fn)
        args = Any[_resolve_bound_callables(a) for a in t.args]
        if fn isa MTS.Lambda
            return _resolve_bound_callables(MTS.beta_reduce(MTS.Apply(fn, args)))
        end
        invoked = _try_invoke_bound_callable(fn, args)
        invoked !== nothing && return invoked
        return MTS.Apply(fn, args)
    elseif t isa MTS.SymCall
        if t.op === Tilde.argvals && length(t.args) == 1 && t.args[1] isa AbstractConditionalModel
            return argvals(t.args[1])
        end
        op = _resolve_bound_callables(t.op)
        args = Any[_resolve_bound_callables(a) for a in t.args]
        if (op === Base.getproperty || op === Core.getfield) && length(args) == 2 && args[2] isa Symbol
            args[1] isa NamedTuple && haskey(args[1], args[2]) &&
                return _resolve_bound_callables(getproperty(args[1], args[2]))
            args[1] isa MTS.SymTerm && return _resolve_bound_callables(MTS.GetField(args[1], args[2]))
        elseif op === Tilde.argvals && length(args) == 1 && args[1] isa AbstractConditionalModel
            return argvals(args[1])
        elseif op isa MTS.Lambda
            return _resolve_bound_callables(MTS.beta_reduce(MTS.Apply(op, args)))
        end
        invoked = _try_invoke_bound_callable(op, args)
        invoked !== nothing && return invoked
        if !any(a -> a isa MTS.SymTerm, args) && op in _PURE_FOLDABLE_FNS
            return op(args...)
        end
        return MTS.SymCall(op, args)
    elseif t isa MTS.Dist
        kws = MTS.KwArg[MTS.KwArg(kw.key, _resolve_bound_callables(kw.val)) for kw in t.kwargs]
        pos = Any[_resolve_bound_callables(a) for a in t.args]
        return MTS.Dist(t.ctor, kws, pos)
    elseif t isa MTS.NamedProduct
        return MTS.NamedProduct(t.names, Any[_resolve_bound_callables(f) for f in t.factors])
    elseif t isa MTS.Product
        return MTS.Product(Any[_resolve_bound_callables(f) for f in t.factors])
    elseif t isa MTS.Power
        return MTS.Power(_resolve_bound_callables(t.base), _resolve_bound_callables(t.dims))
    elseif t isa MTS.IndexedProduct
        return MTS.IndexedProduct(_resolve_bound_callables(t.index_set), _resolve_bound_callables(t.kernel))
    elseif t isa MTS.Joint
        return MTS.Joint(_resolve_bound_callables(t.base), _resolve_bound_callables(t.kernel), t.combinator)
    elseif t isa MTS.SymBind
        return MTS.SymBind(_resolve_bound_callables(t.base), _resolve_bound_callables(t.kernel))
    elseif t isa MTS.SymPushforward
        return MTS.SymPushforward(_resolve_bound_callables(t.map), _resolve_bound_callables(t.base))
    elseif t isa MTS.LogWeight
        return MTS.LogWeight(_resolve_bound_callables(t.logpotential), _resolve_bound_callables(t.base))
    elseif t isa MTS.Weight
        return MTS.Weight(_resolve_bound_callables(t.potential), _resolve_bound_callables(t.base))
    elseif t isa MTS.Scale
        return MTS.Scale(_resolve_bound_callables(t.factor), _resolve_bound_callables(t.base))
    elseif t isa MTS.Superpose
        return MTS.Superpose(Any[_resolve_bound_callables(c) for c in t.components])
    elseif t isa MTS.RestrictTerm
        return MTS.RestrictTerm(_resolve_bound_callables(t.predicate), _resolve_bound_callables(t.base))
    elseif t isa MTS.DiracTerm
        return MTS.DiracTerm(_resolve_bound_callables(t.atom))
    elseif t isa MTS.HalfTerm
        return MTS.HalfTerm(_resolve_bound_callables(t.base))
    elseif t isa MTS.IfTerm
        c = _resolve_bound_callables(t.cond)
        c === true && return _resolve_bound_callables(t.then_branch)
        c === false && return _resolve_bound_callables(t.else_branch)
        return MTS.IfTerm(
            c,
            _resolve_bound_callables(t.then_branch),
            _resolve_bound_callables(t.else_branch),
        )
    elseif t isa MTS.TupleTerm
        return MTS.TupleTerm(Any[_resolve_bound_callables(e) for e in t.elems])
    elseif t isa MTS.NamedTupleTerm
        return MTS.NamedTupleTerm(t.names, Any[_resolve_bound_callables(v) for v in t.vals])
    elseif t isa MTS.GetIndex
        return MTS.GetIndex(_resolve_bound_callables(t.arr), Any[_resolve_bound_callables(i) for i in t.indices])
    end
    return t
end

function _subst_var_incl_symcall_op(t, target::MTS.Variable, val)
    t === target && return val
    if !(t isa MTS.SymTerm)
        return t
    elseif t isa MTS.Lambda
        target in t.vars && return t
        return MTS.Lambda(t.vars, _subst_var_incl_symcall_op(t.body, target, val))
    elseif t isa MTS.SymCall
        new_op = _subst_var_incl_symcall_op(t.op, target, val)
        new_args = Any[_subst_var_incl_symcall_op(a, target, val) for a in t.args]
        return MTS.SymCall(new_op, new_args)
    elseif t isa MTS.Apply
        new_fn = _subst_var_incl_symcall_op(t.fn, target, val)
        new_args = Any[_subst_var_incl_symcall_op(a, target, val) for a in t.args]
        return MTS.Apply(new_fn, new_args)
    end
    return _map_sym_children(c -> _subst_var_incl_symcall_op(c, target, val), t)
end

# Substitute concrete argument values from `argvals(mc)` into a symbolic term
function _bind_model_args(term, sem::ModelSemantics, mc::AbstractConditionalModel)
    av = argvals(mc)
    out = term
    for (k, v_sym) in sem.arg_vars
        if haskey(av, k)
            val = getproperty(av, k)
            out = _subst_var_incl_symcall_op(out, v_sym, val)
        end
    end
    return _resolve_bound_callables(out)
end

function _collect_observed_stages(sem::ModelSemantics, obs::NamedTuple)::Vector{Pair{Symbol,Any}}
    out = Pair{Symbol,Any}[]
    site_set = Set{SitePath}(sem.site_order)
    function walk_obs(nt::NamedTuple, prefix::Tuple{Vararg{Symbol}})
        for k in keys(nt)
            v = getproperty(nt, k)
            cur_p = SitePath((prefix..., k))
            if cur_p in site_set
                st_sym = _stage_sym_of(sem, cur_p)
                st_sym !== nothing && push!(out, st_sym => v)
            elseif v isa NamedTuple
                walk_obs(v, cur_p.segments)
            end
        end
    end
    walk_obs(obs, ())
    return out
end

"""
    trace_measure_sym(mc::ModelClosure)
    trace_measure_sym(post::ModelPosterior)

Return the `MeasureTheory.Symbolic` measure expression denoting the full execution
trace of `mc` (or the unnormalized conditioned posterior measure of `post`).
"""
function trace_measure_sym(mc::ModelClosure)
    sem = model_semantics(mc)
    sem.has_residual &&
        throw(ArgumentError("Model contains residual imperative control flow and cannot be represented purely as a symbolic trace measure"))
    return _bind_model_args(sem.trace_measure, sem, mc)
end

function trace_measure_sym(post::ModelPosterior)
    sem = model_semantics(post)
    sem.has_residual &&
        throw(ArgumentError("Model contains residual imperative control flow and cannot be represented purely as a symbolic posterior measure"))
    μ = _bind_model_args(sem.trace_measure, sem, post)
    obs_pairs = _collect_observed_stages(sem, observations(post))
    isempty(obs_pairs) && return μ
    if length(obs_pairs) == 1
        k, v = obs_pairs[1]
        return MTS.Conditioned(μ, k, v)
    else
        obs_keys = Tuple(kv.first for kv in obs_pairs)
        obs_nt = NamedTuple{obs_keys}(Tuple(kv.second for kv in obs_pairs))
        # Try conditioning on the tuple of observed site names directly (matches multi-obs `Joint`),
        # else fold sequentially across observed keys.
        if μ isa MTS.Joint && μ.combinator === :merge && μ.kernel isa MTS.Lambda &&
           μ.kernel.body isa MTS.NamedProduct && (μ.kernel.body::MTS.NamedProduct).names == obs_keys
            return MTS.Conditioned(μ, obs_keys, obs_nt)
        end
        acc = μ
        for (k, v) in obs_pairs
            acc = MTS.Conditioned(acc, k, v)
        end
        return acc
    end
end

"""
    return_measure_sym(mc::ModelClosure)

Return the `MeasureTheory.Symbolic` expression `SymPushforward(return_map, trace_measure)`
denoting the distribution of `mc`'s return value.
"""
function return_measure_sym(mc::ModelClosure)
    sem = model_semantics(mc)
    sem.has_residual &&
        throw(ArgumentError("Model contains residual imperative control flow and cannot be represented purely as a symbolic return measure"))
    tr_m = _bind_model_args(sem.trace_measure, sem, mc)
    ret_f = _bind_model_args(sem.return_map, sem, mc)
    return MTS.SymPushforward(ret_f, tr_m)
end

"""
    symbolic_logdensity_rel(μ::AbstractConditionalModel, ν::AbstractConditionalModel, pt = MTS.variable(:tr))

Construct and symbolically simplify the relative log-density (`LogDensityRel`) of
Tilde model/posterior `μ` with respect to `ν` at trace point `pt`, canceling shared
priors and shared hierarchical prefixes via `MeasureTheory.Symbolic.densityplan`.
"""
function symbolic_logdensity_rel(
    μ::AbstractConditionalModel,
    ν::AbstractConditionalModel,
    pt = MTS.variable(:tr),
)
    t_μ = MTS.simplify(trace_measure_sym(μ))
    t_ν = MTS.simplify(trace_measure_sym(ν))
    return MTS.densityplan(MTS.LogDensityRel(t_μ, t_ν, MTS.tosym(pt)))
end

export trace_measure_sym, return_measure_sym, symbolic_logdensity_rel
