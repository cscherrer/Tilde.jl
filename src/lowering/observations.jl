# Top-level semantic lowering (`L1Model` -> `ModelSemantics`), observation
# conditioning (`ModelPosterior` -> `MeasureTheory.Symbolic` queries), and
# symbolic relative log-density (`LogDensityRel`).

"""
    lower_model_semantics(ir::L1Model) -> ModelSemantics

Lower a Level-1 `L1Model` into a [`ModelSemantics`](@ref) separating the symbolic
`trace_measure`, `return_map`, and `site_maps`. Imperative constructs outside the
algebraic measure fragment (`while`, mutating `setindex!`, non-factorizable loops)
are preserved in `residual_stmts` (`has_residual = true`).
"""
function lower_model_semantics(ir::L1Model; in_generated::Bool = false)::ModelSemantics
    ctx = LoweringContext(ir; in_generated)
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
            if st.optic isa L1IdentityOptic && length(st.path.segments) == 1 && ctx.pending_init_site[] === nothing
                sym_d = lower_l1_measure(st.measure, ctx)
                site_sym = st.path.segments[1]
                push!(ctx.stages, site_sym => sym_d)
                push!(ctx.site_order, st.path)
                proj = _trace_field_expr(ctx.trace_var, st.path)
                ctx.site_maps[st.path] = MTS.Lambda(ctx.trace_var, proj)
                ctx.env[st.target] = proj
            elseif st.optic isa L1IndexOptic &&
                   length((st.optic::L1IndexOptic).indices) == 1 &&
                   (st.optic::L1IndexOptic).indices[1] == L1Lit(1) &&
                   length(st.path.segments) == 1 &&
                   ctx.pending_init_site[] === nothing
                # Candidate `y[1] ~ init_dist` preceding an autoregressive `for i in 2:n` loop
                sym_init = lower_l1_measure(st.measure, ctx)
                ctx.pending_init_site[] = (
                    target = st.target,
                    sym = st.path.segments[1],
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
        top_names = Tuple(p.segments[1] for p in ctx.site_order if length(p.segments) == 1)
        MTS.NamedTupleTerm(top_names, Any[MTS.symfield(ctx.trace_var, k) for k in top_names])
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

# Substitute concrete argument values from `argvals(mc)` into a symbolic term
function _bind_model_args(term, sem::ModelSemantics, mc::AbstractConditionalModel)
    av = argvals(mc)
    out = term
    for (k, v_sym) in sem.arg_vars
        if haskey(av, k)
            out = MTS.substitute(out, v_sym => getproperty(av, k))
        end
    end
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
    obs = observations(post)
    obs_keys = keys(obs)
    isempty(obs_keys) && return μ
    if length(obs_keys) == 1
        k = obs_keys[1]
        return MTS.Conditioned(μ, k, getproperty(obs, k))
    else
        # Try conditioning on the tuple of observed site names directly (matches multi-obs `Joint`),
        # else fold sequentially across observed keys.
        if μ isa MTS.Joint && μ.combinator === :merge && μ.kernel isa MTS.Lambda &&
           μ.kernel.body isa MTS.NamedProduct && (μ.kernel.body::MTS.NamedProduct).names == obs_keys
            return MTS.Conditioned(μ, obs_keys, obs)
        end
        acc = μ
        for k in obs_keys
            acc = MTS.Conditioned(acc, k, getproperty(obs, k))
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
