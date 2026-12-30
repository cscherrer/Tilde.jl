# Recognition and lowering of structured imperative `for` loops into
# `MeasureTheory.Symbolic.IndexedProduct` (independent loops, Slice A) and
# `MeasureTheory.Symbolic.Scan` (first-order autoregressive Markov loops).

# Check whether every explicit read of `arr_id` in `ex` has the exact form `arr[ivar - 1]`.
function _all_array_reads_are_prev_index(ex::L1Expr, arr_id::BindingId, ivar_id::BindingId)::Bool
    if ex isa L1Var
        return ex.id != arr_id
    elseif ex isa L1Global || ex isa L1Lit
        return true
    elseif ex isa L1Call
        if _global_callee_name(ex.fn) === :getindex &&
           length(ex.args) == 2 && ex.args[1] == L1Var(arr_id)
            idx_ex = ex.args[2]
            is_prev = idx_ex isa L1Call &&
                      _global_callee_name(idx_ex.fn) === :- &&
                      length(idx_ex.args) == 2 &&
                      idx_ex.args[1] == L1Var(ivar_id) &&
                      idx_ex.args[2] == L1Lit(1)
            return is_prev
        end
        return _all_array_reads_are_prev_index(ex.fn, arr_id, ivar_id) &&
               all(a -> _all_array_reads_are_prev_index(a, arr_id, ivar_id), ex.args)
    elseif ex isa L1KwCall || ex isa L1Measure
        return _all_array_reads_are_prev_index(ex.fn, arr_id, ivar_id) &&
               all(kv -> _all_array_reads_are_prev_index(kv.second, arr_id, ivar_id), ex.kwargs) &&
               all(a -> _all_array_reads_are_prev_index(a, arr_id, ivar_id), ex.args)
    elseif ex isa L1Tuple
        return all(a -> _all_array_reads_are_prev_index(a, arr_id, ivar_id), ex.args)
    elseif ex isa L1ShortCircuit
        return _all_array_reads_are_prev_index(ex.lhs, arr_id, ivar_id) &&
               _all_array_reads_are_prev_index(ex.rhs, arr_id, ivar_id)
    elseif ex isa L1Lambda
        return all(c -> _all_array_reads_are_prev_index(c, arr_id, ivar_id), ex.captures)
    elseif ex isa L1BlockExpr
        for st in ex.block.stmts
            st isa L1Assign || return false
            _all_array_reads_are_prev_index(st.rhs, arr_id, ivar_id) || return false
        end
        return _all_array_reads_are_prev_index(ex.result, arr_id, ivar_id)
    end
    return false
end

# Replace `arr[ivar - 1]` with `L1Var(prev_bid)` throughout `ex`.
function _subst_prev_index_read(
    ex::L1Expr,
    arr_id::BindingId,
    ivar_id::BindingId,
    prev_bid::BindingId,
)::L1Expr
    if ex isa L1Call
        if _global_callee_name(ex.fn) === :getindex &&
           length(ex.args) == 2 && ex.args[1] == L1Var(arr_id)
            return L1Var(prev_bid)
        end
        return L1Call(
            _subst_prev_index_read(ex.fn, arr_id, ivar_id, prev_bid),
            L1Expr[_subst_prev_index_read(a, arr_id, ivar_id, prev_bid) for a in ex.args],
        )
    elseif ex isa L1KwCall
        return L1KwCall(
            _subst_prev_index_read(ex.fn, arr_id, ivar_id, prev_bid),
            Pair{Symbol,L1Expr}[k => _subst_prev_index_read(v, arr_id, ivar_id, prev_bid) for (k, v) in ex.kwargs],
            L1Expr[_subst_prev_index_read(a, arr_id, ivar_id, prev_bid) for a in ex.args],
        )
    elseif ex isa L1Measure
        return L1Measure(
            ex.head,
            _subst_prev_index_read(ex.fn, arr_id, ivar_id, prev_bid),
            Pair{Symbol,L1Expr}[k => _subst_prev_index_read(v, arr_id, ivar_id, prev_bid) for (k, v) in ex.kwargs],
            L1Expr[_subst_prev_index_read(a, arr_id, ivar_id, prev_bid) for a in ex.args],
        )
    elseif ex isa L1Tuple
        return L1Tuple(L1Expr[_subst_prev_index_read(a, arr_id, ivar_id, prev_bid) for a in ex.args])
    elseif ex isa L1ShortCircuit
        return L1ShortCircuit(
            ex.op,
            _subst_prev_index_read(ex.lhs, arr_id, ivar_id, prev_bid),
            _subst_prev_index_read(ex.rhs, arr_id, ivar_id, prev_bid),
        )
    elseif ex isa L1BlockExpr
        new_stmts = L1Stmt[
            st isa L1Assign ? L1Assign(st.lhs, _subst_prev_index_read(st.rhs, arr_id, ivar_id, prev_bid), st.src) : st
            for st in ex.block.stmts
        ]
        return L1BlockExpr(L1Block(new_stmts), _subst_prev_index_read(ex.result, arr_id, ivar_id, prev_bid))
    end
    return ex
end

function _is_range_starting_at_2(dom)
    if dom isa AbstractRange
        return first(dom) == 2 && step(dom) == 1
    elseif dom isa MTS.SymCall && dom.op === Colon() && length(dom.args) == 2
        return dom.args[1] == 2
    end
    return false
end

# Recognize a pure site-free deterministic additive accumulation loop:
# `for j in J; <pure local temps>; acc = acc ± term(j); end`
# where `acc` is an already-initialized local binding not belong to `outer_protected`
# and `acc` is not read inside `term(j)`!
function _try_lower_pure_sum_for!(
    s::L1For,
    ctx::LoweringContext,
    outer_protected::Set{BindingId} = Set{BindingId}(),
)::Bool
    local_temps = Set{BindingId}()
    acc_id = nothing
    acc_sign = 0
    term_ex = nothing

    for st in s.body.stmts
        if st isa L1Inbounds || st isa L1TypeDecl
            continue
        elseif st isa L1Assign
            if !(st.lhs in local_temps) && haskey(ctx.env, st.lhs) && !(st.lhs in outer_protected)
                # Candidate accumulator update `acc = acc + term` or `acc = term + acc` or `acc = acc - term`
                acc_id === nothing || return false
                st.rhs isa L1Call && length(st.rhs.args) == 2 || return false
                op_nm = _global_callee_name(st.rhs.fn)
                a1, a2 = st.rhs.args[1], st.rhs.args[2]
                if op_nm === :+ && a1 == L1Var(st.lhs)
                    acc_id, acc_sign, term_ex = st.lhs, 1, a2
                elseif op_nm === :+ && a2 == L1Var(st.lhs)
                    acc_id, acc_sign, term_ex = st.lhs, 1, a1
                elseif op_nm === :- && a1 == L1Var(st.lhs)
                    acc_id, acc_sign, term_ex = st.lhs, -1, a2
                else
                    return false
                end
            elseif !haskey(ctx.env, st.lhs)
                acc_id === nothing || return false
                push!(local_temps, st.lhs)
            else
                return false
            end
        else
            return false
        end
    end
    acc_id === nothing && return false

    # Ensure `acc_id` is never read in any local temp or inside `term_ex`!
    term_reads = Set{BindingId}()
    for st in s.body.stmts
        if st isa L1Assign && st.lhs in local_temps
            _collect_free_bindings_expr!(term_reads, st.rhs)
        end
    end
    _collect_free_bindings_expr!(term_reads, term_ex::L1Expr)
    (acc_id in term_reads) && return false

    sym_dom = _canonicalize_index_domain(lower_l1_expr(s.domain, ctx))
    j_var = MTS.variable(_clean_binding_name(ctx.bindings, s.ivar))
    sub_env = copy(ctx.env)
    sub_env[s.ivar] = j_var
    sub_ctx = _child_lowering_ctx(ctx, sub_env)
    for st in s.body.stmts
        if st isa L1Assign && st.lhs in local_temps
            sub_ctx.env[st.lhs] = lower_l1_expr(st.rhs, sub_ctx)
        end
    end
    sym_term = lower_l1_expr(term_ex::L1Expr, sub_ctx)
    sum_node = MTS.Sum(sym_dom, MTS.Lambda(j_var, sym_term))
    ctx.env[acc_id] = acc_sign == 1 ? (ctx.env[acc_id] + sum_node) : (ctx.env[acc_id] - sum_node)
    return true
end

function _try_lower_for_stmt!(s::L1For, ctx::LoweringContext)::Bool
    # First check if `s` itself is a pure site-free additive accumulation loop!
    _try_lower_pure_sum_for!(s, ctx) && return true

    # Inspect loop body: allow pure local `L1Assign`s, pure inner accumulation `L1For`s, `L1Inbounds`, `L1TypeDecl`, and `L1Site`s.
    outer_protected = Set{BindingId}(keys(ctx.env))
    local_assigns = L1Assign[]
    inner_fors = L1For[]
    loop_sites = L1Site[]
    local_defined = Set{BindingId}()
    for st in s.body.stmts
        if st isa L1Inbounds || st isa L1TypeDecl
            continue
        elseif st isa L1Assign
            # Must not mutate/rebind an already-bound outer variable!
            (st.lhs in outer_protected) && return false
            push!(local_defined, st.lhs)
            push!(local_assigns, st)
        elseif st isa L1For
            push!(inner_fors, st)
        elseif st isa L1Site
            push!(loop_sites, st)
        else
            return false
        end
    end
    isempty(loop_sites) && return false

    # Pattern A (Autoregressive `Scan`): preceded by `y[1] ~ init_dist`, followed by
    # `for i in 2:n; y[i] ~ f(i, y[i - 1]); end`
    pend = ctx.pending_init_site[]
    if pend !== nothing && length(loop_sites) == 1 && isempty(inner_fors)
        st_only = loop_sites[1]
        sym_dom = _canonicalize_index_domain(lower_l1_expr(s.domain, ctx))
        if st_only.target == pend.target &&
           st_only.optic isa L1IndexOptic &&
           length((st_only.optic::L1IndexOptic).indices) == 1 &&
           (st_only.optic::L1IndexOptic).indices[1] == L1Var(s.ivar) &&
           _is_range_starting_at_2(sym_dom) &&
           all(a -> _all_array_reads_are_prev_index(a.rhs, pend.target, s.ivar), local_assigns) &&
           _all_array_reads_are_prev_index(st_only.measure, pend.target, s.ivar)
            ctx.pending_init_site[] = nothing
            i_var = MTS.variable(_clean_binding_name(ctx.bindings, s.ivar))
            prev_var = MTS.variable(Symbol(pend.path.segments[end], :_prev))
            prev_bid = BindingId(-999_001)

            sub_env = copy(ctx.env)
            sub_env[s.ivar] = i_var
            sub_env[prev_bid] = prev_var
            sub_ctx = _child_lowering_ctx(ctx, sub_env)

            for st in s.body.stmts
                if st isa L1Assign
                    rewritten = _subst_prev_index_read(st.rhs, pend.target, s.ivar, prev_bid)
                    sub_ctx.env[st.lhs] = lower_l1_expr(rewritten, sub_ctx)
                elseif st isa L1Site
                    rewritten_m = _subst_prev_index_read(st.measure, pend.target, s.ivar, prev_bid)
                    step_sym = lower_l1_measure(rewritten_m, sub_ctx)
                    scan_term = MTS.Scan(pend.init, MTS.Lambda((i_var, prev_var), step_sym), sym_dom)
                    stage_sym = _alloc_stage_sym!(ctx.used_stage_syms, pend.path)
                    push!(ctx.stages, stage_sym => scan_term)
                    push!(ctx.site_order, st.path)
                    proj = MTS.symfield(ctx.trace_var, stage_sym)
                    ctx.site_maps[st.path] = MTS.Lambda(ctx.trace_var, proj)
                    ctx.env[pend.target] = proj
                end
            end
            return true
        end
    end

    # If an unrelated pending partial indexed site was open, flush it as residual
    if pend !== nothing
        return false
    end

    # Pattern B (Independent `IndexedProduct` loop, Slice A):
    # Every site writes `arr[ivar] ~ d(ivar)`, `arr` is never read in `s.body`,
    # targets are pairwise distinct and have no prior partial site writes.
    explicit_reads = _collect_explicit_reads!(Set{BindingId}(), s.body)
    seen_targets = Set{BindingId}()
    for st in loop_sites
        (st.optic isa L1IndexOptic &&
         length((st.optic::L1IndexOptic).indices) == 1 &&
         (st.optic::L1IndexOptic).indices[1] == L1Var(s.ivar)) || return false
        st.target in explicit_reads && return false
        st.target in seen_targets && return false
        st.path in ctx.site_order && return false
        push!(seen_targets, st.target)
    end

    sym_dom = _canonicalize_index_domain(lower_l1_expr(s.domain, ctx))
    i_var = MTS.variable(_clean_binding_name(ctx.bindings, s.ivar))
    sub_env = copy(ctx.env)
    sub_env[s.ivar] = i_var
    sub_ctx = _child_lowering_ctx(ctx, sub_env)
    protected_in_outer = union(outer_protected, Set{BindingId}([s.ivar]))

    new_stages = Pair{SitePath,Any}[]
    new_targets = Pair{BindingId,SitePath}[]

    for st in s.body.stmts
        if st isa L1Assign
            sub_ctx.env[st.lhs] = lower_l1_expr(st.rhs, sub_ctx)
        elseif st isa L1For
            _try_lower_pure_sum_for!(st, sub_ctx, protected_in_outer) || return false
        elseif st isa L1Site
            sym_d = lower_l1_measure(st.measure, sub_ctx)
            ip = MTS.IndexedProduct(sym_dom, MTS.Lambda(i_var, sym_d))
            push!(new_stages, st.path => ip)
            push!(new_targets, st.target => st.path)
        end
    end

    for (pth, ip) in new_stages
        stage_sym = _alloc_stage_sym!(ctx.used_stage_syms, pth)
        push!(ctx.stages, stage_sym => ip)
        push!(ctx.site_order, pth)
        proj = MTS.symfield(ctx.trace_var, stage_sym)
        ctx.site_maps[pth] = MTS.Lambda(ctx.trace_var, proj)
    end
    for (tgt, pth) in new_targets
        ctx.env[tgt] = ctx.site_maps[pth].body
    end
    return true
end
