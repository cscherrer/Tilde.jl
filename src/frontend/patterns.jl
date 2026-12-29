# Shared structural matchers and `Expr` reconstruction on `LoweredSyntax` / `JNode`.
# Used by closure lifting (`src/codegen/closures.jl`) and Level 1 IR construction
# (`src/ir/level1.jl`). No `Base.JuliaLowering` types appear here.

is_binding(n::JNode) = n.head === :bindingid
is_binding(n::JNode, bid::BindingId) = n.head === :bindingid && n.val == bid
is_core(n::JNode, name::Symbol) = n.head === :core && n.val === name
is_top(n::JNode, name::Symbol) = n.head === :top && n.val === name
is_val(n::JNode, @nospecialize(v)) = n.head === :value && n.val === v

function is_global_binding(n::JNode, bindings::Dict{BindingId,BindingMeta}, mod::Module, name::Symbol)
    n.head === :bindingid || return false
    bm = get(bindings, n.val::BindingId, nothing)
    return bm !== nothing && bm.kind === :global && bm.mod === mod && bm.name === name
end

# Match the `~` marker calls inserted on `st2` by `src/frontend/lowering.jl`.
# Returns `(kind, site_sym, lhs_arg, optic_arg, rhs_node)` or `nothing`, where
# `kind` is `:plain`, `:optic`, or `:dynamic`.
function match_site_rhs(rhs::JNode)
    rhs.head === :call && !isempty(rhs.children) || return nothing
    callee = rhs.children[1]
    callee.head === :value || return nothing
    tag = callee.val
    if tag === _SITE_MARKER && length(rhs.children) == 3
        v = rhs.children[2].val
        v isa Val || return nothing
        sym = typeof(v).parameters[1]::Symbol
        return (:plain, sym, nothing, nothing, rhs.children[3])
    elseif tag === _OPTIC_SITE_MARKER && length(rhs.children) == 5
        v = rhs.children[2].val
        v isa Val || return nothing
        sym = typeof(v).parameters[1]::Symbol
        return (:optic, sym, rhs.children[3], rhs.children[4], rhs.children[5])
    elseif tag === _DYNAMIC_SITE_MARKER && length(rhs.children) == 5
        v = rhs.children[2].val
        v isa Val || return nothing
        sym = typeof(v).parameters[1]::Symbol
        return (:dynamic, sym, rhs.children[3], rhs.children[4], rhs.children[5])
    end
    return nothing
end

function match_site_assign(node::JNode)
    node.head === :(=) && length(node.children) == 2 || return nothing
    lhs, rhs = node.children[1], node.children[2]
    lhs.head === :bindingid || return nothing
    m = match_site_rhs(rhs)
    m === nothing && return nothing
    kind, sym, lhs_arg, optic_arg, measure_node = m
    return (lhs.val::BindingId, kind, sym, optic_arg, measure_node)
end

# Match JuliaLowering's canonical `for` loop desugaring:
#   [symbolicblock :loop-exit
#     [block ...
#       [= #coll domain]
#       [= #iter (top.iterate #coll)]
#       [if (top.not_int (core.=== #iter core.nothing))
#         [_do_while
#           [block
#             [symbolicblock :loop-cont
#               [block [local #ivar]... [block [= #tmp #iter] [= #ivar (core.getfield #tmp 1)] [= #state (core.getfield #tmp 2)]] body_block]]
#             [= #iter (top.iterate #coll #state)]]
#           cond]]]]
# Returns `(; exit_label, cont_label, ivar, state_var, domain, body)` or `nothing`.
function match_lowered_for_loop(node::JNode)
    node.head === :symbolicblock && length(node.children) == 2 || return nothing
    lbl_exit = node.children[1]
    lbl_exit.head === :symboliclabel || return nothing
    outer_blk = node.children[2]
    outer_blk.head === :block || return nothing

    # Strip trivial leading `nothing` blocks
    stmts = JNode[s for s in outer_blk.children if !_is_noop_node(s)]
    length(stmts) == 3 || return nothing

    s_coll, s_iter, s_if = stmts[1], stmts[2], stmts[3]
    (s_coll.head === :(=) && length(s_coll.children) == 2 && is_binding(s_coll.children[1])) || return nothing
    coll_id = s_coll.children[1].val::BindingId
    domain_node = s_coll.children[2]

    (s_iter.head === :(=) && length(s_iter.children) == 2 && is_binding(s_iter.children[1])) || return nothing
    iter_id = s_iter.children[1].val::BindingId
    iter_call = s_iter.children[2]
    (iter_call.head === :call && length(iter_call.children) == 2 &&
     is_top(iter_call.children[1], :iterate) && is_binding(iter_call.children[2], coll_id)) || return nothing

    (s_if.head === :if && length(s_if.children) == 2) || return nothing
    dw = s_if.children[2]
    (dw.head === :_do_while && length(dw.children) == 2) || return nothing
    dw_blk = dw.children[1]
    dw_blk.head === :block && length(dw_blk.children) == 2 || return nothing

    cont_sb = dw_blk.children[1]
    (cont_sb.head === :symbolicblock && length(cont_sb.children) == 2 &&
     cont_sb.children[1].head === :symboliclabel) || return nothing
    cont_label = cont_sb.children[1].val::Symbol

    step_assign = dw_blk.children[2]
    (step_assign.head === :(=) && length(step_assign.children) == 2 &&
     is_binding(step_assign.children[1], iter_id)) || return nothing
    step_call = step_assign.children[2]
    (step_call.head === :call && length(step_call.children) == 3 &&
     is_top(step_call.children[1], :iterate) && is_binding(step_call.children[2], coll_id) &&
     is_binding(step_call.children[3])) || return nothing
    state_id = step_call.children[3].val::BindingId

    # Inside `cont_sb.children[2]`, locate the unpacking block (`#ivar = getfield(#tmp, 1); #state = getfield(#tmp, 2)`)
    # and the user body block. Note: tuple-destructured loop variables `for (a, b) in xs`
    # unpack into an internal `#ivar` first and then destructure `#ivar` inside `body_block`,
    # which works seamlessly!
    inner_res = _extract_for_iter_body(cont_sb.children[2], iter_id, state_id)
    inner_res === nothing && return nothing
    ivar_id, body_nodes = inner_res

    return (;
        exit_label = lbl_exit.val::Symbol,
        cont_label,
        ivar = ivar_id,
        state_var = state_id,
        iter_var = iter_id,
        coll_var = coll_id,
        domain = domain_node,
        body = JNode(:block, nothing, body_nodes, cont_sb.src),
    )
end

function _is_noop_node(n::JNode)
    n.head in (:nothing, :tombstone) && return true
    n.head === :core && n.val === :nothing && return true
    n.head === :value && n.val === nothing && return true
    if n.head === :block
        return all(_is_noop_node, n.children)
    end
    return false
end

function _match_iter_unpack_block(blk::JNode, iter_id::BindingId, state_id::BindingId)
    blk.head === :block && length(blk.children) == 3 || return nothing
    a1, a2, a3 = blk.children[1], blk.children[2], blk.children[3]
    (a1.head === :(=) && is_binding(a1.children[1]) && is_binding(a1.children[2], iter_id)) || return nothing
    tmp_id = a1.children[1].val::BindingId
    (a2.head === :(=) && is_binding(a2.children[1]) &&
     _is_getfield_idx(a2.children[2], tmp_id, 1)) || return nothing
    ivar_id = a2.children[1].val::BindingId
    (a3.head === :(=) && is_binding(a3.children[1], state_id) &&
     _is_getfield_idx(a3.children[2], tmp_id, 2)) || return nothing
    return ivar_id
end

function _is_getfield_idx(n::JNode, obj_id::BindingId, idx::Int)
    n.head === :call && length(n.children) == 3 || return false
    return is_core(n.children[1], :getfield) &&
           is_binding(n.children[2], obj_id) &&
           is_val(n.children[3], idx)
end

function _extract_for_iter_body(blk::JNode, iter_id::BindingId, state_id::BindingId)
    blk.head === :block || return nothing
    # Flatten one level of nested wrapper block after `[local #j]`
    flat = JNode[]
    for c in blk.children
        c.head === :local && continue
        _is_noop_node(c) && continue
        push!(flat, c)
    end
    if length(flat) == 1 && flat[1].head === :block
        return _extract_for_iter_body(flat[1], iter_id, state_id)
    end
    isempty(flat) && return nothing
    ivar_id = _match_iter_unpack_block(flat[1], iter_id, state_id)
    ivar_id === nothing && return nothing
    return (ivar_id, flat[2:end])
end

# Match JuliaLowering's canonical `while` loop desugaring:
#   [symbolicblock :loop-exit
#     [_while cond
#       [symbolicblock :loop-cont body_block]]]
function match_lowered_while_loop(node::JNode)
    node.head === :symbolicblock && length(node.children) == 2 || return nothing
    lbl_exit = node.children[1]
    lbl_exit.head === :symboliclabel || return nothing
    w = node.children[2]
    (w.head === :_while && length(w.children) == 2) || return nothing
    cond_node = w.children[1]
    cont_sb = w.children[2]
    (cont_sb.head === :symbolicblock && length(cont_sb.children) == 2 &&
     cont_sb.children[1].head === :symboliclabel) || return nothing
    return (;
        exit_label = lbl_exit.val::Symbol,
        cont_label = cont_sb.children[1].val::Symbol,
        cond = cond_node,
        body = cont_sb.children[2],
    )
end

# Match `[= #kw_ssa (NamedTuple{(:k1,:k2)}((v1, v2)))]` followed immediately by
# `[call core.kwcall #kw_ssa fn pos...]`.
# Returns `(; fn, kwargs = Pair{Symbol,JNode}[...], args = JNode[...])` or `nothing`.
function match_kw_container_assign(stmt::JNode, bindings::Dict{BindingId,BindingMeta})
    stmt.head === :(=) && length(stmt.children) == 2 || return nothing
    lhs, rhs = stmt.children[1], stmt.children[2]
    lhs.head === :bindingid || return nothing
    bid = lhs.val::BindingId
    bm = get(bindings, bid, nothing)
    (bm !== nothing && bm.is_ssa) || return nothing
    nt = match_namedtuple_ctor(rhs)
    nt === nothing && return nothing
    return (bid, nt)
end

function match_namedtuple_ctor(rhs::JNode)
    rhs.head === :call && length(rhs.children) == 2 || return nothing
    ty_call, val_call = rhs.children[1], rhs.children[2]
    (ty_call.head === :call && length(ty_call.children) == 3 &&
     is_core(ty_call.children[1], :apply_type) &&
     is_core(ty_call.children[2], :NamedTuple)) || return nothing
    names_tup = ty_call.children[3]
    (names_tup.head === :call && !isempty(names_tup.children) &&
     is_core(names_tup.children[1], :tuple)) || return nothing
    (val_call.head === :call && !isempty(val_call.children) &&
     is_core(val_call.children[1], :tuple)) || return nothing
    names = Symbol[]
    for c in @view names_tup.children[2:end]
        c.head === :symbol || return nothing
        push!(names, c.val::Symbol)
    end
    vals = val_call.children[2:end]
    length(names) == length(vals) || return nothing
    return Pair{Symbol,JNode}[names[i] => vals[i] for i in eachindex(names)]
end

function match_kwcall_pair(s1::JNode, s2::JNode, bindings::Dict{BindingId,BindingMeta})
    m1 = match_kw_container_assign(s1, bindings)
    m1 === nothing && return nothing
    kw_id, kws = m1
    (s2.head === :call && length(s2.children) >= 3 &&
     is_core(s2.children[1], :kwcall) && is_binding(s2.children[2], kw_id)) || return nothing
    fn = s2.children[3]
    pos = s2.children[4:end]
    return (; fn, kwargs = kws, args = pos)
end

###############################################################################
# Hygienic `BindingId -> Symbol` assignment and `JNode -> Expr` reconstruction

function allocate_local_symbols(
    root::JNode,
    bindings::Dict{BindingId,BindingMeta},
    priority_ids::Vector{BindingId} = BindingId[],
)::Dict{BindingId,Symbol}
    sym_map = Dict{BindingId,Symbol}()
    used = Set{Symbol}(RUNMODEL_RESERVED)

    function assign!(bid::BindingId)
        haskey(sym_map, bid) && return
        bm = get(bindings, bid, nothing)
        (bm === nothing || bm.kind === :global) && return
        raw = bm.name
        base = if raw === Symbol("") || startswith(String(raw), "#")
            Symbol("_tmp_", bid.id)
        else
            raw
        end
        chosen = if !(base in used) && !bm.is_ssa && !bm.is_internal
            base
        else
            cand = Symbol(base, "_", bid.id)
            while cand in used
                cand = Symbol(cand, "_")
            end
            cand
        end
        push!(used, chosen)
        sym_map[bid] = chosen
    end

    # Reserve priority bindings (arguments + top-level `~` site targets) first so
    # they always keep their exact user-visible names.
    for bid in priority_ids
        assign!(bid)
    end

    site_ids = BindingId[]
    function find_sites!(n::JNode)
        n.head === :lambda && return
        sm = match_site_assign(n)
        sm !== nothing && push!(site_ids, sm[1])
        for c in n.children
            find_sites!(c)
        end
    end
    for c in root.children
        find_sites!(c)
    end
    for bid in site_ids
        assign!(bid)
    end

    function walk_all!(n::JNode)
        if n.head === :bindingid
            assign!(n.val::BindingId)
        end
        if n.head !== :lambda
            for c in n.children
                walk_all!(c)
            end
        end
    end
    for c in root.children
        walk_all!(c)
    end
    return sym_map
end

struct LoopLabels
    exit_label::Union{Nothing,Symbol}
    cont_label::Union{Nothing,Symbol}
    custom_labels::Dict{Symbol,Symbol}
end

LoopLabels() = LoopLabels(nothing, nothing, Dict{Symbol,Symbol}())

function _quote_expr_value(@nospecialize(v))
    (v isa Symbol || v isa Expr || v isa QuoteNode || v isa LineNumberNode) && return QuoteNode(v)
    return v
end

# Reconstruct a `x[i]` / `x.a` surface LHS expression from the lowered read expression
# `optic_node` in `_OPTIC_SITE_MARKER` (for `#_TILDE_BODIES` display/P1 compatibility).
function reconstruct_optic_lhs_expr(
    base_id::BindingId,
    optic_node::JNode,
    bindings::Dict{BindingId,BindingMeta},
    sym_map::Dict{BindingId,Symbol},
    loops::LoopLabels,
)
    # Unwrap `[block [= #tmp #base] [call top.getindex #tmp idx...]]`
    alias_map = Dict{BindingId,BindingId}(base_id => base_id)
    cur = optic_node
    while cur.head === :block && !isempty(cur.children)
        for s in @view cur.children[1:(end - 1)]
            if s.head === :(=) && length(s.children) == 2 &&
               is_binding(s.children[1]) && is_binding(s.children[2])
                src_id = s.children[2].val::BindingId
                if haskey(alias_map, src_id)
                    alias_map[s.children[1].val::BindingId] = alias_map[src_id]
                end
            end
        end
        cur = cur.children[end]
    end

    function subst_alias(n::JNode)
        if n.head === :bindingid
            bid = n.val::BindingId
            haskey(alias_map, bid) && return JNode(:bindingid, alias_map[bid], JNode[], n.src)
        end
        isempty(n.children) && return n
        return JNode(n.head, n.val, JNode[subst_alias(c) for c in n.children], n.src)
    end

    function build_lhs(n::JNode)
        if n.head === :bindingid && haskey(alias_map, n.val::BindingId)
            return sym_map[base_id]
        elseif n.head === :call && length(n.children) >= 3 && is_top(n.children[1], :getindex)
            obj_ex = build_lhs(n.children[2])
            idxs = Any[
                jnode_to_expr(subst_alias(idx), bindings, sym_map, loops) for
                idx in @view n.children[3:end]
            ]
            return Expr(:ref, obj_ex, idxs...)
        elseif n.head === :call && length(n.children) == 3 &&
               is_top(n.children[1], :getproperty) && n.children[3].head === :symbol
            obj_ex = build_lhs(n.children[2])
            return Expr(:(.), obj_ex, QuoteNode(n.children[3].val::Symbol))
        end
        return jnode_to_expr(subst_alias(n), bindings, sym_map, loops)
    end

    return build_lhs(cur)
end

function jnode_to_expr(
    node::JNode,
    bindings::Dict{BindingId,BindingMeta},
    sym_map::Dict{BindingId,Symbol},
    loops::LoopLabels = LoopLabels(),
)
    h = node.head
    cs = node.children

    if h === :bindingid
        bid = node.val::BindingId
        bm = bindings[bid]
        bm.kind === :global && return GlobalRef(bm.mod::Module, bm.name)
        return sym_map[bid]
    elseif h === :value
        return _quote_expr_value(node.val)
    elseif h === :symbol
        return QuoteNode(node.val::Symbol)
    elseif h === :nothing || h === :tombstone
        return nothing
    elseif h === :core
        s = node.val::Symbol
        s === :nothing && return nothing
        return GlobalRef(Core, s)
    elseif h === :top
        return GlobalRef(Base, node.val::Symbol)
    elseif h === :globalref
        return node.val
    elseif h === :inert || h === :quote
        return isempty(cs) ? QuoteNode(node.val) : QuoteNode(jnode_to_expr(cs[1], bindings, sym_map, loops))
    elseif h === :removable
        return isempty(cs) ? nothing : jnode_to_expr(cs[1], bindings, sym_map, loops)
    elseif h === :local
        # Omit SSA / internal local declarations if desired, or emit `local sym`
        bid = cs[1].val::BindingId
        bm = bindings[bid]
        bm.is_ssa && return nothing
        return Expr(:local, sym_map[bid])
    elseif h === :decl && length(cs) == 2
        v_ex = jnode_to_expr(cs[1], bindings, sym_map, loops)
        T_ex = jnode_to_expr(cs[2], bindings, sym_map, loops)
        return Expr(:local, Expr(:(::), v_ex, T_ex))
    elseif h === :inbounds
        return Expr(:inbounds, isempty(cs) ? true : jnode_to_expr(cs[1], bindings, sym_map, loops))
    elseif h === :inbounds_pop
        return Expr(:inbounds, :pop)
    elseif h === :return
        val_ex = isempty(cs) ? nothing : jnode_to_expr(cs[1], bindings, sym_map, loops)
        return Expr(:return, val_ex)
    elseif h === :(&&) || h === :(||)
        return Expr(h, jnode_to_expr(cs[1], bindings, sym_map, loops), jnode_to_expr(cs[2], bindings, sym_map, loops))
    elseif h === :if || h === :elseif
        return Expr(h, Any[jnode_to_expr(c, bindings, sym_map, loops) for c in cs]...)
    elseif h === :break
        if isempty(cs)
            return Expr(:break)
        end
        lbl = cs[1].val::Symbol
        if lbl === loops.exit_label
            return Expr(:break)
        elseif lbl === loops.cont_label
            return Expr(:continue)
        elseif haskey(loops.custom_labels, lbl)
            return Expr(:symbolicgoto, loops.custom_labels[lbl])
        else
            return Expr(:break)
        end
    elseif h === :symbolicblock
        fl = match_lowered_for_loop(node)
        if fl !== nothing
            inner_loops = LoopLabels(fl.exit_label, fl.cont_label, loops.custom_labels)
            ivar_sym = sym_map[fl.ivar]
            dom_ex = jnode_to_expr(fl.domain, bindings, sym_map, loops)
            body_ex = _jblock_to_expr(fl.body, bindings, sym_map, inner_loops; value_pos = false)
            return Expr(:for, Expr(:(=), ivar_sym, dom_ex), body_ex)
        end
        wl = match_lowered_while_loop(node)
        if wl !== nothing
            inner_loops = LoopLabels(wl.exit_label, wl.cont_label, loops.custom_labels)
            cond_ex = jnode_to_expr(wl.cond, bindings, sym_map, loops)
            body_ex = _jblock_to_expr(wl.body, bindings, sym_map, inner_loops; value_pos = false)
            return Expr(:while, cond_ex, body_ex)
        end
        # Generic labeled block fallback
        lbl = cs[1].val::Symbol
        gs = gensym(lbl)
        custom = copy(loops.custom_labels)
        custom[lbl] = gs
        inner_loops = LoopLabels(loops.exit_label, loops.cont_label, custom)
        b_ex = jnode_to_expr(cs[2], bindings, sym_map, inner_loops)
        res_tmp = gensym(:sb_val)
        return Expr(:block, :($res_tmp = nothing), :($res_tmp = $b_ex), Expr(:symboliclabel, gs), res_tmp)
    elseif h === :_while
        cond_ex = jnode_to_expr(cs[1], bindings, sym_map, loops)
        body_ex = jnode_to_expr(cs[2], bindings, sym_map, loops)
        return Expr(:while, cond_ex, body_ex)
    elseif h === :_do_while
        body_ex = jnode_to_expr(cs[1], bindings, sym_map, loops)
        cond_ex = jnode_to_expr(cs[2], bindings, sym_map, loops)
        return Expr(:while, true, Expr(:block, body_ex, :($cond_ex || break)))
    elseif h === :(=) && length(cs) == 2
        sm = match_site_assign(node)
        if sm !== nothing
            target_id, kind, _, optic_arg, d_node = sm
            d_ex = jnode_to_expr(d_node, bindings, sym_map, loops)
            if kind === :plain
                return Expr(:call, :~, sym_map[target_id], d_ex)
            elseif kind === :optic
                lhs_ex = reconstruct_optic_lhs_expr(target_id, optic_arg::JNode, bindings, sym_map, loops)
                return Expr(:call, :~, lhs_ex, d_ex)
            else
                lens_ex = jnode_to_expr(optic_arg::JNode, bindings, sym_map, loops)
                return Expr(:call, :~, Expr(:tuple, sym_map[target_id], lens_ex), d_ex)
            end
        end
        return Expr(:(=), jnode_to_expr(cs[1], bindings, sym_map, loops), jnode_to_expr(cs[2], bindings, sym_map, loops))
    elseif h === :block
        return _jblock_to_expr(node, bindings, sym_map, loops; value_pos = true)
    elseif h === :lifted_closure
        spec = node.val
        return Expr(
            :call,
            Closure,
            spec.rgf,
            Expr(:tuple, Any[jnode_to_expr(c, bindings, sym_map, loops) for c in cs]...),
        )
    elseif h === :call
        if !isempty(cs) && is_core(cs[1], :tuple)
            return Expr(:tuple, Any[jnode_to_expr(c, bindings, sym_map, loops) for c in @view cs[2:end]]...)
        end
        return Expr(:call, Any[jnode_to_expr(c, bindings, sym_map, loops) for c in cs]...)
    elseif h === :function_decl
        return nothing
    end

    return Expr(h, Any[jnode_to_expr(c, bindings, sym_map, loops) for c in cs]...)
end

function _jblock_to_expr(
    blk::JNode,
    bindings::Dict{BindingId,BindingMeta},
    sym_map::Dict{BindingId,Symbol},
    loops::LoopLabels;
    value_pos::Bool = true,
)
    cs = blk.children
    out = Any[]
    i = 1
    n = length(cs)
    while i <= n
        c = cs[i]
        # Fold `[= #kw_ssa NamedTuple{K}((v...))]; [call core.kwcall #kw_ssa fn pos...]`
        # into `fn(pos...; k = v...)` when `pos...` are pure atoms so evaluation order is preserved.
        if i < n
            kwm = match_kwcall_pair(c, cs[i + 1], bindings)
            if kwm !== nothing && all(_is_pure_atom, kwm.args) && _is_pure_atom(kwm.fn)
                push!(out, _build_kwcall_expr(kwm, bindings, sym_map, loops))
                i += 2
                continue
            elseif c.head === :(=) && length(c.children) == 2 && cs[i + 1].head === :(=)
                # never mind; handled normally
            end
        end
        # Also fold when `cs[i+1]` is `[= lhs [call core.kwcall #kw_ssa fn pos...]]`
        if i < n && cs[i + 1].head === :(=) && length(cs[i + 1].children) == 2
            kwm2 = match_kwcall_pair(c, cs[i + 1].children[2], bindings)
            if kwm2 !== nothing && all(_is_pure_atom, kwm2.args) && _is_pure_atom(kwm2.fn)
                lhs_ex = jnode_to_expr(cs[i + 1].children[1], bindings, sym_map, loops)
                rhs_ex = _build_kwcall_expr(kwm2, bindings, sym_map, loops)
                push!(out, Expr(:(=), lhs_ex, rhs_ex))
                i += 2
                continue
            end
        end

        if _is_noop_node(c) && (i < n || !value_pos)
            i += 1
            continue
        end
        ex = jnode_to_expr(c, bindings, sym_map, loops)
        if ex === nothing && (i < n || !value_pos)
            i += 1
            continue
        end
        push!(out, ex)
        i += 1
    end

    if isempty(out)
        return value_pos ? Expr(:block, nothing) : Expr(:block)
    elseif length(out) == 1 && value_pos && !(out[1] isa Expr && out[1].head === :local)
        return out[1]
    end
    return Expr(:block, out...)
end

function _is_pure_atom(n::JNode)
    return n.head in (:bindingid, :value, :symbol, :core, :top, :nothing, :globalref)
end

function _build_kwcall_expr(kwm, bindings, sym_map, loops)
    fn_ex = jnode_to_expr(kwm.fn, bindings, sym_map, loops)
    pos_exs = Any[jnode_to_expr(a, bindings, sym_map, loops) for a in kwm.args]
    kw_exs = Any[Expr(:kw, k, jnode_to_expr(v, bindings, sym_map, loops)) for (k, v) in kwm.kwargs]
    return Expr(:call, fn_ex, Expr(:parameters, kw_exs...), pos_exs...)
end
