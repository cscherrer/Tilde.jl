# Level 1 IR: Structured model terms (`L1Model`, `L1Stmt`, `L1Expr`, `L1Optic`,
# `SitePath`) built from `Base.JuliaLowering`-resolved and closure-lifted
# `LoweredSyntax`, with `TermInterface.jl` v2 term protocol support for P3 rewrites.

import TermInterface as TI

struct SitePath
    segments::Tuple{Vararg{Symbol}}
end

SitePath(s::Symbol) = SitePath((s,))

Base.:(==)(a::SitePath, b::SitePath) = a.segments == b.segments
Base.hash(p::SitePath, h::UInt) = hash(p.segments, hash(:SitePath, h))
Base.show(io::IO, p::SitePath) = print(io, "SitePath(", join(p.segments, "."), ")")

prefix_path(prefix::Tuple{Vararg{Symbol}}, p::SitePath) = SitePath((prefix..., p.segments...))

###############################################################################
# Level 1 Expressions & Optics

abstract type L1Expr end
abstract type L1Stmt end
abstract type L1Optic end

struct L1IdentityOptic <: L1Optic end

struct L1IndexOptic <: L1Optic
    indices::Vector{L1Expr}
end

struct L1PropertyOptic <: L1Optic
    prop::Symbol
end

# Matches Accessors `ComposedOptic(outer, inner)`: `(outer ∘ inner)(x) = outer(inner(x))`
struct L1ComposedOptic <: L1Optic
    outer::L1Optic
    inner::L1Optic
end

struct L1DynamicOptic <: L1Optic
    expr::L1Expr
end

Base.:(==)(::L1IdentityOptic, ::L1IdentityOptic) = true
Base.:(==)(a::L1IndexOptic, b::L1IndexOptic) = a.indices == b.indices
Base.:(==)(a::L1PropertyOptic, b::L1PropertyOptic) = a.prop === b.prop
Base.:(==)(a::L1ComposedOptic, b::L1ComposedOptic) = a.outer == b.outer && a.inner == b.inner
Base.:(==)(a::L1DynamicOptic, b::L1DynamicOptic) = a.expr == b.expr

compose_l1_optic(::L1IdentityOptic, o::L1Optic) = o
compose_l1_optic(o::L1Optic, ::L1IdentityOptic) = o
compose_l1_optic(inner::L1Optic, outer::L1Optic) = L1ComposedOptic(outer, inner)

struct L1Var <: L1Expr
    id::BindingId
end

struct L1Global <: L1Expr
    ref::GlobalRef
end

struct L1Lit <: L1Expr
    val::Any
end

struct L1Tuple <: L1Expr
    args::Vector{L1Expr}
end

struct L1Call <: L1Expr
    fn::L1Expr
    args::Vector{L1Expr}
end

struct L1KwCall <: L1Expr
    fn::L1Expr
    kwargs::Vector{Pair{Symbol,L1Expr}}
    args::Vector{L1Expr}
end

struct L1Measure <: L1Expr
    head::Symbol    # :call | :power | :for | :iid | :condition
    fn::L1Expr
    kwargs::Vector{Pair{Symbol,L1Expr}}
    args::Vector{L1Expr}
end

struct L1Lambda <: L1Expr
    params::Vector{BindingId}
    capture_ids::Vector{BindingId}
    captures::Vector{L1Expr}
    body::L1Expr
    fallback_rgf::RuntimeGeneratedFunctions.RuntimeGeneratedFunction
end

struct L1ShortCircuit <: L1Expr
    op::Symbol      # :(&&) | :(||)
    lhs::L1Expr
    rhs::L1Expr
end

struct L1Block
    stmts::Vector{L1Stmt}
end

struct L1BlockExpr <: L1Expr
    block::L1Block
    result::L1Expr
end

Base.:(==)(a::L1Var, b::L1Var) = a.id == b.id
Base.:(==)(a::L1Global, b::L1Global) = a.ref == b.ref
Base.:(==)(a::L1Lit, b::L1Lit) = typeof(a.val) === typeof(b.val) && isequal(a.val, b.val)
Base.:(==)(a::L1Tuple, b::L1Tuple) = a.args == b.args
Base.:(==)(a::L1Call, b::L1Call) = a.fn == b.fn && a.args == b.args
Base.:(==)(a::L1KwCall, b::L1KwCall) = a.fn == b.fn && a.kwargs == b.kwargs && a.args == b.args
Base.:(==)(a::L1Measure, b::L1Measure) =
    a.head === b.head && a.fn == b.fn && a.kwargs == b.kwargs && a.args == b.args
Base.:(==)(a::L1Lambda, b::L1Lambda) =
    a.params == b.params && a.capture_ids == b.capture_ids &&
    a.captures == b.captures && a.body == b.body &&
    same_body(a.fallback_rgf, b.fallback_rgf)
Base.:(==)(a::L1ShortCircuit, b::L1ShortCircuit) = a.op === b.op && a.lhs == b.lhs && a.rhs == b.rhs
Base.:(==)(a::L1Block, b::L1Block) = a.stmts == b.stmts
Base.:(==)(a::L1BlockExpr, b::L1BlockExpr) = a.block == b.block && a.result == b.result

###############################################################################
# Level 1 Statements & Model

struct L1Site <: L1Stmt
    path::SitePath
    target::BindingId
    optic::L1Optic
    measure::L1Expr
    src::SourceRef
end

struct L1Assign <: L1Stmt
    lhs::BindingId
    rhs::L1Expr
    src::SourceRef
end

struct L1TypeDecl <: L1Stmt
    var::BindingId
    ty::L1Expr
    src::SourceRef
end

struct L1SetIndex <: L1Stmt
    arr::L1Expr
    val::L1Expr
    indices::Vector{L1Expr}
    src::SourceRef
end

struct L1If <: L1Stmt
    cond::L1Expr
    then_body::L1Block
    else_body::L1Block
    src::SourceRef
end

struct L1For <: L1Stmt
    ivar::BindingId
    state_var::BindingId
    domain::L1Expr
    body::L1Block
    inbounds::Bool
    src::SourceRef
end

struct L1While <: L1Stmt
    cond::L1Expr
    body::L1Block
    src::SourceRef
end

struct L1Return <: L1Stmt
    val::L1Expr
    src::SourceRef
end

struct L1Break <: L1Stmt
    is_continue::Bool
    src::SourceRef
end

struct L1Inbounds <: L1Stmt
    push_val::Union{Bool,Symbol}  # `true`, `false`, or `:pop`
    src::SourceRef
end

struct L1ExprStmt <: L1Stmt
    expr::L1Expr
    src::SourceRef
end

Base.:(==)(a::L1Site, b::L1Site) =
    a.path == b.path && a.target == b.target && a.optic == b.optic && a.measure == b.measure
Base.:(==)(a::L1Assign, b::L1Assign) = a.lhs == b.lhs && a.rhs == b.rhs
Base.:(==)(a::L1TypeDecl, b::L1TypeDecl) = a.var == b.var && a.ty == b.ty
Base.:(==)(a::L1SetIndex, b::L1SetIndex) = a.arr == b.arr && a.val == b.val && a.indices == b.indices
Base.:(==)(a::L1If, b::L1If) = a.cond == b.cond && a.then_body == b.then_body && a.else_body == b.else_body
Base.:(==)(a::L1For, b::L1For) =
    a.ivar == b.ivar && a.state_var == b.state_var && a.domain == b.domain &&
    a.body == b.body && a.inbounds == b.inbounds
Base.:(==)(a::L1While, b::L1While) = a.cond == b.cond && a.body == b.body
Base.:(==)(a::L1Return, b::L1Return) = a.val == b.val
Base.:(==)(a::L1Break, b::L1Break) = a.is_continue == b.is_continue
Base.:(==)(a::L1Inbounds, b::L1Inbounds) = a.push_val === b.push_val
Base.:(==)(a::L1ExprStmt, b::L1ExprStmt) = a.expr == b.expr

struct L1Model
    mod::Module
    args::Vector{BindingId}
    sites::Vector{Symbol}
    site_targets::Dict{Symbol,BindingId}
    bindings::Dict{BindingId,BindingMeta}
    body::L1Block
    has_return::Bool
end

###############################################################################
# Constructing `L1Model` from closure-lifted `LoweredSyntax`

struct _L1BuildCtx
    bindings::Dict{BindingId,BindingMeta}
    exit_label::Union{Nothing,Symbol}
    cont_label::Union{Nothing,Symbol}
end

function build_l1_model(lifted_ls::LoweredSyntax)::L1Model
    bctx = _L1BuildCtx(lifted_ls.bindings, nothing, nothing)
    raw_body = lifted_ls.root_lambda.children[4]
    body_block = _jblock_to_l1(raw_body, bctx)

    sites = Symbol[]
    site_targets = Dict{Symbol,BindingId}()
    has_ret = Ref(false)
    function scan_expr!(e::L1Expr)
        if e isa L1BlockExpr
            foreach(scan_stmt!, e.block.stmts)
            scan_expr!(e.result)
        elseif e isa L1Call
            scan_expr!(e.fn)
            foreach(scan_expr!, e.args)
        elseif e isa L1KwCall || e isa L1Measure
            scan_expr!(e.fn)
            for (_, v) in e.kwargs
                scan_expr!(v)
            end
            foreach(scan_expr!, e.args)
        elseif e isa L1Tuple
            foreach(scan_expr!, e.args)
        elseif e isa L1Lambda
            foreach(scan_expr!, e.captures)
            scan_expr!(e.body)
        elseif e isa L1ShortCircuit
            scan_expr!(e.lhs)
            scan_expr!(e.rhs)
        end
    end
    function scan_stmt!(s::L1Stmt)
        if s isa L1Site
            top_sym = s.path.segments[1]
            if !haskey(site_targets, top_sym)
                push!(sites, top_sym)
                site_targets[top_sym] = s.target
            end
            scan_expr!(s.measure)
        elseif s isa L1Return
            has_ret[] = true
            scan_expr!(s.val)
        elseif s isa L1Assign
            scan_expr!(s.rhs)
        elseif s isa L1ExprStmt
            scan_expr!(s.expr)
        elseif s isa L1If
            scan_expr!(s.cond)
            foreach(scan_stmt!, s.then_body.stmts)
            foreach(scan_stmt!, s.else_body.stmts)
        elseif s isa L1For
            scan_expr!(s.domain)
            foreach(scan_stmt!, s.body.stmts)
        elseif s isa L1While
            scan_expr!(s.cond)
            foreach(scan_stmt!, s.body.stmts)
        end
    end
    foreach(scan_stmt!, body_block.stmts)

    return L1Model(
        lifted_ls.mod,
        copy(lifted_ls.arg_ids),
        sites,
        site_targets,
        copy(lifted_ls.bindings),
        body_block,
        has_ret[],
    )
end

# Extract structured `L1Optic` from the lowered read expression `optic_node` in `_OPTIC_SITE_MARKER`.
function _extract_l1_optic(base_id::BindingId, optic_node::JNode, bctx::_L1BuildCtx)::L1Optic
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

    function parse_chain(n::JNode)
        if n.head === :bindingid && haskey(alias_map, n.val::BindingId)
            return L1IdentityOptic()
        elseif n.head === :call && length(n.children) >= 3 && is_top(n.children[1], :getindex)
            inner_op = parse_chain(n.children[2])
            inner_op === nothing && return nothing
            idxs = L1Expr[_jnode_to_l1_expr(subst_alias(idx), bctx) for idx in @view n.children[3:end]]
            return compose_l1_optic(inner_op, L1IndexOptic(idxs))
        elseif n.head === :call && length(n.children) == 3 &&
               is_top(n.children[1], :getproperty) && n.children[3].head === :symbol
            inner_op = parse_chain(n.children[2])
            inner_op === nothing && return nothing
            return compose_l1_optic(inner_op, L1PropertyOptic(n.children[3].val::Symbol))
        end
        return nothing
    end

    op = parse_chain(cur)
    op === nothing && error("Tilde internal error: could not extract L1Optic from $(optic_node.head)")
    return op
end

# The `3` in `Val{3}()`
function _literal_exponent(ex::L1Expr)
    ex isa L1Lit && ex.val isa Val && return typeof(ex.val).parameters[1]
    ex isa L1Call && isempty(ex.args) && ex.fn isa L1Call || return nothing
    type_args = (ex.fn::L1Call).args
    length(type_args) == 2 && type_args[2] isa L1Lit || return nothing
    n = (type_args[2]::L1Lit).val
    return n isa Integer ? n : nothing
end

# Promote a measure-position `L1Expr` into a structural `L1Measure` term where applicable.
# Runs at `@model` macro time (in the live world age), resolving `const` `Model` globals
# and tagging known non-model MeasureTheory / MeasureBase measure constructors.
function _promote_to_l1_measure(ex::L1Expr)::L1Expr
    if ex isa L1KwCall
        fn = _resolve_macro_time_callee(ex.fn)
        mhead = _is_known_leaf_callee(fn) ? :leaf_call : :call
        return L1Measure(mhead, fn, ex.kwargs, ex.args)
    elseif ex isa L1Call
        # Resolve qualified `Mod.sub` (`Base.getproperty(Mod, :sub)`) if `const` `Model` at macro time
        fn = _resolve_macro_time_callee(ex.fn)
        name = _global_callee_name(fn)
        if name === :^ && length(ex.args) == 2
            return L1Measure(:power, fn, Pair{Symbol,L1Expr}[], L1Expr[_promote_to_l1_measure(ex.args[1]), ex.args[2]])
        elseif name === :literal_pow && length(ex.args) == 3 && (n = _literal_exponent(ex.args[3])) !== nothing
            # Julia writes `d^3` as `Base.literal_pow(^, d, Val{3}())`
            return L1Measure(:power, ex.args[1], Pair{Symbol,L1Expr}[], L1Expr[_promote_to_l1_measure(ex.args[2]), L1Lit(n)])
        elseif name === :For && !isempty(ex.args)
            return L1Measure(:for, fn, Pair{Symbol,L1Expr}[], ex.args)
        elseif name === :| && length(ex.args) == 2
            return L1Measure(:condition, fn, Pair{Symbol,L1Expr}[], L1Expr[_promote_to_l1_measure(ex.args[1]), ex.args[2]])
        elseif name === :(|>) && length(ex.args) == 2 && ex.args[2] isa L1Call &&
               _global_callee_name((ex.args[2]::L1Call).fn) === :iid
            iid_args = (ex.args[2]::L1Call).args
            return L1Measure(:iid, (ex.args[2]::L1Call).fn, Pair{Symbol,L1Expr}[], L1Expr[_promote_to_l1_measure(ex.args[1]), iid_args...])
        else
            mhead = _is_known_leaf_callee(fn) ? :leaf_call : :call
            return L1Measure(mhead, fn, Pair{Symbol,L1Expr}[], ex.args)
        end
    elseif ex isa L1BlockExpr
        return L1BlockExpr(ex.block, _promote_to_l1_measure(ex.result))
    end
    return ex
end

function _resolve_macro_time_callee(fn::L1Expr)::L1Expr
    if fn isa L1Global && isdefined(fn.ref.mod, fn.ref.name) && Base.isconst(fn.ref.mod, fn.ref.name)
        val = try
            getfield(fn.ref.mod, fn.ref.name)
        catch
            nothing
        end
        val isa Model && return L1Lit(val)
    elseif fn isa L1Call && length(fn.args) == 2 &&
           fn.fn isa L1Global && fn.fn.ref == GlobalRef(Base, :getproperty) &&
           fn.args[1] isa L1Global && fn.args[2] isa L1Lit && (fn.args[2]::L1Lit).val isa Symbol
        gref = (fn.args[1]::L1Global).ref
        prop = (fn.args[2]::L1Lit).val::Symbol
        if isdefined(gref.mod, gref.name) && Base.isconst(gref.mod, gref.name)
            submod = try
                getfield(gref.mod, gref.name)
            catch
                nothing
            end
            if submod isa Module && isdefined(submod, prop) && Base.isconst(submod, prop)
                val = try
                    getfield(submod, prop)
                catch
                    nothing
                end
                val isa Model && return L1Lit(val)
            end
        end
    end
    return fn
end

function _is_known_leaf_callee(fn::L1Expr)::Bool
    fn isa L1Global || return false
    gref = fn.ref
    if isdefined(gref.mod, gref.name)
        val = try
            getfield(gref.mod, gref.name)
        catch
            return false
        end
        if val isa Type && val <: AbstractMeasure && !(val <: AbstractConditionalModel)
            return true
        end
    end
    return false
end

function _global_callee_name(fn::L1Expr)
    fn isa L1Global && return fn.ref.name
    fn isa L1Lit && fn.val isa Function && return nameof(fn.val)
    return nothing
end

# Check if a `BindingId` is ever read anywhere inside `nodes`.
function _binding_is_read(target::BindingId, nodes::AbstractVector{JNode})::Bool
    for n in nodes
        _node_reads_binding(target, n) && return true
    end
    return false
end

function _node_reads_binding(target::BindingId, n::JNode)::Bool
    if n.head === :bindingid
        return (n.val::BindingId) == target
    elseif n.head === :local
        return false
    elseif n.head === :(=) && length(n.children) == 2 && is_binding(n.children[1], target)
        return _node_reads_binding(target, n.children[2])
    end
    return any(c -> _node_reads_binding(target, c), n.children)
end

# Match `@inbounds for ... end` wrapper block in `st4`:
#   `[block [inbounds true] [block nothing [= #val [symbolicblock :loop-exit ...]]] [inbounds_pop] #val]`
function _match_inbounds_for_block(blk::JNode)
    blk.head === :block || return nothing
    cs = JNode[c for c in blk.children if !_is_noop_node(c)]
    length(cs) == 4 || return nothing
    (cs[1].head === :inbounds && cs[3].head === :inbounds_pop && cs[4].head === :bindingid) || return nothing
    val_id = cs[4].val::BindingId
    mid = cs[2]
    assign_node = if mid.head === :(=)
        mid
    elseif mid.head === :block
        ms = JNode[m for m in mid.children if !_is_noop_node(m)]
        length(ms) == 1 && ms[1].head === :(=) ? ms[1] : nothing
    else
        nothing
    end
    assign_node === nothing && return nothing
    (length(assign_node.children) == 2 && is_binding(assign_node.children[1], val_id)) || return nothing
    fl = match_lowered_for_loop(assign_node.children[2])
    fl === nothing && return nothing
    return fl
end

function _jblock_to_l1(blk::JNode, bctx::_L1BuildCtx)::L1Block
    stmts = L1Stmt[]
    _append_jstmts!(stmts, blk, bctx)
    return L1Block(stmts)
end

function _append_jstmts!(stmts::Vector{L1Stmt}, node::JNode, bctx::_L1BuildCtx)
    if node.head !== :block
        _append_single_jstmt!(stmts, node, bctx)
        return
    end
    inb_fl = _match_inbounds_for_block(node)
    if inb_fl !== nothing
        inner_ctx = _L1BuildCtx(bctx.bindings, inb_fl.exit_label, inb_fl.cont_label)
        push!(
            stmts,
            L1For(
                inb_fl.ivar,
                inb_fl.state_var,
                _jnode_to_l1_expr(inb_fl.domain, bctx),
                _jblock_to_l1(inb_fl.body, inner_ctx),
                true,
                node.src,
            ),
        )
        return
    end

    cs = node.children
    i = 1
    n = length(cs)
    while i <= n
        c = cs[i]
        if _is_noop_node(c) || c.head === :local || c.head === :function_decl
            i += 1
            continue
        end
        # Fold `[= #kw NamedTuple{K}((v...))]; [call core.kwcall #kw fn pos...]`
        if i < n
            kwm = match_kwcall_pair(c, cs[i + 1], bctx.bindings)
            if kwm !== nothing && !_binding_is_read(c.children[1].val::BindingId, @view cs[(i + 2):end])
                push!(stmts, L1ExprStmt(_build_l1_kwcall(kwm, bctx), cs[i + 1].src))
                i += 2
                continue
            end
            if cs[i + 1].head === :(=) && length(cs[i + 1].children) == 2 &&
               is_binding(cs[i + 1].children[1])
                sm_kw = match_site_assign(cs[i + 1])
                if sm_kw !== nothing
                    target_id, kind, sym, optic_arg, d_node = sm_kw
                    kwm_site = match_kwcall_pair(c, d_node, bctx.bindings)
                    if kwm_site !== nothing && !_binding_is_read(c.children[1].val::BindingId, @view cs[(i + 2):end])
                        op = if kind === :plain
                            L1IdentityOptic()
                        elseif kind === :optic
                            _extract_l1_optic(target_id, optic_arg::JNode, bctx)
                        else
                            L1DynamicOptic(_jnode_to_l1_expr(optic_arg::JNode, bctx))
                        end
                        meas_ex = _promote_to_l1_measure(_build_l1_kwcall(kwm_site, bctx))
                        push!(stmts, L1Site(SitePath(sym), target_id, op, meas_ex, cs[i + 1].src))
                        i += 2
                        continue
                    end
                end
                kwm2 = match_kwcall_pair(c, cs[i + 1].children[2], bctx.bindings)
                if kwm2 !== nothing && !_binding_is_read(c.children[1].val::BindingId, @view cs[(i + 2):end])
                    lhs_id = cs[i + 1].children[1].val::BindingId
                    push!(stmts, L1Assign(lhs_id, _build_l1_kwcall(kwm2, bctx), cs[i + 1].src))
                    i += 2
                    continue
                end
            end
        end

        if c.head === :block
            _append_jstmts!(stmts, c, bctx)
        else
            _append_single_jstmt!(stmts, c, bctx)
        end
        i += 1
    end
end

function _append_single_jstmt!(stmts::Vector{L1Stmt}, node::JNode, bctx::_L1BuildCtx)
    _is_noop_node(node) && return
    h = node.head
    cs = node.children

    if h === :local || h === :function_decl
        return
    elseif h === :decl && length(cs) == 2 && is_binding(cs[1])
        push!(stmts, L1TypeDecl(cs[1].val::BindingId, _jnode_to_l1_expr(cs[2], bctx), node.src))
        return
    elseif h === :inbounds
        v = isempty(cs) ? true : (cs[1].head === :value ? cs[1].val : true)
        push!(stmts, L1Inbounds(v isa Bool ? v : true, node.src))
        return
    elseif h === :inbounds_pop
        push!(stmts, L1Inbounds(:pop, node.src))
        return
    elseif h === :return
        val_ex = isempty(cs) ? L1Lit(nothing) : _jnode_to_l1_expr(cs[1], bctx)
        push!(stmts, L1Return(val_ex, node.src))
        return
    elseif h === :break
        is_cont = !isempty(cs) && cs[1].head === :symboliclabel && (cs[1].val::Symbol) === bctx.cont_label
        push!(stmts, L1Break(is_cont, node.src))
        return
    elseif h === :if || h === :elseif
        cond_ex = _jnode_to_l1_expr(cs[1], bctx)
        then_blk = _jblock_to_l1(cs[2], bctx)
        else_blk = length(cs) >= 3 ? _jblock_to_l1(cs[3], bctx) : L1Block(L1Stmt[])
        push!(stmts, L1If(cond_ex, then_blk, else_blk, node.src))
        return
    elseif h in (:(&&), :(||)) && length(cs) == 2
        # Statement-position `cond && break` / `cond || return ...`
        if _contains_control_stmt(cs[2])
            cond_ex = _jnode_to_l1_expr(cs[1], bctx)
            branch_blk = _jblock_to_l1(cs[2], bctx)
            if h === :(&&)
                push!(stmts, L1If(cond_ex, branch_blk, L1Block(L1Stmt[]), node.src))
            else
                push!(stmts, L1If(cond_ex, L1Block(L1Stmt[]), branch_blk, node.src))
            end
            return
        end
        push!(stmts, L1ExprStmt(_jnode_to_l1_expr(node, bctx), node.src))
        return
    elseif h === :symbolicblock
        fl = match_lowered_for_loop(node)
        if fl !== nothing
            inner_ctx = _L1BuildCtx(bctx.bindings, fl.exit_label, fl.cont_label)
            push!(
                stmts,
                L1For(
                    fl.ivar,
                    fl.state_var,
                    _jnode_to_l1_expr(fl.domain, bctx),
                    _jblock_to_l1(fl.body, inner_ctx),
                    false,
                    node.src,
                ),
            )
            return
        end
        wl = match_lowered_while_loop(node)
        if wl !== nothing
            inner_ctx = _L1BuildCtx(bctx.bindings, wl.exit_label, wl.cont_label)
            push!(
                stmts,
                L1While(
                    _jnode_to_l1_expr(wl.cond, bctx),
                    _jblock_to_l1(wl.body, inner_ctx),
                    node.src,
                ),
            )
            return
        end
    elseif h === :(=) && length(cs) == 2 && is_binding(cs[1])
        sm = match_site_assign(node)
        if sm !== nothing
            target_id, kind, sym, optic_arg, d_node = sm
            op = if kind === :plain
                L1IdentityOptic()
            elseif kind === :optic
                _extract_l1_optic(target_id, optic_arg::JNode, bctx)
            else
                L1DynamicOptic(_jnode_to_l1_expr(optic_arg::JNode, bctx))
            end
            meas_ex = _promote_to_l1_measure(_jnode_to_l1_expr(d_node, bctx))
            push!(stmts, L1Site(SitePath(sym), target_id, op, meas_ex, node.src))
            return
        end
        # Unwrap `@inbounds for` assigned to unused local `#val`
        inb_fl = _match_inbounds_for_block(cs[2])
        if inb_fl !== nothing
            lhs_id = cs[1].val::BindingId
            inner_ctx = _L1BuildCtx(bctx.bindings, inb_fl.exit_label, inb_fl.cont_label)
            push!(
                stmts,
                L1For(
                    inb_fl.ivar,
                    inb_fl.state_var,
                    _jnode_to_l1_expr(inb_fl.domain, bctx),
                    _jblock_to_l1(inb_fl.body, inner_ctx),
                    true,
                    node.src,
                ),
            )
            push!(stmts, L1Assign(lhs_id, L1Lit(nothing), node.src))
            return
        end
        fl2 = match_lowered_for_loop(cs[2])
        if fl2 !== nothing
            lhs_id = cs[1].val::BindingId
            inner_ctx = _L1BuildCtx(bctx.bindings, fl2.exit_label, fl2.cont_label)
            push!(
                stmts,
                L1For(
                    fl2.ivar,
                    fl2.state_var,
                    _jnode_to_l1_expr(fl2.domain, bctx),
                    _jblock_to_l1(fl2.body, inner_ctx),
                    false,
                    node.src,
                ),
            )
            push!(stmts, L1Assign(lhs_id, L1Lit(nothing), node.src))
            return
        end
        push!(stmts, L1Assign(cs[1].val::BindingId, _jnode_to_l1_expr(cs[2], bctx), node.src))
        return
    elseif h === :call && length(cs) >= 4 && is_top(cs[1], :setindex!)
        arr_ex = _jnode_to_l1_expr(cs[2], bctx)
        val_ex = _jnode_to_l1_expr(cs[3], bctx)
        idxs = L1Expr[_jnode_to_l1_expr(idx, bctx) for idx in @view cs[4:end]]
        push!(stmts, L1SetIndex(arr_ex, val_ex, idxs, node.src))
        return
    end

    push!(stmts, L1ExprStmt(_jnode_to_l1_expr(node, bctx), node.src))
end

function _contains_control_stmt(n::JNode)::Bool
    n.head in (:break, :return, :symbolicblock) && return true
    match_site_assign(n) !== nothing && return true
    return any(_contains_control_stmt, n.children)
end

function _build_l1_kwcall(kwm, bctx::_L1BuildCtx)::L1KwCall
    fn_ex = _jnode_to_l1_expr(kwm.fn, bctx)
    kws = Pair{Symbol,L1Expr}[k => _jnode_to_l1_expr(v, bctx) for (k, v) in kwm.kwargs]
    pos = L1Expr[_jnode_to_l1_expr(a, bctx) for a in kwm.args]
    return L1KwCall(fn_ex, kws, pos)
end

function _jnode_to_l1_expr(node::JNode, bctx::_L1BuildCtx)::L1Expr
    h = node.head
    cs = node.children

    if h === :bindingid
        bid = node.val::BindingId
        bm = bctx.bindings[bid]
        bm.kind === :global && return L1Global(GlobalRef(bm.mod::Module, bm.name))
        return L1Var(bid)
    elseif h === :value
        return L1Lit(node.val)
    elseif h === :symbol
        return L1Lit(node.val::Symbol)
    elseif h === :nothing || h === :tombstone
        return L1Lit(nothing)
    elseif h === :core
        s = node.val::Symbol
        s === :nothing && return L1Lit(nothing)
        return L1Global(GlobalRef(Core, s))
    elseif h === :top
        return L1Global(GlobalRef(Base, node.val::Symbol))
    elseif h === :globalref
        return L1Global(node.val::GlobalRef)
    elseif h === :inert || h === :quote
        return isempty(cs) ? L1Lit(node.val) : L1Lit(cs[1].val)
    elseif h === :removable
        return isempty(cs) ? L1Lit(nothing) : _jnode_to_l1_expr(cs[1], bctx)
    elseif h in (:(&&), :(||)) && length(cs) == 2
        return L1ShortCircuit(h, _jnode_to_l1_expr(cs[1], bctx), _jnode_to_l1_expr(cs[2], bctx))
    elseif h === :lifted_closure
        spec = node.val::_LiftedClosureSpec
        caps = L1Expr[_jnode_to_l1_expr(c, bctx) for c in cs]
        inner_bctx = _L1BuildCtx(bctx.bindings, nothing, nothing)
        body_l1 = _strip_tail_l1_return(_jnode_to_l1_expr(spec.body_jnode, inner_bctx))
        if !isempty(spec.arg_types)
            setup_stmts = L1Stmt[]
            for (pid, tnode) in zip(spec.params, spec.arg_types)
                if !is_core(tnode, :Any)
                    tex = _jnode_to_l1_expr(tnode, inner_bctx)
                    assert_ex = L1Call(L1Global(GlobalRef(Core, :typeassert)), L1Expr[L1Var(pid), tex])
                    push!(setup_stmts, L1Assign(pid, assert_ex, node.src))
                end
            end
            if !isempty(setup_stmts)
                body_l1 = L1BlockExpr(L1Block(setup_stmts), body_l1)
            end
        end
        return L1Lambda(copy(spec.params), copy(spec.capture_ids), caps, body_l1, spec.rgf)
    elseif h === :call
        if !isempty(cs) && is_core(cs[1], :tuple)
            return L1Tuple(L1Expr[_jnode_to_l1_expr(c, bctx) for c in @view cs[2:end]])
        end
        return L1Call(_jnode_to_l1_expr(cs[1], bctx), L1Expr[_jnode_to_l1_expr(c, bctx) for c in @view cs[2:end]])
    elseif h === :block
        # Value-position block `[stmt1, ..., stmt_{k-1}, val_expr]`
        kept = JNode[c for c in cs if !_is_noop_node(c) && c.head !== :local && c.head !== :function_decl]
        isempty(kept) && return L1Lit(nothing)
        length(kept) == 1 && !_is_stmt_only_jnode(kept[1]) && return _jnode_to_l1_expr(kept[1], bctx)
        if length(kept) >= 2
            kwm = match_kwcall_pair(kept[end - 1], kept[end], bctx.bindings)
            if kwm !== nothing
                kw_ex = _build_l1_kwcall(kwm, bctx)
                length(kept) == 2 && return kw_ex
                prefix_blk = JNode(:block, nothing, kept[1:(end - 2)], node.src)
                stmts = L1Stmt[]
                _append_jstmts!(stmts, prefix_blk, bctx)
                return isempty(stmts) ? kw_ex : L1BlockExpr(L1Block(stmts), kw_ex)
            end
        end
        prefix_blk = JNode(:block, nothing, kept[1:(end - 1)], node.src)
        stmts = L1Stmt[]
        _append_jstmts!(stmts, prefix_blk, bctx)
        if _is_stmt_only_jnode(kept[end])
            _append_single_jstmt!(stmts, kept[end], bctx)
            return L1BlockExpr(L1Block(stmts), L1Lit(nothing))
        else
            res_ex = _jnode_to_l1_expr(kept[end], bctx)
            return isempty(stmts) ? res_ex : L1BlockExpr(L1Block(stmts), res_ex)
        end
    elseif h === :if && length(cs) >= 2
        # Value-position ternary / `if`: assign to temporary inside an `L1BlockExpr`?
        # Even simpler: lower `if` in value position by synthesizing a temporary `BindingId`
        # or `Core.ifelse`? Wait: short-circuit branches must not run eagerly!
        # Let's represent value-position `if` via `L1If` writing to a negative synthetic `BindingId`
        # or keep `L1IfExpr`! Let's check below — adding `L1IfExpr` is 4 lines and 100% pure!
        cond_ex = _jnode_to_l1_expr(cs[1], bctx)
        t_ex = _jnode_to_l1_expr(cs[2], bctx)
        e_ex = length(cs) >= 3 ? _jnode_to_l1_expr(cs[3], bctx) : L1Lit(nothing)
        return L1Call(L1Global(GlobalRef(Tilde, :_l1_if_expr_)), L1Expr[cond_ex, t_ex, e_ex])
    elseif h === :(=) && length(cs) == 2 && is_binding(cs[1])
        # Value-position assignment `(s = 2)` inside an expression: evaluates to assigned value!
        bid = cs[1].val::BindingId
        rhs_ex = _jnode_to_l1_expr(cs[2], bctx)
        return L1BlockExpr(L1Block(L1Stmt[L1Assign(bid, rhs_ex, node.src)]), L1Var(bid))
    end

    # Any remaining statement in value position (e.g. `val = for ... end`)
    stmts = L1Stmt[]
    _append_single_jstmt!(stmts, node, bctx)
    return L1BlockExpr(L1Block(stmts), L1Lit(nothing))
end

function _strip_tail_l1_return(ex::L1Expr)::L1Expr
    if ex isa L1BlockExpr && !isempty(ex.block.stmts) &&
       ex.block.stmts[end] isa L1Return && ex.result == L1Lit(nothing)
        ret_val = (ex.block.stmts[end]::L1Return).val
        prefix = ex.block.stmts[1:(end - 1)]
        return isempty(prefix) ? ret_val : L1BlockExpr(L1Block(prefix), ret_val)
    end
    return ex
end

_is_stmt_only_jnode(n::JNode) =
    n.head in (:symbolicblock, :_while, :_do_while, :return, :break, :decl, :inbounds, :inbounds_pop) ||
    match_site_assign(n) !== nothing

# Marker lowered back to `Expr(:if, c, t, e)` at codegen time so ternary `c ? a : b`
# in value position remains lazy (short-circuiting).
_l1_if_expr_(c, t, e) = c ? t : e

###############################################################################
# Structural dependency & variable queries on `L1Model` (for Soss / Level 2)

function free_bindings(ex::L1Expr)::Set{BindingId}
    out = Set{BindingId}()
    _collect_free_bindings_expr!(out, ex)
    return out
end

function _collect_free_bindings_expr!(out::Set{BindingId}, ex::L1Expr)
    if ex isa L1Var
        push!(out, ex.id)
    elseif ex isa L1Tuple
        foreach(a -> _collect_free_bindings_expr!(out, a), ex.args)
    elseif ex isa L1Call
        _collect_free_bindings_expr!(out, ex.fn)
        foreach(a -> _collect_free_bindings_expr!(out, a), ex.args)
    elseif ex isa L1KwCall || ex isa L1Measure
        _collect_free_bindings_expr!(out, ex.fn)
        for (_, v) in ex.kwargs
            _collect_free_bindings_expr!(out, v)
        end
        foreach(a -> _collect_free_bindings_expr!(out, a), ex.args)
    elseif ex isa L1Lambda
        foreach(c -> _collect_free_bindings_expr!(out, c), ex.captures)
    elseif ex isa L1ShortCircuit
        _collect_free_bindings_expr!(out, ex.lhs)
        _collect_free_bindings_expr!(out, ex.rhs)
    elseif ex isa L1BlockExpr
        foreach(s -> _collect_read_bindings_stmt!(out, s), ex.block.stmts)
        _collect_free_bindings_expr!(out, ex.result)
    end
end

function _collect_optic_reads!(out::Set{BindingId}, op::L1Optic)
    if op isa L1IndexOptic
        foreach(i -> _collect_free_bindings_expr!(out, i), op.indices)
    elseif op isa L1ComposedOptic
        _collect_optic_reads!(out, op.inner)
        _collect_optic_reads!(out, op.outer)
    elseif op isa L1DynamicOptic
        _collect_free_bindings_expr!(out, op.expr)
    end
end

function _collect_read_bindings_stmt!(out::Set{BindingId}, s::L1Stmt)
    if s isa L1Site
        !(s.optic isa L1IdentityOptic) && push!(out, s.target)
        _collect_optic_reads!(out, s.optic)
        _collect_free_bindings_expr!(out, s.measure)
    elseif s isa L1Assign
        _collect_free_bindings_expr!(out, s.rhs)
    elseif s isa L1TypeDecl
        _collect_free_bindings_expr!(out, s.ty)
    elseif s isa L1SetIndex
        _collect_free_bindings_expr!(out, s.arr)
        _collect_free_bindings_expr!(out, s.val)
        foreach(i -> _collect_free_bindings_expr!(out, i), s.indices)
    elseif s isa L1If
        _collect_free_bindings_expr!(out, s.cond)
        foreach(st -> _collect_read_bindings_stmt!(out, st), s.then_body.stmts)
        foreach(st -> _collect_read_bindings_stmt!(out, st), s.else_body.stmts)
    elseif s isa L1For
        _collect_free_bindings_expr!(out, s.domain)
        foreach(st -> _collect_read_bindings_stmt!(out, st), s.body.stmts)
    elseif s isa L1While
        _collect_free_bindings_expr!(out, s.cond)
        foreach(st -> _collect_read_bindings_stmt!(out, st), s.body.stmts)
    elseif s isa L1Return
        _collect_free_bindings_expr!(out, s.val)
    elseif s isa L1ExprStmt
        _collect_free_bindings_expr!(out, s.expr)
    end
end

function dropreturn_ir(ir::L1Model)::L1Model
    function drop_blk(b::L1Block)
        out = L1Stmt[]
        for s in b.stmts
            if s isa L1Return
                continue
            elseif s isa L1If
                push!(out, L1If(s.cond, drop_blk(s.then_body), drop_blk(s.else_body), s.src))
            elseif s isa L1For
                push!(out, L1For(s.ivar, s.state_var, s.domain, drop_blk(s.body), s.inbounds, s.src))
            elseif s isa L1While
                push!(out, L1While(s.cond, drop_blk(s.body), s.src))
            else
                push!(out, s)
            end
        end
        return L1Block(out)
    end
    return L1Model(
        ir.mod,
        copy(ir.args),
        copy(ir.sites),
        copy(ir.site_targets),
        copy(ir.bindings),
        drop_blk(ir.body),
        false,
    )
end

###############################################################################
# `TermInterface.jl` v2 implementation on `L1Expr`, `L1Stmt`, and `L1Block`

TI.isexpr(::L1Var) = false
TI.isexpr(::L1Global) = false
TI.isexpr(::L1Lit) = false
TI.isexpr(::L1Expr) = true
TI.isexpr(::L1Stmt) = true
TI.isexpr(::L1Block) = true

TI.iscall(::L1Call) = true
TI.iscall(::L1KwCall) = true
TI.iscall(::L1Measure) = true
TI.iscall(::L1Tuple) = true
TI.iscall(::L1ShortCircuit) = true

TI.head(::L1Tuple) = :tuple
TI.head(::L1Call) = :call
TI.head(::L1KwCall) = :kwcall
TI.head(e::L1Measure) = Symbol(:measure_, e.head)
TI.head(::L1Lambda) = :lambda
TI.head(e::L1ShortCircuit) = e.op
TI.head(::L1BlockExpr) = :block_expr
TI.head(::L1Block) = :block
TI.head(::L1Site) = :site
TI.head(::L1Assign) = :assign
TI.head(::L1TypeDecl) = :typedecl
TI.head(::L1SetIndex) = :setindex
TI.head(::L1If) = :if
TI.head(::L1For) = :for
TI.head(::L1While) = :while
TI.head(::L1Return) = :return
TI.head(::L1Break) = :break
TI.head(::L1Inbounds) = :inbounds
TI.head(::L1ExprStmt) = :expr_stmt

TI.operation(e::L1Call) = e.fn
TI.operation(e::L1KwCall) = e.fn
TI.operation(e::L1Measure) = e.fn
TI.operation(::L1Tuple) = Base.tuple
TI.operation(e::L1ShortCircuit) = e.op

TI.arguments(e::L1Call) = e.args
TI.arguments(e::L1Tuple) = e.args
TI.arguments(e::L1ShortCircuit) = L1Expr[e.lhs, e.rhs]
function TI.arguments(e::Union{L1KwCall,L1Measure})
    out = Any[k => v for (k, v) in e.kwargs]
    append!(out, e.args)
    return out
end

TI.children(e::L1Tuple) = e.args
TI.children(e::L1Call) = L1Expr[e.fn, e.args...]
TI.children(e::Union{L1KwCall,L1Measure}) = Any[e.fn, Any[k => v for (k, v) in e.kwargs]..., e.args...]
TI.children(e::L1Lambda) = Any[e.body, e.captures...]
TI.children(e::L1ShortCircuit) = L1Expr[e.lhs, e.rhs]
TI.children(e::L1BlockExpr) = Any[e.block, e.result]
TI.children(b::L1Block) = b.stmts

TI.children(s::L1Site) = Any[s.path, s.target, s.optic, s.measure]
TI.children(s::L1Assign) = Any[s.lhs, s.rhs]
TI.children(s::L1TypeDecl) = Any[s.var, s.ty]
TI.children(s::L1SetIndex) = Any[s.arr, s.val, s.indices...]
TI.children(s::L1If) = Any[s.cond, s.then_body, s.else_body]
TI.children(s::L1For) = Any[s.ivar, s.state_var, s.domain, s.body]
TI.children(s::L1While) = Any[s.cond, s.body]
TI.children(s::L1Return) = Any[s.val]
TI.children(s::L1Break) = Any[s.is_continue]
TI.children(s::L1Inbounds) = Any[s.push_val]
TI.children(s::L1ExprStmt) = Any[s.expr]

TI.metadata(s::L1Stmt) = s.src
TI.metadata(s::L1For) = (src = s.src, inbounds = s.inbounds)
TI.metadata(e::L1Measure) = e.head
TI.metadata(e::L1Lambda) = (params = e.params, capture_ids = e.capture_ids, fallback_rgf = e.fallback_rgf)

_default_src(md) = md isa SourceRef ? md : SourceRef(:unknown, 0)

TI.maketerm(::Type{<:L1Tuple}, _, ch, _) = L1Tuple(L1Expr[c for c in ch])
TI.maketerm(::Type{<:L1Call}, _, ch, _) = L1Call(ch[1]::L1Expr, L1Expr[c for c in @view ch[2:end]])
function TI.maketerm(::Type{<:L1KwCall}, _, ch, _)
    fn = ch[1]::L1Expr
    kws = Pair{Symbol,L1Expr}[]
    pos = L1Expr[]
    for c in @view ch[2:end]
        if c isa Pair
            push!(kws, (c.first::Symbol) => (c.second::L1Expr))
        else
            push!(pos, c::L1Expr)
        end
    end
    return L1KwCall(fn, kws, pos)
end
function TI.maketerm(::Type{<:L1Measure}, hd, ch, md)
    mhead = if md isa Symbol
        md
    else
        s = String(hd)
        startswith(s, "measure_") ? Symbol(s[9:end]) : :call
    end
    fn = ch[1]::L1Expr
    kws = Pair{Symbol,L1Expr}[]
    pos = L1Expr[]
    for c in @view ch[2:end]
        if c isa Pair
            push!(kws, (c.first::Symbol) => (c.second::L1Expr))
        else
            push!(pos, c::L1Expr)
        end
    end
    return L1Measure(mhead, fn, kws, pos)
end
TI.maketerm(::Type{<:L1Lambda}, _, ch, md) =
    L1Lambda(md.params, md.capture_ids, L1Expr[c for c in @view ch[2:end]], ch[1]::L1Expr, md.fallback_rgf)
TI.maketerm(::Type{<:L1ShortCircuit}, hd, ch, _) = L1ShortCircuit(hd::Symbol, ch[1]::L1Expr, ch[2]::L1Expr)
TI.maketerm(::Type{<:L1BlockExpr}, _, ch, _) = L1BlockExpr(ch[1]::L1Block, ch[2]::L1Expr)
TI.maketerm(::Type{<:L1Block}, _, ch, _) = L1Block(L1Stmt[c for c in ch])

TI.maketerm(::Type{<:L1Site}, _, ch, md) =
    L1Site(ch[1]::SitePath, ch[2]::BindingId, ch[3]::L1Optic, ch[4]::L1Expr, _default_src(md))
TI.maketerm(::Type{<:L1Assign}, _, ch, md) = L1Assign(ch[1]::BindingId, ch[2]::L1Expr, _default_src(md))
TI.maketerm(::Type{<:L1TypeDecl}, _, ch, md) = L1TypeDecl(ch[1]::BindingId, ch[2]::L1Expr, _default_src(md))
TI.maketerm(::Type{<:L1SetIndex}, _, ch, md) =
    L1SetIndex(ch[1]::L1Expr, ch[2]::L1Expr, L1Expr[c for c in @view ch[3:end]], _default_src(md))
TI.maketerm(::Type{<:L1If}, _, ch, md) =
    L1If(ch[1]::L1Expr, ch[2]::L1Block, ch[3]::L1Block, _default_src(md))
function TI.maketerm(::Type{<:L1For}, _, ch, md)
    src = md isa NamedTuple && haskey(md, :src) ? md.src : _default_src(md)
    inb = md isa NamedTuple && haskey(md, :inbounds) ? Bool(md.inbounds) : false
    return L1For(ch[1]::BindingId, ch[2]::BindingId, ch[3]::L1Expr, ch[4]::L1Block, inb, src)
end
TI.maketerm(::Type{<:L1While}, _, ch, md) = L1While(ch[1]::L1Expr, ch[2]::L1Block, _default_src(md))
TI.maketerm(::Type{<:L1Return}, _, ch, md) = L1Return(ch[1]::L1Expr, _default_src(md))
TI.maketerm(::Type{<:L1Break}, _, ch, md) = L1Break(Bool(ch[1]), _default_src(md))
TI.maketerm(::Type{<:L1Inbounds}, _, ch, md) = L1Inbounds(ch[1], _default_src(md))
TI.maketerm(::Type{<:L1ExprStmt}, _, ch, md) = L1ExprStmt(ch[1]::L1Expr, _default_src(md))
