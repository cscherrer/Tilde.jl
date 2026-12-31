# Staging-time concrete submodel inlining on `L1Model` (spec §5.10, P2 design §5.4).
#
# When a `~` site with an identity optic statically resolves to a concrete,
# non-recursive `Model` (via a model argument `sub(args...)`, a `ModelClosure`
# argument `μ ~ m`, or a literal `@model` in the body), its `L1Model` is spliced
# into the parent `L1Model` with fresh `BindingId`s and hierarchical `SitePath`s.

abstract type _StaticModelVal end

struct _KnownModel <: _StaticModelVal
    M::DataType   # `Model{A,Tag,Id}`
end

struct _KnownClosureArg <: _StaticModelVal
    M::DataType   # `Model{A,Tag,Id}`
    V::DataType   # `NamedTuple{...}`
    var::BindingId
end

# Inspect `NT` (a `Type{<:NamedTuple}`) along `path`:
#   - returns `:absent` if any segment is missing (while prefixes are `NamedTuple`s),
#   - returns `:non_nt` if an existing value at `path` (or a prefix of `path`) is NOT a `NamedTuple`,
#   - returns the `DataType`/`Type` at `path` if present and `<: NamedTuple`.
function _submodel_nt_status(@nospecialize(NT), path::SitePath)
    cur = NT
    for (idx, seg) in enumerate(path.segments)
        (cur isa Type && cur <: NamedTuple && isconcretetype(cur)) || return :non_nt
        names = fieldnames(cur)
        pos = findfirst(==(seg), names)
        pos === nothing && return :absent
        cur = fieldtype(cur, pos)
        if idx == length(path.segments)
            return (cur isa Type && cur <: NamedTuple) ? cur : :non_nt
        end
    end
    return cur
end

function _nt_field_type(@nospecialize(NT), name::Symbol)
    (NT isa Type && NT <: NamedTuple) || return Any
    names = fieldnames(NT)
    pos = findfirst(==(name), names)
    pos === nothing && return Any
    # Handle UnionAll `NamedTuple{names}` vs concrete `NamedTuple{names, Tuple{...}}`
    return try
        fieldtype(NT, pos)
    catch
        Any
    end
end

# Check whether all `L1Return` statements in `blk` appear in tail position (never inside a loop),
# so returns can be rewritten cleanly into assignments to the parent's `target` binding.
function _returns_are_tail_only(blk::L1Block)::Bool
    n = length(blk.stmts)
    for (i, s) in enumerate(blk.stmts)
        is_last = (i == n)
        if s isa L1Return
            is_last || return false
        elseif s isa L1If
            if _block_contains_return(s.then_body) || _block_contains_return(s.else_body)
                is_last || return false
                (_returns_are_tail_only(s.then_body) && _returns_are_tail_only(s.else_body)) || return false
            end
        elseif s isa L1For || s isa L1While
            _block_contains_return(s.body) && return false
        elseif _stmt_expr_contains_return(s)
            return false
        end
    end
    return true
end

function _block_contains_return(blk::L1Block)::Bool
    for s in blk.stmts
        s isa L1Return && return true
        if s isa L1If
            (_block_contains_return(s.then_body) || _block_contains_return(s.else_body)) && return true
        elseif s isa L1For || s isa L1While
            _block_contains_return(s.body) && return true
        elseif _stmt_expr_contains_return(s)
            return true
        end
    end
    return false
end

# Recognize a pure single-site wrapper `@model (...) begin s ~ D; return s end`
# whose trace `(; s = v)` and return value `v` are canonically isomorphic.
function _single_identity_return_site(ir::L1Model)::Union{Symbol,Nothing}
    (ir.has_return && length(ir.sites) == 1) || return nothing
    stmts = ir.body.stmts
    isempty(stmts) && return nothing
    last_s = stmts[end]
    (last_s isa L1Return && last_s.val isa L1Var) || return nothing
    ret_id = (last_s.val::L1Var).id

    site_stmt = nothing
    site_idx = 0
    for (i, s) in enumerate(@view stmts[1:(end - 1)])
        _block_stmt_has_site_or_return(s) && !(s isa L1Site) && return nothing
        if s isa L1Site
            site_stmt !== nothing && return nothing
            (s.optic isa L1IdentityOptic && length(s.path.segments) == 1 && s.target == ret_id) ||
                return nothing
            site_stmt = s
            site_idx = i
        end
    end
    site_stmt === nothing && return nothing
    # Ensure `ret_id` is not reassigned after `site_idx`
    for s in @view stmts[(site_idx + 1):(end - 1)]
        (s isa L1Assign && s.lhs == ret_id) && return nothing
    end
    return site_stmt.path.segments[1]
end

function _block_stmt_has_site_or_return(s::L1Stmt)::Bool
    (s isa L1Site || s isa L1Return) && return true
    if s isa L1If
        return any(_block_stmt_has_site_or_return, s.then_body.stmts) ||
               any(_block_stmt_has_site_or_return, s.else_body.stmts)
    elseif s isa L1For || s isa L1While
        return any(_block_stmt_has_site_or_return, s.body.stmts)
    end
    return false
end

_single_identity_return_site(m::Model) = _single_identity_return_site(model_ir(m)::L1Model)
# This depends only on the model, so look it up at compile time. `For` asks for every element.
@generated _single_identity_return_site(::ModelClosure{M}) where {M} =
    QuoteNode(_single_identity_return_site(type2model(M)))

_stmt_expr_contains_return(::L1Stmt) = false

function _make_l1_namedtuple(names::Vector{Symbol}, vals::Vector{L1Expr})::L1Expr
    name_lits = L1Expr[L1Lit(s) for s in names]
    nt_ty = L1Call(
        L1Global(GlobalRef(Core, :apply_type)),
        L1Expr[L1Global(GlobalRef(Core, :NamedTuple)), L1Tuple(name_lits)],
    )
    return L1Call(nt_ty, L1Expr[L1Tuple(vals)])
end

function _remap_l1_optic(op::L1Optic, remap::Dict{BindingId,BindingId})::L1Optic
    if op isa L1IdentityOptic || op isa L1PropertyOptic
        return op
    elseif op isa L1IndexOptic
        return L1IndexOptic(L1Expr[_remap_l1_expr(i, remap) for i in op.indices])
    elseif op isa L1ComposedOptic
        return L1ComposedOptic(_remap_l1_optic(op.outer, remap), _remap_l1_optic(op.inner, remap))
    elseif op isa L1DynamicOptic
        return L1DynamicOptic(_remap_l1_expr(op.expr, remap))
    end
    return op
end

function _remap_l1_expr(ex::L1Expr, remap::Dict{BindingId,BindingId})::L1Expr
    if ex isa L1Var
        return L1Var(get(remap, ex.id, ex.id))
    elseif ex isa L1Global || ex isa L1Lit
        return ex
    elseif ex isa L1Tuple
        return L1Tuple(L1Expr[_remap_l1_expr(a, remap) for a in ex.args])
    elseif ex isa L1Call
        return L1Call(_remap_l1_expr(ex.fn, remap), L1Expr[_remap_l1_expr(a, remap) for a in ex.args])
    elseif ex isa L1KwCall
        return L1KwCall(
            _remap_l1_expr(ex.fn, remap),
            Pair{Symbol,L1Expr}[k => _remap_l1_expr(v, remap) for (k, v) in ex.kwargs],
            L1Expr[_remap_l1_expr(a, remap) for a in ex.args],
        )
    elseif ex isa L1Measure
        return L1Measure(
            ex.head,
            _remap_l1_expr(ex.fn, remap),
            Pair{Symbol,L1Expr}[k => _remap_l1_expr(v, remap) for (k, v) in ex.kwargs],
            L1Expr[_remap_l1_expr(a, remap) for a in ex.args],
        )
    elseif ex isa L1Lambda
        return L1Lambda(
            BindingId[get(remap, p, p) for p in ex.params],
            BindingId[get(remap, cid, cid) for cid in ex.capture_ids],
            L1Expr[_remap_l1_expr(c, remap) for c in ex.captures],
            _remap_l1_expr(ex.body, remap),
            ex.fallback_rgf,
        )
    elseif ex isa L1ShortCircuit
        return L1ShortCircuit(ex.op, _remap_l1_expr(ex.lhs, remap), _remap_l1_expr(ex.rhs, remap))
    elseif ex isa L1BlockExpr
        return L1BlockExpr(_remap_l1_block(ex.block, remap, ()), _remap_l1_expr(ex.result, remap))
    end
    return ex
end

function _remap_l1_block(
    blk::L1Block,
    remap::Dict{BindingId,BindingId},
    path_prefix::Tuple{Vararg{Symbol}},
)::L1Block
    out = L1Stmt[]
    for s in blk.stmts
        if s isa L1Site
            push!(
                out,
                L1Site(
                    prefix_path(path_prefix, s.path),
                    get(remap, s.target, s.target),
                    _remap_l1_optic(s.optic, remap),
                    _remap_l1_expr(s.measure, remap),
                    s.src,
                ),
            )
        elseif s isa L1Assign
            push!(out, L1Assign(get(remap, s.lhs, s.lhs), _remap_l1_expr(s.rhs, remap), s.src))
        elseif s isa L1TypeDecl
            push!(out, L1TypeDecl(get(remap, s.var, s.var), _remap_l1_expr(s.ty, remap), s.src))
        elseif s isa L1SetIndex
            push!(
                out,
                L1SetIndex(
                    _remap_l1_expr(s.arr, remap),
                    _remap_l1_expr(s.val, remap),
                    L1Expr[_remap_l1_expr(i, remap) for i in s.indices],
                    s.src,
                ),
            )
        elseif s isa L1If
            push!(
                out,
                L1If(
                    _remap_l1_expr(s.cond, remap),
                    _remap_l1_block(s.then_body, remap, path_prefix),
                    _remap_l1_block(s.else_body, remap, path_prefix),
                    s.src,
                ),
            )
        elseif s isa L1For
            push!(
                out,
                L1For(
                    get(remap, s.ivar, s.ivar),
                    get(remap, s.state_var, s.state_var),
                    _remap_l1_expr(s.domain, remap),
                    _remap_l1_block(s.body, remap, path_prefix),
                    s.inbounds,
                    s.src,
                ),
            )
        elseif s isa L1While
            push!(
                out,
                L1While(
                    _remap_l1_expr(s.cond, remap),
                    _remap_l1_block(s.body, remap, path_prefix),
                    s.src,
                ),
            )
        elseif s isa L1Return
            push!(out, L1Return(_remap_l1_expr(s.val, remap), s.src))
        elseif s isa L1Break || s isa L1Inbounds
            push!(out, s)
        elseif s isa L1ExprStmt
            push!(out, L1ExprStmt(_remap_l1_expr(s.expr, remap), s.src))
        end
    end
    return L1Block(out)
end

# Rewrite tail `L1Return(v)` statements in `blk` into `L1Assign(target, v, src)`.
# If a branch falls through without an explicit `return`, assign `fallback_expr`.
function _bind_tail_returns(
    blk::L1Block,
    target::BindingId,
    fallback_expr::L1Expr,
    src::SourceRef,
)::Vector{L1Stmt}
    stmts = blk.stmts
    if isempty(stmts)
        return L1Stmt[L1Assign(target, fallback_expr, src)]
    end
    last_s = stmts[end]
    prefix = stmts[1:(end - 1)]
    if last_s isa L1Return
        return L1Stmt[prefix..., L1Assign(target, last_s.val, last_s.src)]
    elseif last_s isa L1If && (_block_contains_return(last_s.then_body) || _block_contains_return(last_s.else_body))
        t_stmts = _bind_tail_returns(last_s.then_body, target, fallback_expr, last_s.src)
        e_stmts = _bind_tail_returns(last_s.else_body, target, fallback_expr, last_s.src)
        return L1Stmt[prefix..., L1If(last_s.cond, L1Block(t_stmts), L1Block(e_stmts), last_s.src)]
    else
        return L1Stmt[stmts..., L1Assign(target, fallback_expr, src)]
    end
end

# Resolve a submodel site's measure expression to `(M::DataType, arg_exprs::Vector{L1Expr}, nt_arg::Union{Nothing,L1Expr})`
# where `M == Model{A2,Tag2,Id2}`, or `nothing` if not statically concrete.
function _resolve_concrete_submodel_call(
    meas::L1Expr,
    env::Dict{BindingId,_StaticModelVal},
)
    # Direct `ModelClosure` variable `μ ~ m` or literal `L1Lit(mc::ModelClosure)`
    if meas isa L1Lit && meas.val isa ModelClosure
        mc_lit = meas.val::ModelClosure
        M_lit = typeof(model(mc_lit))
        if M_lit <: Model && isconcretetype(M_lit)
            A2 = M_lit.parameters[1]
            cnames = Symbol[fieldnames(A2)...]
            av_nt = argvals(mc_lit)
            ordered = L1Expr[L1Lit(getfield(av_nt, cn)) for cn in cnames]
            return (M_lit, cnames, ordered, nothing)
        end
        return nothing
    end
    if meas isa L1Var
        sv = get(env, meas.id, nothing)
        if sv isa _KnownClosureArg
            A2 = sv.M.parameters[1]
            cnames = Symbol[fieldnames(A2)...]
            av_call = L1Call(L1Global(GlobalRef(Tilde, :argvals)), L1Expr[L1Var(sv.var)])
            return (sv.M, cnames, nothing, av_call)
        end
        return nothing
    end

    # Model call `sub(...)` or `(@model ...)()` or splatted `Core.kwcall(nt, sub)`
    fn_ex, kwargs, pos_args = if meas isa L1Measure && meas.head in (:call, :leaf_call)
        (meas.fn, meas.kwargs, meas.args)
    elseif meas isa L1Call
        (meas.fn, Pair{Symbol,L1Expr}[], meas.args)
    elseif meas isa L1KwCall
        (meas.fn, meas.kwargs, meas.args)
    else
        return nothing
    end

    if fn_ex isa L1Global && fn_ex.ref == GlobalRef(Core, :kwcall) &&
       isempty(kwargs) && length(pos_args) == 2
        nt_kw_ex = pos_args[1]
        callee_ex = pos_args[2]
        M_kw = if callee_ex isa L1Lit && callee_ex.val isa Model
            typeof(callee_ex.val)
        elseif callee_ex isa L1Var
            sv = get(env, callee_ex.id, nothing)
            sv isa _KnownModel ? sv.M : nothing
        else
            nothing
        end
        if M_kw !== nothing && M_kw <: Model && isconcretetype(M_kw)
            A_kw = M_kw.parameters[1]
            return (M_kw, Symbol[fieldnames(A_kw)...], nothing, nt_kw_ex)
        end
        return nothing
    end

    M = if fn_ex isa L1Lit && fn_ex.val isa Model
        typeof(fn_ex.val)
    elseif fn_ex isa L1Var
        sv = get(env, fn_ex.id, nothing)
        sv isa _KnownModel ? sv.M : nothing
    else
        nothing
    end
    (M !== nothing && M <: Model && isconcretetype(M)) || return nothing

    A2 = M.parameters[1]
    cnames = Symbol[fieldnames(A2)...]

    if !isempty(kwargs)
        isempty(pos_args) || return nothing
        kw_dict = Dict{Symbol,L1Expr}(k => v for (k, v) in kwargs)
        length(kw_dict) == length(cnames) && all(k -> haskey(kw_dict, k), cnames) || return nothing
        ordered = L1Expr[kw_dict[k] for k in cnames]
        return (M, cnames, ordered, nothing)
    elseif length(pos_args) == length(cnames)
        return (M, cnames, pos_args, nothing)
    elseif length(pos_args) == 1 && length(cnames) != 1
        # Single NamedTuple argument `sub((; a = 1, b = 2))`
        return (M, cnames, nothing, pos_args[1])
    end
    return nothing
end

"""
    inline_submodels(ir::L1Model, argsT::Type, obsT::Type, parsT::Type) -> L1Model

Inline concrete, non-recursive submodel `~` sites into `ir` at staging time,
remapping child `BindingId`s hygienically and prefixing child `SitePath`s.
"""
function inline_submodels(
    ir::L1Model,
    @nospecialize(argsT),
    @nospecialize(obsT),
    @nospecialize(parsT);
    root_id::UInt64 = UInt64(0),
)::L1Model
    bindings = copy(ir.bindings)
    max_id = isempty(bindings) ? 0 : maximum(b.id for b in keys(bindings))
    next_id = Ref(max_id)

    function fresh_binding!(template::BindingMeta, as_local::Bool = true)::BindingId
        next_id[] += 1
        nid = BindingId(next_id[])
        bindings[nid] = BindingMeta(
            nid,
            template.name,
            as_local ? :local : template.kind,
            template.mod,
            template.has_type_decl,
            template.lambda_id,
            template.is_ssa,
            template.is_internal,
            false,
            true,
            template.is_assigned_once,
        )
        return nid
    end

    function fresh_temp!(name::Symbol)::BindingId
        next_id[] += 1
        nid = BindingId(next_id[])
        bindings[nid] = BindingMeta(nid, name, :local, nothing, false, 0, true, true, false, true, true)
        return nid
    end

    env = Dict{BindingId,_StaticModelVal}()
    for aid in ir.args
        aname = bindings[aid].name
        FT = _nt_field_type(argsT, aname)
        if FT isa DataType && isconcretetype(FT)
            if FT <: Model
                env[aid] = _KnownModel(FT)
            elseif FT <: ModelClosure && isconcretetype(FT.parameters[1]) && FT.parameters[1] <: Model
                env[aid] = _KnownClosureArg(FT.parameters[1]::DataType, FT.parameters[2]::DataType, aid)
            end
        end
    end

    active_stack = Tuple{Module,UInt64,Any}[(ir.mod, root_id, argsT)]

    function inline_block(blk::L1Block)::L1Block
        out = L1Stmt[]
        for s in blk.stmts
            if s isa L1Assign
                bm = get(bindings, s.lhs, nothing)
                if bm !== nothing && bm.is_assigned_once
                    if s.rhs isa L1Lit && s.rhs.val isa Model
                        env[s.lhs] = _KnownModel(typeof(s.rhs.val))
                    elseif s.rhs isa L1Lit && s.rhs.val isa ModelClosure &&
                           isconcretetype(typeof(s.rhs.val)) &&
                           isconcretetype(typeof(s.rhs.val).parameters[1])
                        CT = typeof(s.rhs.val)
                        env[s.lhs] = _KnownClosureArg(CT.parameters[1]::DataType, CT.parameters[2]::DataType, s.lhs)
                    elseif s.rhs isa L1Var && haskey(env, s.rhs.id)
                        sv = env[s.rhs.id]
                        env[s.lhs] = sv isa _KnownClosureArg ? _KnownClosureArg(sv.M, sv.V, s.lhs) : sv
                    end
                end
                push!(out, s)
            elseif s isa L1Site && s.optic isa L1IdentityOptic
                if s.measure isa L1BlockExpr &&
                   all(bs -> bs isa L1Assign || bs isa L1TypeDecl || bs isa L1Inbounds, (s.measure::L1BlockExpr).block.stmts)
                    bex = s.measure::L1BlockExpr
                    resolved_b = _resolve_concrete_submodel_call(bex.result, env)
                    if resolved_b !== nothing
                        trial = L1Stmt[]
                        unwrapped_site = L1Site(s.path, s.target, s.optic, bex.result, s.src)
                        if _try_splice_submodel!(trial, unwrapped_site, resolved_b)
                            for bs in bex.block.stmts
                                if bs isa L1Assign
                                    bm = get(bindings, bs.lhs, nothing)
                                    if bm !== nothing && bm.is_assigned_once
                                        if bs.rhs isa L1Lit && bs.rhs.val isa Model
                                            env[bs.lhs] = _KnownModel(typeof(bs.rhs.val))
                                        elseif bs.rhs isa L1Var && haskey(env, bs.rhs.id)
                                            env[bs.lhs] = env[bs.rhs.id]
                                        end
                                    end
                                end
                                push!(out, bs)
                            end
                            append!(out, trial)
                            continue
                        end
                    end
                end
                resolved = _resolve_concrete_submodel_call(s.measure, env)
                if resolved !== nothing && _try_splice_submodel!(out, s, resolved)
                    continue
                end
                push!(out, s)
            elseif s isa L1If
                push!(out, L1If(s.cond, inline_block(s.then_body), inline_block(s.else_body), s.src))
            elseif s isa L1For
                push!(out, L1For(s.ivar, s.state_var, s.domain, inline_block(s.body), s.inbounds, s.src))
            elseif s isa L1While
                push!(out, L1While(s.cond, inline_block(s.body), s.src))
            else
                push!(out, s)
            end
        end
        return L1Block(out)
    end

    function _try_splice_submodel!(out::Vector{L1Stmt}, site::L1Site, resolved)::Bool
        M, cnames, ordered_args, nt_expr = resolved
        Tag2 = M.parameters[2]
        Id2 = M.parameters[3]::UInt64
        child_mod = parentmodule(Tag2)
        sub_V_key = if ordered_args === nothing && site.measure isa L1Var &&
                       get(env, (site.measure::L1Var).id, nothing) isa _KnownClosureArg
            (env[(site.measure::L1Var).id]::_KnownClosureArg).V
        else
            nothing
        end
        key = (child_mod, Id2, sub_V_key)
        # Also block unguarded direct recursion `(child_mod, Id2, nothing)` if `(child_mod, Id2, ...)` is active
        if sub_V_key === nothing
            any(k -> k[1] === child_mod && k[2] == Id2, active_stack) && return false
        else
            key in active_stack && return false
        end

        obs_status = _submodel_nt_status(obsT, site.path)
        par_status = _submodel_nt_status(parsT, site.path)

        raw_child = try_lookup_ir(child_mod, Id2)
        raw_child isa L1Model || return false
        child_ir = raw_child::L1Model
        _returns_are_tail_only(child_ir.body) || return false

        direct_single_site = (obs_status === :non_nt || par_status === :non_nt)
        if direct_single_site
            _single_identity_return_site(child_ir) === nothing && return false
        end

        # Create fresh bindings in parent table for every non-global child binding
        remap = Dict{BindingId,BindingId}()
        for (cbid, cbm) in child_ir.bindings
            cbm.kind === :global && continue
            remap[cbid] = fresh_binding!(cbm, true)
        end

        spliced = L1Stmt[]
        child_site_set = Set{Symbol}(child_ir.sites)

        if ordered_args !== nothing
            for (idx, caid) in enumerate(child_ir.args)
                cname = cnames[idx]
                arg_ex = ordered_args[idx]
                if cname in child_site_set
                    arg_ex = L1Call(
                        L1Global(GlobalRef(Tilde, :_copy_site_arg_val)),
                        L1Expr[arg_ex],
                    )
                end
                push!(spliced, L1Assign(remap[caid], arg_ex, site.src))
                # Propagate static model values passed as arguments into the child!
                if ordered_args[idx] isa L1Var && haskey(env, (ordered_args[idx]::L1Var).id)
                    sv_arg = env[(ordered_args[idx]::L1Var).id]
                    env[remap[caid]] = sv_arg isa _KnownClosureArg ?
                                       _KnownClosureArg(sv_arg.M, sv_arg.V, remap[caid]) : sv_arg
                elseif ordered_args[idx] isa L1Lit && (ordered_args[idx]::L1Lit).val isa Model
                    env[remap[caid]] = _KnownModel(typeof((ordered_args[idx]::L1Lit).val))
                elseif ordered_args[idx] isa L1Lit && (ordered_args[idx]::L1Lit).val isa ModelClosure &&
                       isconcretetype(typeof((ordered_args[idx]::L1Lit).val))
                    CT = typeof((ordered_args[idx]::L1Lit).val)
                    if isconcretetype(CT.parameters[1]) && CT.parameters[1] <: Model
                        env[remap[caid]] = _KnownClosureArg(CT.parameters[1]::DataType, CT.parameters[2]::DataType, remap[caid])
                    end
                end
            end
        else
            nt_tmp = fresh_temp!(:_sub_args)
            push!(spliced, L1Assign(nt_tmp, nt_expr::L1Expr, site.src))
            # Check static argument types if `nt_expr` came from `_KnownClosureArg`
            sub_V = if site.measure isa L1Var && get(env, (site.measure::L1Var).id, nothing) isa _KnownClosureArg
                (env[(site.measure::L1Var).id]::_KnownClosureArg).V
            else
                Any
            end
            for (idx, caid) in enumerate(child_ir.args)
                cname = cnames[idx]
                prop_ex = L1Call(
                    L1Global(GlobalRef(Core, :getfield)),
                    L1Expr[L1Var(nt_tmp), L1Lit(cname)],
                )
                if cname in child_site_set
                    prop_ex = L1Call(
                        L1Global(GlobalRef(Tilde, :_copy_site_arg_val)),
                        L1Expr[prop_ex],
                    )
                end
                push!(spliced, L1Assign(remap[caid], prop_ex, site.src))
                FT = _nt_field_type(sub_V, cname)
                if FT isa DataType && isconcretetype(FT)
                    if FT <: Model
                        env[remap[caid]] = _KnownModel(FT)
                    elseif FT <: ModelClosure && isconcretetype(FT.parameters[1]) && FT.parameters[1] <: Model
                        env[remap[caid]] = _KnownClosureArg(FT.parameters[1]::DataType, FT.parameters[2]::DataType, remap[caid])
                    end
                end
            end
        end

        remapped_body = if direct_single_site
            # Map the child's single identity-returned site directly onto `site.path`
            remapped_raw = _remap_l1_block(child_ir.body, remap, ())
            L1Block(
                L1Stmt[
                    st isa L1Site ? L1Site(site.path, st.target, st.optic, st.measure, st.src) : st
                    for st in remapped_raw.stmts
                ],
            )
        else
            _remap_l1_block(child_ir.body, remap, site.path.segments)
        end
        child_nt_ex = _make_l1_namedtuple(
            child_ir.sites,
            L1Expr[L1Var(remap[child_ir.site_targets[s]]) for s in child_ir.sites],
        )

        body_with_target = if child_ir.has_return
            L1Block(_bind_tail_returns(remapped_body, site.target, child_nt_ex, site.src))
        else
            L1Block(L1Stmt[remapped_body.stmts..., L1Assign(site.target, child_nt_ex, site.src)])
        end

        push!(active_stack, key)
        inlined_child_blk = inline_block(body_with_target)
        pop!(active_stack)

        append!(out, spliced)
        append!(out, inlined_child_blk.stmts)
        return true
    end

    new_body = inline_block(ir.body)
    return L1Model(
        ir.mod,
        copy(ir.args),
        copy(ir.sites),
        copy(ir.site_targets),
        bindings,
        new_body,
        ir.has_return,
    )
end

@inline _copy_site_arg_val(x) = rmap(_copy_arg, x)
