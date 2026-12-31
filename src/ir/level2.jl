# Level 2 IR: Explicit loop structure (`L2MapLoop` vs `L2UnfoldLoop` with
# loop-carried state bindings), site source classification (`SRC_OBS`, `SRC_PAR`,
# `SRC_ARG_DEFAULT`, `SRC_FRESH`), and backward liveness / dead-write elimination
# (spec §5.1, §5.5; P2 design §5.5).

@enum SiteSource::UInt8 begin
    SRC_OBS = 1
    SRC_PAR = 2
    SRC_ARG_DEFAULT = 3
    SRC_FRESH = 4
end

abstract type L2Stmt end

struct L2Region
    stmts::Vector{L2Stmt}
end

struct L2Site <: L2Stmt
    path::SitePath
    source::SiteSource
    target::BindingId
    optic::L1Optic
    measure::L1Expr
    target_is_live::Bool
    needs_target_update::Bool
    may_be_submodel::Bool
    src::SourceRef
end

struct L2Assign <: L2Stmt
    lhs::BindingId
    rhs::L1Expr
    src::SourceRef
end

struct L2TypeDecl <: L2Stmt
    var::BindingId
    ty::L1Expr
    src::SourceRef
end

struct L2SetIndex <: L2Stmt
    arr::L1Expr
    val::L1Expr
    indices::Vector{L1Expr}
    src::SourceRef
end

struct L2If <: L2Stmt
    cond::L1Expr
    then_region::L2Region
    else_region::L2Region
    src::SourceRef
end

# Conditional-independence / product-factorizable loop (no carried outer bindings,
# no `break`/`return`, indexed site writes depend only on the loop index `ivar`).
struct L2MapLoop <: L2Stmt
    ivar::BindingId
    domain::L1Expr
    reads::Vector{BindingId}
    body::L2Region
    inbounds::Bool
    src::SourceRef
end

# Sequential / stateful loop θ-node with explicit loop-carried bindings.
struct L2UnfoldLoop <: L2Stmt
    ivar::Union{Nothing,BindingId}
    state_var::Union{Nothing,BindingId}
    domain_or_cond::L1Expr
    is_for::Bool
    carried::Vector{BindingId}
    has_early_exit::Bool
    body::L2Region
    inbounds::Bool
    src::SourceRef
end

struct L2Return <: L2Stmt
    val::L1Expr
    src::SourceRef
end

struct L2Break <: L2Stmt
    is_continue::Bool
    src::SourceRef
end

struct L2Inbounds <: L2Stmt
    push_val::Union{Bool,Symbol}
    src::SourceRef
end

struct L2ExprStmt <: L2Stmt
    expr::L1Expr
    src::SourceRef
end

struct L2Model
    mod::Module
    args::Vector{BindingId}
    arg_sources::Dict{BindingId,SiteSource}
    top_sites::Vector{Symbol}
    top_site_targets::Dict{Symbol,BindingId}
    site_paths::Vector{SitePath}
    path_sources::Dict{SitePath,SiteSource}
    bindings::Dict{BindingId,BindingMeta}
    # Submodels with an observation, which may cover only some of their variables
    observed_submodels::Set{SitePath}
    # The ones with other values among the parameters. The two have to be merged.
    split_paths::Set{SitePath}
    # Arrays that are the data themselves (see `_find_data_targets`)
    data_targets::Dict{BindingId,SitePath}
    body::L2Region
    has_return::Bool
    needs_params_tuple::Bool
end

###############################################################################
# Static site-source & submodel-possibility helpers

function _has_nested_path(@nospecialize(NT), path::SitePath)::Bool
    cur = NT
    for (idx, seg) in enumerate(path.segments)
        (cur isa Type && cur <: NamedTuple) || return false
        names = fieldnames(cur)
        pos = findfirst(==(seg), names)
        pos === nothing && return false
        if idx < length(path.segments)
            cur = try
                fieldtype(cur, pos)
            catch
                return false
            end
        end
    end
    return true
end

# Is the value at `path` a `NamedTuple`, as it is for a submodel?
function _has_nested_namedtuple(@nospecialize(NT), path::SitePath)::Bool
    _has_nested_path(NT, path) || return false
    cur = NT
    for seg in path.segments
        cur = fieldtype(cur, seg)
    end
    return cur <: NamedTuple
end

function _known_non_submodel_measure(ex::L1Expr)::Bool
    if ex isa L1Measure
        if ex.head === :leaf_call
            return true
        elseif ex.head in (:power, :iid) && !isempty(ex.args)
            return _known_non_submodel_measure(ex.args[1])
        end
    elseif ex isa L1BlockExpr
        return _known_non_submodel_measure(ex.result)
    end
    return false
end

"""
    _find_data_targets(ir, arg_ids, reassigned, path_sources)

The local arrays that `ir` fills with `y[i] ~ …` but never allocates, where the observations or
parameters hold `y`. Such a variable can be the data's array: no copy, and nothing to write.

This needs every `y[i]` to be the value of its site, so it excludes measures that may be
submodels, and arrays that other code writes to.
"""
function _find_data_targets(ir::L1Model, arg_ids, reassigned, path_sources)
    found = Dict{BindingId,SitePath}()
    excluded = union(arg_ids, reassigned)
    function visit(blk::L1Block)
        for s in blk.stmts
            if s isa L1Site
                ok = s.optic isa L1IndexOptic &&
                     path_sources[s.path] in (SRC_OBS, SRC_PAR) &&
                     _known_non_submodel_measure(s.measure) &&
                     get!(found, s.target, s.path) == s.path
                ok || push!(excluded, s.target)
            elseif s isa L1SetIndex
                _collect_free_bindings_expr!(excluded, s.arr)
            elseif s isa L1If
                visit(s.then_body)
                visit(s.else_body)
            elseif s isa L1For || s isa L1While
                visit(s.body)
            end
        end
    end
    visit(ir.body)
    return filter!(p -> !(p.first in excluded), found)
end

function _config_consumes_params_or_return(@nospecialize(cfgT))::Symbol
    if cfgT <: LogdensityConfig || cfgT <: InsupportConfig ||
       cfgT <: RandConfig || cfgT <: MeasuresConfig || cfgT <: BasemeasureConfig
        return :none
    else
        # `PredictConfig` (or custom `AbstractConfig`) returns `r` (or `_params` if no explicit `return`).
        return :return_or_params
    end
end

function _config_is_readonly_eval(@nospecialize(cfgT))::Bool
    return cfgT <: LogdensityConfig || cfgT <: InsupportConfig
end

###############################################################################
# Assigned / read binding sets & loop classification

function _collect_assigned_bindings!(
    assigns::Set{BindingId},
    site_targets::Set{BindingId},
    mutated_arrays::Set{BindingId},
    has_exit::Base.RefValue{Bool},
    blk::L1Block,
)
    for s in blk.stmts
        if s isa L1Assign
            push!(assigns, s.lhs)
            _collect_expr_assigns!(assigns, s.rhs)
        elseif s isa L1Site
            push!(site_targets, s.target)
            _collect_expr_assigns!(assigns, s.measure)
        elseif s isa L1SetIndex
            s.arr isa L1Var && push!(mutated_arrays, (s.arr::L1Var).id)
            _collect_expr_assigns!(assigns, s.arr)
            _collect_expr_assigns!(assigns, s.val)
            foreach(i -> _collect_expr_assigns!(assigns, i), s.indices)
        elseif s isa L1If
            _collect_expr_assigns!(assigns, s.cond)
            _collect_assigned_bindings!(assigns, site_targets, mutated_arrays, has_exit, s.then_body)
            _collect_assigned_bindings!(assigns, site_targets, mutated_arrays, has_exit, s.else_body)
        elseif s isa L1For
            _collect_expr_assigns!(assigns, s.domain)
            inner_exit = Ref(false)
            _collect_assigned_bindings!(assigns, site_targets, mutated_arrays, inner_exit, s.body)
        elseif s isa L1While
            _collect_expr_assigns!(assigns, s.cond)
            inner_exit = Ref(false)
            _collect_assigned_bindings!(assigns, site_targets, mutated_arrays, inner_exit, s.body)
        elseif s isa L1Break
            s.is_continue || (has_exit[] = true)
        elseif s isa L1Return
            has_exit[] = true
            _collect_expr_assigns!(assigns, s.val)
        elseif s isa L1ExprStmt
            _collect_expr_assigns!(assigns, s.expr)
        end
    end
end

function _collect_expr_assigns!(assigns::Set{BindingId}, ex::L1Expr)
    if ex isa L1BlockExpr
        dummy_s = Set{BindingId}()
        dummy_m = Set{BindingId}()
        dummy_e = Ref(false)
        _collect_assigned_bindings!(assigns, dummy_s, dummy_m, dummy_e, ex.block)
        _collect_expr_assigns!(assigns, ex.result)
    elseif ex isa L1Tuple
        foreach(a -> _collect_expr_assigns!(assigns, a), ex.args)
    elseif ex isa L1Call
        _collect_expr_assigns!(assigns, ex.fn)
        foreach(a -> _collect_expr_assigns!(assigns, a), ex.args)
    elseif ex isa L1KwCall || ex isa L1Measure
        _collect_expr_assigns!(assigns, ex.fn)
        for (_, v) in ex.kwargs
            _collect_expr_assigns!(assigns, v)
        end
        foreach(a -> _collect_expr_assigns!(assigns, a), ex.args)
    elseif ex isa L1Lambda
        foreach(c -> _collect_expr_assigns!(assigns, c), ex.captures)
    elseif ex isa L1ShortCircuit
        _collect_expr_assigns!(assigns, ex.lhs)
        _collect_expr_assigns!(assigns, ex.rhs)
    end
end

# Check whether every `L1Site` in `blk` is an indexed write `arr[ivar]` whose target
# array `arr` is never read anywhere in `blk` (save as the implicit container of `arr[ivar] ~ ...`).
function _sites_are_disjoint_map_writes(
    blk::L1Block,
    ivar::BindingId,
    pure_body_reads::Set{BindingId},
)::Bool
    function check_blk(b::L1Block)
        for s in b.stmts
            if s isa L1Site
                (s.optic isa L1IndexOptic &&
                 length((s.optic::L1IndexOptic).indices) == 1 &&
                 (s.optic::L1IndexOptic).indices[1] == L1Var(ivar)) || return false
                s.target in pure_body_reads && return false
            elseif s isa L1If
                (check_blk(s.then_body) && check_blk(s.else_body)) || return false
            elseif s isa L1For || s isa L1While
                return false
            end
        end
        return true
    end
    return check_blk(blk)
end

# Collect reads inside `blk` EXCEPT the implicit `s.target` container reference of `L1Site`!
function _collect_explicit_reads!(out::Set{BindingId}, blk::L1Block)
    for s in blk.stmts
        if s isa L1Site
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
            _collect_explicit_reads!(out, s.then_body)
            _collect_explicit_reads!(out, s.else_body)
        elseif s isa L1For
            _collect_free_bindings_expr!(out, s.domain)
            _collect_explicit_reads!(out, s.body)
        elseif s isa L1While
            _collect_free_bindings_expr!(out, s.cond)
            _collect_explicit_reads!(out, s.body)
        elseif s isa L1Return
            _collect_free_bindings_expr!(out, s.val)
        elseif s isa L1ExprStmt
            _collect_free_bindings_expr!(out, s.expr)
        end
    end
    return out
end

###############################################################################
# Lowering `L1Model` -> `L2Model` with backward liveness & dead-write elimination

"""
    lower_to_l2(ir::L1Model, argsT::Type, obsT::Type, parsT::Type, cfgT::Type) -> L2Model

Lower an (already submodel-inlined) `L1Model` to Level 2 IR (`L2Model`),
classifying site sources (`obsT > parsT > argsT > fresh`), classifying loops into
`L2MapLoop` vs `L2UnfoldLoop`, and running backward liveness + dead-write
elimination for the target primitive `cfgT`.
"""
function lower_to_l2(
    ir::L1Model,
    @nospecialize(argsT),
    @nospecialize(obsT),
    @nospecialize(parsT),
    @nospecialize(cfgT),
)::L2Model
    arg_name_to_id = Dict{Symbol,BindingId}(ir.bindings[a].name => a for a in ir.args)
    arg_id_set = Set{BindingId}(ir.args)

    # Collect all distinct `SitePath`s in appearance order, and whether each target
    # binding is ever reassigned by a non-site `L1Assign` (such as `x = zeros(3)`).
    site_paths = SitePath[]
    seen_paths = Set{SitePath}()
    reassigned_by_plain = Set{BindingId}()

    function prescan!(blk::L1Block)
        for s in blk.stmts
            if s isa L1Site
                if !(s.path in seen_paths)
                    push!(seen_paths, s.path)
                    push!(site_paths, s.path)
                end
            elseif s isa L1Assign
                push!(reassigned_by_plain, s.lhs)
            elseif s isa L1If
                prescan!(s.then_body)
                prescan!(s.else_body)
            elseif s isa L1For || s isa L1While
                prescan!(s.body)
            end
        end
    end
    prescan!(ir.body)

    path_sources = Dict{SitePath,SiteSource}()
    for p in site_paths
        src = if _has_nested_path(obsT, p)
            SRC_OBS
        elseif _has_nested_path(parsT, p)
            SRC_PAR
        elseif length(p.segments) == 1 && haskey(arg_name_to_id, p.segments[1])
            SRC_ARG_DEFAULT
        else
            SRC_FRESH
        end
        path_sources[p] = src
    end
    observed_submodels = Set{SitePath}(p for p in site_paths if _has_nested_namedtuple(obsT, p))
    split_paths = Set{SitePath}(p for p in observed_submodels if _has_nested_namedtuple(parsT, p))

    arg_sources = Dict{BindingId,SiteSource}()
    for aid in ir.args
        aname = ir.bindings[aid].name
        p = SitePath(aname)
        arg_sources[aid] = get(path_sources, p, SRC_ARG_DEFAULT)
    end

    data_targets = _find_data_targets(ir, arg_id_set, reassigned_by_plain, path_sources)
    demand = _config_consumes_params_or_return(cfgT)
    needs_params_tuple = (demand === :return_or_params) && !ir.has_return
    readonly_eval = _config_is_readonly_eval(cfgT)

    # Initial live-out set at the end of `ir.body`
    live_at_exit = Set{BindingId}()
    if needs_params_tuple
        for s in ir.sites
            haskey(ir.site_targets, s) && push!(live_at_exit, ir.site_targets[s])
        end
    end

    # Forward set of bindings defined before each statement + backward liveness!
    function lower_block(
        blk::L1Block,
        defined_before_in::Set{BindingId},
        live_out_in::Set{BindingId},
    )::Tuple{L2Region,Set{BindingId}}
        n = length(blk.stmts)
        # 1. Forward pass: record `defined_before[i]` for each statement `i`
        defs_before = Vector{Set{BindingId}}(undef, n)
        cur_defs = copy(defined_before_in)
        for i in 1:n
            defs_before[i] = copy(cur_defs)
            _add_defined_bindings!(cur_defs, blk.stmts[i])
        end

        # 2. Backward pass: compute liveness and build `L2Stmt`s in reverse
        l2_rev = Vector{L2Stmt}(undef, n)
        live = copy(live_out_in)
        for i in n:-1:1
            s = blk.stmts[i]
            l2_s, live = _lower_stmt_backward(s, defs_before[i], live)
            l2_rev[i] = l2_s
        end
        return (L2Region(l2_rev), live)
    end

    function _add_defined_bindings!(defs::Set{BindingId}, s::L1Stmt)
        if s isa L1Assign
            push!(defs, s.lhs)
        elseif s isa L1Site
            push!(defs, s.target)
        elseif s isa L1If
            d1 = copy(defs)
            d2 = copy(defs)
            foreach(st -> _add_defined_bindings!(d1, st), s.then_body.stmts)
            foreach(st -> _add_defined_bindings!(d2, st), s.else_body.stmts)
            union!(defs, d1, d2)
        elseif s isa L1For || s isa L1While
            foreach(st -> _add_defined_bindings!(defs, st), s.body.stmts)
        end
    end

    function _lower_stmt_backward(
        s::L1Stmt,
        defined_before::Set{BindingId},
        live_after::Set{BindingId},
    )::Tuple{L2Stmt,Set{BindingId}}
        if s isa L1Site
            src_kind = path_sources[s.path]
            is_live = s.target in live_after && !haskey(data_targets, s.target)
            may_sub = !_known_non_submodel_measure(s.measure)

            # Determine if `target` local variable actually needs updating!
            # 1. If `!is_live` and we're not using `target` to assemble latent output: dead write!
            # 2. Even if `is_live`, in `readonly_eval` (`logdensityof`/`insupportof`), if
            #    `s.target` is an un-rebound argument loaded straight from `_obs` or `_pars`
            #    and `!may_sub`, `target` already holds the exact observed/parameter container,
            #    so writing `zj` back into `target` is a guaranteed no-op!
            already_holds_val = readonly_eval && !may_sub &&
                                (src_kind in (SRC_OBS, SRC_PAR)) &&
                                (s.target in arg_id_set) &&
                                !(s.target in reassigned_by_plain)
            needs_upd = is_live && !already_holds_val

            live_before = copy(live_after)
            if s.optic isa L1IdentityOptic
                delete!(live_before, s.target)
            elseif needs_upd
                push!(live_before, s.target)
            end
            _collect_optic_reads!(live_before, s.optic)
            _collect_free_bindings_expr!(live_before, s.measure)

            return (
                L2Site(s.path, src_kind, s.target, s.optic, s.measure, is_live, needs_upd, may_sub, s.src),
                live_before,
            )
        elseif s isa L1Assign
            live_before = copy(live_after)
            delete!(live_before, s.lhs)
            _collect_free_bindings_expr!(live_before, s.rhs)
            return (L2Assign(s.lhs, s.rhs, s.src), live_before)
        elseif s isa L1TypeDecl
            live_before = copy(live_after)
            _collect_free_bindings_expr!(live_before, s.ty)
            return (L2TypeDecl(s.var, s.ty, s.src), live_before)
        elseif s isa L1SetIndex
            live_before = copy(live_after)
            _collect_free_bindings_expr!(live_before, s.arr)
            _collect_free_bindings_expr!(live_before, s.val)
            foreach(i -> _collect_free_bindings_expr!(live_before, i), s.indices)
            return (L2SetIndex(s.arr, s.val, s.indices, s.src), live_before)
        elseif s isa L1Return
            live_before = Set{BindingId}()
            if demand === :return_or_params
                _collect_free_bindings_expr!(live_before, s.val)
            end
            return (L2Return(s.val, s.src), live_before)
        elseif s isa L1Break || s isa L1Inbounds
            out_s = s isa L1Break ? L2Break(s.is_continue, s.src) : L2Inbounds(s.push_val, s.src)
            return (out_s, copy(live_after))
        elseif s isa L1ExprStmt
            live_before = copy(live_after)
            _collect_free_bindings_expr!(live_before, s.expr)
            return (L2ExprStmt(s.expr, s.src), live_before)
        elseif s isa L1If
            then_reg, live_t = lower_block(s.then_body, defined_before, live_after)
            else_reg, live_e = lower_block(s.else_body, defined_before, live_after)
            live_before = union(live_t, live_e)
            _collect_free_bindings_expr!(live_before, s.cond)
            return (L2If(s.cond, then_reg, else_reg, s.src), live_before)
        elseif s isa L1For
            assigns = Set{BindingId}()
            site_targs = Set{BindingId}()
            mut_arrs = Set{BindingId}()
            has_exit = Ref(false)
            _collect_assigned_bindings!(assigns, site_targs, mut_arrs, has_exit, s.body)

            explicit_reads = _collect_explicit_reads!(Set{BindingId}(), s.body)

            # Fixed-point live-out of loop body = `live_after ∪ (reads_in_body_from_before_or_prev_iter)`
            body_defs = union(defined_before, Set{BindingId}((s.ivar,)), assigns, site_targs)
            # Two backward passes reach exact liveness fixpoint across loop back-edge!
            _, live_iter1 = lower_block(s.body, union(defined_before, Set{BindingId}((s.ivar,))), live_after)
            loop_live_out = union(live_after, delete!(copy(live_iter1), s.ivar))
            body_reg, live_body_in = lower_block(
                s.body,
                union(defined_before, Set{BindingId}((s.ivar,))),
                loop_live_out,
            )

            carried_set = union(
                intersect(assigns, union(defined_before, live_after)),
                intersect(mut_arrs, union(defined_before, live_after)),
            )
            delete!(carried_set, s.ivar)

            is_map = isempty(carried_set) &&
                     !has_exit[] &&
                     isempty(intersect(mut_arrs, defined_before)) &&
                     _sites_are_disjoint_map_writes(s.body, s.ivar, explicit_reads)

            if !is_map
                for st in site_targs
                    (st in explicit_reads || st in live_after || st in defined_before) && push!(carried_set, st)
                end
            end

            live_before = union(copy(live_after), delete!(copy(live_body_in), s.ivar))
            _collect_free_bindings_expr!(live_before, s.domain)

            if is_map
                outer_reads = sort!(
                    collect(intersect(explicit_reads, defined_before));
                    by = b -> b.id,
                )
                return (
                    L2MapLoop(s.ivar, s.domain, outer_reads, body_reg, s.inbounds, s.src),
                    live_before,
                )
            else
                carried_vec = sort!(collect(carried_set); by = b -> b.id)
                return (
                    L2UnfoldLoop(
                        s.ivar,
                        s.state_var,
                        s.domain,
                        true,
                        carried_vec,
                        has_exit[],
                        body_reg,
                        s.inbounds,
                        s.src,
                    ),
                    live_before,
                )
            end
        elseif s isa L1While
            assigns = Set{BindingId}()
            site_targs = Set{BindingId}()
            mut_arrs = Set{BindingId}()
            has_exit = Ref(false)
            _collect_assigned_bindings!(assigns, site_targs, mut_arrs, has_exit, s.body)

            cond_reads = free_bindings(s.cond)
            _, live_iter1 = lower_block(s.body, defined_before, union(live_after, cond_reads))
            loop_live_out = union(live_after, cond_reads, live_iter1)
            body_reg, live_body_in = lower_block(s.body, defined_before, loop_live_out)

            carried_set = union(
                intersect(union(assigns, site_targs, mut_arrs), union(defined_before, live_after, cond_reads)),
            )
            carried_vec = sort!(collect(carried_set); by = b -> b.id)

            live_before = union(copy(live_after), cond_reads, live_body_in)
            return (
                L2UnfoldLoop(
                    nothing,
                    nothing,
                    s.cond,
                    false,
                    carried_vec,
                    has_exit[],
                    body_reg,
                    false,
                    s.src,
                ),
                live_before,
            )
        end
        error("Tilde internal error: unhandled L1Stmt $(typeof(s))")
    end

    init_defined = union(Set{BindingId}(ir.args), keys(data_targets))
    body_l2, _ = lower_block(ir.body, init_defined, live_at_exit)

    return L2Model(
        ir.mod,
        copy(ir.args),
        arg_sources,
        copy(ir.sites),
        copy(ir.site_targets),
        site_paths,
        path_sources,
        copy(ir.bindings),
        observed_submodels,
        split_paths,
        data_targets,
        body_l2,
        ir.has_return,
        needs_params_tuple,
    )
end
