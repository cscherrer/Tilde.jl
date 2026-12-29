# Bottom-up lifting of inner closures on `Base.JuliaLowering`-resolved
# `LoweredSyntax` (`JNode` + `BindingId`s) to zero-overhead
# `RuntimeGeneratedFunction`s wrapped in `Tilde.Closure` (spec §3, §5.3).

"""
    Closure(f, captures)

A lambda from a model body. `f` takes the captured values first, then the
lambda's own arguments, so calling the closure costs no more than calling a
function defined at top level.
"""
struct Closure{F,C<:Tuple} <: Function
    f::F
    captures::C
end

@inline (c::Closure)(args...) = c.f(c.captures..., args...)

# `invokelatest`, because `init_module!` may have just defined the module's cache.
lifted_function(mod::Module, fexpr::Expr) = Base.invokelatest(new_lifted_function, mod, fexpr)

# The cache keeps the body, so the function needs no reference to it. Without
# one it has no fields, and a `Closure` holds only its captured values.
function new_lifted_function(mod::Module, fexpr::Expr)
    f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(mod, mod, fexpr; opaque_closures = false)
    return RuntimeGeneratedFunctions.drop_expr(f)
end

struct _LiftedClosureSpec
    params::Vector{BindingId}
    capture_ids::Vector{BindingId}
    arg_types::Vector{JNode}
    body_jnode::JNode
    rgf::RuntimeGeneratedFunctions.RuntimeGeneratedFunction
end

# Lift `[method fn_id sig [lambda lb args sparams body]]` into a `JNode`
# `[:lifted_closure spec cap_nodes...]` that preserves the transparent lowered
# lambda body for `L1Lambda` / P3 symbolic lowering while rendering as
# `Closure(rgf, (caps...,))` in `m.body` and residual Level-3 codegen.
function _lift_method_jnode(method_node::JNode, ls::LoweredSyntax)::JNode
    fn_id = method_node.children[1].val::BindingId
    fn_bm = ls.bindings[fn_id]
    sig_node = method_node.children[2]
    lam_node = method_node.children[3]

    caps, is_rec = method_captured_bindings(method_node, ls.bindings)
    if is_rec
        throw(
            ArgumentError(
                "the local function `$(fn_bm.name)` in a model body calls itself$(_loc_suffix(method_node.src)); recursive local functions are not supported, so define it outside the model",
            ),
        )
    end

    # Lift any nested closures inside `lam_node`'s body first (bottom-up!).
    lifted_body = _lift_closures_in_jnode(lam_node.children[4], ls)
    lifted_lam = JNode(
        :lambda,
        lam_node.val,
        JNode[lam_node.children[1], lam_node.children[2], lam_node.children[3], lifted_body],
        lam_node.src,
    )

    raw_args = lifted_lam.children[2].children
    lam_arg_nodes = @view raw_args[2:end]
    param_ids = BindingId[]
    next_bid = isempty(ls.bindings) ? 1 : (maximum(b.id for b in keys(ls.bindings)) + 1)
    for (idx, c) in enumerate(lam_arg_nodes)
        if c.head === :bindingid
            push!(param_ids, c.val::BindingId)
        else
            ubid = BindingId(next_bid)
            next_bid += 1
            uname = Symbol("_unused_", idx)
            ls.bindings[ubid] = BindingMeta(
                ubid, uname, :argument, nothing, false, 0, false, true, false, false, true,
            )
            push!(param_ids, ubid)
        end
    end

    priority = BindingId[caps..., param_ids...]
    sym_map = allocate_local_symbols(lifted_lam, ls.bindings, priority)
    arg_syms = Any[sym_map[pid] for pid in param_ids]

    # Argument type assertions from `sig_node = [call core.svec [function_type #fn] T1 T2 ...]`
    setup = Any[]
    arg_type_nodes = JNode[]
    if sig_node.head === :call && length(sig_node.children) >= 2 + length(lam_arg_nodes)
        has_non_any = false
        for (idx, asym) in enumerate(arg_syms)
            tnode = sig_node.children[2 + idx]
            push!(arg_type_nodes, tnode)
            if !is_core(tnode, :Any)
                has_non_any = true
                tex = jnode_to_expr(tnode, ls.bindings, sym_map)
                push!(setup, :($asym = $asym::$tex))
            end
        end
        has_non_any || empty!(arg_type_nodes)
    end

    body_ex = _jblock_to_expr(lifted_body, ls.bindings, sym_map, LoopLabels(); value_pos = true)
    fbody = if isempty(setup)
        body_ex
    else
        Expr(:block, setup..., body_ex)
    end

    cap_syms = Any[sym_map[c] for c in caps]
    fexpr = Expr(:->, Expr(:tuple, cap_syms..., arg_syms...), fbody)
    rgf = lifted_function(ls.mod, fexpr)

    cap_jnodes = JNode[JNode(:bindingid, c, JNode[], method_node.src) for c in caps]
    spec = _LiftedClosureSpec(param_ids, copy(caps), arg_type_nodes, lifted_body, rgf)
    return JNode(:lifted_closure, spec, cap_jnodes, method_node.src)
end

function _extract_single_method(md_node::JNode)
    md_node.head === :method_defs && length(md_node.children) >= 3 || return nothing
    fn_node = md_node.children[1]
    fn_node.head === :bindingid || return nothing
    methods = JNode[]
    function find_methods!(n::JNode)
        if n.head === :method
            push!(methods, n)
            return
        elseif n.head === :lambda
            return
        end
        for c in n.children
            find_methods!(c)
        end
    end
    find_methods!(md_node)
    length(methods) == 1 || return nothing
    return (fn_node.val::BindingId, methods[1])
end

# Collapse anonymous closure blocks:
#   `[block (function_decl #f) (method_defs #f ...) (removable #f)]` -> `Closure(rgf, ...)`
#   `[block (function_decl #f) (method_defs #f ...) (= lhs (removable #f))]` -> `(= lhs Closure(rgf, ...))`
function _try_collapse_closure_block(blk::JNode, ls::LoweredSyntax)
    blk.head === :block || return nothing
    stmts = JNode[s for s in blk.children if !_is_noop_node(s) && s.head !== :function_decl]
    if length(stmts) == 1 && stmts[1].head === :block
        return _try_collapse_closure_block(stmts[1], ls)
    end
    length(stmts) == 2 || return nothing
    s1, s2 = stmts[1], stmts[2]
    m = _extract_single_method(s1)
    m === nothing && return nothing
    fn_id, method_node = m
    ls.bindings[fn_id].is_internal || return nothing

    if s2.head === :removable && length(s2.children) == 1 && is_binding(s2.children[1], fn_id)
        return _lift_method_jnode(method_node, ls)
    elseif s2.head === :(=) && length(s2.children) == 2 &&
           s2.children[2].head === :removable && length(s2.children[2].children) == 1 &&
           is_binding(s2.children[2].children[1], fn_id)
        closure_node = _lift_method_jnode(method_node, ls)
        lhs_lifted = _lift_closures_in_jnode(s2.children[1], ls)
        return JNode(:(=), nothing, JNode[lhs_lifted, closure_node], s2.src)
    end
    return nothing
end

function _lift_closures_in_jnode(node::JNode, ls::LoweredSyntax)::JNode
    if node.head === :block
        collapsed = _try_collapse_closure_block(node, ls)
        collapsed !== nothing && return collapsed
    elseif node.head === :function_decl
        return JNode(:nothing, nothing, JNode[], node.src)
    elseif node.head === :method_defs
        m = _extract_single_method(node)
        if m !== nothing
            fn_id, method_node = m
            closure_node = _lift_method_jnode(method_node, ls)
            fn_jnode = JNode(:bindingid, fn_id, JNode[], node.src)
            return JNode(:(=), nothing, JNode[fn_jnode, closure_node], node.src)
        end
    end

    isempty(node.children) && return node
    return JNode(
        node.head,
        node.val,
        JNode[_lift_closures_in_jnode(c, ls) for c in node.children],
        node.src,
    )
end

"""
    lift_closures(ls::LoweredSyntax) -> Tuple{LoweredSyntax, Expr}

Lift every inner closure in `ls` to a module-cached `RuntimeGeneratedFunction`
wrapped in `Tilde.Closure`, returning both the closure-free `LoweredSyntax` (for
Level 1 IR construction) and the reconstructed model body `Expr` (for
`#_TILDE_BODIES` / display compatibility).
"""
function lift_closures(ls::LoweredSyntax)::Tuple{LoweredSyntax,Expr}
    lifted_body_jnode = _lift_closures_in_jnode(ls.root_lambda.children[4], ls)
    lifted_root = JNode(
        :lambda,
        ls.root_lambda.val,
        JNode[
            ls.root_lambda.children[1],
            ls.root_lambda.children[2],
            ls.root_lambda.children[3],
            lifted_body_jnode,
        ],
        ls.root_lambda.src,
    )
    lifted_ls = LoweredSyntax(
        ls.mod,
        ls.entry_fn_id,
        ls.arg_ids,
        lifted_root,
        ls.bindings,
        ls.property_destruct_targets,
        ls.src,
    )

    sym_map = allocate_local_symbols(lifted_root, ls.bindings, ls.arg_ids)
    body_ex = _jblock_to_expr(lifted_body_jnode, ls.bindings, sym_map, LoopLabels(); value_pos = false)
    body_block = Meta.isexpr(body_ex, :block) ? body_ex : Expr(:block, body_ex)
    return (lifted_ls, body_block)
end

###############################################################################
# Display

"""
    display_body(ex, mod::Module)

The model body `ex` from module `mod` as a user would write it: each lifted
closure is shown as a lambda again, and globals qualified with `mod` lose the
qualification.
"""
function display_body(ex, mod::Module)
    MacroTools.postwalk(ex) do x
        x isa GlobalRef && x.mod === mod && return x.name
        is_lifted_closure(x) || return x
        fexpr = RuntimeGeneratedFunctions.get_expression(x.args[2])
        ncaptures = length(x.args[3].args)
        params = fexpr.args[1].args[(ncaptures + 1):end]
        return Expr(:->, Expr(:tuple, params...), display_body(fexpr.args[2], mod))
    end
end

function is_lifted_closure(x)
    Meta.isexpr(x, :call, 3) &&
        x.args[1] === Closure &&
        x.args[2] isa RuntimeGeneratedFunctions.RuntimeGeneratedFunction
end
