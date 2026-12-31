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

# Print the source, and then the values it uses from outside: `x -> α + β * x, with α = 1.0, β = 2.0`
function Base.show(io::IO, c::Closure{<:RuntimeGeneratedFunctions.RuntimeGeneratedFunction})
    fexpr = RuntimeGeneratedFunctions.get_expression(c.f)
    names = fexpr.args[1].args
    n = length(c.captures)
    params = names[(n + 1):end]
    lhs = length(params) == 1 && params[1] isa Symbol ? params[1] : Expr(:tuple, params...)
    print(io, _one_line(Expr(:->, lhs, _only_statement(display_body(fexpr.args[2], @__MODULE__)))))
    n == 0 && return nothing
    print(io, ", with ")
    join(io, (string(k, " = ", repr(v; context = io)) for (k, v) in zip(names, c.captures)), ", ")
end
Base.show(io::IO, ::MIME"text/plain", c::Closure{<:RuntimeGeneratedFunctions.RuntimeGeneratedFunction}) =
    show(io, c)

_only_statement(ex) = Meta.isexpr(ex, :block, 1) ? ex.args[1] : ex
_one_line(ex) = Base.replace(string(ex), r"^(\w+)->" => s"\1 -> ")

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

function _is_namedtuple_apply_type(fn)
    Meta.isexpr(fn, :call, 3) || return nothing
    ap = fn.args[1]
    (ap === :apply_type || ap == GlobalRef(Core, :apply_type)) || return nothing
    nt_ref = fn.args[2]
    (nt_ref === :NamedTuple || nt_ref == GlobalRef(Core, :NamedTuple) || nt_ref == GlobalRef(Base, :NamedTuple)) ||
        return nothing
    ktup = fn.args[3]
    Meta.isexpr(ktup, :tuple) || return nothing
    ks = Symbol[]
    for k in ktup.args
        if k isa QuoteNode && k.value isa Symbol
            push!(ks, k.value)
        elseif k isa Symbol
            push!(ks, k)
        else
            return nothing
        end
    end
    return ks
end

function _extract_val_exponent(v)
    if v isa Val && !isempty(typeof(v).parameters)
        return typeof(v).parameters[1]
    elseif Meta.isexpr(v, :call, 1) && Meta.isexpr(v.args[1], :call, 3)
        inner = v.args[1]
        ap = inner.args[1]
        vt = inner.args[2]
        if (ap === :apply_type || ap == GlobalRef(Core, :apply_type)) &&
           (vt === :Val || vt == GlobalRef(Base, :Val) || vt == Val)
            return inner.args[3]
        end
    elseif Meta.isexpr(v, :call, 1) && Meta.isexpr(v.args[1], :curly, 2) &&
           (v.args[1].args[1] === :Val || v.args[1].args[1] == Val)
        return v.args[1].args[2]
    end
    return nothing
end

function _unsugar_display_node(x, mod::Module)
    if x isa GlobalRef
        if x.mod === mod || x.mod === Base || x.mod === Core ||
           x.mod === Tilde || x.mod === MeasureTheory || x.mod === MeasureBase
            return x.name
        end
        return x
    elseif x isa AbstractModel
        return convert(Expr, x)
    elseif x isa AbstractConditionalModel && isempty(observations(x))
        m_ex = convert(Expr, model(x))
        av = argvals(x)
        isempty(av) && return Expr(:call, m_ex)
        kws = Any[Expr(:kw, k, _unsugar_display_node(v, mod)) for (k, v) in pairs(av)]
        return Expr(:call, m_ex, kws...)
    elseif is_lifted_closure(x)
        fexpr = RuntimeGeneratedFunctions.get_expression(x.args[2])
        ncaptures = length(x.args[3].args)
        params = fexpr.args[1].args[(ncaptures + 1):end]
        b = display_body(fexpr.args[2], mod)
        if Meta.isexpr(b, :block) && length(b.args) == 1
            b = b.args[1]
        end
        lhs = length(params) == 1 && params[1] isa Symbol ? params[1] : Expr(:tuple, params...)
        return Expr(:->, lhs, b)
    elseif Meta.isexpr(x, :->, 2)
        lhs, rhs = x.args[1], x.args[2]
        if Meta.isexpr(lhs, :tuple) && length(lhs.args) == 1 && lhs.args[1] isa Symbol
            lhs = lhs.args[1]
        end
        if Meta.isexpr(rhs, :block) && length(rhs.args) == 1
            rhs = rhs.args[1]
        end
        return Expr(:->, lhs, rhs)
    elseif Meta.isexpr(x, :block)
        kept = Any[]
        for st in x.args
            st isa LineNumberNode && continue
            Meta.isexpr(st, :local) && continue
            Meta.isexpr(st, :block) ? append!(kept, st.args) : push!(kept, st)
        end
        return Expr(:block, _inline_temporaries!(kept)...)
    elseif Meta.isexpr(x, (:call, :(=), :kw)) && any(a -> Meta.isexpr(a, :block, 1), x.args)
        return _unsugar_display_node(Expr(x.head, map(_only_statement, x.args)...), mod)
    elseif x isa QuoteNode && !(x.value isa Union{Symbol,Expr,QuoteNode})
        return x.value
    elseif Meta.isexpr(x, :call, 2) && Meta.isexpr(x.args[2], :parameters)
        # `f(; a = 1)` -> `f(a = 1)`, but `f(; a, b = 1)` stays as it is
        kws = Any[Meta.isexpr(k, :kw) && k.args[1] === k.args[2] ? k.args[1] : k for k in x.args[2].args]
        all(k -> Meta.isexpr(k, :kw), kws) && return Expr(:call, x.args[1], kws...)
        return Expr(:call, x.args[1], Expr(:parameters, kws...))
    elseif Meta.isexpr(x, :call) && !isempty(x.args)
        fn = x.args[1]
        cargs = @view x.args[2:end]
        # `(Core.apply_type(Core.NamedTuple, (:a, :b)))((va, vb))` -> `(; a, b)` or `(a = va, b = vb)`
        if length(cargs) == 1
            ks = _is_namedtuple_apply_type(fn)
            if ks !== nothing && Meta.isexpr(cargs[1], :tuple) && length(cargs[1].args) == length(ks)
                vs = cargs[1].args
                if !isempty(ks) && all(i -> vs[i] === ks[i], eachindex(ks))
                    return Expr(:tuple, Expr(:parameters, ks...))
                else
                    return Expr(:tuple, Any[Expr(:(=), ks[i], vs[i]) for i in eachindex(ks)]...)
                end
            end
        end
        if (fn === :vect || fn == GlobalRef(Base, :vect))
            return Expr(:vect, cargs...)
        elseif (fn === :tuple || fn == GlobalRef(Core, :tuple) || fn == GlobalRef(Base, :tuple))
            return Expr(:tuple, cargs...)
        elseif (fn === :getproperty || fn == GlobalRef(Base, :getproperty)) &&
               length(cargs) == 2 && cargs[2] isa QuoteNode && cargs[2].value isa Symbol
            return Expr(:., cargs[1], cargs[2])
        elseif (fn === :getindex || fn == GlobalRef(Base, :getindex)) && length(cargs) >= 2
            return Expr(:ref, cargs...)
        elseif (fn === :literal_pow || fn == GlobalRef(Base, :literal_pow)) && length(cargs) == 3
            p = _extract_val_exponent(cargs[3])
            p !== nothing && return Expr(:call, cargs[1], cargs[2], p)
        elseif (fn === :_l1_if_expr_ || fn == GlobalRef(Tilde, :_l1_if_expr_)) && length(cargs) == 3
            return Expr(:if, cargs[1], cargs[2], cargs[3])
        elseif (fn === :_copy_site_arg_val || fn == GlobalRef(Tilde, :_copy_site_arg_val)) && length(cargs) == 1
            return cargs[1]
        end
    end
    return x
end

# Lowering names some arguments, as in `tmp_4 = α + x; Bernoulli(logitp = tmp_4)`. Put them back.
function _inline_temporaries!(stmts)
    i = 1
    while i < length(stmts)
        st = stmts[i]
        if Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol && occursin(r"^_?tmp_\d+$", string(st.args[1]))
            name, val = st.args
            uses(ex) = (n = 0; MacroTools.postwalk(y -> (n += y === name; y), ex); n)
            if uses(stmts[i + 1]) == 1 && sum(uses, stmts) == 2
                stmts[i + 1] = MacroTools.postwalk(y -> y === name ? val : y, stmts[i + 1])
                deleteat!(stmts, i)
                i = max(1, i - 1)
                continue
            end
        end
        i += 1
    end
    return stmts
end

"""
    display_body(ex, mod::Module)

The model body `ex` from module `mod` formatted back into idiomatic surface Julia
syntax: lifted closures become lambdas, lowered `NamedTuple` / `vect` / `literal_pow` /
`getproperty` / `getindex` forms are unsugared, implicit `local` declarations are
elided, and embedded `Model` / `ModelClosure` values render cleanly inline.
"""
function display_body(ex, mod::Module)
    return MacroTools.postwalk(x -> _unsugar_display_node(x, mod), ex)
end

function is_lifted_closure(x)
    Meta.isexpr(x, :call, 3) &&
        x.args[1] === Closure &&
        x.args[2] isa RuntimeGeneratedFunctions.RuntimeGeneratedFunction
end
