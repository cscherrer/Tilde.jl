# Captured-variable analysis and `@allow_boxed_captures` `RefValue{Any}` boxing on
# `Base.JuliaLowering`-resolved `LoweredSyntax` (`JNode` + `BindingId`s; spec §5.4).
#
# A lifted closure captures values when it is created (`src/codegen/closures.jl`),
# whereas a Julia closure captures the variable itself in a `Core.Box` if reassigned.
# `@model` rejects programs where those differ unless the closure is wrapped in
# `@allow_boxed_captures`.

"""
    BoxedCaptureError(vars, detail)

Closures in a model capture the variables `vars` in a way the model cannot
reproduce. Either a closure in the model body captures a variable that is
assigned after the closure is created, or a nested `@model` uses a local
variable of the enclosing model, or a closure passed as a model argument keeps
a variable in a `Core.Box`. `detail` names the variables, says what would
happen, and says how to fix it.
"""
struct BoxedCaptureError <: Exception
    vars::Vector{Symbol}
    detail::String
end

Base.showerror(io::IO, e::BoxedCaptureError) = print(io, "BoxedCaptureError: ", e.detail)

###############################################################################
# `@allow_boxed_captures` opt-out marker

_allow_boxed_captures(f) = f

const OPT_OUT = GlobalRef(@__MODULE__, :_allow_boxed_captures)

opt_out(ex) = Expr(:call, OPT_OUT, ex)

function _do_call_surface(call::Expr, lam)
    f, rest = call.args[1], call.args[2:end]
    nparams = count(a -> Meta.isexpr(a, :parameters), rest)
    return Expr(:call, f, rest[1:nparams]..., lam, rest[(nparams + 1):end]...)
end

"""
    @allow_boxed_captures closure

In a `@model` body, let `closure` capture variables that are assigned after it
is created, as a Julia closure does. Each such variable is kept in a
`Base.RefValue{Any}` throughout its scope, so the closure and the rest of the
body share it, and, as in Julia's `Core.Box`, it may change type. Reading it is
type-unstable, so this is slower than a closure that captures values. A
variable assigned by `~` cannot be kept in a `Ref`, so marking a closure that
needs one is an `ArgumentError`.

`closure` is `args -> body`, `function (args) … end`, or a call with a `do`
block. Outside a model, `@allow_boxed_captures` returns the closure unchanged.

```julia
m = @model begin
    s = 0
    inc = @allow_boxed_captures(() -> (s += 1))
    inc()
    inc()
    return s
end

predict(m(), NamedTuple())  # 2
```
"""
macro allow_boxed_captures(ex)
    if Meta.isexpr(ex, :do, 2) && Meta.isexpr(ex.args[1], :call)
        return esc(_do_call_surface(ex.args[1], opt_out(ex.args[2])))
    elseif Meta.isexpr(ex, :->) || (Meta.isexpr(ex, :function, 2) && Meta.isexpr(ex.args[1], :tuple))
        return opt_out(esc(ex))
    end
    throw(
        ArgumentError(
            "`@allow_boxed_captures` takes one closure: `args -> body`, `function (args) … end`, or a call with a `do` block, not `$ex`",
        ),
    )
end

is_opt_out_call(n::JNode, bindings::Dict{BindingId,BindingMeta}) =
    n.head === :call &&
    length(n.children) == 2 &&
    (is_global_binding(n.children[1], bindings, @__MODULE__, :_allow_boxed_captures) ||
     is_val(n.children[1], OPT_OUT) ||
     (n.children[1].head === :globalref && n.children[1].val == OPT_OUT))

###############################################################################
# Free-variable & site collection on `LoweredSyntax` (`JNode` + `BindingId`)

# Collect all local/argument `BindingId`s declared inside `lam` (`head === :lambda`),
# including nested lambdas inside `lam`.
function _collect_lambda_owned_bindings!(owned::Set{BindingId}, lam::JNode, bindings::Dict{BindingId,BindingMeta})
    for c in lam.children[2].children
        c.head === :bindingid && push!(owned, c.val::BindingId)
    end
    function walk!(n::JNode)
        if n.head === :local && !isempty(n.children) && n.children[1].head === :bindingid
            push!(owned, n.children[1].val::BindingId)
        elseif n.head === :(=) && length(n.children) == 2 && n.children[1].head === :bindingid
            bid = n.children[1].val::BindingId
            bm = get(bindings, bid, nothing)
            (bm !== nothing && bm.is_ssa) && push!(owned, bid)
        elseif n.head === :lambda
            _collect_lambda_owned_bindings!(owned, n, bindings)
            return
        end
        for c in n.children
            walk!(c)
        end
    end
    walk!(lam.children[4])
    return owned
end

# Collect outer non-global `BindingId`s referenced by `[method fn_id sig lam]`.
# Also returns `is_recursive::Bool` if `fn_id` is referenced inside `lam` or `sig`
# (excluding `[function_type fn_id]`).
function method_captured_bindings(
    method_node::JNode,
    bindings::Dict{BindingId,BindingMeta},
)::Tuple{Vector{BindingId},Bool}
    fn_id = method_node.children[1].val::BindingId
    sig_node = method_node.children[2]
    lam_node = method_node.children[3]

    owned = _collect_lambda_owned_bindings!(Set{BindingId}(), lam_node, bindings)
    seen = Set{BindingId}()
    caps = BindingId[]
    recursive = Ref(false)

    function visit!(n::JNode, in_fn_type::Bool)
        if n.head === :function_type
            for c in n.children
                visit!(c, true)
            end
            return
        elseif n.head === :bindingid
            bid = n.val::BindingId
            if bid == fn_id
                in_fn_type || (recursive[] = true)
                return
            end
            bid in owned && return
            bm = get(bindings, bid, nothing)
            if bm !== nothing && bm.kind in (:local, :argument) && !(bid in seen)
                push!(seen, bid)
                push!(caps, bid)
            end
            return
        end
        for c in n.children
            visit!(c, false)
        end
    end

    visit!(sig_node, false)
    visit!(lam_node.children[4], false)
    sort!(caps; by = b -> (bindings[b].name, b.id))
    return (caps, recursive[])
end

struct JSite
    nodes::Vector{JNode}
    path::Vector{Int}
end

jsite_node(s::JSite) = s.nodes[end].children[s.path[end]]

struct JClosureSite
    site::JSite
    fn_id::BindingId
    captured::Vector{BindingId}
    opted_out::Bool
    src::SourceRef
end

struct JAssignmentSite
    site::JSite
    binding::BindingId
    kind::Symbol     # :assign | :tilde | :definition
    src::SourceRef
end

by_tilde(a::JAssignmentSite) = a.kind === :tilde

struct JNestedModelSite
    model::Model
    in_scope::Vector{Symbol}
    src::SourceRef
end

struct JCaptureSites
    closures::Vector{JClosureSite}
    assignments::Vector{JAssignmentSite}
    models::Vector{JNestedModelSite}
    decl_depths::Dict{BindingId,Int}
    decl_nodes::Dict{BindingId,JNode}
end

function collect_capture_sites(ls::LoweredSyntax)::JCaptureSites
    found = JCaptureSites(
        JClosureSite[],
        JAssignmentSite[],
        JNestedModelSite[],
        Dict{BindingId,Int}(),
        Dict{BindingId,JNode}(),
    )
    # Record model arguments at root_lambda depth = 1
    for aid in ls.arg_ids
        found.decl_depths[aid] = 1
        found.decl_nodes[aid] = ls.root_lambda
    end

    nodes = JNode[ls.root_lambda]
    path = Int[]
    scope_stack = Vector{Symbol}[Symbol[ls.bindings[a].name for a in ls.arg_ids]]

    function walk!(n::JNode, depth::Int, opt_out_active::Bool)
        if n.head === :value && n.val isa Model
            in_scope = unique!(Symbol[s for frame in scope_stack for s in frame])
            push!(found.models, JNestedModelSite(n.val::Model, in_scope, n.src))
            return
        end

        # Record lexical declarations in a `:block` or `:lambda`
        pushed_frame = false
        if n.head === :block
            local_names = Symbol[]
            for c in n.children
                if c.head === :local && !isempty(c.children) && c.children[1].head === :bindingid
                    bid = c.children[1].val::BindingId
                    found.decl_depths[bid] = depth
                    found.decl_nodes[bid] = n
                    bm = ls.bindings[bid]
                    bm.is_internal || push!(local_names, bm.name)
                end
            end
            if !isempty(local_names)
                push!(scope_stack, local_names)
                pushed_frame = true
            end
        elseif n.head === :lambda && n !== ls.root_lambda
            arg_names = Symbol[]
            for c in @view n.children[2].children[2:end]
                if c.head === :bindingid
                    bid = c.val::BindingId
                    found.decl_depths[bid] = depth
                    found.decl_nodes[bid] = n
                    bm = ls.bindings[bid]
                    bm.is_internal || push!(arg_names, bm.name)
                end
            end
            push!(scope_stack, arg_names)
            pushed_frame = true
        end

        if is_opt_out_call(n, ls.bindings)
            push!(nodes, n)
            push!(path, 2)
            walk!(n.children[2], depth + 1, true)
            pop!(path)
            pop!(nodes)
            pushed_frame && pop!(scope_stack)
            return
        end

        if n.head === :method && length(n.children) >= 3 && n.children[1].head === :bindingid
            fn_id = n.children[1].val::BindingId
            fn_bm = ls.bindings[fn_id]
            caps, _ = method_captured_bindings(n, ls.bindings)
            here = JSite(copy(nodes[1:(end - 1)]), copy(path))
            push!(found.closures, JClosureSite(here, fn_id, caps, opt_out_active, n.src))
            if !fn_bm.is_internal
                push!(found.assignments, JAssignmentSite(here, fn_id, :definition, n.src))
            end
            # Inside the lambda body, an outer `@allow_boxed_captures` does NOT
            # automatically opt out nested lambdas unless marked themselves.
            lam = n.children[3]
            push!(nodes, lam)
            push!(path, 3)
            # Walk sig (`children[2]`) at current opt_out_active = false
            pop!(nodes)
            pop!(path)
            for (i, c) in enumerate(n.children)
                push!(path, i)
                push!(nodes, c)
                walk!(c, depth + 1, false)
                pop!(nodes)
                pop!(path)
            end
            pushed_frame && pop!(scope_stack)
            return
        end

        if n.head === :(=) && length(n.children) == 2 && n.children[1].head === :bindingid
            bid = n.children[1].val::BindingId
            bm = ls.bindings[bid]
            if !bm.is_ssa && !bm.is_internal && bm.kind in (:local, :argument)
                sm = match_site_assign(n)
                kind = sm === nothing ? :assign : :tilde
                here = JSite(copy(nodes[1:(end - 1)]), copy(path))
                push!(found.assignments, JAssignmentSite(here, bid, kind, n.src))
            end
        end

        for (i, c) in enumerate(n.children)
            push!(path, i)
            push!(nodes, c)
            # Pass `opt_out_active` down through wrapper blocks around an anonymous closure
            keep_opt = opt_out_active && n.head in (:block, :method_defs)
            walk!(c, depth + 1, keep_opt)
            pop!(nodes)
            pop!(path)
        end
        pushed_frame && pop!(scope_stack)
        return
    end

    push!(path, 4)
    push!(nodes, ls.root_lambda.children[4])
    walk!(ls.root_lambda.children[4], 2, false)
    pop!(nodes)
    pop!(path)

    check_local_functions_j(found, ls)
    return found
end

function check_local_functions_j(found::JCaptureSites, ls::LoweredSyntax)
    defs = filter(a -> a.kind === :definition, found.assignments)
    for a in defs
        b = a.binding
        if count(d -> d.binding == b, defs) > 1
            bname = ls.bindings[b].name
            throw(
                ArgumentError(
                    "the local function `$bname` is defined more than once in a model body$(_loc_suffix(a.src)). Julia adds every method of a local function before the body runs, so its last definition would apply to every call, but a model would apply each definition from where it appears. Give the definitions distinct names, or write a single definition that handles every case (for example with optional arguments, or an `if` on its arguments).",
                ),
            )
        end
    end
    return nothing
end

###############################################################################
# Evaluation-order reassignment rule

struct JReassignment
    closure::JClosureSite
    assignment::JAssignmentSite
    inside::Bool
    later::Bool
    in_loop::Bool
end

function j_reassignments(found::JCaptureSites)
    out = JReassignment[]
    for c in found.closures, b in c.captured, a in found.assignments
        a.binding == b || continue
        r = j_reassignment(found, c, a)
        r === nothing || push!(out, r)
    end
    return out
end

function j_reassignment(found::JCaptureSites, c::JClosureSite, a::JAssignmentSite)
    pc, pa = c.site.path, a.site.path
    k = 0
    while k < min(length(pc), length(pa)) && pc[k + 1] == pa[k + 1]
        k += 1
    end
    inside = k == length(pc) && k < length(pa)
    inside && by_tilde(a) && return nothing

    later = if k == length(pc)
        inside
    elseif k == length(pa)
        true
    else
        holder = c.site.nodes[k + 1]
        if holder.head === :block
            pa[k + 1] > pc[k + 1]
        elseif holder.head in (:if, :elseif)
            pc[k + 1] == 1
        else
            true
        end
    end

    decl_d = get(found.decl_depths, a.binding, 1)
    common = c.site.nodes[1:min(k + 1, length(pc))]
    in_loop = decl_d < length(common) &&
              any(n -> n.head in (:_do_while, :_while), @view common[(decl_d + 1):end])

    (later || in_loop) || return nothing
    return JReassignment(c, a, inside, later, in_loop)
end

function check_captures(ls::LoweredSyntax)
    found = collect_capture_sites(ls)
    rs = filter(r -> !r.closure.opted_out, j_reassignments(found))
    isempty(rs) || throw(_j_reassignment_error(found, ls, rs))

    for site in found.models
        vars = intersect(free_globals(site.model), site.in_scope)
        isempty(vars) || throw(BoxedCaptureError(vars, nested_model_detail(vars, site.src)))
    end
    return nothing
end

function _j_reassignment_error(found::JCaptureSites, ls::LoweredSyntax, rs::Vector{JReassignment})
    sampling = filter(r -> by_tilde(r.assignment), rs)
    if !isempty(sampling)
        vars = _j_binding_names(ls, sampling)
        return BoxedCaptureError(vars, tilde_reassignment_detail(vars, sampling))
    end
    sampled = filter(r -> _j_assigned_by_tilde(found, r.assignment.binding), rs)
    if !isempty(sampled)
        vars = _j_binding_names(ls, sampled)
        return BoxedCaptureError(vars, reassignment_detail(vars, sampled; opt_out = false))
    end
    vars = _j_binding_names(ls, rs)
    return BoxedCaptureError(vars, reassignment_detail(vars, rs; opt_out = true))
end

_j_assigned_by_tilde(found::JCaptureSites, b::BindingId) =
    any(a -> a.binding == b && by_tilde(a), found.assignments)

_j_binding_names(ls::LoweredSyntax, rs::Vector{JReassignment}) =
    unique!(Symbol[ls.bindings[r.assignment.binding].name for r in rs])

# Free globals of `m`'s body in `getmodule(m)`, looking inside lifted RGFs too.
function free_globals(m::Model)
    mod = getmodule(m)
    found = Symbol[]
    function scan!(x)
        if x isa GlobalRef
            x.mod === mod && x.name ∉ (:begin, :end) && push!(found, x.name)
        elseif x isa RuntimeGeneratedFunctions.RuntimeGeneratedFunction
            scan!(RuntimeGeneratedFunctions.get_expression(x))
        elseif x isa Expr
            for a in x.args
                scan!(a)
            end
        end
    end
    scan!(m.body)
    return unique!(found)
end

###############################################################################
# Diagnostic messages

code_list(vars) = join(("`$v`" for v in vars), ", ", " and ")

const CAPTURE_CONSEQUENCE = "Lambdas, `do` blocks, local functions, comprehensions and generators in a model capture the values of variables when they are created, so the closure would not see the new value, while a Julia closure would: the model would silently compute something else."

function reassignment_detail(vars, rs; opt_out::Bool)
    listed = code_list(vars)
    loc = isempty(rs) ? "" : _loc_suffix(rs[1].assignment.src)
    if length(vars) == 1
        when = if any(r -> r.inside, rs)
            "inside the closure"
        elseif any(r -> r.later, rs)
            "after the closure is created"
        else
            "in a later iteration of the loop that creates the closure"
        end
        fix = "assign $listed only before the closure is created (give a later value a new name)"
        return "$listed is captured by a closure in this model and assigned $when$loc. $CAPTURE_CONSEQUENCE To fix this, " *
               (opt_out ?
                "$fix, or, if the closure must see every assignment, write it as `@allow_boxed_captures(closure)`, which keeps $listed in an untyped `Ref`, like Julia's `Core.Box` (slower)." :
                "$fix. `@allow_boxed_captures` cannot be used for $listed, because it is also assigned by `~`.")
    end
    fix = "assign them only before the closures are created (give later values new names)"
    return "$listed are captured by closures in this model and assigned after the closures are created$loc. $CAPTURE_CONSEQUENCE To fix this, " *
           (opt_out ?
            "$fix, or, if a closure must see every assignment, write it as `@allow_boxed_captures(closure)`, which keeps the variables it captures in untyped `Ref`s, like Julia's `Core.Box` (slower)." :
            "$fix. `@allow_boxed_captures` cannot be used for $listed, because they are also assigned by `~`.")
end

function tilde_reassignment_detail(vars, rs)
    listed = code_list(vars)
    loc = isempty(rs) ? "" : _loc_suffix(rs[1].assignment.src)
    captured = length(vars) == 1 ? "$listed is captured by a closure" : "$listed are captured by closures"
    in_loop = any(r -> r.in_loop, rs)
    when = in_loop ? "after the closure is created, in the loop that creates it" : "after the closure is created"
    fix = if in_loop
        "move the closure out of the loop, after the last `~` that assigns $listed, or don't capture $listed in it"
    else
        "create the closure after the last `~` that assigns $listed, or don't capture $listed in it"
    end
    return "$captured in this model and assigned by `~` $when$loc. $CAPTURE_CONSEQUENCE To fix this, $fix (for example, index $listed directly, or use an explicit loop, instead of a lambda or comprehension over it). `@allow_boxed_captures` cannot be used for variables assigned by `~`."
end

function nested_model_detail(vars, src::SourceRef = SourceRef(:unknown, 0))
    listed = code_list(vars)
    loc = _loc_suffix(src)
    if length(vars) == 1
        return "a nested `@model`$loc uses $listed, which is a local variable of the enclosing model. A model cannot capture local variables, so in the nested model $listed would be a global variable of the module instead. To fix this, pass it as an argument: write `@model $(only(vars)) begin … end` and give $listed when calling the nested model."
    end
    return "a nested `@model`$loc uses $listed, which are local variables of the enclosing model. A model cannot capture local variables, so in the nested model they would be global variables of the module instead. To fix this, pass them as arguments: write `@model $(join(vars, ", ")) begin … end` and give them when calling the nested model."
end

function boxed_argument_detail(arg::Symbol, vars)
    listed = code_list(vars)
    which = length(vars) == 1 ? "$listed, which is" : "$listed, which are"
    v = first(vars)
    return "the model argument `$arg` is a closure that keeps $which assigned after the closure is created, in a `Core.Box`. Reading a `Core.Box` is type-unstable, so every evaluation of the model would be slow, and a closure that assigns the variable carries state from one evaluation to the next. To fix this, change the code that creates the closure: assign $listed only before it is created, or keep the state in an explicit `Ref` (for example `$v = Ref(0)`, then `$v[] += 1` in the closure)."
end

###############################################################################
# `@allow_boxed_captures` `RefValue{Any}` transformation on `LoweredSyntax`

function box_allowed_captures(ls::LoweredSyntax)::LoweredSyntax
    found = collect_capture_sites(ls)
    any(c -> c.opted_out, found.closures) || return ls

    boxed = BindingId[]
    for r in j_reassignments(found)
        b = r.assignment.binding
        r.closure.opted_out && !(b in boxed) && push!(boxed, b)
    end
    if isempty(boxed)
        new_root = _strip_opt_out_jnode(ls.root_lambda, ls.bindings)
        return LoweredSyntax(
            ls.mod,
            ls.entry_fn_id,
            ls.arg_ids,
            new_root,
            ls.bindings,
            ls.property_destruct_targets,
            ls.src,
        )
    end

    inits = IdDict{JNode,BindingId}()
    for b in boxed
        init_node = _validate_and_find_ref_init(found, ls, b)
        inits[init_node] = b
    end

    boxed_set = Set{BindingId}(boxed)
    boxed_root = _strip_opt_out_jnode(_box_jnode(ls.root_lambda, boxed_set, inits), ls.bindings)
    return LoweredSyntax(
        ls.mod,
        ls.entry_fn_id,
        ls.arg_ids,
        boxed_root,
        ls.bindings,
        ls.property_destruct_targets,
        ls.src,
    )
end

function _validate_and_find_ref_init(found::JCaptureSites, ls::LoweredSyntax, b::BindingId)::JNode
    bm = ls.bindings[b]
    vname = bm.name
    assignments = filter(a -> a.binding == b, found.assignments)

    if any(by_tilde, assignments)
        throw(
            ArgumentError(
                "`@allow_boxed_captures` cannot keep `$vname` in a `Ref`, because `$vname` is assigned by `~`; don't capture `$vname` in the closure, or create the closure after the last `~` that assigns it",
            ),
        )
    end
    if bm.has_type_decl
        throw(
            ArgumentError(
                "`@allow_boxed_captures` cannot keep `$vname` in a `Ref`, because `$vname::T` gives it a type, which Julia converts every value assigned to `$vname` to, but a `Ref` would not. Drop the type annotation, or convert explicitly: `$vname = convert(T, value)`.",
            ),
        )
    end
    if b in ls.property_destruct_targets
        throw(
            ArgumentError(
                "`@allow_boxed_captures` cannot keep `$vname` in a `Ref` that `(; $vname) = …` assigns. Assign the property explicitly instead: `$vname = x.$vname`.",
            ),
        )
    end
    if bm.kind === :argument || isempty(assignments)
        throw(
            ArgumentError(
                "`@allow_boxed_captures` keeps `$vname` in a `Ref` created by its first assignment, which must be a plain `$vname = value` at the top level of the block that holds `$vname`, not in a loop, a branch or a closure. A model argument, loop variable or lambda argument must first be copied to a new local variable.",
            ),
        )
    end

    earliest = assignments[argmin(map(a -> a.site.path, assignments))]
    init = jsite_node(earliest.site)
    decl_d = get(found.decl_depths, b, 1)
    holders = earliest.site.nodes[(decl_d + 1):end]
    runs_once = all(n -> n.head === :block, holders)
    is_destruct_init = init.head === :(=) && init.children[2].head === :call &&
                       is_core(init.children[2].children[1], :getfield)
    if earliest.kind !== :assign || !runs_once || is_destruct_init
        throw(
            ArgumentError(
                "`@allow_boxed_captures` keeps `$vname` in a `Ref` created by its first assignment, which must be a plain `$vname = value` at the top level of the block that holds `$vname`, not in a loop, a branch or a closure. A model argument, loop variable or lambda argument must first be copied to a new local variable.",
            ),
        )
    end
    return init
end

function _strip_opt_out_jnode(n::JNode, bindings::Dict{BindingId,BindingMeta})::JNode
    if is_opt_out_call(n, bindings)
        return _strip_opt_out_jnode(n.children[2], bindings)
    end
    isempty(n.children) && return n
    return JNode(n.head, n.val, JNode[_strip_opt_out_jnode(c, bindings) for c in n.children], n.src)
end

function _box_jnode(n::JNode, boxed::Set{BindingId}, inits::IdDict{JNode,BindingId})::JNode
    if n.head === :bindingid
        bid = n.val::BindingId
        if bid in boxed
            return JNode(
                :call,
                nothing,
                JNode[JNode(:value, Base.getindex, JNode[], n.src), n],
                n.src,
            )
        end
        return n
    elseif n.head === :local || n.head === :function_decl || n.head === :removable
        return n
    elseif n.head === :lambda
        # Don't rewrite argument declarations (`children[2]`), only the body (`children[4]`)!
        new_body = _box_jnode(n.children[4], boxed, inits)
        return JNode(:lambda, n.val, JNode[n.children[1], n.children[2], n.children[3], new_body], n.src)
    elseif n.head === :(=) && length(n.children) == 2 && n.children[1].head === :bindingid
        bid = n.children[1].val::BindingId
        rhs_boxed = _box_jnode(n.children[2], boxed, inits)
        if haskey(inits, n)
            ref_call = JNode(
                :call,
                nothing,
                JNode[JNode(:value, Base.RefValue{Any}, JNode[], n.src), rhs_boxed],
                n.src,
            )
            return JNode(:(=), nothing, JNode[n.children[1], ref_call], n.src)
        elseif bid in boxed
            return JNode(
                :call,
                nothing,
                JNode[JNode(:value, Base.setindex!, JNode[], n.src), n.children[1], rhs_boxed],
                n.src,
            )
        else
            return JNode(:(=), nothing, JNode[n.children[1], rhs_boxed], n.src)
        end
    end

    isempty(n.children) && return n
    return JNode(n.head, n.val, JNode[_box_jnode(c, boxed, inits) for c in n.children], n.src)
end

###############################################################################
# Closures passed in as model arguments

"""
    boxed_argument_fields(T::Type) -> Vector{Symbol}

The variables that a closure of type `T` keeps in a `Core.Box`: the names of
its `Core.Box` fields, and recursively those of the closures it captures. Empty
unless `T` is a concrete function type. This looks only at types, so
`runmodel`'s generator can check its arguments for free. A field whose type is
abstract is not followed.
"""
function boxed_argument_fields(T::Type)
    found = Symbol[]
    boxed_fields!(found, T, Any[])
    return found
end

function boxed_fields!(found::Vector{Symbol}, @nospecialize(T), seen::Vector{Any})
    (isconcretetype(T) && T <: Function) || return
    any(S -> S === T, seen) && return
    push!(seen, T)
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        FT === Core.Box ? push!(found, fieldname(T, i)) : boxed_fields!(found, FT, seen)
    end
    return
end

function boxed_argument_error(::Type{NamedTuple{N,T}}) where {N,T}
    for (arg, A) in zip(N, fieldtypes(T))
        vars = boxed_argument_fields(A)
        isempty(vars) || return BoxedCaptureError(vars, boxed_argument_detail(arg, vars))
    end
    return nothing
end
