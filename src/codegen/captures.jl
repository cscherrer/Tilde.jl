# Captured variables (spec §5.4). A lifted closure captures by value when it is
# created (see closures.jl), while a Julia closure captures the variable itself,
# keeping it in a `Core.Box` if it is reassigned. The two agree unless a
# captured variable can be assigned after the closure is created, so `@model`
# rejects those programs. It checks the scope-solved body before lifting it:
#
#     solved = solve_model_body(args, ex)
#     solved = box_allowed_captures(solved)   # `@allow_boxed_captures`
#     check_captures(solved)
#     lifted = lift_closures(mod, solved)
#
# A closure passed in as a model argument is a Julia closure. `runmodel`'s
# generator rejects one that holds a `Core.Box` (see `boxed_argument_fields`).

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
# The opt-out

# `@allow_boxed_captures` leaves a call to this around its closure, which
# survives the macro expansion of a `@model` body. Outside a model it does
# nothing.
_allow_boxed_captures(f) = f

const OPT_OUT = GlobalRef(@__MODULE__, :_allow_boxed_captures)

opt_out(ex) = Expr(:call, OPT_OUT, ex)

is_opt_out(x) =
    Meta.isexpr(x, :call, 2) &&
    x.args[1] isa GlobalRef &&
    x.args[1].mod === OPT_OUT.mod &&
    x.args[1].name === OPT_OUT.name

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
        return esc(do_call(ex.args[1], opt_out(ex.args[2])))
    elseif Meta.isexpr(ex, :->) || (Meta.isexpr(ex, :function, 2) && Meta.isexpr(ex.args[1], :tuple))
        return opt_out(esc(ex))
    end
    throw(
        ArgumentError(
            "`@allow_boxed_captures` takes one closure: `args -> body`, `function (args) … end`, or a call with a `do` block, not `$ex`",
        ),
    )
end

###############################################################################
# Finding closures and assignments

# A local variable: its name and the `Expr(:scoped, …)` that binds it (a
# JuliaVariables `Var` has no unique id). Compare with `===`, which compares
# `scope` by identity.
struct Binding
    name::Symbol
    scope::Expr
end

# A place in a solved body: `nodes` are the expressions that hold it, outermost
# first, and `nodes[i].args[path[i]]` is `nodes[i + 1]`, or the site itself for
# the last `i`.
struct Site
    nodes::Vector{Expr}
    path::Vector{Int}
end

site_expr(s::Site) = s.nodes[end].args[s.path[end]]

# The index in `s.nodes` of the scope that binds `b`, which holds `s`.
scope_depth(s::Site, b) = findfirst(n -> n === b.scope, s.nodes)

struct ClosureSite
    site::Site
    captured::Vector{Binding}
    opted_out::Bool
end

struct AssignmentSite
    site::Site
    binding::Binding
    kind::Symbol  # `:assign`, `:tilde` (by `~`) or `:definition` (of a local function)
end

by_tilde(a::AssignmentSite) = a.kind === :tilde

# A nested `@model` literal, which is a `Model` value once its macro has run, and
# the names of the local variables in scope where it is.
struct NestedModelSite
    model::Model
    in_scope::Vector{Symbol}
end

struct CaptureSites
    closures::Vector{ClosureSite}
    assignments::Vector{AssignmentSite}
    models::Vector{NestedModelSite}
    gotos::Vector{Expr}
end

# Throws an `ArgumentError` for what the rule cannot follow: `for outer`,
# `@goto` in a body with closures that capture local variables, and local
# functions that lifting would not define as Julia does.
function capture_sites(solved::Expr)
    found = CaptureSites(ClosureSite[], AssignmentSite[], NestedModelSite[], Expr[])
    collect_sites!(found, solved, Expr[], Int[], Expr[])
    if !isempty(found.gotos) && any(c -> !isempty(c.captured), found.closures)
        throw(
            ArgumentError(
                "`@goto` is not supported in a model body with closures (lambdas, `do` blocks, local functions, comprehensions or generators) that capture local variables, because the capture check cannot follow its jumps. Write the loop with `for` or `while` instead.",
            ),
        )
    end
    check_local_functions(found)
    return found
end

# Lifting turns each definition of a local function `g` into `g = Closure(…)`,
# which runs where the definition is. Julia instead adds every method of `g`
# before its scope runs, so the last definition of a method applies to every
# call, even one in a branch that never runs, and it rejects a method on a
# function argument. The two agree for a single definition of a name that is
# not an argument of the model or of a lambda: a plain assignment to `g`, or a
# `let` or loop variable `g`, is rebound where the definition is in both.
function check_local_functions(found::CaptureSites)
    definitions = filter(a -> a.kind === :definition, found.assignments)
    for a in definitions
        b = a.binding
        if count(d -> d.binding === b, definitions) > 1
            throw(
                ArgumentError(
                    "the local function `$(b.name)` is defined more than once in a model body. Julia adds every method of a local function before the body runs, so its last definition would apply to every call, but a model would apply each definition from where it appears. Give the definitions distinct names, or write a single definition that handles every case (for example with optional arguments, or an `if` on its arguments).",
                ),
            )
        end
        if is_argument(a.site, b)
            throw(
                ArgumentError(
                    "the local function `$(b.name)` has the name of an argument of the model or of a lambda, and Julia rejects a method on a function argument (\"cannot add method to a function argument\"). Give the function another name.",
                ),
            )
        end
    end
    return nothing
end

# `scopes` holds the enclosing `Expr(:scoped, …)`s, outermost first.
function collect_sites!(found::CaptureSites, x, nodes, path, scopes)
    if x isa Model
        in_scope = Symbol[v.name for scope in scopes for v in scope.args[1].bounds]
        push!(found.models, NestedModelSite(x, unique!(in_scope)))
    end
    x isa Expr || return
    x.head === :outer && throw(outer_loop_error(x.args[1]))
    x.head === :function && length(x.args) == 1 && throw(bare_function_error(x.args[1]))
    x.head === :symbolicgoto && push!(found.gotos, x)
    if is_lambda(x)
        opted_out = !isempty(nodes) && is_opt_out(nodes[end])
        push!(found.closures, ClosureSite(Site(copy(nodes), copy(path)), captured_bindings(x, scopes), opted_out))
    end
    for (v, kind) in assigned_vars(x)
        b = binding(v.name, scopes)
        b === nothing || push!(found.assignments, AssignmentSite(Site(copy(nodes), copy(path)), b, kind))
    end
    scoped = x.head === :scoped
    scoped && push!(scopes, x)
    push!(nodes, x)
    for (i, a) in enumerate(x.args)
        push!(path, i)
        collect_sites!(found, a, nodes, path, scopes)
        pop!(path)
    end
    pop!(nodes)
    scoped && pop!(scopes)
    return
end

# Whether `b`, whose scope holds `site`, is an argument of the model (whose
# scope is the root) or of a lambda.
function is_argument(site::Site, b::Binding)
    b.name in b.scope.args[1].bound_inits || return false
    d = scope_depth(site, b)
    return d == 1 || site.nodes[d-1].head === :function
end

# JuliaVariables takes the variable of `for outer v in …` to be a new local of
# the loop, so the rule would miss that the loop assigns the outer `v`.
function outer_loop_error(v)
    name = v isa Var ? v.name : v
    return ArgumentError(
        "`for outer $name in …` is not supported in a model body, because the capture check cannot see that the loop assigns the outer `$name`. Use a plain `for` loop instead: give `last_$name` a value before the loop, and assign `last_$name = $name` in the loop body.",
    )
end

# Lifting defines a local function where its method is, so a declaration
# without methods has nothing to define.
function bare_function_error(v)
    name = v isa Var ? v.name : v
    return ArgumentError(
        "`function $name end` (a function without methods) is not supported in a model body. Define the method of `$name` directly, for example `$name(x) = …`.",
    )
end

# The same test as `lift`'s: the lambdas that `lift_closures` lifts.
is_lambda(x::Expr) = x.head === :function && length(x.args) == 2 && Meta.isexpr(x.args[2], :scoped)

# The innermost scope in `scopes` that binds `name`.
function binding(name::Symbol, scopes)
    for scope in Iterators.reverse(scopes)
        any(v -> v.name === name, scope.args[1].bounds) && return Binding(name, scope)
    end
    return nothing
end

# The variables that `lambda` captures, as `lift_function` computes them, except
# that a named local function's own name is left to `lift_function`, which
# rejects recursion.
function captured_bindings(lambda::Expr, scopes)
    header = lambda.args[1]
    self = Meta.isexpr(header, :call) && header.args[1] isa Var ? header.args[1].name : nothing
    captured = Binding[]
    for v in lambda.args[2].args[1].freevars
        (v.is_global || v.name === self) && continue
        b = binding(v.name, scopes)
        b === nothing || push!(captured, b)
    end
    return captured
end

# The local variables that `x` assigns, and how (see `AssignmentSite`).
# Indexed assignments such as `x[i] = v` change a value without assigning the
# variable.
function assigned_vars(x::Expr)
    if x.head in ASSIGNMENT_HEADS && length(x.args) == 2
        return [(v, :assign) for v in target_vars(x.args[1])]
    elseif x.head === :call && length(x.args) == 3 && x.args[1] === :~
        v = sampled_variable(x.args[2])
        return v isa Var && !v.is_global ? [(v, :tilde)] : Tuple{Var,Symbol}[]
    elseif x.head === :function
        v = function_name(x)
        return v isa Var && !v.is_global ? [(v, :definition)] : Tuple{Var,Symbol}[]
    end
    return Tuple{Var,Symbol}[]
end

# The name of a named local function: `function g(…) … end` or `g(…) = …`.
function_name(x::Expr) = Meta.isexpr(x.args[1], :call) ? x.args[1].args[1] : nothing

# The variables in an assignment's target, including destructuring:
# `(a, (b, c)) = …`, `(a, b...) = …`, `(; a, b) = …` and `a::T = …`.
target_vars(v::Var) = v.is_global ? Var[] : [v]
target_vars(_) = Var[]

function target_vars(ex::Expr)
    ex.head in (:(::), :...) && return target_vars(ex.args[1])
    ex.head in (:tuple, :parameters) || return Var[]
    return reduce(vcat, map(target_vars, ex.args); init = Var[])
end

###############################################################################
# The rule

# An assignment to a captured variable that can run after the closure is
# created.
struct Reassignment
    closure::ClosureSite
    assignment::AssignmentSite
    inside::Bool   # in the closure's body
    later::Bool    # in the closure's body, a later statement, or the same statement
    in_loop::Bool  # in a loop that also creates the closure, inside the variable's scope
end

binding(r::Reassignment) = r.assignment.binding

function reassignments(found::CaptureSites)
    found_reassignments = Reassignment[]
    for c in found.closures, b in c.captured, a in found.assignments
        a.binding === b || continue
        r = reassignment(c, a)
        r === nothing || push!(found_reassignments, r)
    end
    return found_reassignments
end

# Whether the assignment `a` can run after the closure `c` is created: it is in
# the closure's body, or `c` is in the value that `a` assigns, or `a` is in a
# later statement of a block that holds both, or both are in one statement,
# whose evaluation order need not be its textual order (keyword arguments run
# after positional ones, and the array of an indexed assignment after the
# value), unless they are in different branches of an `if`, or `a` is in its
# condition. Or both are in a loop inside the variable's scope, which runs `a`
# again on its next iteration.
function reassignment(c::ClosureSite, a::AssignmentSite)
    pc, pa = c.site.path, a.site.path
    k = 0
    while k < min(length(pc), length(pa)) && pc[k+1] == pa[k+1]
        k += 1
    end
    inside = k == length(pc) && k < length(pa)
    # `lift_function` rejects a `~` inside a lambda, with a better message.
    inside && by_tilde(a) && return nothing
    later = if k == length(pc)
        inside
    elseif k == length(pa)
        true
    else
        holder = c.site.nodes[k+1]
        if holder.head === :block
            pa[k+1] > pc[k+1]
        elseif holder.head in (:if, :elseif)
            pc[k+1] == 1
        else
            true
        end
    end
    common = c.site.nodes[1:min(k + 1, length(pc))]
    in_loop = any(n -> n.head in (:for, :while), common[scope_depth(c.site, a.binding)+1:end])
    later || in_loop || return nothing
    return Reassignment(c, a, inside, later, in_loop)
end

"""
    check_captures(solved::Expr) -> nothing

Throw a [`BoxedCaptureError`](@ref) if a closure in the scope-solved model body
`solved` (see [`solve_model_body`](@ref)) captures a variable that can be
assigned after the closure is created: in a later statement of a block that
holds the closure, in the same statement (except in another branch of an `if`,
or in its condition), in the closure's body, or anywhere in a loop that
creates the closure and is inside the variable's scope. Assignments by `~`
count. Also throw one if a nested `@model` literal uses a local variable of the
enclosing body, which the nested model would read as a global.

Throws an `ArgumentError` for `for outer`, and for `@goto` in a body with
closures that capture local variables, whose effects the check cannot follow;
and for a local function defined more than once in a scope, or with the name of
an argument, which lifting would not define as Julia does.
"""
function check_captures(solved::Expr)
    found = capture_sites(solved)
    found_reassignments = reassignments(found)
    isempty(found_reassignments) || throw(reassignment_error(found, found_reassignments))
    for site in found.models
        vars = intersect(free_globals(site.model), site.in_scope)
        isempty(vars) || throw(BoxedCaptureError(vars, nested_model_detail(vars)))
    end
    return nothing
end

# One error, for the reassignments of one kind: by `~` first; then plain ones of
# variables that `~` also assigns, which `@allow_boxed_captures` cannot keep in
# a `Ref`; then the rest.
function reassignment_error(found::CaptureSites, rs)
    sampling = filter(r -> by_tilde(r.assignment), rs)
    if !isempty(sampling)
        vars = binding_names(sampling)
        return BoxedCaptureError(vars, tilde_reassignment_detail(vars, sampling))
    end
    sampled = filter(r -> assigned_by_tilde(found, binding(r)), rs)
    if !isempty(sampled)
        vars = binding_names(sampled)
        return BoxedCaptureError(vars, reassignment_detail(vars, sampled; opt_out = false))
    end
    vars = binding_names(rs)
    return BoxedCaptureError(vars, reassignment_detail(vars, rs; opt_out = true))
end

assigned_by_tilde(found::CaptureSites, b::Binding) =
    any(a -> a.binding === b && by_tilde(a), found.assignments)

binding_names(rs) = unique!(Symbol[binding(r).name for r in rs])

# The globals of a model's body: names it does not bind, other than `begin` and
# `end` in indexing.
function free_globals(m::Model)
    solved = solve_body(display_body(m.body, getmodule(m)), m.args)
    found = Symbol[]
    MacroTools.postwalk(solved) do x
        x isa Var && x.is_global && x.name ∉ (:begin, :end) && push!(found, x.name)
        return x
    end
    return unique!(found)
end

###############################################################################
# Messages

code_list(vars) = join(("`$v`" for v in vars), ", ", " and ")

const CAPTURE_CONSEQUENCE = "Lambdas, `do` blocks, local functions, comprehensions and generators in a model capture the values of variables when they are created, so the closure would not see the new value, while a Julia closure would: the model would silently compute something else."

# `opt_out`: whether `@allow_boxed_captures` can keep the variables in a `Ref`,
# which it cannot for a variable that `~` assigns.
function reassignment_detail(vars, rs; opt_out::Bool)
    listed = code_list(vars)
    if length(vars) == 1
        when = if any(r -> r.inside, rs)
            "inside the closure"
        elseif any(r -> r.later, rs)
            "after the closure is created"
        else
            "in a later iteration of the loop that creates the closure"
        end
        fix = "assign $listed only before the closure is created (give a later value a new name)"
        return "$listed is captured by a closure in this model and assigned $when. $CAPTURE_CONSEQUENCE To fix this, " *
               (opt_out ?
                "$fix, or, if the closure must see every assignment, write it as `@allow_boxed_captures(closure)`, which keeps $listed in an untyped `Ref`, like Julia's `Core.Box` (slower)." :
                "$fix. `@allow_boxed_captures` cannot be used for $listed, because it is also assigned by `~`.")
    end
    fix = "assign them only before the closures are created (give later values new names)"
    return "$listed are captured by closures in this model and assigned after the closures are created. $CAPTURE_CONSEQUENCE To fix this, " *
           (opt_out ?
            "$fix, or, if a closure must see every assignment, write it as `@allow_boxed_captures(closure)`, which keeps the variables it captures in untyped `Ref`s, like Julia's `Core.Box` (slower)." :
            "$fix. `@allow_boxed_captures` cannot be used for $listed, because they are also assigned by `~`.")
end

function tilde_reassignment_detail(vars, rs)
    listed = code_list(vars)
    captured = length(vars) == 1 ? "$listed is captured by a closure" : "$listed are captured by closures"
    in_loop = any(r -> r.in_loop, rs)
    when = in_loop ? "after the closure is created, in the loop that creates it" : "after the closure is created"
    fix = if in_loop
        "move the closure out of the loop, after the last `~` that assigns $listed, or don't capture $listed in it"
    else
        "create the closure after the last `~` that assigns $listed, or don't capture $listed in it"
    end
    return "$captured in this model and assigned by `~` $when. $CAPTURE_CONSEQUENCE To fix this, $fix (for example, index $listed directly, or use an explicit loop, instead of a lambda or comprehension over it). `@allow_boxed_captures` cannot be used for variables assigned by `~`."
end

function nested_model_detail(vars)
    listed = code_list(vars)
    if length(vars) == 1
        return "a nested `@model` uses $listed, which is a local variable of the enclosing model. A model cannot capture local variables, so in the nested model $listed would be a global variable of the module instead. To fix this, pass it as an argument: write `@model $(only(vars)) begin … end` and give $listed when calling the nested model."
    end
    return "a nested `@model` uses $listed, which are local variables of the enclosing model. A model cannot capture local variables, so in the nested model they would be global variables of the module instead. To fix this, pass them as arguments: write `@model $(join(vars, ", ")) begin … end` and give them when calling the nested model."
end

function boxed_argument_detail(arg::Symbol, vars)
    listed = code_list(vars)
    which = length(vars) == 1 ? "$listed, which is" : "$listed, which are"
    v = first(vars)
    return "the model argument `$arg` is a closure that keeps $which assigned after the closure is created, in a `Core.Box`. Reading a `Core.Box` is type-unstable, so every evaluation of the model would be slow, and a closure that assigns the variable carries state from one evaluation to the next. To fix this, change the code that creates the closure: assign $listed only before it is created, or keep the state in an explicit `Ref` (for example `$v = Ref(0)`, then `$v[] += 1` in the closure)."
end

###############################################################################
# Keeping opted-out variables in a `Ref`

"""
    box_allowed_captures(solved::Expr) -> Expr

Apply each [`@allow_boxed_captures`](@ref) in the scope-solved model body
`solved`, and remove the markers. Each variable that a marked closure captures,
and that can be assigned after the closure is created, is kept in a
`Base.RefValue{Any}` throughout its scope, which may change type as Julia's
`Core.Box` does: its first assignment `v = x` becomes
`v = Base.RefValue{Any}(x)`, other assignments become `v[] = …`, and reads
become `v[]`. Throws an `ArgumentError` for a variable assigned by `~`, and for
one whose first assignment is not a plain `v = x` that runs once, at the top
level of its scope.
"""
function box_allowed_captures(solved::Expr)
    found = capture_sites(solved)
    any(c -> c.opted_out, found.closures) || return solved
    boxed = Binding[]
    for r in reassignments(found)
        b = binding(r)
        r.closure.opted_out && !any(x -> x === b, boxed) && push!(boxed, b)
    end
    isempty(boxed) && return strip_opt_outs(solved)
    inits = Expr[ref_init(found, b) for b in boxed]
    return strip_opt_outs(box_variables(solved, boxed, inits, Expr[]))
end

# The assignment of `b` that creates its `Ref`: the first one.
function ref_init(found::CaptureSites, b::Binding)
    assignments = filter(a -> a.binding === b, found.assignments)
    if any(by_tilde, assignments)
        throw(
            ArgumentError(
                "`@allow_boxed_captures` cannot keep `$(b.name)` in a `Ref`, because `$(b.name)` is assigned by `~`; don't capture `$(b.name)` in the closure, or create the closure after the last `~` that assigns it",
            ),
        )
    end
    earliest = assignments[argmin(map(a -> a.site.path, assignments))]
    init = site_expr(earliest.site)
    runs_once = all(n -> n.head in (:block, :local), earliest.site.nodes[scope_depth(earliest.site, b)+1:end])
    if b.name in b.scope.args[1].bound_inits ||
       !(init.head === :(=) && init.args[1] isa Var) ||
       !runs_once
        throw(
            ArgumentError(
                "`@allow_boxed_captures` keeps `$(b.name)` in a `Ref` created by its first assignment, which must be a plain `$(b.name) = value` at the top level of the block that holds `$(b.name)`, not in a loop, a branch or a closure. A model argument, loop variable or lambda argument must first be copied to a new local variable.",
            ),
        )
    end
    return init
end

function is_boxed(v::Var, boxed, scopes)
    v.is_global && return false
    b = binding(v.name, scopes)
    return b !== nothing && any(y -> y === b, boxed)
end

function box_variables(x, boxed, inits, scopes)
    x isa Var && return is_boxed(x, boxed, scopes) ? Expr(:ref, x) : x
    x isa Expr || return x
    if any(init -> init === x, inits)
        value = box_variables(x.args[2], boxed, inits, scopes)
        return Expr(:(=), x.args[1], Expr(:call, Base.RefValue{Any}, value))
    end
    x.head in ASSIGNMENT_HEADS && length(x.args) == 2 && check_boxed_target(x.args[1], boxed, scopes)
    if x.head === :local
        foreach(a -> check_boxed_target(a, boxed, scopes), x.args)
        # A declaration `local v` names the variable without reading it.
        return Expr(:local, map(a -> a isa Var ? a : box_variables(a, boxed, inits, scopes), x.args)...)
    end
    # In `(; v)` and `f(; v)`, `v` is also the name of the field or keyword.
    if x.head === :parameters
        return Expr(
            :parameters,
            map(x.args) do a
                a isa Var && is_boxed(a, boxed, scopes) ? Expr(:kw, a.name, Expr(:ref, a)) :
                box_variables(a, boxed, inits, scopes)
            end...,
        )
    end
    scoped = x.head === :scoped
    scoped && push!(scopes, x)
    args = map(a -> box_variables(a, boxed, inits, scopes), x.args)
    scoped && pop!(scopes)
    return Expr(x.head, args...)
end

# A `Ref` holds any value, so it would not apply a type that an assignment
# target or declaration gives a variable (`v::T = x`, `local v::T`), which Julia
# converts to; and `(; v) = x` cannot assign `v[]`. Throws an `ArgumentError`
# for a kept variable in such a target.
function check_boxed_target(t, boxed, scopes)
    t isa Expr || return
    if t.head === :(::) && t.args[1] isa Var && is_boxed(t.args[1], boxed, scopes)
        v = t.args[1].name
        throw(
            ArgumentError(
                "`@allow_boxed_captures` cannot keep `$v` in a `Ref`, because `$v::T` gives it a type, which Julia converts every value assigned to `$v` to, but a `Ref` would not. Drop the type annotation, or convert explicitly: `$v = convert(T, value)`.",
            ),
        )
    elseif t.head === :parameters
        for a in t.args
            a isa Var && is_boxed(a, boxed, scopes) || continue
            throw(
                ArgumentError(
                    "`@allow_boxed_captures` cannot keep `$(a.name)` in a `Ref` that `(; $(a.name)) = …` assigns. Assign the property explicitly instead: `$(a.name) = x.$(a.name)`.",
                ),
            )
        end
    end
    t.head in (:tuple, :..., :(::), :parameters) && foreach(a -> check_boxed_target(a, boxed, scopes), t.args)
    return
end

strip_opt_outs(solved) = MacroTools.postwalk(x -> is_opt_out(x) ? x.args[2] : x, solved)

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

# After OhMyThreads' `boxed_fields!` (src/implementation.jl).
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

# The error for the first model argument that keeps a variable in a `Core.Box`,
# or `nothing`.
function boxed_argument_error(::Type{NamedTuple{N,T}}) where {N,T}
    for (arg, A) in zip(N, fieldtypes(T))
        vars = boxed_argument_fields(A)
        isempty(vars) || return BoxedCaptureError(vars, boxed_argument_detail(arg, vars))
    end
    return nothing
end
