using MLStyle
# import SimplePosets

schema_shallow(::NamedTuple{(),Tuple{}}) = NamedTuple()
schema_shallow(::Type{NamedTuple{(),Tuple{}}}) = NamedTuple()

function schema_shallow(::Type{NamedTuple{names,T}}) where {names,T}
    return NamedTuple{names}(schema_shallow(T))
end

function schema_shallow(TT::Type{T}) where {T<:Tuple}
    return Tuple(TT.types)
end

schema_shallow(t::T) where {T<:NamedTuple} = schema_shallow(T)

schema_shallow(T) = T

expr(x) = :(identity($x))

# like `something`, but doesn't throw an error
maybesomething() = nothing
maybesomething(x::Nothing, y...) = maybesomething(y...)
maybesomething(x::Some, y...) = x.value
maybesomething(x::Any, y...) = x

export argtuple
argtuple(m) = arguments(m) |> astuple

astuple(x) = Expr(:tuple, x...)
astuple(x::Symbol) = Expr(:tuple, x)

export arguments
arguments(m::AbstractModel) = model(m).args

export parameters
parameters(m::AbstractModel) = parameters(m.body)

parameters(m::AbstractConditionalModel) = parameters(model(m))

function parameters(ast)
    leaf(x) = Set{Symbol}()
    @inline function branch(f, head, args)
        default() = mapreduce(f, union, args; init = Set{Symbol}())
        head == :call || return default()
        first(args) == :~ || return default()
        length(args) == 3 || return default()

        # If we get here, we know we're working with something like `lhs ~ rhs`
        lhs = args[2]
        rhs = args[3]

        lhs′ = @match lhs begin
            :(($(x::Symbol), $o)) => return Set{Symbol}((x,))
            :(($(x::Var), $o)) => return Set{Symbol}((x.name,))
            _ => begin
                (x, o) = parse_optic(lhs)
                return Set{Symbol}((x,))
            end
        end
    end

    foldast(leaf, branch)(ast)
end

export variables
variables(m::AbstractModel) = union(arguments(m), parameters(m))

function variables(expr::Expr)
    leaf(s::Symbol) = begin
        [s]
    end
    leaf(x) = []
    branch(head, newargs) = begin
        union(newargs...)
    end
    foldall(leaf, branch)(expr)
end

variables(s::Symbol) = [s]
variables(x) = []

export foldast

function foldast(leaf, branch; kwargs...)
    @inline f(ast::Expr; kwargs...) = branch(f, ast.head, ast.args; kwargs...)
    @inline f(x; kwargs...) = leaf(x; kwargs...)
    return f
end

export foldall
function foldall(leaf, branch; kwargs...)
    function go(ast)
        MLStyle.@match ast begin
            Expr(head, args...) => branch(head, map(go, args); kwargs...)
            x                   => leaf(x; kwargs...)
        end
    end

    return go
end

export foldall1
function foldall1(leaf, branch; kwargs...)
    function go(ast)
        MLStyle.@match ast begin
            Expr(head, arg1, args...) => branch(head, arg1, map(go, args); kwargs...)
            x                         => leaf(x; kwargs...)
        end
    end

    return go
end

import MacroTools: striplines, @q

# # fold example usage:
# # ------------------
# # function leafCount(ast)
# #     leaf(x) = 1
# #     expr(head, arg1, newargs) = sum(newargs)
# #     fold(leaf, expr)(ast)
# # end

# # leaves = begin
# #     leaf(x) = [x]
# #     expr(head, arg1, newargs) = union(newargs...)
# #     fold(leaf, expr)
# # end

# # ast = :(f(x + 3y))

# # leaves(ast)

# # Example of Tamas Papp's `as` combinator:
# # julia> as((;s=as(Array, as𝕀,4), a=asℝ))(randn(5))
# # (s = [0.545324, 0.281332, 0.418541, 0.485946], a = 2.217762640580984)

# using BenchmarkTools
# f(;kwargs...) = kwargs[:a] + kwargs[:b]

# @btime invokefrozen(f, Int; a=3,b=4)  # 3.466 ns (0 allocations: 0 bytes)
# @btime f(;a=3,b=4)                    # 1.152 ns (0 allocations: 0 bytes)

# @isdefined
# Base.@locals
# @__MODULE__
# names

function loadvals(argstype)
    args = schema_shallow(argstype)

    loader = @q begin end

    for k in keys(args)
        T = getproperty(args, k)
        push!(loader.args, :(local $k = _args.$k))
    end

    src -> (@q begin
        $loader
        $src
    end) |> MacroTools.flatten
end

export dropreturn

function dropreturn(m::Model)
    mod = getmodule(m)
    id = typeof(m).parameters[3]::UInt64
    old_ir = try_lookup_ir(mod, id)
    new_ir = old_ir === nothing ? nothing : dropreturn_ir(old_ir)
    Model(mod, arguments(m), dropreturn(body(m)), new_ir)
end

function dropreturn(ast)
    leaf(x) = x
    function branch(f, head, args)
        head === :return && return quote end
        return Expr(head, map(f, args)...)
    end
    foldast(leaf, branch)(ast) |> MacroTools.flatten
end

export setreturn

# `expr` may hold lambdas, so the new body is lifted like a `@model` body.
function setreturn(m::Model, expr)
    expand_model(getmodule(m), arguments(m), setreturn(dropreturn(body(m)), expr))
end

function setreturn(ast, expr)
    ast = copy(ast)
    push!(ast.args, Expr(:return, expr))
    return ast
end

# Before scope resolution, `detilde` rewrites `~` statements and indexed
# assignments, and after it `retilde` restores them:
#
#     x ~ d          =>  x = __SAMPLE__(d)
#     x[i] ~ d       =>  x = __SAMPLE__(d, x[i])
#     (x, lens) ~ d  =>  x = __SAMPLE__(d, (x, lens))
#     x[i] = v       =>  __ASSIGN__(:(=), x[i], v)      (and `x[i] += v` etc.)
#
# JuliaVariables takes every name in an assignment's target to be a local that
# the assignment binds. In `x[i] = v` that would make `i` local, and a global `i`
# would then never be qualified with the model's module. In the rewritten forms
# only the variable that the statement rebinds is a target, and the names that
# select a part of it are read.
detilde(x) = x

function detilde(ast::Expr)
    q = if ast.head === :call && length(ast.args) == 3 && ast.args[1] === :~
        detilde_sample(detilde(ast.args[2]), detilde(ast.args[3]))
    elseif ast.head in ASSIGNMENT_HEADS && length(ast.args) == 2 && is_indexed(ast.args[1])
        Expr(:call, :__ASSIGN__, QuoteNode(ast.head), map(detilde, ast.args)...)
    else
        Expr(ast.head, map(detilde, ast.args)...)
    end

    MacroTools.flatten(q)
end

function detilde_sample(lhs, rhs)
    x = sampled_variable(lhs)
    x === lhs && return :($x = __SAMPLE__($rhs))
    # Not a form `@model` knows; treat it as before.
    x === nothing && return :($lhs = __SAMPLE__($rhs))
    return :($x = __SAMPLE__($rhs, $lhs))
end

const ASSIGNMENT_HEADS = (
    :(=),
    :(+=),
    :(-=),
    :(*=),
    :(/=),
    :(//=),
    :(\=),
    :(^=),
    :(%=),
    :(÷=),
    :(&=),
    :(|=),
    :(⊻=),
    :(<<=),
    :(>>=),
    :(>>>=),
)

is_indexed(lhs) = Meta.isexpr(lhs, :ref) || Meta.isexpr(lhs, :.)

# The variable that `lhs ~ d` rebinds: `x` for `x`, `x[i]`, `x.a`, or an
# opticized `(x, lens)`.
sampled_variable(x::Symbol) = x
sampled_variable(v::JuliaVariables.Var) = v  # in a scope-solved body
sampled_variable(_) = nothing

function sampled_variable(lhs::Expr)
    is_indexed(lhs) && return sampled_variable(lhs.args[1])
    Meta.isexpr(lhs, :tuple, 2) && return sampled_variable(lhs.args[1])
    return nothing
end

retilde(x) = x

function retilde(ast::Expr)
    if ast.head === :(=) && length(ast.args) == 2 && is_marker_call(ast.args[2], :__SAMPLE__)
        call = ast.args[2]
        lhs = length(call.args) == 3 ? call.args[3] : ast.args[1]
        return Expr(:call, :~, retilde(lhs), retilde(call.args[2]))
    elseif is_marker_call(ast, :__ASSIGN__)
        head, lhs, rhs = ast.args[2:4]
        return Expr(head.value, retilde(lhs), retilde(rhs))
    end
    return Expr(ast.head, map(retilde, ast.args)...)
end

is_marker_call(ex, name) = Meta.isexpr(ex, :call) && marker_name(ex.args[1]) === name

marker_name(v::JuliaVariables.Var) = v.name
marker_name(s::Symbol) = s
marker_name(_) = nothing

asfun(m::AbstractModel) = :(($(arguments(m)...),) -> $(Tilde.body(m)))

function solve_scope(m::AbstractModel)
    solve_scope(asfun(m))
end

function solve_scope(ex::Expr)
    ex |>
    detilde |>
    simplify_ex |>
    MacroTools.flatten |>
    block_function_bodies |>
    solve_from_local! |>
    retilde
end

# JuliaVariables can scope a function body only if it is an `Expr`, but
# `MacroTools.flatten` unwraps a block holding one statement, as in `x -> x`.
function block_function_bodies(ex)
    MacroTools.postwalk(ex) do x
        Meta.isexpr(x, :function) && length(x.args) == 2 && !(x.args[2] isa Expr) || return x
        Expr(:function, x.args[1], Expr(:block, x.args[2]))
    end
end

"""
    solve_body(ast, bound) -> Expr

Resolve the scopes of `ast` as the body of a function whose arguments are the
names in `bound`, so that those names are local. Returns the solved body, an
`Expr(:scoped, …)`.
"""
function solve_body(ast, bound)
    solved = unwrap_top_scope(solve_scope(Expr(:function, Expr(:tuple, bound...), ast)))
    return solved.args[2]
end

unwrap_top_scope(ex) = Meta.isexpr(ex, :scoped) ? ex.args[2] : ex

function locally_bound(ex, optic)
    isolated = solve_scope(optic(ex))
    in_context = optic(solve_scope(ex))

    setdiff(globals(isolated), globals(in_context))
end

"""
    unsolve(ex[, mod::Module])

Given a JuliaVariables "solved" expression, convert back to a standard expression.
With `mod`, a free global `name` becomes `GlobalRef(mod, name)`, so that it
resolves in `mod` wherever the expression is compiled.
"""
function unsolve(ex, mod::Union{Module,Nothing} = nothing)
    @match ex begin
        Expr(:scoped, _, inner) => unsolve(inner, mod)
        v::JuliaVariables.Var => unsolve_var(v, mod)
        Expr(head, args...) => begin
            # Symbols in these forms are syntax, not variables.
            m = head in UNQUALIFIED_HEADS ? nothing : mod
            Expr(head, map(a -> unsolve(a, m), args)...)
        end
        x => x
    end
end

const UNQUALIFIED_HEADS = (
    :meta,
    :inbounds,
    :boundscheck,
    :loopinfo,
    :symboliclabel,
    :symbolicgoto,
    :isdefined,
    :generated,
    :locals,
    :quote,
)

function unsolve_var(v::JuliaVariables.Var, mod::Module)
    # `begin` and `end` inside indexing are syntax.
    qualify = v.is_global && v.name !== :begin && v.name !== :end
    return qualify ? GlobalRef(mod, v.name) : v.name
end

unsolve_var(v::JuliaVariables.Var, ::Nothing) = v.name

"""
Return the set of local variable names from a *solved* expression (using JuliaVariables)
"""
function locals(ex)
    go(ex) = @match ex begin
        v::JuliaVariables.Var => ifelse(v.is_global, Set{Symbol}(), Set((v.name,)))
        Expr(head, args...) => union(map(go, args)...)
        x => Set{Symbol}()
    end

    Tuple(go(ex))
end

# make_closure(funexpr)

# @gg function make_closure(__vars::NamedTuple{N,T}, funexpr) where {N,T}
#     funexpr = 
#     fdict = MacroTools.splitdef(funexpr)
#     for v in N
#         qv = QuoteNode(v)
#         pushfirst!(fdict[:body], :($v = getproperty(__vars, $qv)))
#     end

#     fdict[:args] = Any[:__ctx, Expr(:tuple, fdict[:args]...)]  

# f(ctx) = Base.Fix1(ctx) do ctx, j
#     p = ctx.p
#     Bernoulli(p/j)
# end

struct ReturnNow{T}
    value::T
end

"""
    julia> a = Any[1, 2, 3.0];

    julia> narrow_array(a)
    3-element Vector{Real}:
     1
     2
     3.0
"""
narrow_array(x) = collect(Base.Generator(identity, x))

function parse_optic(ex)
    unescape.(Accessors.parse_obj_optic(ex))
end

Base.@pure function merge_names(an::Tuple{Vararg{Symbol}}, bn::Tuple{Vararg{Symbol}})
    @nospecialize an bn
    names = Symbol[an...]
    for n in bn
        if !Base.sym_in(n, an)
            push!(names, n)
        end
    end
    (names...,)
end

Base.@pure function merge_types(
    names::Tuple{Vararg{Symbol}},
    a::Type{<:NamedTuple},
    b::Type{<:NamedTuple},
)
    @nospecialize names a b
    bn = Base._nt_names(b)
    return Tuple{
        Any[
            fieldtype(Base.sym_in(names[n], bn) ? b : a, names[n]) for n in 1:length(names)
        ]...,
    }
end

@generated function mymerge(a::NamedTuple{an}, b::NamedTuple{bn}) where {an,bn}
    names = Base.merge_names(an, bn)
    types = Base.merge_types(names, a, b)
    vals = Any[
        :(getfield($(Base.sym_in(names[n], bn) ? :b : :a), $(QuoteNode(names[n])))) for
        n in 1:length(names)
    ]
    quote
        # $(Expr(:meta, :inline))
        NamedTuple{$names,$types}(($(vals...),))::NamedTuple{$names,$types}
    end
end

abstract type MayReturn end
struct HasReturn <: MayReturn end
struct NoReturn <: MayReturn end

export hasreturn

# These work just fine without the `@generated` but take *much* longer 
# (92μs vs 1.3ns on a small model)
@generated function hasreturn(::M) where {M<:AbstractModel}
    _hasreturn(body(M)) ? HasReturn() : NoReturn()
end

@generated function hasreturn(::M) where {M<:AbstractConditionalModel}
    _hasreturn(body(model(M))) ? HasReturn() : NoReturn()
end

_hasreturn(x) = false

function _hasreturn(ast::Expr)
    ast.head == :return && return true
    return any(_hasreturn, ast.args)
end
