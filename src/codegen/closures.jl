# Lambdas in a model body (`->`, anonymous `function`, `do` blocks, named local
# functions, and the bodies of comprehensions and generators) are lifted when
# `@model` runs. Each becomes a `RuntimeGeneratedFunction` whose leading arguments
# are the lambda's captured variables, and the body keeps only a call that
# builds a `Closure` from it. `runmodel`'s generator can then return the body as
# it is: an `@generated` function may not contain closures, and converting them
# to opaque closures is about 70 times slower (spec §3, §5.3).
#
# `@model` runs these steps on the macro-expanded body:
#
#     solved = solve_model_body(args, ex)   # scope resolution
#     solved = box_allowed_captures(solved) # see captures.jl
#     check_captures(solved)
#     lifted = lift_closures(mod, solved)
#
# A closure captures by value when it is created, so `check_captures` rejects a
# captured variable that can be assigned after that.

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

###############################################################################
# Comprehensions, generators and `do` blocks

# JuliaVariables does not scope comprehensions, generators or `do` blocks, so they
# are first rewritten into calls with lambdas, as Julia's own lowering does:
# `[f(x) for x in xs if p(x)]` becomes
# `collect(Base.Generator(x -> f(x), Iterators.filter(x -> p(x), xs)))`.
desugar_lambdas(x) = x

function desugar_lambdas(ex::Expr)
    args = map(desugar_lambdas, ex.args)
    head = ex.head
    if head === :comprehension
        return Expr(:call, GlobalRef(Base, :collect), only(args))
    elseif head === :typed_comprehension
        return Expr(:call, GlobalRef(Base, :collect), args...)
    elseif head === :generator
        return generator_call(args[1], args[2:end])
    elseif head === :flatten
        return Expr(:call, GlobalRef(Base.Iterators, :flatten), only(args))
    elseif head === :do && Meta.isexpr(args[1], :call)
        return do_call(args[1], args[2])
    end
    return Expr(head, args...)
end

function generator_call(body, specs)
    cond = nothing
    if length(specs) == 1 && Meta.isexpr(specs[1], :filter)
        cond = specs[1].args[1]
        specs = specs[1].args[2:end]
    end
    vars = Any[spec.args[1] for spec in specs]
    iters = Any[spec.args[2] for spec in specs]
    if length(specs) == 1
        var = only(vars)
        iter = only(iters)
    else
        # Each element is a tuple, destructured into the loop variables.
        var = Expr(:tuple, vars...)
        iter = Expr(:call, GlobalRef(Base.Iterators, :product), iters...)
    end
    lambda(ex) = Expr(:->, Expr(:tuple, var), ex)
    if cond !== nothing
        iter = Expr(:call, GlobalRef(Base.Iterators, :filter), lambda(cond), iter)
    end
    return Expr(:call, GlobalRef(Base, :Generator), lambda(body), iter)
end

# `f(args...; kw...) do x ... end` passes the lambda as the first positional argument.
function do_call(call::Expr, lam)
    f, rest = call.args[1], call.args[2:end]
    nparams = count(a -> Meta.isexpr(a, :parameters), rest)
    return Expr(:call, f, rest[1:nparams]..., lam, rest[nparams+1:end]...)
end

###############################################################################
# Lifting

const TILDE_IN_LAMBDA =
    "`~` inside a lambda or comprehension is not supported yet (P1); write the loop explicitly"

"""
    solve_model_body(args, ex) -> Expr

Resolve the scopes of the macro-expanded model body `ex`, whose arguments are
`args`. The result is a JuliaVariables-solved `Expr(:scoped, …)`, with
comprehensions, generators and `do` blocks already rewritten as lambdas.
"""
solve_model_body(args, ex::Expr) = solve_body(desugar_lambdas(ex), args)

"""
    lift_closures(mod::Module, solved::Expr) -> Expr

Lift every lambda in the scope-solved model body `solved` (see
[`solve_model_body`](@ref)) to a `RuntimeGeneratedFunction` cached in `mod`, and
return the body as a plain expression. Each lambda becomes

    Closure(RuntimeGeneratedFunction(mod, mod, :((caps..., args...) -> body)), (caps...,))

where `caps` are the local variables it captures, and a named local function `f`
becomes `f = Closure(…)`. Free globals inside a lifted body become
`GlobalRef(mod, name)`. `mod` must already be set up by
[`init_module!`](@ref).

Throws an `ArgumentError` for a `~` inside a lambda, for a recursive local
function, and for argument forms that a `RuntimeGeneratedFunction` cannot take.
"""
lift_closures(mod::Module, solved::Expr) = unsolve(lift(mod, solved))

lift(::Module, x) = x

function lift(mod::Module, ex::Expr)
    if ex.head === :function && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :scoped)
        return lift_function(mod, ex.args[1], ex.args[2])
    end
    return Expr(ex.head, map(a -> lift(mod, a), ex.args)...)
end

function lift_function(mod::Module, header, scoped::Expr)
    scope, body = scoped.args
    name, params = @match header begin
        Expr(:call, f::Var, ps...) => (f, ps)
        Expr(:tuple, ps...) => (nothing, ps)
        _ => throw(
            ArgumentError(
                "a local function in a model body takes only a name and arguments, not a return type, `where` clause or qualified name: `$(unsolve(header))`",
            ),
        )
    end
    has_tilde(body) && throw(ArgumentError(TILDE_IN_LAMBDA))
    captures = sort!([v.name for v in scope.freevars if !v.is_global])
    if name !== nothing && name.name in captures
        throw(
            ArgumentError(
                "the local function `$(name.name)` in a model body calls itself; recursive local functions are not supported, so define it outside the model",
            ),
        )
    end
    argnames, setup = lambda_arguments(mod, params)
    inner = unsolve(lift(mod, body), mod)
    fbody = isempty(setup) ? inner : Expr(:block, setup..., inner)
    fexpr = Expr(:->, Expr(:tuple, captures..., argnames...), fbody)
    closure = Expr(:call, Closure, lifted_function(mod, fexpr), Expr(:tuple, captures...))
    return name === nothing ? closure : Expr(:(=), name, closure)
end

# A `RuntimeGeneratedFunction` takes plain argument names. A typed argument keeps
# its type as an assertion, and a destructured one is unpacked in the body.
# (JuliaVariables leaves argument names as `Symbol`s.)
function lambda_arguments(mod::Module, params)
    argnames = Symbol[]
    setup = Expr[]
    for p in params
        @match p begin
            v::Symbol => push!(argnames, v)
            Expr(:(::), v::Symbol, T) => begin
                push!(argnames, v)
                push!(setup, :($v = $v::$(unsolve(T, mod))))
            end
            Expr(:tuple, _...) => begin
                t = gensym(:arg)
                push!(argnames, t)
                push!(setup, :($(unsolve(p)) = $t))
            end
            _ => throw(
                ArgumentError(
                    "lambdas in a model body take only plain, typed or destructured arguments, not `$(unsolve(p))`",
                ),
            )
        end
    end
    return argnames, setup
end

has_tilde(x) = false
has_tilde(ex::Expr) = (ex.head === :call && length(ex.args) == 3 && ex.args[1] === :~) ||
    any(has_tilde, ex.args)

# `invokelatest`, because `init_module!` may have just defined the module's cache.
lifted_function(mod::Module, fexpr::Expr) = Base.invokelatest(new_lifted_function, mod, fexpr)

# The cache keeps the body, so the function needs no reference to it. Without
# one it has no fields, and a `Closure` holds only its captured values.
function new_lifted_function(mod::Module, fexpr::Expr)
    f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(mod, mod, fexpr; opaque_closures = false)
    return RuntimeGeneratedFunctions.drop_expr(f)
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
        params = fexpr.args[1].args[ncaptures+1:end]
        return Expr(:->, Expr(:tuple, params...), display_body(fexpr.args[2], mod))
    end
end

function is_lifted_closure(x)
    Meta.isexpr(x, :call, 3) &&
        x.args[1] === Closure &&
        x.args[2] isa RuntimeGeneratedFunctions.RuntimeGeneratedFunction
end
