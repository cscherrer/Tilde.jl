using MLStyle
import MacroTools: striplines, @q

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
parameters(m::AbstractModel) = copy(model_ir(m).sites)
parameters(m::AbstractConditionalModel) = parameters(model(m))

function parameters(ast)
    leaf(_) = Set{Symbol}()
    @inline function branch(f, head, args)
        default() = mapreduce(f, union, args; init = Set{Symbol}())
        head == :call || return default()
        first(args) == :~ || return default()
        length(args) == 3 || return default()
        lhs = args[2]
        @match lhs begin
            :(($(x::Symbol), $_)) => return Set{Symbol}((x,))
            _ => begin
                (x, _) = parse_optic(lhs)
                return Set{Symbol}((x,))
            end
        end
    end
    foldast(leaf, branch)(ast)
end

export variables
variables(m::AbstractModel) = union(arguments(m), parameters(m))

function variables(expr::Expr)
    leaf(s::Symbol) = [s]
    leaf(_) = Symbol[]
    branch(_, newargs) = union(newargs...)
    foldall(leaf, branch)(expr)
end

variables(s::Symbol) = [s]
variables(_) = Symbol[]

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

function setreturn(m::Model, expr)
    expand_model(getmodule(m), arguments(m), setreturn(dropreturn(body(m)), expr))
end

function setreturn(ast, expr)
    ast = copy(ast)
    push!(ast.args, Expr(:return, expr))
    return ast
end

struct ReturnNow{T}
    value::T
end

narrow_array(x) = collect(Base.Generator(identity, x))

function parse_optic(ex)
    unescape.(Accessors.parse_obj_optic(ex))
end

@generated function mymerge(a::NamedTuple{an}, b::NamedTuple{bn}) where {an,bn}
    names = Base.merge_names(an, bn)
    types = Base.merge_types(names, a, b)
    vals = Any[
        :(getfield($(Base.sym_in(names[n], bn) ? :b : :a), $(QuoteNode(names[n])))) for
        n in 1:length(names)
    ]
    quote
        NamedTuple{$names,$types}(($(vals...),))::NamedTuple{$names,$types}
    end
end

abstract type MayReturn end
struct HasReturn <: MayReturn end
struct NoReturn <: MayReturn end

export hasreturn

@generated function hasreturn(::M) where {M<:AbstractModel}
    (model_ir(M)::L1Model).has_return ? HasReturn() : NoReturn()
end

@generated function hasreturn(::M) where {M<:AbstractConditionalModel}
    (model_ir(model(M))::L1Model).has_return ? HasReturn() : NoReturn()
end
