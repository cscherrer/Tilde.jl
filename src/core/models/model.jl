struct Model{A,Tag,Id} <: AbstractModel{A,Tag,Id} end

function Model(theModule::Module, args::Vector{Symbol}, body::Expr, ir = nothing)
    init_module!(theModule)
    if ir === nothing
        ls = box_allowed_captures(lower_model_syntax(theModule, args, body))
        check_captures(ls)
        lifted_ls, body = lift_closures(ls)
        ir = canonicalize_l1_measures(build_l1_model(lifted_ls))
    end
    A = NamedTuple{Tuple(args)}
    Tag = modtag(theModule)
    Id = register_body!(theModule, body, args)
    register_ir!(theModule, Id, ir)
    return Model{A,Tag,Id}()
end

Base.propertynames(::Model) = (:args, :body)

function Base.getproperty(m::Model{A}, s::Symbol) where {A}
    s === :args && return Symbol[fieldnames(A)...]
    s === :body && return body(m)
    return getfield(m, s)
end

# The type determines the arguments and the body.
Base.:(==)(a::Model, b::Model) = typeof(a) === typeof(b)
Base.hash(m::Model, h::UInt) = hash(typeof(m), h)

model(m::Model) = m
model(::Type{M}) where {M} = type2model(M)

function Base.convert(::Type{Expr}, m::Model)
    numArgs = length(m.args)
    args = if numArgs == 1
        m.args[1]
    elseif numArgs > 1
        Expr(:tuple, [x for x in m.args]...)
    end

    body = display_body(m.body, getmodule(m))

    q = if numArgs == 0
        @q begin
            @model $body
        end
    else
        @q begin
            @model $(args) $body
        end
    end

    striplines(q).args[1]
end

function Base.show(io::IO, m::Model)
    args = m.args
    print(io, "@model ")
    isempty(args) || print(io, length(args) == 1 ? only(args) : Expr(:tuple, args...), " ")
    print(io, display_body(m.body, getmodule(m)))
end

type2model(::Type{Model{A,Tag,Id}}) where {A,Tag,Id} = Model{A,Tag,Id}()

toargs(vs::Vector{Symbol}) = Tuple(vs)
toargs(vs::NTuple{N,Symbol} where {N}) = vs

const RUNMODEL_RESERVED = (:_mc, :_cfg, :_ctx, :_pars, :_args, :_obs, :_params, :_MC, :_N, :_T)

# What `@model` does with the unexpanded or macro-expanded body `ex`.
function expand_model(
    mod::Module,
    args::Vector{Symbol},
    ex::Expr;
    source::LineNumberNode = LineNumberNode(0, :unknown),
)
    init_module!(mod)
    ls = lower_model_syntax(mod, args, ex; source)
    ls = box_allowed_captures(ls)
    check_captures(ls)
    lifted_ls, lifted_expr = lift_closures(ls)
    ir = canonicalize_l1_measures(build_l1_model(lifted_ls))
    return Model(mod, args, lifted_expr, ir)
end

"""
    @model args begin
        ...
    end

Define a model. The body is ordinary Julia code, except that `x ~ d` says that `x` comes from the
distribution `d`. `args` can be one name, a tuple of names like `(x, n)`, or left out.

Call the model with its arguments, and use `|` to say what you observed. What the model returns is up to
you. Without a `return`, it returns all of its variables.

```jldoctest
julia> coin = @model n begin
           p ~ Beta(2, 2)
           heads ~ Binomial(n, p)
       end;

julia> post = coin(10) | (heads = 7,);

julia> marginal(post, :p)
Beta(α = 9, β = 5)
```

See also [`sample`](@ref), [`marginal`](@ref), and [`predictive`](@ref).
"""
macro model(vs::Expr, expr::Expr)
    @assert vs.head == :tuple
    @assert expr.head == :block
    ex = macroexpand(__module__, expr)
    expand_model(__module__, Vector{Symbol}(vs.args), ex; source = __source__)
end

macro model(v::Symbol, expr::Expr)
    ex = macroexpand(__module__, expr)
    expand_model(__module__, [v], ex; source = __source__)
end

macro model(expr::Expr)
    ex = macroexpand(__module__, expr)
    expand_model(__module__, Vector{Symbol}(), ex; source = __source__)
end
