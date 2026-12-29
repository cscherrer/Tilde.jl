struct Model{A,Tag,Id} <: AbstractModel{A,Tag,Id}
    args::Vector{Symbol}
    body::Expr
end

function Model(theModule::Module, args::Vector{Symbol}, body::Expr)
    init_module!(theModule)
    A = NamedTuple{Tuple(args)}
    Tag = modtag(theModule)
    Id = register_body!(theModule, body)
    # Use the stored body, so that the field always agrees with the type.
    return Model{A,Tag,Id}(args, lookup_body(theModule, Id))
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

Base.show(io::IO, m::Model) = println(io, convert(Expr, m))

function type2model(::Type{Model{A,Tag,Id}}) where {A,Tag,Id}
    args = Symbol[fieldnames(A)...]
    Model{A,Tag,Id}(args, body(Model{A,Tag,Id}))
end

toargs(vs::Vector{Symbol}) = Tuple(vs)
toargs(vs::NTuple{N,Symbol} where {N}) = vs

const RUNMODEL_RESERVED = (:_mc, :_cfg, :_ctx, :_pars, :_args, :_obs, :_params, :_MC, :_N, :_T)

function check_reserved_names(args::Vector{Symbol}, solved::Expr)
    for a in args
        a in RUNMODEL_RESERVED && throw(
            ArgumentError("`$a` is reserved for Tilde's code generator; choose another variable name"),
        )
    end
    MacroTools.postwalk(solved) do x
        if x isa JuliaVariables.Var && !x.is_global && x.name in RUNMODEL_RESERVED
            throw(
                ArgumentError(
                    "`$(x.name)` is reserved for Tilde's code generator; choose another variable name",
                ),
            )
        end
        return x
    end
    return nothing
end

# What `@model` does with the macro-expanded body `ex`.
function expand_model(mod::Module, args::Vector{Symbol}, ex::Expr)
    init_module!(mod)
    solved = box_allowed_captures(solve_model_body(args, ex))
    check_reserved_names(args, solved)
    check_captures(solved)
    return Model(mod, args, lift_closures(mod, solved))
end

macro model(vs::Expr, expr::Expr)
    @assert vs.head == :tuple
    @assert expr.head == :block
    ex = macroexpand(__module__, expr)
    expand_model(__module__, Vector{Symbol}(vs.args), ex)
end

macro model(v::Symbol, expr::Expr)
    ex = macroexpand(__module__, expr)
    expand_model(__module__, [v], ex)
end

macro model(expr::Expr)
    ex = macroexpand(__module__, expr)
    expand_model(__module__, Vector{Symbol}(), ex)
end
