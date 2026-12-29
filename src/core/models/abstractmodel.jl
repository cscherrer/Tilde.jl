# using Dists: ValueSupport, VariateForm

# struct MixedSupport <: ValueSupport end
# struct MixedVariate <: VariateForm end

"""
    AbstractModel{A,Tag,Id}

Gives an abstract type for all Tilde models.

- `A` is `NamedTuple{names}`, giving the names of the arguments
- `Tag` is a type defined in the model's module, so that `parentmodule(Tag)` is
  that module
- `Id` is the key of the model's body in that module's body cache
"""
abstract type AbstractModel{A,Tag,Id} end

abstract type AbstractConditionalModel{M,Args,Obs} <: AbstractMeasure end

argstype(::AbstractModel{A}) where {A} = A

getmodule(::Type{<:AbstractModel{A,Tag}}) where {A,Tag} = parentmodule(Tag)
getmodule(m::AbstractModel) = getmodule(typeof(m))

argvalstype(::AbstractModel{A}) where {A} = A
argvalstype(::Type{AM}) where {A,AM<:AbstractModel{A}} = A

obstype(::AbstractModel) = NamedTuple{(),Tuple{}}
obstype(::Type{<:AbstractModel}) = NamedTuple{(),Tuple{}}

(m::AbstractModel)(; argvals...) = m((; argvals...))

(m::AbstractModel{A})(args...) where {A} = m(A(args))

body(m::AbstractModel) = body(typeof(m))

function body(::Type{<:AbstractModel{A,Tag,Id}}) where {A,Tag,Id}
    lookup_body(parentmodule(Tag), Id)
end

model_ir(m::AbstractModel) = model_ir(typeof(m))

function model_ir(::Type{<:AbstractModel{A,Tag,Id}}) where {A,Tag,Id}
    lookup_ir(parentmodule(Tag), Id)
end
