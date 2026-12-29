# Copied from NestedTuples.jl 0.3.12 (MIT license, Copyright (c) 2020 Chad
# Scherrer and contributors), keeping only what Tilde uses: `rmap` and `schema`.
# NestedTuples itself depends on a closure-conversion package that Tilde no
# longer uses, and on Static 0.6, so Tilde can't depend on it.

###############################################################################
# rmap

rmap(f, x) = f(x)

function rmap(f, t::Tuple)
    map(x -> rmap(f,x), t)
end

function rmap(f, nt::NamedTuple{N,T}) where {N,T}
    NamedTuple{N}(map(x -> rmap(f,x), values(nt)))
end

###############################################################################
# schema

"""
    schema(::Type)

`schema` turns a (possibly nested) `NamedTuple` or `Tuple` type into a value with
the same shape, with types at the leaves.
"""
function schema end

schema(::NamedTuple{(), Tuple{}}) = NamedTuple()
schema(::Type{NamedTuple{(), Tuple{}}}) = NamedTuple()

function schema(NT::Type{NamedTuple{names, T}}) where {names, T}
    return NamedTuple{names}(schema(T))
end

function schema(TT::Type{T}) where {T <: Tuple} 
    return schema.(Tuple(TT.types))
end

schema(t::T) where {T <: Tuple} = schema(T) 

schema(t::T) where {T <: NamedTuple} = schema(T) 

schema(T) = T

# Copy values that define `Base.copy` (such as arrays and nested model closures),
# leaving non-copyable values (such as functions and immutable measures) as they are.
@inline _copy_arg(x::T) where {T} = hasmethod(copy, Tuple{T}) ? copy(x) : x
