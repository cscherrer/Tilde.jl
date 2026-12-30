struct ModelClosure{M,V} <: AbstractConditionalModel{M,V,NamedTuple{(),Tuple{}}}
    model::M
    argvals::V
end

function Base.show(io::IO, mc::ModelClosure)
    if get(io, :compact, false)
        print(io, "ModelClosure(", keys(argvals(mc)), ")")
        return
    end
    av = argvals(mc)
    if isempty(av)
        println(io, "ModelClosure()")
    else
        println(io, "ModelClosure", av)
    end
    print(io, model(mc))
end

export argvals
argvals(c::ModelClosure) = c.argvals

export observations
observations(c::ModelClosure) = NamedTuple()

export observed
function observed(mc::ModelClosure{M,A}) where {M,A}
    NamedTuple()
end

model(c::ModelClosure) = c.model

function (m::AbstractModel{A,Tag,Id})(nt::NT) where {A,Tag,Id,NT<:NamedTuple}
    ModelClosure{Model{A,Tag,Id},NT}(m, nt)
end

(mc::ModelClosure)(nt::NamedTuple) = ModelClosure(model(mc), mymerge(mc.argvals, nt))

argvalstype(mc::ModelClosure{M,A}) where {M,A} = A
argvalstype(::Type{MC}) where {M,A,MC<:ModelClosure{M,A}} = A

obstype(::ModelClosure) = NamedTuple{(),Tuple{}}
obstype(::Type{<:ModelClosure}) = NamedTuple{(),Tuple{}}

type2model(::Type{MC}) where {M,MC<:ModelClosure{M}} = type2model(M)
