# `subsample`: rewrite a loop over the data into a loop over a batch of it

"""
    reweight(μ, w)

The measure `μ` with its log density multiplied by `w`. [`subsample`](@ref) uses this to make a
batch stand in for the whole data set. It isn't normalized, so there is no `rand`.
"""
struct Reweighted{M<:AbstractMeasure,W<:Real} <: AbstractMeasure
    base::M
    weight::W
end

@inline reweight(μ::AbstractMeasure, w::Real) = Reweighted(μ, w)

# These call the inner hooks because going through `logdensityof` again would make the generic
# functions recursive, and inference gives up on recursion.
@inline MeasureBase.logdensityof_impl(μ::Reweighted, x) =
    μ.weight * MeasureBase.logdensityof_impl(μ.base, x)
@inline MeasureBase.unsafe_logdensityof(μ::Reweighted, x) =
    μ.weight * MeasureBase.unsafe_logdensityof(μ.base, x)
@inline MeasureBase.insupportof(μ::Reweighted, x) = MeasureBase.insupportof(μ.base, x)

Base.show(io::IO, μ::Reweighted) = print(io, "reweight(", μ.base, ", ", μ.weight, ")")

# Iterates over `domain[k] for k in batch`. `batch` only needs `iterate` and `length`, so it can
# draw its indices as it goes.
struct LoopBatch{D,B}
    domain::D
    batch::B
    weight::Float64
end

@inline function LoopBatch(domain, batch)
    n = length(batch)
    n > 0 || throw(ArgumentError("`batch` is empty, so it can't stand in for the data"))
    return LoopBatch(domain, batch, length(domain) / n)
end

@inline function Base.iterate(b::LoopBatch, state...)
    next = iterate(b.batch, state...)
    next === nothing && return nothing
    k, s = next
    return (b.domain[k], s)
end
Base.length(b::LoopBatch) = length(b.batch)
Base.eltype(::Type{LoopBatch{D,B}}) where {D,B} = eltype(D)

@inline _batch_weight(b::LoopBatch) = b.weight
@inline _data_indices(n::Integer) = Base.OneTo(n)
@inline _data_indices(xs) = Base.OneTo(length(xs))

# The data must fit the whole loop, not only the batch
@inline _check_loop_shape(x::AbstractArray, b::LoopBatch) = _check_loop_shape(x, b.domain)

_reweighted(measure::L1Expr, batch::BindingId) = L1Measure(
    _known_non_submodel_measure(measure) ? :leaf_call : :call,
    L1Global(GlobalRef(Tilde, :reweight)),
    Pair{Symbol,L1Expr}[],
    L1Expr[measure, _tilde_call(:_batch_weight, L1Var(batch))],
)

_tilde_call(f::Symbol, args::L1Expr...) = L1Call(L1Global(GlobalRef(Tilde, f)), L1Expr[args...])

function _reweight_sites(blk::L1Block, batch::BindingId)::L1Block
    return L1Block(L1Stmt[_reweight_site(st, batch) for st in blk.stmts])
end
_reweight_site(st::L1Stmt, ::BindingId) = st
_reweight_site(st::L1Site, batch::BindingId) =
    L1Site(st.path, st.target, st.optic, _reweighted(st.measure, batch), st.src)
_reweight_site(st::L1If, batch::BindingId) =
    L1If(st.cond, _reweight_sites(st.then_body, batch), _reweight_sites(st.else_body, batch), st.src)

_has_site(blk::L1Block, site::Symbol) = any(st -> _has_site(st, site), blk.stmts)
_has_site(st::L1Stmt, ::Symbol) = false
_has_site(st::L1Site, site::Symbol) = first(st.path.segments) === site
_has_site(st::L1If, site::Symbol) = _has_site(st.then_body, site) || _has_site(st.else_body, site)
_has_site(st::Union{L1For,L1While}, site::Symbol) = _has_site(st.body, site)

# Whether Level 2 finds the iterations of the loop over `ivar` independent
function _is_map_loop(ir::L1Model, site::Symbol, ivar::BindingId)::Bool
    any_nt(names) = NamedTuple{Tuple(names),NTuple{length(names),Any}}
    others = filter(!=(site), ir.sites)
    l2 = lower_to_l2(
        ir,
        any_nt([ir.bindings[a].name for a in ir.args]),
        any_nt((site,)),
        any_nt(others),
        LogdensityConfig{typeof(logdensityof)},
    )
    found(r::L2Region) = any(found, r.stmts)
    found(::L2Stmt) = false
    found(s::L2MapLoop) = s.ivar == ivar
    found(s::L2If) = found(s.then_region) || found(s.else_region)
    return found(l2.body)
end

"""
    subsample(m::Model, site::Symbol) -> Model

Rewrite the loop that describes `site` so that it visits only a batch of its iterations. The new
model takes one more argument, `batch`: the positions in the loop to visit.

Each term is weighted by `(iterations in the full loop) / length(batch)`, so when `batch` is drawn
uniformly, the log density and its gradient are unbiased estimates of those of `m`.

`site` can come from a `for` loop, from `For`, or from a power such as `Normal(μ, σ)^n`. The
iterations of a loop have to be independent of each other; otherwise this throws an `ArgumentError`.

# Example

```julia
m = @model x begin
    β ~ Normal()
    for i in eachindex(x)
        y[i] ~ Normal(β * x[i], 1.0)
    end
end

mb = subsample(m, :y)
logdensityof(mb(; x, batch = rand(eachindex(x), 100)) | (; y), (β = 0.5,))
```
"""
function subsample(m::Model, site::Symbol)
    ir = model_ir(m)::L1Model
    haskey(ir.site_targets, site) ||
        throw(ArgumentError("`:$site` is not a site of this model (available: $(ir.sites))"))
    names = Set{Symbol}(b.name for b in values(ir.bindings))
    :batch in names && throw(ArgumentError(
        "`subsample` adds an argument called `batch`, but this model already uses that name",
    ))

    bindings = copy(ir.bindings)
    next_id = maximum(b.id for b in keys(bindings))
    function fresh!(name::Symbol, kind::Symbol = :local)
        next_id += 1
        id = BindingId(next_id)
        bindings[id] =
            BindingMeta(id, name, kind, nothing, false, 0, false, false, false, kind === :local, true)
        return id
    end
    batch_arg = fresh!(:batch, :argument)
    loops = BindingId[]

    # `for i in LoopBatch(domain, batch)`, with `prologue` run first in each iteration
    function batch_loop(ivar, state_var, domain, body, inbounds, src)
        b = fresh!(:_loop_batch)
        push!(loops, ivar)
        return L1Stmt[
            L1Assign(b, _tilde_call(:LoopBatch, domain, L1Var(batch_arg)), src),
            L1For(ivar, state_var, L1Var(b), _reweight_sites(body, b), inbounds, src),
        ]
    end

    # `y ~ For(f, xs)` and `y ~ μ^n`, one element at a time
    function elementwise(st::L1Site)
        meas = st.measure
        st.optic isa L1IdentityOptic && meas isa L1Measure || return nothing
        isempty(meas.kwargs) && length(meas.args) == 2 || return nothing
        i = fresh!(:i)
        site_i(μ) = L1Site(st.path, st.target, L1IndexOptic(L1Expr[L1Var(i)]), μ, st.src)
        if meas.head === :power
            μ, n = meas.args
            domain, body, before = _tilde_call(:_data_indices, n), L1Stmt[site_i(μ)], L1Stmt[]
        elseif meas.head === :for && meas.args[1] isa L1Lambda && length(meas.args[1].params) == 1 &&
               meas.args[1].captures == L1Expr[L1Var(c) for c in meas.args[1].capture_ids]
            f, xs = meas.args[1]::L1Lambda, meas.args[2]
            x = only(f.params)
            bm = bindings[x]
            bindings[x] = BindingMeta(
                x, bm.name, :local, bm.mod, bm.has_type_decl, 0, false, false, false, true, true,
            )
            all_xs = fresh!(:_loop_domain)
            before = L1Stmt[L1Assign(all_xs, xs, st.src)]
            x_i = L1Call(L1Global(GlobalRef(Base, :getindex)), L1Expr[L1Var(all_xs), L1Var(i)])
            domain = _tilde_call(:_data_indices, L1Var(all_xs))
            body = L1Stmt[L1Assign(x, x_i, st.src), site_i(f.body)]
        else
            return nothing
        end
        return L1Stmt[before; batch_loop(i, fresh!(:_state), domain, L1Block(body), false, st.src)]
    end

    function rewrite(blk::L1Block)::L1Block
        out = L1Stmt[]
        for st in blk.stmts
            if st isa L1For && _has_site(st, site)
                append!(out, batch_loop(st.ivar, st.state_var, st.domain, st.body, st.inbounds, st.src))
            elseif st isa L1Site && _has_site(st, site)
                new = elementwise(st)
                new === nothing ? push!(out, st) : append!(out, new)
            elseif st isa L1If
                push!(out, L1If(st.cond, rewrite(st.then_body), rewrite(st.else_body), st.src))
            else
                push!(out, st)
            end
        end
        return L1Block(out)
    end

    body = rewrite(ir.body)
    length(loops) == 1 || throw(ArgumentError(
        "`subsample` needs `:$site` to come from one `for` loop, `For`, or power like `μ^n`; " *
        "found $(length(loops)) of them",
    ))
    new_ir = L1Model(
        ir.mod, [ir.args; batch_arg], copy(ir.sites), copy(ir.site_targets), bindings, body, ir.has_return,
    )
    _is_map_loop(new_ir, site, only(loops)) || throw(ArgumentError(
        "Can't subsample the loop for `:$site`, because its iterations depend on each other",
    ))
    shown = _subsample_ast(display_body(Tilde.body(m), getmodule(m)), site)
    return Model(getmodule(m), [arguments(m); :batch], shown, new_ir)
end

# The surface syntax for the same rewrite
function _subsample_ast(ast, site::Symbol)
    is_site(ex) = Meta.isexpr(ex, :call, 3) && ex.args[1] === :~ &&
                  (ex.args[2] === site || Meta.isexpr(ex.args[2], :ref) && ex.args[2].args[1] === site)
    has_site(ex) = is_site(ex) || ex isa Expr && any(has_site, ex.args)
    weigh(ex, w) = ex isa Expr ? (
        Meta.isexpr(ex, :call, 3) && ex.args[1] === :~ ?
        Expr(:call, :~, ex.args[2], :(reweight($(ex.args[3]), $w))) :
        Expr(ex.head, (weigh(a, w) for a in ex.args)...)
    ) : ex
    function walk(ex)
        ex isa Expr || return ex
        if ex.head === :for && has_site(ex)
            i, domain = ex.args[1].args
            all = Meta.isexpr(domain, :call, 2) && domain.args[1] === :eachindex ? domain.args[2] : domain
            w = :(length($all) / length(batch))
            return Expr(:for, :($i = view($domain, batch)), weigh(ex.args[2], w))
        elseif is_site(ex) && ex.args[2] === site && Meta.isexpr(ex.args[3], :call, 3)
            f, a, b = ex.args[3].args
            if f === :^
                return Expr(:for, :(i = batch), Expr(:block, :($site[i] ~ reweight($a, $b / length(batch)))))
            elseif f === :For && Meta.isexpr(a, :->, 2)
                w = :(length($b) / length(batch))
                return Expr(:for, :(i = batch), Expr(
                    :block, :($(a.args[1]) = $b[i]), :($site[i] ~ reweight($(a.args[2]), $w)),
                ))
            end
        end
        return Expr(ex.head, map(walk, ex.args)...)
    end
    return walk(ast)
end

export subsample
