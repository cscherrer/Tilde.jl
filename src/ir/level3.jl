# Level 3 Staged Codegen: Emits specialized, `@inline`d, closure-free Julia `Expr`
# from `L2Model` for each Tilde primitive (`LogdensityConfig`, `InsupportConfig`,
# `RandConfig`, `PredictConfig`, `MeasuresConfig`, `BasemeasureConfig`).

struct _UnsetSite end
const _UNSET_SITE = _UnsetSite()

@inline _maybe_add_site(nt::NamedTuple, ::Val, ::_UnsetSite) = nt

# The variables of a submodel that `obs` doesn't cover
@inline _draw_unobserved(_, ::AbstractMeasure, _) = _UNSET_SITE
@inline function _draw_unobserved(ctx, d::ModelClosure, obs::NamedTuple)
    x = _draw_latents(ctx, d | obs)
    return isempty(x) ? _UNSET_SITE : x
end
@inline _with_unobserved(::_UnsetSite, obs) = obs
@inline _with_unobserved(x::NamedTuple, obs) = _with_observations(x, obs)
@inline function _maybe_add_site(nt::NamedTuple, ::Val{k}, v) where {k}
    return mymerge(nt, NamedTuple{(k,)}((v,)))
end

@inline function _maybe_add_submodel(nt::NamedTuple, ::Val{k}, sub::NamedTuple) where {k}
    isempty(sub) && return nt
    return mymerge(nt, NamedTuple{(k,)}((sub,)))
end

# Type-stable scalar logdensity accumulation without `(ℓ = ...,)` wrapping or
# recursive `runmodel` inside `Base.promote_op`.
@inline _raw_site_ld(ℓ, d, x) = ℓ + logdensityof(d, x)

@inline function _combine_site_ld(ℓ::Integer, site_ℓ::Real)
    return site_ℓ
end

@inline function _combine_site_ld(ℓ::Real, site_ℓ::Real)
    if _is_neg_inf(ℓ)
        return convert(promote_type(typeof(ℓ), typeof(site_ℓ)), ℓ)
    end
    return ℓ + site_ℓ
end

# As for `logdensityof` on measures, data of the wrong shape is an error: `-Inf` is for data
# of the right shape that lies outside the support.
@noinline _throw_wrong_shape(expected, x) =
    throw(ArgumentError("Expected data of size $expected, got size $(size(x))"))

# The array for a site `y[i] ~ …` that the model doesn't allocate, where `data` holds `y`.
# The program sees the return value `x` if the measure is a submodel, and otherwise the datum.
@inline _site_buffer(data::AbstractArray, x) = similar(data, typeof(x))
@inline _site_buffer(data::AbstractArray{T}, ::T) where {T} = copyto!(similar(data), data)

@noinline _throw_unallocated(name) = throw(
    ArgumentError(
        "The model fills `$name` one element at a time, but doesn't say how large it is. " *
        "Allocate it first, for example with `$name = zeros(n)`.",
    ),
)

# `for i in 1:n; y[i] ~ …; end` describes all of `y`, so `y` must have exactly `n` elements.
# A loop that starts later (e.g. `2:n` in a time series) leaves part of `y` to other code.
@inline _check_loop_shape(x, domain) = nothing
@inline function _check_loop_shape(x::AbstractArray, domain::AbstractUnitRange{<:Integer})
    first(domain) == firstindex(x) || return nothing
    last(domain) == lastindex(x) || _throw_wrong_shape((length(domain),), x)
    return nothing
end

@inline function _typed_zero_ld(f_ld, d, x)
    R = Base.promote_op(f_ld, typeof(d), eltype(x))
    return (R <: Real && isconcretetype(R)) ? zero(R) : 0.0
end

# Allocation-free scalar logdensity accumulator for IID `PowerMeasure` with scalar parent
# (avoids `MeasureBase._sum_leading_logd`'s `init = 0.0` `Float64`/`Dual` Union box).
@inline function _power_logdensity(f_ld, d::MeasureBase.PowerMeasure, x::AbstractArray)
    p = d.parent
    MeasureBase.mspace_ndims(typeof(p)) === 0 || return f_ld(d, x)
    sz = map(length, d.axes)
    size(x) == sz || _throw_wrong_shape(sz, x)
    it = eachindex(x)
    y = iterate(it)
    y === nothing && return _typed_zero_ld(f_ld, p, x)
    idx1, st = y
    acc = f_ld(p, @inbounds x[idx1])
    while true
        y = iterate(it, st)
        y === nothing && break
        idx, st = y
        acc = acc + f_ld(p, @inbounds x[idx])
    end
    return acc
end
@inline _power_logdensity(f_ld, d::AbstractMeasure, x) = f_ld(d, x)

# Allocation-free scalar logdensity accumulator for `MeasureTheory.For` with scalar marginals.
@inline function _for_logdensity(
    f_ld,
    d::MeasureTheory.For{T,F,Tuple{Ind}},
    x::AbstractArray,
) where {T,F,Ind<:AbstractArray}
    ind = first(d.inds)
    # A model doesn't say how many dimensions its values have. If there's one number for each index,
    # they're scalars.
    if !(T <: AbstractConditionalModel && eltype(x) <: Number && size(x) == size(ind))
        MeasureBase.mspace_ndims(T) === 0 || return f_ld(d, x)
        size(x) == size(ind) || _throw_wrong_shape(size(ind), x)
    end
    it_i = eachindex(ind)
    it_x = eachindex(x)
    yi = iterate(it_i)
    yx = iterate(it_x)
    (yi === nothing || yx === nothing) && return zero(float(eltype(x)))
    ii, sti = yi
    ix, stx = yx
    acc = f_ld(d.f(@inbounds ind[ii]), @inbounds x[ix])
    while true
        yi = iterate(it_i, sti)
        yx = iterate(it_x, stx)
        (yi === nothing || yx === nothing) && break
        ii, sti = yi
        ix, stx = yx
        acc = acc + f_ld(d.f(@inbounds ind[ii]), @inbounds x[ix])
    end
    return acc
end
@inline _for_logdensity(f_ld, d::AbstractMeasure, x) = f_ld(d, x)

@inline _eval_site_ld(f_ld, d::MeasureBase.PowerMeasure, x::AbstractArray) = _power_logdensity(f_ld, d, x)
@inline _eval_site_ld(f_ld, d::MeasureTheory.For, x::AbstractArray) = _for_logdensity(f_ld, d, x)
@inline _eval_site_ld(f_ld, d::AbstractMeasure, x) = f_ld(d, x)

@inline function _add_site_logdensity(ℓ::Integer, d::AbstractMeasure, x)
    return _eval_site_ld(logdensityof, d, x)
end

@inline function _add_site_logdensity(ℓ::Real, d::AbstractMeasure, x)
    if _is_neg_inf(ℓ)
        return _widen_neginf_ld(ℓ, d, x)
    else
        return _combine_site_ld(ℓ, _eval_site_ld(logdensityof, d, x))
    end
end

@inline function _widen_neginf_ld(ℓ::Real, d::AbstractConditionalModel, _)
    return convert(promote_type(typeof(ℓ), Float64), ℓ)
end

@inline function _widen_neginf_ld(ℓ::Real, d::AbstractMeasure, x)
    R = Base.promote_op(_raw_site_ld, typeof(ℓ), typeof(d), typeof(x))
    T = (R <: Real && isconcretetype(R)) ? R : promote_type(typeof(ℓ), Float64)
    return convert(T, ℓ)
end

###############################################################################
# Symbol allocation & expression emission from `L2Model`

function _allocate_l3_symbols(l2::L2Model)::Dict{BindingId,Symbol}
    sym_map = Dict{BindingId,Symbol}()
    used = Set{Symbol}([
        RUNMODEL_RESERVED...,
        :_ℓ, :_ok, :_out_nt,
    ])

    function assign!(bid::BindingId)
        haskey(sym_map, bid) && return
        bm = get(l2.bindings, bid, nothing)
        (bm === nothing || bm.kind === :global) && return
        raw = bm.name
        base = (raw === Symbol("") || startswith(String(raw), "#")) ? Symbol("_v_", bid.id) : raw
        chosen = if !(base in used) && !bm.is_ssa && !bm.is_internal
            base
        else
            cand = Symbol(base, "_", bid.id)
            while cand in used
                cand = Symbol(cand, "_")
            end
            cand
        end
        push!(used, chosen)
        sym_map[bid] = chosen
    end

    for aid in l2.args
        assign!(aid)
    end
    for (bid, _) in sort!(collect(l2.bindings); by = kv -> kv[1].id)
        assign!(bid)
    end
    return sym_map
end

function _emit_l1_expr(ex::L1Expr, sym_map::Dict{BindingId,Symbol})::Any
    if ex isa L1Var
        return sym_map[ex.id]
    elseif ex isa L1Global
        return ex.ref
    elseif ex isa L1Lit
        return _quote_expr_value(ex.val)
    elseif ex isa L1Tuple
        return Expr(:tuple, Any[_emit_l1_expr(a, sym_map) for a in ex.args]...)
    elseif ex isa L1Call
        if ex.fn isa L1Global && ex.fn.ref == GlobalRef(Tilde, :_l1_if_expr_) && length(ex.args) == 3
            return Expr(
                :if,
                _emit_l1_expr(ex.args[1], sym_map),
                _emit_l1_expr(ex.args[2], sym_map),
                _emit_l1_expr(ex.args[3], sym_map),
            )
        end
        return Expr(:call, _emit_l1_expr(ex.fn, sym_map), Any[_emit_l1_expr(a, sym_map) for a in ex.args]...)
    elseif ex isa L1KwCall
        kw_exs = Any[Expr(:kw, k, _emit_l1_expr(v, sym_map)) for (k, v) in ex.kwargs]
        pos_exs = Any[_emit_l1_expr(a, sym_map) for a in ex.args]
        return Expr(:call, _emit_l1_expr(ex.fn, sym_map), Expr(:parameters, kw_exs...), pos_exs...)
    elseif ex isa L1Measure
        return _emit_l1_measure(ex, sym_map)
    elseif ex isa L1Lambda
        return Expr(
            :call,
            Closure,
            ex.fallback_rgf,
            Expr(:tuple, Any[_emit_l1_expr(c, sym_map) for c in ex.captures]...),
        )
    elseif ex isa L1ShortCircuit
        return Expr(ex.op, _emit_l1_expr(ex.lhs, sym_map), _emit_l1_expr(ex.rhs, sym_map))
    elseif ex isa L1BlockExpr
        stmts_ex = Any[_emit_pure_l1_stmt(s, sym_map) for s in ex.block.stmts]
        push!(stmts_ex, _emit_l1_expr(ex.result, sym_map))
        return Expr(:block, stmts_ex...)
    end
    error("Tilde internal error: unhandled L1Expr $(typeof(ex))")
end

function _emit_l1_measure(m::L1Measure, sym_map::Dict{BindingId,Symbol})::Any
    if m.head === :power
        return Expr(:call, _emit_l1_expr(m.fn, sym_map), _emit_l1_expr(m.args[1], sym_map), _emit_l1_expr(m.args[2], sym_map))
    elseif m.head === :for || m.head === :condition
        return Expr(:call, _emit_l1_expr(m.fn, sym_map), Any[_emit_l1_expr(a, sym_map) for a in m.args]...)
    elseif m.head === :iid
        base_ex = _emit_l1_expr(m.args[1], sym_map)
        iid_call = Expr(:call, _emit_l1_expr(m.fn, sym_map), Any[_emit_l1_expr(a, sym_map) for a in @view m.args[2:end]]...)
        return Expr(:call, GlobalRef(Base, :(|>)), base_ex, iid_call)
    else
        if isempty(m.kwargs)
            return Expr(:call, _emit_l1_expr(m.fn, sym_map), Any[_emit_l1_expr(a, sym_map) for a in m.args]...)
        else
            kw_exs = Any[Expr(:kw, k, _emit_l1_expr(v, sym_map)) for (k, v) in m.kwargs]
            pos_exs = Any[_emit_l1_expr(a, sym_map) for a in m.args]
            return Expr(:call, _emit_l1_expr(m.fn, sym_map), Expr(:parameters, kw_exs...), pos_exs...)
        end
    end
end

function _emit_pure_l1_stmt(s::L1Stmt, sym_map::Dict{BindingId,Symbol})::Any
    if s isa L1Assign
        return Expr(:(=), sym_map[s.lhs], _emit_l1_expr(s.rhs, sym_map))
    elseif s isa L1TypeDecl
        return Expr(:local, Expr(:(::), sym_map[s.var], _emit_l1_expr(s.ty, sym_map)))
    elseif s isa L1SetIndex
        return Expr(
            :call,
            GlobalRef(Base, :setindex!),
            _emit_l1_expr(s.arr, sym_map),
            _emit_l1_expr(s.val, sym_map),
            Any[_emit_l1_expr(i, sym_map) for i in s.indices]...,
        )
    elseif s isa L1Inbounds
        return Expr(:inbounds, s.push_val)
    elseif s isa L1ExprStmt
        return _emit_l1_expr(s.expr, sym_map)
    elseif s isa L1If
        t_ex = Expr(:block, Any[_emit_pure_l1_stmt(x, sym_map) for x in s.then_body.stmts]...)
        e_ex = Expr(:block, Any[_emit_pure_l1_stmt(x, sym_map) for x in s.else_body.stmts]...)
        return Expr(:if, _emit_l1_expr(s.cond, sym_map), t_ex, e_ex)
    end
    error("Tilde internal error: unexpected statement $(typeof(s)) inside L1BlockExpr")
end

# Emit pure Accessors optic expression (`identity`, `IndexLens`, `PropertyLens`, `ComposedOptic`, or user lens)
function _emit_l1_optic(op::L1Optic, sym_map::Dict{BindingId,Symbol})::Any
    if op isa L1IdentityOptic
        return GlobalRef(Base, :identity)
    elseif op isa L1IndexOptic
        idx_tup = Expr(:tuple, Any[_emit_l1_expr(i, sym_map) for i in op.indices]...)
        return Expr(:call, Accessors.IndexLens, idx_tup)
    elseif op isa L1PropertyOptic
        return Accessors.PropertyLens{op.prop}()
    elseif op isa L1ComposedOptic
        # `(outer ∘ inner)(x) = outer(inner(x))` -> `ComposedOptic(outer, inner)`
        return Expr(:call, Accessors.ComposedOptic, _emit_l1_optic(op.outer, sym_map), _emit_l1_optic(op.inner, sym_map))
    elseif op isa L1DynamicOptic
        return _emit_l1_expr(op.expr, sym_map)
    end
    return GlobalRef(Base, :identity)
end

function _emit_optic_get(container_ex, op::L1Optic, sym_map::Dict{BindingId,Symbol})
    if op isa L1IdentityOptic
        return container_ex
    elseif op isa L1IndexOptic
        return Expr(:ref, container_ex, Any[_emit_l1_expr(i, sym_map) for i in op.indices]...)
    elseif op isa L1PropertyOptic
        return Expr(:(.), container_ex, QuoteNode(op.prop))
    else
        lens_ex = _emit_l1_optic(op, sym_map)
        return Expr(:call, lens_ex, container_ex)
    end
end

function _emit_optic_set(container_ex, op::L1Optic, val_ex, sym_map::Dict{BindingId,Symbol})
    op isa L1IdentityOptic && return val_ex
    lens_ex = _emit_l1_optic(op, sym_map)
    return :($set($container_ex, $Lens!!($lens_ex), $val_ex))
end

function _emit_nested_get(root_sym::Symbol, path::SitePath)
    ex = Any[root_sym][1]
    for seg in path.segments
        ex = :($Base.getproperty($ex, $(QuoteNode(seg))))
    end
    return ex
end

# The observed or given value of a site. For a partly observed submodel it's both together.
function _emit_data_get(l2::L2Model, path::SitePath)
    l2.path_sources[path] === SRC_OBS || return _emit_nested_get(:_pars, path)
    obs_ex = _emit_nested_get(:_obs, path)
    path in l2.split_paths || return obs_ex
    return :($_with_observations($(_emit_nested_get(:_pars, path)), $obs_ex))
end

# Build nested `NamedTuple` constructor expression from `lat_vars::Dict{SitePath, Symbol}`
# for `RandConfig` and `BasemeasureConfig`.
function _emit_nested_latent_nt(
    paths::Vector{SitePath},
    lat_vars::Dict{SitePath,Symbol},
    prefix::Tuple{Vararg{Symbol}} = (),
)
    plen = length(prefix)
    # Ordered immediate child keys under `prefix`
    child_keys = Symbol[]
    seen = Set{Symbol}()
    for p in paths
        haskey(lat_vars, p) || continue
        if length(p.segments) > plen && p.segments[1:plen] == prefix
            k = p.segments[plen + 1]
            if !(k in seen)
                push!(seen, k)
                push!(child_keys, k)
            end
        end
    end

    acc = :(NamedTuple())
    for k in child_keys
        sub_prefix = (prefix..., k)
        exact_path = SitePath(sub_prefix)
        if haskey(lat_vars, exact_path)
            v_sym = lat_vars[exact_path]
            acc = :($_maybe_add_site($acc, $(Val(k)), $v_sym))
        else
            sub_ex = _emit_nested_latent_nt(paths, lat_vars, sub_prefix)
            acc = :($_maybe_add_submodel($acc, $(Val(k)), $sub_ex))
        end
    end
    return acc
end

# How many sites write to each path. A path with several sites may be filled piecewise.
function _count_sites!(counts::Dict{SitePath,Int}, reg::L2Region)
    for s in reg.stmts
        if s isa L2Site
            counts[s.path] = get(counts, s.path, 0) + 1
        elseif s isa L2If
            _count_sites!(counts, s.then_region)
            _count_sites!(counts, s.else_region)
        elseif s isa L2MapLoop || s isa L2UnfoldLoop
            _count_sites!(counts, s.body)
        end
    end
    return counts
end

###############################################################################
# Top-level Level 3 generator (`emit_l3`)

function emit_l3(l2::L2Model, @nospecialize(cfgT))::Expr
    sym_map = _allocate_l3_symbols(l2)
    site_counts = _count_sites!(Dict{SitePath,Int}(), l2.body)
    out = Any[
        :(_args = $argvals(_mc)),
        :(_obs = $observations(_mc)),
    ]

    # Bind model arguments
    arg_id_set = Set{BindingId}(l2.args)
    for aid in l2.args
        aname = l2.bindings[aid].name
        asym = sym_map[aid]
        asrc = l2.arg_sources[aid]
        rhs = if asrc === SRC_OBS
            :(_obs.$aname)
        elseif asrc === SRC_PAR
            :(_pars.$aname)
        elseif SitePath(aname) in l2.site_paths
            :($_copy_site_arg(_cfg, _args.$aname))
        else
            :(_args.$aname)
        end
        push!(out, :(local $asym = $rhs))
    end
    for (id, path) in l2.data_targets
        push!(out, :(local $(sym_map[id]) = $(_emit_data_get(l2, path))))
    end

    # Mode-specific accumulator setup
    is_ld_safe = cfgT <: LogdensityConfig{typeof(logdensityof)}
    is_ld_unsafe = cfgT <: LogdensityConfig{typeof(unsafe_logdensityof)}
    is_ld_def = cfgT <: LogdensityConfig{typeof(logdensity_def)}
    is_insup = cfgT <: InsupportConfig
    is_rand = cfgT <: RandConfig
    is_pred = cfgT <: PredictConfig
    is_meas = cfgT <: MeasuresConfig
    is_base = cfgT <: BasemeasureConfig

    lat_vars = Dict{SitePath,Symbol}()
    defined_targets = union(arg_id_set, keys(l2.data_targets))

    if is_ld_safe || is_ld_unsafe
        push!(out, :(local _ℓ = $(isempty(l2.site_paths) ? 0.0 : 0)))
    elseif is_ld_def
        push!(out, :(local _ℓ = 0.0))
    elseif is_insup
        push!(out, :(local _ok = true))
    elseif is_rand || is_base
        for p in l2.site_paths
            l2.path_sources[p] === SRC_OBS && !(is_rand && p in l2.observed_submodels) && continue
            lsym = gensym(Symbol("_lat_", join(p.segments, "_")))
            lat_vars[p] = lsym
            if is_rand && l2.path_sources[p] === SRC_ARG_DEFAULT && length(p.segments) == 1
                aname = p.segments[1]
                aid = only(filter(a -> l2.bindings[a].name === aname, l2.args))
                push!(out, :(local $lsym = $(sym_map[aid])))
            else
                push!(out, :(local $lsym = $_UNSET_SITE))
            end
        end
    end

    function make_return_expr(ret_val_ex)
        if is_ld_safe || is_ld_unsafe || is_ld_def
            return :(_ℓ)
        elseif is_insup
            return :(_ok)
        elseif is_rand
            return _emit_nested_latent_nt(l2.site_paths, lat_vars)
        elseif is_base
            return _emit_nested_latent_nt(l2.site_paths, lat_vars)
        elseif is_meas
            return :(_ctx)
        elseif is_pred
            return ret_val_ex
        else
            return :(Tilde.retfun(_cfg, $ret_val_ex, _ctx))
        end
    end

    # `y[i] = x`, where this may be the first use of `y`
    function emit_target_update!(stmts::Vector{Any}, s::L2Site, x_ex)
        tsym = sym_map[s.target]
        if s.target in defined_targets
            push!(stmts, :($tsym = $(_emit_optic_set(tsym, s.optic, x_ex, sym_map))))
            return
        end
        x_sym = gensym(:_x)
        push!(stmts, :($x_sym = $x_ex))
        init_ex = if s.source === SRC_OBS || s.source === SRC_PAR
            :($_site_buffer($(_emit_data_get(l2, s.path)), $x_sym))
        else
            :($_throw_unallocated($(join(s.path.segments, "."))))
        end
        push!(stmts, :($tsym = $(_emit_optic_set(init_ex, s.optic, x_sym, sym_map))))
        push!(defined_targets, s.target)
        return
    end

    function emit_site!(stmts::Vector{Any}, s::L2Site)
        d_raw = _emit_l1_expr(s.measure, sym_map)
        d_sym = gensym(:_d)
        push!(stmts, :($d_sym = $AbstractMeasure($d_raw)))
        tsym = sym_map[s.target]

        if is_ld_safe || is_ld_unsafe || is_ld_def || is_insup
            zj_ex = if s.source === SRC_OBS
                _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
            elseif s.source === SRC_PAR
                _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
            elseif s.source === SRC_ARG_DEFAULT
                _emit_optic_get(tsym, s.optic, sym_map)
            else
                :(missing)
            end
            zj_sym = gensym(:_zj)
            push!(stmts, :($zj_sym = $zj_ex))

            if s.needs_target_update
                xj_ex = s.may_be_submodel ? :($predict($FixedRNG(), $d_sym, $zj_sym)) : zj_sym
                if s.optic isa L1IdentityOptic
                    push!(stmts, :($tsym = $xj_ex))
                    push!(defined_targets, s.target)
                else
                    emit_target_update!(stmts, s, xj_ex)
                end
            end

            if is_ld_safe
                push!(stmts, :(_ℓ = $_add_site_logdensity(_ℓ, $d_sym, $zj_sym)))
            elseif is_ld_unsafe
                push!(stmts, :(_ℓ += $_eval_site_ld($unsafe_logdensityof, $d_sym, $zj_sym)))
            elseif is_ld_def
                push!(stmts, :(_ℓ += $_eval_site_ld($logdensity_def, $d_sym, $zj_sym)))
            else
                push!(stmts, :(_ok = _ok && $_site_insupport($insupportof($d_sym, $zj_sym))))
            end
        elseif is_rand
            if s.source === SRC_OBS
                zj_ex = _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
                if haskey(lat_vars, s.path) && s.optic isa L1IdentityOptic
                    # Draw what the observation leaves out
                    lsym = lat_vars[s.path]
                    push!(stmts, :($lsym = $_draw_unobserved(_cfg.ctx, $d_sym, $zj_ex)))
                    zj_ex = :($_with_unobserved($lsym, $zj_ex))
                end
                if s.target_is_live
                    xj_ex = s.may_be_submodel ? :($predict($get_rng(_cfg.ctx), $d_sym, $zj_ex)) : zj_ex
                    if s.optic isa L1IdentityOptic
                        push!(stmts, :($tsym = $xj_ex))
                    else
                        emit_target_update!(stmts, s, xj_ex)
                    end
                    push!(defined_targets, s.target)
                end
            else
                lsym = lat_vars[s.path]
                zj_sym = gensym(:_zj)
                push!(stmts, :($zj_sym = $_draw_site(_cfg.ctx, $d_sym)))
                if s.optic isa L1IdentityOptic
                    push!(stmts, :($lsym = $zj_sym))
                else
                    # If target was initialized locally (e.g. `x = zeros(3)`), seed `lsym` from `tsym`
                    base_c = if s.target in defined_targets
                        :(ifelse($lsym isa $_UnsetSite, $tsym, $lsym))
                    else
                        :($lsym isa $_UnsetSite ? $_throw_unallocated($(join(s.path.segments, "."))) : $lsym)
                    end
                    push!(stmts, :($lsym = $(_emit_optic_set(base_c, s.optic, zj_sym, sym_map))))
                end
                if s.target_is_live
                    xj_ex = s.may_be_submodel ? :($predict($get_rng(_cfg.ctx), $d_sym, $zj_sym)) : zj_sym
                    if s.optic isa L1IdentityOptic
                        push!(stmts, :($tsym = $xj_ex))
                    else
                        push!(stmts, :($tsym = $lsym))
                    end
                    push!(defined_targets, s.target)
                end
            end
        elseif is_pred
            xj_sym = gensym(:_xj)
            if s.source === SRC_PAR
                zj_ex = _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
                xj_rhs = s.may_be_submodel ? :($predict(_cfg.rng, $d_sym, $zj_ex)) : zj_ex
                push!(stmts, :($xj_sym = $xj_rhs))
            elseif s.source === SRC_OBS
                zj_ex = _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
                xj_rhs = s.may_be_submodel ? :($predict(_cfg.rng, $d_sym, $zj_ex)) : zj_ex
                push!(stmts, :($xj_sym = $xj_rhs))
            else
                push!(stmts, :($xj_sym = $predict(_cfg.rng, $d_sym)))
            end
            if s.target_is_live
                if s.optic isa L1IdentityOptic
                    push!(stmts, :($tsym = $xj_sym))
                else
                    emit_target_update!(stmts, s, xj_sym)
                end
                push!(defined_targets, s.target)
            end
        elseif is_meas
            zj_ex = if s.source === SRC_OBS
                _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
            elseif s.source === SRC_PAR
                _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
            elseif s.source === SRC_ARG_DEFAULT
                _emit_optic_get(tsym, s.optic, sym_map)
            else
                :(missing)
            end
            zj_sym = gensym(:_zj)
            push!(stmts, :($zj_sym = $zj_ex))

            # Build nested PropertyLens chain `PropertyLens{:a}() ⨟ PropertyLens{:β}() ⨟ Lens!!(optic)`
            path_lens_ex = Any[:($(Accessors.PropertyLens{s.path.segments[1]}()))][1]
            for seg in Base.tail(s.path.segments)
                path_lens_ex = :($path_lens_ex ⨟ $(Accessors.PropertyLens{seg}()))
            end
            if !(s.optic isa L1IdentityOptic)
                op_ex = _emit_l1_optic(s.optic, sym_map)
                path_lens_ex = :($path_lens_ex ⨟ $Lens!!($op_ex))
            else
                path_lens_ex = :($path_lens_ex ⨟ $Lens!!(identity))
            end

            # Only what's observed, and not the other values that `zj_sym` may include
            entry_ex = if s.path in l2.split_paths
                obs_ex = _emit_optic_get(_emit_nested_get(:_obs, s.path), s.optic, sym_map)
                :($measures($d_sym | $obs_ex))
            elseif s.source === SRC_OBS
                :($measures($d_sym | $zj_sym))
            else
                d_sym
            end
            push!(stmts, :(_ctx = $set(_ctx, $path_lens_ex, $entry_ex)))

            if s.target_is_live
                xj_ex = s.may_be_submodel ? :($predict($FixedRNG(), $d_sym, $zj_sym)) : zj_sym
                if s.optic isa L1IdentityOptic
                    push!(stmts, :($tsym = $xj_ex))
                else
                    emit_target_update!(stmts, s, xj_ex)
                end
                push!(defined_targets, s.target)
            end
        elseif is_base
            zj_ex = if s.source === SRC_OBS
                _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
            elseif s.source === SRC_PAR
                _emit_optic_get(_emit_data_get(l2, s.path), s.optic, sym_map)
            elseif s.source === SRC_ARG_DEFAULT
                _emit_optic_get(tsym, s.optic, sym_map)
            else
                :(missing)
            end
            zj_sym = gensym(:_zj)
            push!(stmts, :($zj_sym = $zj_ex))
            if s.source !== SRC_OBS
                lsym = lat_vars[s.path]
                push!(stmts, :($lsym = $_basemeasure($d_sym, $zj_sym)))
            end
            if s.target_is_live
                xj_ex = s.may_be_submodel ? :($predict($FixedRNG(), $d_sym, $zj_sym)) : zj_sym
                if s.optic isa L1IdentityOptic
                    push!(stmts, :($tsym = $xj_ex))
                else
                    emit_target_update!(stmts, s, xj_ex)
                end
                push!(defined_targets, s.target)
            end
        else
            error("Tilde internal error: unsupported AbstractConfig $(cfgT)")
        end
    end

    # Check each `y[i] ~ …` that every iteration reaches, where `i` is the loop index and no
    # other site writes to `y`. As for any site, nothing is checked once the density is `-Inf`.
    function emit_loop_shape_checks!(stmts::Vector{Any}, loop::Union{L2MapLoop,L2UnfoldLoop}, dom_sym::Symbol)
        is_ld_safe || is_ld_unsafe || is_ld_def || return
        for st in loop.body.stmts
            st isa L2Site && site_counts[st.path] == 1 || continue
            st.source === SRC_OBS || st.source === SRC_PAR || continue
            st.optic isa L1IndexOptic && st.optic.indices == [L1Var(loop.ivar)] || continue
            data_ex = _emit_nested_get(st.source === SRC_OBS ? :_obs : :_pars, st.path)
            check_ex = :($_check_loop_shape($data_ex, $dom_sym))
            push!(stmts, is_ld_safe ? :($_is_neg_inf(_ℓ) || $check_ex) : check_ex)
        end
        return
    end

    function emit_region!(stmts::Vector{Any}, reg::L2Region)
        for s in reg.stmts
            if s isa L2Site
                emit_site!(stmts, s)
            elseif s isa L2Assign
                push!(stmts, Expr(:(=), sym_map[s.lhs], _emit_l1_expr(s.rhs, sym_map)))
                push!(defined_targets, s.lhs)
            elseif s isa L2TypeDecl
                push!(stmts, Expr(:local, Expr(:(::), sym_map[s.var], _emit_l1_expr(s.ty, sym_map))))
            elseif s isa L2SetIndex
                push!(
                    stmts,
                    Expr(
                        :call,
                        GlobalRef(Base, :setindex!),
                        _emit_l1_expr(s.arr, sym_map),
                        _emit_l1_expr(s.val, sym_map),
                        Any[_emit_l1_expr(i, sym_map) for i in s.indices]...,
                    ),
                )
            elseif s isa L2If
                b_then = Any[]
                b_else = Any[]
                saved = copy(defined_targets)
                emit_region!(b_then, s.then_region)
                d_then = copy(defined_targets)
                empty!(defined_targets)
                union!(defined_targets, saved)
                emit_region!(b_else, s.else_region)
                intersect!(defined_targets, d_then)
                union!(defined_targets, saved)
                push!(stmts, Expr(:if, _emit_l1_expr(s.cond, sym_map), Expr(:block, b_then...), Expr(:block, b_else...)))
            elseif s isa L2MapLoop
                dom_sym = gensym(:_dom)
                push!(stmts, :($dom_sym = $(_emit_l1_expr(s.domain, sym_map))))
                emit_loop_shape_checks!(stmts, s, dom_sym)
                b_loop = Any[]
                emit_region!(b_loop, s.body)
                loop_ex = Expr(
                    :for,
                    Expr(:(=), sym_map[s.ivar], dom_sym),
                    Expr(:block, b_loop...),
                )
                if s.inbounds
                    push!(stmts, Expr(:inbounds, true))
                    push!(stmts, loop_ex)
                    push!(stmts, Expr(:inbounds, :pop))
                else
                    push!(stmts, loop_ex)
                end
            elseif s isa L2UnfoldLoop
                b_loop = Any[]
                emit_region!(b_loop, s.body)
                if s.is_for
                    dom_sym = gensym(:_dom)
                    push!(stmts, :($dom_sym = $(_emit_l1_expr(s.domain_or_cond, sym_map))))
                    s.has_early_exit || emit_loop_shape_checks!(stmts, s, dom_sym)
                    loop_ex = Expr(
                        :for,
                        Expr(:(=), sym_map[s.ivar::BindingId], dom_sym),
                        Expr(:block, b_loop...),
                    )
                    if s.inbounds
                        push!(stmts, Expr(:inbounds, true))
                        push!(stmts, loop_ex)
                        push!(stmts, Expr(:inbounds, :pop))
                    else
                        push!(stmts, loop_ex)
                    end
                else
                    push!(
                        stmts,
                        Expr(:while, _emit_l1_expr(s.domain_or_cond, sym_map), Expr(:block, b_loop...)),
                    )
                end
            elseif s isa L2Return
                val_ex = _emit_l1_expr(s.val, sym_map)
                push!(stmts, Expr(:return, make_return_expr(val_ex)))
            elseif s isa L2Break
                push!(stmts, Expr(s.is_continue ? :continue : :break))
            elseif s isa L2Inbounds
                push!(stmts, Expr(:inbounds, s.push_val))
            elseif s isa L2ExprStmt
                push!(stmts, _emit_l1_expr(s.expr, sym_map))
            end
        end
    end

    emit_region!(out, l2.body)

    # Default trailing return when model body does not end with an explicit `return`
    if l2.needs_params_tuple
        pnames = Tuple(l2.top_sites)
        pvals = Expr(:tuple, Any[sym_map[l2.top_site_targets[k]] for k in pnames]...)
        push!(out, :(_params = NamedTuple{$pnames}($pvals)))
        push!(out, Expr(:return, make_return_expr(:_params)))
    else
        push!(out, Expr(:return, make_return_expr(:nothing)))
    end

    q = Expr(:block, Expr(:meta, :inline), out...)
    return q
end
