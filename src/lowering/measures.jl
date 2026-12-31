# Lowering of measure constructors and composition of stochastic trace stages
# into `MeasureTheory.Symbolic` measure expressions (`NamedProduct`, `Joint`,
# `IndexedProduct`, `Power`, `LogWeight`, `Scale`, `SymPushforward`).

function _is_one_based_unit_range(dom)::Bool
    if dom isa AbstractUnitRange{<:Integer}
        return first(dom) == 1 && step(dom) == 1
    elseif dom isa MTS.SymCall && dom.op === Colon() && length(dom.args) == 2
        return dom.args[1] == 1
    end
    return false
end

function _is_covariate_1d_arg(x)::Bool
    x isa Integer && return false
    x isa AbstractArray && return ndims(x) == 1 && !_is_one_based_unit_range(x)
    x isa MTS.SymCall && x.op === Colon() && return false
    return x isa MTS.SymTerm
end

function _symbolic_model_call_measure(
    m::Model,
    kws_val::Vector{Pair{Symbol,Any}},
    args_val::Vector{Any};
    in_generated::Bool = false,
)
    sem = model_semantics(m; in_generated)
    sem.has_residual && return nothing
    margs = arguments(m)
    sub_map = Dict{MTS.Variable,Any}()
    if !isempty(kws_val) && isempty(args_val)
        for (k, v) in kws_val
            haskey(sem.arg_vars, k) && (sub_map[sem.arg_vars[k]] = v)
        end
    elseif isempty(kws_val) && length(args_val) == length(margs)
        for (k, v) in zip(margs, args_val)
            haskey(sem.arg_vars, k) && (sub_map[sem.arg_vars[k]] = v)
        end
    elseif isempty(kws_val) && length(args_val) == 1 && args_val[1] isa NamedTuple
        nt = args_val[1]::NamedTuple
        for k in keys(nt)
            haskey(sem.arg_vars, k) && (sub_map[sem.arg_vars[k]] = getproperty(nt, k))
        end
    else
        return nothing
    end
    tr_m = sem.trace_measure
    ret_f = sem.return_map
    for (vs, val) in sub_map
        tr_m = MTS.substitute(tr_m, vs => val)
        ret_f = MTS.substitute(ret_f, vs => val)
    end
    tr_m = _resolve_bound_callables(tr_m; in_generated)
    ret_f = _resolve_bound_callables(ret_f; in_generated)
    return _collapse_multi_stage_return(MTS.SymPushforward(ret_f, tr_m))
end

# What a traced function returned, as a symbolic measure. It's `nothing` if that would hide some of
# the symbols (or if MeasureTheory doesn't have a symbolic form for the measure), and then the call
# has to stay a call.
function _traced_measure(res)
    sym = try
        MTS.tosym(res)
    catch e
        e isa ArgumentError && return nothing
        rethrow()
    end
    return _hides_symbols(sym) ? nothing : sym
end

# Is there a symbolic term inside an ordinary object, like the `w` in `round_to(1)(Normal(w, 5))`?
# Symbolic algebra treats such an object as a constant, so a likelihood would seem not to depend on
# `w`, and the posterior would come out equal to the prior.
_hides_symbols(x) = _hides_symbols(x, false, Base.IdSet{Any}())
function _hides_symbols(@nospecialize(x), inside::Bool, seen)
    x isa Union{Number,Symbol,AbstractString,Module,Type,Nothing,Missing} && return false
    ismutable(x) && (x in seen ? (return false) : push!(seen, x))
    if x isa MTS.SymTerm
        inside && return true
    elseif x isa Union{Tuple,NamedTuple,Pair,MTS.KwArg}
        # These only group other values
    elseif x isa AbstractArray
        isbitstype(eltype(x)) && return false
        return any(i -> isassigned(x, i) && _hides_symbols(x[i], inside, seen), eachindex(x))
    else
        inside = true
    end
    return any(i -> isdefined(x, i) && _hides_symbols(getfield(x, i), inside, seen), 1:nfields(x))
end

function _construct_sym_measure(
    fn_val,
    kws_val::Vector{Pair{Symbol,Any}},
    args_val::Vector{Any};
    in_generated::Bool = false,
)
    if fn_val === _l1_if_expr_ && isempty(kws_val) && length(args_val) == 3
        return MTS.IfTerm(args_val[1], MTS.tosym(args_val[2]), MTS.tosym(args_val[3]))
    elseif fn_val isa Model
        sm = _symbolic_model_call_measure(fn_val, kws_val, args_val; in_generated)
        sm !== nothing && return sm
    elseif fn_val isa MTS.Lambda && isempty(kws_val)
        return _resolve_bound_callables(MTS.beta_reduce(MTS.Apply(fn_val, args_val)); in_generated)
    elseif fn_val === MeasureBase.Lebesgue || fn_val === MeasureTheory.Lebesgue
        return isempty(args_val) ? MTS.LebesgueTerm(MeasureBase.ℝ) : MTS.LebesgueTerm(args_val[1])
    elseif fn_val === MeasureBase.Counting || fn_val === MeasureTheory.Counting
        return isempty(args_val) ? MTS.CountingTerm(MeasureBase.ℤ) : MTS.CountingTerm(args_val[1])
    elseif fn_val === MeasureBase.Dirac || fn_val === MeasureTheory.Dirac
        return MTS.DiracTerm(args_val[1])
    elseif fn_val === MeasureBase.weightedmeasure && length(args_val) == 2
        return MTS.LogWeight(args_val[1], MTS.tosym(args_val[2]))
    elseif fn_val === MeasureBase.superpose
        return MTS.Superpose(Any[MTS.tosym(a) for a in args_val])
    elseif fn_val isa Type && fn_val <: MeasureBase.ParameterizedMeasure
        # Let MeasureTheory's `@parameterized` constructors expand positional arguments
        # (e.g. `Normal(m, s)` -> `(μ = m, σ = s)`, `Beta(a, b)` -> `(α = a, β = b)`)
        # directly on `SymTerm`s, falling back to raw `MTS.Dist` if a constructor guards types.
        try
            if isempty(kws_val)
                return MTS.tosym(fn_val(args_val...))
            else
                nt = NamedTuple{Tuple(kv.first for kv in kws_val)}(Tuple(kv.second for kv in kws_val))
                return MTS.tosym(fn_val(args_val...; nt...))
            end
        catch
            sym_kws = MTS.KwArg[MTS.KwArg(kv.first, kv.second) for kv in kws_val]
            return MTS.Dist(fn_val, sym_kws, args_val)
        end
    elseif fn_val isa Type && fn_val <: AbstractMeasure
        if !any(a -> a isa MTS.SymTerm, args_val) && !any(kv -> kv.second isa MTS.SymTerm, kws_val)
            if isempty(kws_val)
                return MTS.tosym(fn_val(args_val...))
            else
                nt = NamedTuple{Tuple(kv.first for kv in kws_val)}(Tuple(kv.second for kv in kws_val))
                return MTS.tosym(fn_val(args_val...; nt...))
            end
        end
        sym_kws = MTS.KwArg[MTS.KwArg(kv.first, kv.second) for kv in kws_val]
        return MTS.Dist(fn_val, sym_kws, args_val)
    elseif !in_generated && fn_val isa Function && isempty(kws_val) &&
           any(a -> a isa MTS.SymTerm, args_val) && !(fn_val in _PURE_FOLDABLE_FNS)
        try
            res = MTS.trace_call(fn_val, args_val...)
            if res isa ModelClosure
                return _collapse_multi_stage_return(return_measure_sym(res))
            elseif res isa AbstractMeasure || res isa MTS.SymTerm
                sym = _traced_measure(res)
                sym === nothing || return sym
            end
        catch
        end
    end
    fn_val isa MTS.SymTerm && isempty(kws_val) && return MTS.Apply(fn_val, args_val)
    return MTS.SymCall(fn_val, args_val)
end

function lower_l1_measure(ex::L1Expr, ctx::LoweringContext)
    if ex isa L1Measure
        if ex.head === :power && length(ex.args) == 2
            base_m = lower_l1_measure(ex.args[1], ctx)
            dims_m = lower_l1_expr(ex.args[2], ctx)
            return MTS.Power(base_m, dims_m)
        elseif ex.head === :iid && !isempty(ex.args)
            base_m = lower_l1_measure(ex.args[1], ctx)
            dim_vals = Any[lower_l1_expr(a, ctx) for a in @view ex.args[2:end]]
            dims_m = length(dim_vals) == 1 ? dim_vals[1] : MTS.tosym(Tuple(dim_vals))
            return MTS.Power(base_m, dims_m)
        elseif ex.head === :for && length(ex.args) >= 2
            fn_ex = ex.args[1]
            k_sym = if fn_ex isa L1Lambda
                lower_l1_lambda(fn_ex, ctx; measure_body = true)
            else
                f_val = lower_l1_expr(fn_ex, ctx)
                f_val isa MTS.SymTerm ? f_val : MTS.OpaqueMap(f_val)
            end
            raw_inds = Any[lower_l1_expr(a, ctx) for a in @view ex.args[2:end]]
            if length(raw_inds) == 1
                idx1 = raw_inds[1]
                cand = idx1 isa Integer ? (1:idx1) : _canonicalize_index_domain(idx1)
                if _is_one_based_unit_range(cand)
                    return MTS.IndexedProduct(cand, k_sym)
                end
            end
            # Covariate vector(s) `For(x) do xi ...` or `For(x1, x2) do a, b ...`:
            # `MeasureTheory.For` zips 1D covariate arrays over `j in 1:length(raw_inds[1])`.
            # Guard against multi-integer Cartesian grids `For(3, 4) do i, j` and `ndims > 1` arrays.
            if k_sym isa MTS.Lambda && length(k_sym.vars) == length(raw_inds) &&
               all(_is_covariate_1d_arg, raw_inds)
                len1 = _symbolic_array_length(raw_inds[1])
                dom = len1 isa Integer ? (1:len1) : MTS.SymCall(Colon(), Any[1, len1])
                j_var = MTS.variable(:i)
                elem_args = Any[MTS.GetIndex(arr, Any[j_var]) for arr in raw_inds]
                applied = _resolve_bound_callables(MTS.beta_reduce(MTS.Apply(k_sym, elem_args)); in_generated = ctx.in_generated)
                return MTS.IndexedProduct(dom, MTS.Lambda(j_var, applied))
            end
            ind_sym = length(raw_inds) == 1 ? _canonicalize_index_domain(raw_inds[1]) : MTS.tosym(Tuple(raw_inds))
            return MTS.IndexedProduct(ind_sym, k_sym)
        elseif ex.head === :condition && length(ex.args) == 2
            base_m = lower_l1_measure(ex.args[1], ctx)
            obs_m = lower_l1_expr(ex.args[2], ctx)
            return MTS.Conditioned(base_m, :value, obs_m)
        else
            fn_val = lower_l1_expr(ex.fn, ctx)
            kws_val = Pair{Symbol,Any}[k => lower_l1_expr(v, ctx) for (k, v) in ex.kwargs]
            args_val = Any[lower_l1_expr(a, ctx) for a in ex.args]
            if isempty(kws_val) && fn_val === (*) && length(args_val) == 2
                return MTS.Scale(args_val[1], MTS.tosym(args_val[2]))
            end
            return _construct_sym_measure(fn_val, kws_val, args_val; in_generated = ctx.in_generated)
        end
    elseif ex isa L1Call || ex isa L1KwCall || ex isa L1BlockExpr || ex isa L1Var || ex isa L1Lit
        val = lower_l1_expr(ex, ctx)
        val isa ModelClosure && return _collapse_multi_stage_return(return_measure_sym(val; in_generated = ctx.in_generated))
        return MTS.tosym(val)
    end
    val = lower_l1_expr(ex, ctx)
    val isa ModelClosure && return _collapse_multi_stage_return(return_measure_sym(val; in_generated = ctx.in_generated))
    return MTS.tosym(val)
end

function _referenced_trace_fields!(out::Set{Symbol}, t, trace_var::MTS.Variable)
    if t isa MTS.GetField && t.obj === trace_var
        push!(out, t.field)
        return out
    elseif t isa MTS.SymTerm && TI.isexpr(t)
        for a in TI.arguments(t)
            _referenced_trace_fields!(out, a, trace_var)
        end
    end
    return out
end

function _referenced_trace_fields(t, trace_var::MTS.Variable)::Set{Symbol}
    return _referenced_trace_fields!(Set{Symbol}(), t, trace_var)
end

# Partition ordered `(site_sym => sym_measure)` stages into topological levels
# and fold with `MTS.Joint(..., :merge)`. Purely independent models yield a single
# flat `MTS.NamedProduct`; dependent stages yield left-nested `:merge` `Joint`s.
function _combine_trace_stages(stages::Vector{Pair{Symbol,Any}}, trace_var::MTS.Variable)
    isempty(stages) && return MTS.NamedProduct((), Any[])

    available = Set{Symbol}()
    levels = Vector{Vector{Pair{Symbol,Any}}}()
    cur_level = Pair{Symbol,Any}[]

    for (sym, μ) in stages
        refs = _referenced_trace_fields(μ, trace_var)
        # Also check if `trace_var` appears in any non-GetField way
        raw_has_tr = trace_var in MTS.freevars(μ)
        if !isempty(cur_level) && (!issubset(refs, available) || (raw_has_tr && isempty(refs)))
            push!(levels, cur_level)
            for (s_prev, _) in cur_level
                push!(available, s_prev)
            end
            cur_level = Pair{Symbol,Any}[sym => μ]
        else
            push!(cur_level, sym => μ)
        end
    end
    !isempty(cur_level) && push!(levels, cur_level)

    function level_to_np(lvl::Vector{Pair{Symbol,Any}})
        return MTS.NamedProduct(Tuple(kv.first for kv in lvl), Any[kv.second for kv in lvl])
    end

    acc = level_to_np(levels[1])
    for lvl in @view levels[2:end]
        tr_step = MTS.variable(:tr)
        np_raw = level_to_np(lvl)
        np_sub = MTS.substitute(np_raw, trace_var => tr_step)
        acc = MTS.Joint(acc, MTS.Lambda(tr_step, np_sub), :merge)
    end
    return acc
end
