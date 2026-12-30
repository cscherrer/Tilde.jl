# Lowering of measure constructors and composition of stochastic trace stages
# into `MeasureTheory.Symbolic` measure expressions (`NamedProduct`, `Joint`,
# `IndexedProduct`, `Power`, `LogWeight`, `Scale`, `SymPushforward`).

function _construct_sym_measure(fn_val, kws_val::Vector{Pair{Symbol,Any}}, args_val::Vector{Any})
    if fn_val === MeasureBase.Lebesgue || fn_val === MeasureTheory.Lebesgue
        return isempty(args_val) ? MTS.LebesgueTerm(MeasureBase.ℝ) : MTS.LebesgueTerm(args_val[1])
    elseif fn_val === MeasureBase.Counting || fn_val === MeasureTheory.Counting
        return isempty(args_val) ? MTS.CountingTerm(MeasureBase.ℤ) : MTS.CountingTerm(args_val[1])
    elseif fn_val === MeasureBase.Dirac || fn_val === MeasureTheory.Dirac
        return MTS.DiracTerm(args_val[1])
    elseif fn_val === MeasureBase.weightedmeasure && length(args_val) == 2
        return MTS.LogWeight(args_val[1], MTS.tosym(args_val[2]))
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
    end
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
            ind_sym = if length(raw_inds) == 1
                idx1 = raw_inds[1]
                idx1 isa Integer ? (1:idx1) : _canonicalize_index_domain(idx1)
            else
                MTS.tosym(Tuple(raw_inds))
            end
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
            return _construct_sym_measure(fn_val, kws_val, args_val)
        end
    elseif ex isa L1Call || ex isa L1KwCall || ex isa L1BlockExpr || ex isa L1Var || ex isa L1Lit
        val = lower_l1_expr(ex, ctx)
        return MTS.tosym(val)
    end
    return MTS.tosym(lower_l1_expr(ex, ctx))
end

function _referenced_trace_paths!(out::Set{SitePath}, t, trace_var::MTS.Variable)
    # Match maximal `tr.a.b...` chain rooted at `trace_var`
    if t isa MTS.GetField
        segs = Symbol[t.field]
        cur = t.obj
        while cur isa MTS.GetField
            pushfirst!(segs, cur.field)
            cur = cur.obj
        end
        if cur === trace_var
            push!(out, SitePath(Tuple(segs)))
            return out
        end
    end
    if t isa MTS.SymTerm && TI.isexpr(t)
        for a in TI.arguments(t)
            _referenced_trace_paths!(out, a, trace_var)
        end
    end
    return out
end

function _path_is_available(ref::SitePath, available::Set{SitePath})::Bool
    ref in available && return true
    nr = length(ref.segments)
    has_child = false
    for av in available
        na = length(av.segments)
        if na <= nr && av.segments == ref.segments[1:na]
            return true
        elseif na > nr && av.segments[1:nr] == ref.segments
            has_child = true
        end
    end
    return has_child
end

function _build_nested_named_product(entries::Vector{Pair{SitePath,Any}})
    top_names = Symbol[]
    grouped = Dict{Symbol,Vector{Pair{SitePath,Any}}}()
    direct = Dict{Symbol,Any}()
    for (p, μ) in entries
        s1 = p.segments[1]
        if !(s1 in top_names)
            push!(top_names, s1)
        end
        if length(p.segments) == 1
            direct[s1] = μ
        else
            push!(get!(Vector{Pair{SitePath,Any}}, grouped, s1), SitePath(p.segments[2:end]) => μ)
        end
    end
    factors = Any[
        haskey(direct, nm) ? direct[nm] : _build_nested_named_product(grouped[nm])
        for nm in top_names
    ]
    return MTS.NamedProduct(Tuple(top_names), factors)
end

# Partition ordered `(site_path => sym_measure)` stages into topological levels
# and fold with `MTS.Joint(..., :merge)`. Purely independent models yield a single
# `MTS.NamedProduct` (nested for submodels); dependent stages yield left-nested `:merge` `Joint`s.
function _combine_trace_stages(stages::Vector{Pair{SitePath,Any}}, trace_var::MTS.Variable)
    isempty(stages) && return MTS.NamedProduct((), Any[])

    available = Set{SitePath}()
    levels = Vector{Vector{Pair{SitePath,Any}}}()
    cur_level = Pair{SitePath,Any}[]

    for (path, μ) in stages
        refs = _referenced_trace_paths!(Set{SitePath}(), μ, trace_var)
        raw_has_tr = trace_var in MTS.freevars(μ)
        all_avail = all(r -> _path_is_available(r, available), refs)
        if !isempty(cur_level) && (!all_avail || (raw_has_tr && isempty(refs)))
            push!(levels, cur_level)
            for (p_prev, _) in cur_level
                push!(available, p_prev)
            end
            cur_level = Pair{SitePath,Any}[path => μ]
        else
            push!(cur_level, path => μ)
        end
    end
    !isempty(cur_level) && push!(levels, cur_level)

    acc = _build_nested_named_product(levels[1])
    for lvl in @view levels[2:end]
        tr_step = MTS.variable(:tr)
        np_raw = _build_nested_named_product(lvl)
        np_sub = MTS.substitute(np_raw, trace_var => tr_step)
        acc = MTS.Joint(acc, MTS.Lambda(tr_step, np_sub), :merge)
    end
    return acc
end
