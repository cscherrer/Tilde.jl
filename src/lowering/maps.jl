# Lowering of transparent `L1Expr` and `L1Lambda` expressions into
# `MeasureTheory.Symbolic` mathematical maps and point expressions.

const _PURE_FOLDABLE_FNS = Set{Any}([
    (+), (-), (*), (/), (^), Base.literal_pow,
    exp, log, sqrt, inv, abs, abs2,
    Base.length, Base.size, Base.eachindex, Base.axes, Base.first, Base.last,
    Base.OneTo, Colon(),
])

# World-age-safe symbol table for `@generated` staging without `invokelatest`
const _KNOWN_STAGE_GLOBALS = Dict{Symbol,Any}(
    :+ => (+), :- => (-), :* => (*), :/ => (/), :^ => (^),
    :literal_pow => Base.literal_pow, :Val => Base.Val,
    :exp => exp, :log => log, :sqrt => sqrt, :inv => inv, :abs => abs, :abs2 => abs2,
    :length => Base.length, :size => Base.size, :eachindex => Base.eachindex,
    :axes => Base.axes, :first => Base.first, :last => Base.last,
    :OneTo => Base.OneTo, :(:) => Colon(),
    :getindex => Base.getindex, :getproperty => Base.getproperty, :getfield => Core.getfield,
    :tuple => Core.tuple, :apply_type => Core.apply_type, :NamedTuple => Core.NamedTuple,
    :typeassert => Core.typeassert,
    :zeros => Base.zeros, :ones => Base.ones, :view => Base.view, :sum => Base.sum,
    :broadcast => Base.broadcast, :broadcasted => Base.Broadcast.broadcasted, :materialize => Base.Broadcast.materialize,
    :dot => MeasureTheory.LinearAlgebra.dot,
    :logistic => MeasureTheory.LogExpFunctions.logistic,
    :log1pexp => MeasureTheory.LogExpFunctions.log1pexp,
    :loggamma => MeasureTheory.SpecialFunctions.loggamma,
    :logbeta => MeasureTheory.SpecialFunctions.logbeta,
    :Lebesgue => MeasureBase.Lebesgue, :Counting => MeasureBase.Counting,
    :Dirac => MeasureBase.Dirac, :weightedmeasure => MeasureBase.weightedmeasure,
    :ℝ => MeasureBase.ℝ, :ℤ => MeasureBase.ℤ,
    :For => MeasureTheory.For, :iid => iid,
    :Normal => MeasureTheory.Normal, :HalfNormal => MeasureTheory.HalfNormal,
    :Cauchy => MeasureTheory.Cauchy, :HalfCauchy => MeasureTheory.HalfCauchy,
    :StudentT => MeasureTheory.StudentT, :HalfStudentT => MeasureTheory.HalfStudentT,
    :Laplace => MeasureTheory.Laplace, :Uniform => MeasureTheory.Uniform,
    :Beta => MeasureTheory.Beta, :BetaPrime => MeasureTheory.BetaPrime,
    :Dirichlet => MeasureTheory.Dirichlet, :Gumbel => MeasureTheory.Gumbel,
    :Exponential => MeasureTheory.Exponential, :MvNormal => MeasureTheory.MvNormal,
    :InverseGamma => MeasureTheory.InverseGamma, :Bernoulli => MeasureTheory.Bernoulli,
    :Poisson => MeasureTheory.Poisson, :Binomial => MeasureTheory.Binomial,
    :Multinomial => MeasureTheory.Multinomial, :LKJCholesky => MeasureTheory.LKJCholesky,
    :NegativeBinomial => MeasureTheory.NegativeBinomial, :BetaBinomial => MeasureTheory.BetaBinomial,
    :Gamma => MeasureTheory.Gamma, :SnedecorF => MeasureTheory.SnedecorF,
    :ScaledInvChiSq => MeasureTheory.ScaledInvChiSq, :NormalInvChiSq => MeasureTheory.NormalInvChiSq,
)

function _canonicalize_index_domain(dom)
    if dom isa Base.OneTo
        return 1:length(dom)
    elseif dom isa MTS.SymCall && dom.op === Base.OneTo && length(dom.args) == 1
        return MTS.SymCall(Colon(), Any[1, dom.args[1]])
    elseif dom isa MTS.SymCall && dom.op === Base.eachindex && length(dom.args) == 1
        arr = dom.args[1]
        len_ex = _symbolic_array_length(arr)
        return len_ex isa Integer ? (1:len_ex) : MTS.SymCall(Colon(), Any[1, len_ex])
    elseif dom isa MTS.SymCall && dom.op === Base.axes && length(dom.args) == 2 && dom.args[2] isa Integer
        d = Int(dom.args[2])
        arr = dom.args[1]
        return arr isa AbstractArray ? (1:size(arr, d)) :
               MTS.SymCall(Colon(), Any[1, MTS.SymCall(Base.size, Any[arr, d])])
    elseif dom isa MTS.SymCall && dom.op === Colon() && length(dom.args) == 2
        a1 = dom.args[1]
        a2 = dom.args[2]
        if a2 isa MTS.SymCall && a2.op === Base.length && length(a2.args) == 1
            a2 = _symbolic_array_length(a2.args[1])
        end
        if !(a1 isa MTS.SymTerm) && !(a2 isa MTS.SymTerm)
            return a1:a2
        end
        return MTS.SymCall(Colon(), Any[a1, a2])
    end
    return dom
end

function _symbolic_array_length(arr)
    if arr isa AbstractArray
        return length(arr)
    elseif arr isa MTS.Tabulate && !isempty(arr.domains)
        return MTS.domain_length_expr(arr.domains[1])
    elseif arr isa MTS.SymCall && (arr.op === Base.zeros || arr.op === Base.ones) && !isempty(arr.args)
        # `zeros(n)` or `zeros(Float64, n)`
        if length(arr.args) == 1
            return arr.args[1]
        elseif length(arr.args) == 2 && arr.args[1] isa Type
            return arr.args[2]
        end
    elseif arr isa MTS.SymCall && arr.op === (*) && length(arr.args) == 2
        # Matrix-vector `X * β` has length `size(X, 1)`
        A = arr.args[1]
        return A isa AbstractMatrix ? size(A, 1) : MTS.SymCall(Base.size, Any[A, 1])
    elseif arr isa MTS.SymCall && arr.op === Base.Broadcast.materialize && length(arr.args) == 1
        return _symbolic_array_length(arr.args[1])
    elseif arr isa MTS.SymCall && (arr.op === Base.Broadcast.broadcasted || arr.op === Base.broadcast) && length(arr.args) >= 2
        # Pick the first non-number broadcast argument (preferring matrix*vec, Tabulate, or array)
        for ba in @view arr.args[2:end]
            if ba isa AbstractArray || ba isa MTS.Tabulate ||
               (ba isa MTS.SymCall && (ba.op === (*) || ba.op === Base.Broadcast.broadcasted || ba.op === Base.Broadcast.materialize || ba.op === Base.broadcast))
                return _symbolic_array_length(ba)
            end
        end
        for ba in @view arr.args[2:end]
            !(ba isa Number) && return _symbolic_array_length(ba)
        end
    end
    return MTS.SymCall(Base.length, Any[arr])
end

function _match_l1_namedtuple_ctor(ex::L1Call)
    length(ex.args) == 1 && ex.args[1] isa L1Tuple || return nothing
    fn = ex.fn
    (fn isa L1Call && length(fn.args) == 2 &&
     fn.fn isa L1Global && fn.fn.ref == GlobalRef(Core, :apply_type) &&
     fn.args[1] isa L1Global && (fn.args[1]::L1Global).ref == GlobalRef(Core, :NamedTuple) &&
     fn.args[2] isa L1Tuple) || return nothing
    name_tup = (fn.args[2]::L1Tuple).args
    names = Symbol[]
    for nl in name_tup
        (nl isa L1Lit && nl.val isa Symbol) || return nothing
        push!(names, nl.val::Symbol)
    end
    vals = (ex.args[1]::L1Tuple).args
    length(names) == length(vals) || return nothing
    return (Tuple(names), vals)
end

function lower_l1_expr(ex::L1Expr, ctx::LoweringContext)
    if ex isa L1Lit
        return ex.val
    elseif ex isa L1Var
        haskey(ctx.env, ex.id) && return ctx.env[ex.id]
        return math_var!(ctx, ex.id)
    elseif ex isa L1Global
        gref = ex.ref
        if ctx.in_generated
            haskey(_KNOWN_STAGE_GLOBALS, gref.name) && return _KNOWN_STAGE_GLOBALS[gref.name]
            return gref
        end
        if isdefined(gref.mod, gref.name)
            val = try
                getfield(gref.mod, gref.name)
            catch
                return MTS.variable(gref.name)
            end
            if Base.isconst(gref.mod, gref.name) ||
               val isa AbstractModel || val isa AbstractMeasure || val isa Function || val isa Type
                return val
            end
        end
        return MTS.variable(gref.name)
    elseif ex isa L1Tuple
        elems = Any[lower_l1_expr(a, ctx) for a in ex.args]
        any(e -> e isa MTS.SymTerm || e isa AbstractMeasure, elems) && return MTS.TupleTerm(elems)
        return Tuple(elems)
    elseif ex isa L1Lambda
        return lower_l1_lambda(ex, ctx; measure_body = false)
    elseif ex isa L1Measure
        return lower_l1_measure(ex, ctx)
    elseif ex isa L1ShortCircuit
        lhs = lower_l1_expr(ex.lhs, ctx)
        rhs = lower_l1_expr(ex.rhs, ctx)
        return ex.op === :(&&) ? MTS.IfTerm(lhs, rhs, false) : MTS.IfTerm(lhs, true, rhs)
    elseif ex isa L1BlockExpr
        sub_ctx = _child_lowering_ctx(ctx)
        for st in ex.block.stmts
            if st isa L1Assign
                sub_ctx.env[st.lhs] = lower_l1_expr(st.rhs, sub_ctx)
            elseif st isa L1TypeDecl || st isa L1Inbounds
                continue
            else
                error("Unsupported imperative statement $(typeof(st)) in symbolic L1BlockExpr")
            end
        end
        return lower_l1_expr(ex.result, sub_ctx)
    elseif ex isa L1Call
        if ex.fn isa L1Global && ex.fn.ref == GlobalRef(Tilde, :_l1_if_expr_) && length(ex.args) == 3
            return MTS.IfTerm(
                lower_l1_expr(ex.args[1], ctx),
                lower_l1_expr(ex.args[2], ctx),
                lower_l1_expr(ex.args[3], ctx),
            )
        elseif ex.fn isa L1Global && ex.fn.ref == GlobalRef(Tilde, :_copy_site_arg_val) && length(ex.args) == 1
            return lower_l1_expr(ex.args[1], ctx)
        end
        nt_m = _match_l1_namedtuple_ctor(ex)
        if nt_m !== nothing
            names, val_exs = nt_m
            vals = Any[lower_l1_expr(v, ctx) for v in val_exs]
            any(v -> v isa MTS.SymTerm || v isa AbstractMeasure, vals) &&
                return MTS.NamedTupleTerm(names, vals)
            return NamedTuple{names}(Tuple(vals))
        end

        fn_val = lower_l1_expr(ex.fn, ctx)
        args_val = Any[lower_l1_expr(a, ctx) for a in ex.args]
        return _apply_symbolic_call(fn_val, Pair{Symbol,Any}[], args_val; in_generated = ctx.in_generated)
    elseif ex isa L1KwCall
        fn_val = lower_l1_expr(ex.fn, ctx)
        kws_val = Pair{Symbol,Any}[k => lower_l1_expr(v, ctx) for (k, v) in ex.kwargs]
        args_val = Any[lower_l1_expr(a, ctx) for a in ex.args]
        return _apply_symbolic_call(fn_val, kws_val, args_val; in_generated = ctx.in_generated)
    end
    error("Unhandled L1Expr $(typeof(ex)) in lower_l1_expr")
end

function _extract_val_param(v)
    v isa Val && return typeof(v).parameters[1]
    (v isa DataType && v <: Val && !isempty(v.parameters)) && return v.parameters[1]
    return nothing
end

function _apply_symbolic_call(
    fn_val,
    kws_val::Vector{Pair{Symbol,Any}},
    args_val::Vector{Any};
    in_generated::Bool = false,
)
    if fn_val isa Model
        sm = _symbolic_model_call_measure(fn_val, kws_val, args_val; in_generated)
        sm !== nothing && return sm
    end
    if (fn_val isa Type && fn_val <: AbstractMeasure) ||
       fn_val === MeasureBase.Lebesgue || fn_val === MeasureBase.Counting ||
       fn_val === MeasureBase.Dirac || fn_val === MeasureBase.weightedmeasure ||
       fn_val === MeasureBase.superpose
        return _construct_sym_measure(fn_val, kws_val, args_val; in_generated)
    end

    if isempty(kws_val)
        if fn_val === Core.apply_type && !isempty(args_val) && !any(a -> a isa MTS.SymTerm, args_val)
            return Core.apply_type(args_val...)
        elseif fn_val isa DataType && fn_val <: Val && isempty(args_val) && !isempty(fn_val.parameters)
            return fn_val()
        elseif fn_val === Base.literal_pow && length(args_val) == 3
            p = _extract_val_param(args_val[3])
            if p !== nothing
                return _apply_symbolic_call(args_val[1], Pair{Symbol,Any}[], Any[args_val[2], p]; in_generated)
            end
        elseif fn_val === Base.getindex && length(args_val) >= 2
            any(a -> a isa MTS.SymTerm, args_val) &&
                return MTS.GetIndex(args_val[1], args_val[2:end])
            return getindex(args_val...)
        elseif (fn_val === Base.getproperty || fn_val === Core.getfield) &&
               length(args_val) == 2 && args_val[2] isa Symbol
            if args_val[1] isa MTS.NamedTupleTerm
                pos = findfirst(==(args_val[2]), (args_val[1]::MTS.NamedTupleTerm).names)
                pos !== nothing && return (args_val[1]::MTS.NamedTupleTerm).vals[pos]
            end
            args_val[1] isa MTS.SymTerm && return MTS.GetField(args_val[1], args_val[2])
            return getproperty(args_val[1], args_val[2])
        elseif fn_val === Base.tuple || fn_val === Core.tuple
            any(a -> a isa MTS.SymTerm || a isa AbstractMeasure, args_val) &&
                return MTS.TupleTerm(args_val)
            return Tuple(args_val)
        elseif fn_val === Base.length && length(args_val) == 1
            return _symbolic_array_length(args_val[1])
        elseif fn_val isa MTS.Lambda
            return MTS.beta_reduce(MTS.Apply(fn_val, args_val))
        elseif fn_val isa MTS.SymTerm
            return MTS.Apply(fn_val, args_val)
        elseif !any(a -> a isa MTS.SymTerm, args_val) && fn_val in _PURE_FOLDABLE_FNS
            return fn_val(args_val...)
        elseif length(args_val) == 1 && args_val[1] isa MTS.SymTerm &&
               fn_val in ((+), (-), exp, log, sqrt, inv, abs, abs2, MeasureTheory.LogExpFunctions.logistic, MeasureTheory.LogExpFunctions.log1pexp)
            return fn_val(args_val[1])
        elseif length(args_val) == 2 && any(a -> a isa MTS.SymTerm, args_val) &&
               all(a -> a isa MTS.SymTerm || a isa Number, args_val) &&
               fn_val in ((+), (-), (*), (/), (^))
            return fn_val(args_val[1], args_val[2])
        elseif length(args_val) >= 3 && any(a -> a isa MTS.SymTerm, args_val) &&
               all(a -> a isa MTS.SymTerm || a isa Number, args_val) &&
               fn_val in ((+), (*))
            return foldl(fn_val, args_val)
        end
        return MTS.SymCall(fn_val, args_val)
    else
        if !any(a -> a isa MTS.SymTerm, args_val) && !any(kv -> kv.second isa MTS.SymTerm, kws_val) &&
           fn_val in _PURE_FOLDABLE_FNS
            nt = NamedTuple{Tuple(kv.first for kv in kws_val)}(Tuple(kv.second for kv in kws_val))
            return fn_val(args_val...; nt...)
        end
        kw_fn = (pos_and_kws...) -> begin
            npos = length(args_val)
            pos = pos_and_kws[1:npos]
            kw_vals = pos_and_kws[(npos + 1):end]
            nt = NamedTuple{Tuple(kv.first for kv in kws_val)}(Tuple(kw_vals))
            fn_val(pos...; nt...)
        end
        all_args = Any[args_val..., Any[kv.second for kv in kws_val]...]
        return MTS.SymCall(kw_fn, all_args)
    end
end

function lower_l1_lambda(lam::L1Lambda, ctx::LoweringContext; measure_body::Bool = false)
    sym_caps = Any[lower_l1_expr(c, ctx) for c in lam.captures]
    sub_env = copy(ctx.env)
    for (cid, sc) in zip(lam.capture_ids, sym_caps)
        sub_env[cid] = sc
    end
    pvars = MTS.Variable[]
    for pid in lam.params
        pv = MTS.variable(_clean_binding_name(ctx.bindings, pid))
        push!(pvars, pv)
        sub_env[pid] = pv
    end
    sub_ctx = _child_lowering_ctx(ctx, sub_env)
    try
        sym_body = measure_body ? lower_l1_measure(lam.body, sub_ctx) : lower_l1_expr(lam.body, sub_ctx)
        return MTS.Lambda(Tuple(pvars), sym_body)
    catch
        if !any(c -> c isa MTS.SymTerm, sym_caps)
            return MTS.OpaqueMap(Closure(lam.fallback_rgf, Tuple(sym_caps)))
        end
        return MTS.Lambda(Tuple(pvars), MTS.SymCall(lam.fallback_rgf, Any[sym_caps..., pvars...]))
    end
end
