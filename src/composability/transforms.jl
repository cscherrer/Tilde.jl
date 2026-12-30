# First-class model & kernel transformations:
# - Syntactic/IR refactoring: `predictive`, `prior`, `compose_models`
# - Causal mechanism replacement: `intervene` (contrasted with `condition` / `|`)
# - Functional sequential inference: type-stable `bayesian_update` (for `foldl` & `accumulate`)
# - Bayesian kernel inversion & chaining: `invert`, `chain_kernels`, `compose_kernels`, `push_kernel`
# - Submodel marginalization & Rao–Blackwellization: `CompoundNormal`, `collapse`
# - Predictive measures & refactoring: `predictive` (dispatching on `Model`, `ModelClosure`, and `ModelPosterior`)
# - Compilation plan explanation: `explain_logdensity`

import LinearAlgebra

###############################################################################
# 1. `predictive`, `prior`, and `compose_models`

function _drop_sites_ast(ast, drop_set::Set{Symbol})
    leaf(x) = x
    function branch(f, head, args)
        if head === :call && length(args) == 3 && args[1] === :~ && args[2] isa Symbol && args[2] in drop_set
            return Expr(:block)
        end
        return Expr(head, map(f, args)...)
    end
    return foldast(leaf, branch)(ast) |> MacroTools.flatten
end

"""
    predictive(m::Model, sites::Symbol...) -> Model
    predictive(mc::ModelClosure; new_args...) -> AbstractMeasure
    predictive(post::ModelPosterior[, draws]; joint::Bool = false, n_draws::Int = 1_500, rng = Random.Xoshiro(0), new_args...) -> AbstractMeasure

Construct a downstream simulator or predictive measure via multiple dispatch:

1. **Unapplied `Model`** (`predictive(m, :α, :β, :σ)`): promotes stochastic `sites`
   into explicit model arguments and drops their `~` statements, returning a new
   `Model` simulator (a syntactic refactoring distinct from Bayesian conditioning `|`).
2. **Unconditioned `ModelClosure`** (`predictive(mc; new_args...)`): returns the
   **prior predictive measure** over `mc`'s return value (or observation site),
   optionally overriding arguments via `new_args...`.
3. **Conditioned `ModelPosterior`** (`predictive(post[, draws]; joint = false, new_args...)`):
   returns the first-class **posterior predictive measure** over replicated data `y_rep`
   (or over `(; θ, y_rep)` when `joint = true` for Gelman–Meng–Stern realized discrepancy
   checks `T(y_rep, θ) >= T(y_obs, θ)`), collapsing analytically to closed forms such as
   `BetaBinomial` or `Normal` whenever conjugate.
"""
function predictive(m::Model, sites::Symbol...)
    ir = model_ir(m)::L1Model
    promote_list = Symbol[s for s in sites]
    promote_set = Set{Symbol}(promote_list)
    for s in promote_list
        haskey(ir.site_targets, s) ||
            throw(ArgumentError("Site `:$s` is not a top-level stochastic site of model (available: $(ir.sites))"))
    end

    new_bindings = copy(ir.bindings)
    new_args = copy(ir.args)
    existing_arg_names = Set{Symbol}(ir.bindings[a].name for a in ir.args)

    for s in promote_list
        bid = ir.site_targets[s]
        bm = new_bindings[bid]
        new_bindings[bid] = BindingMeta(
            bid, bm.name, :argument, bm.mod, bm.has_type_decl, bm.lambda_id,
            false, false, bm.is_captured, false, true,
        )
        if !(s in existing_arg_names)
            push!(new_args, bid)
            push!(existing_arg_names, s)
        end
    end

    function filter_blk(blk::L1Block)::L1Block
        out = L1Stmt[]
        for st in blk.stmts
            if st isa L1Site && length(st.path.segments) == 1 && st.path.segments[1] in promote_set
                st.optic isa L1IdentityOptic ||
                    throw(ArgumentError("`predictive` requires identity-optic sites, got indexed/property site `$(st.path)`"))
                continue
            elseif st isa L1If
                push!(out, L1If(st.cond, filter_blk(st.then_body), filter_blk(st.else_body), st.src))
            elseif st isa L1For
                push!(out, L1For(st.ivar, st.state_var, st.domain, filter_blk(st.body), st.inbounds, st.src))
            elseif st isa L1While
                push!(out, L1While(st.cond, filter_blk(st.body), st.src))
            else
                push!(out, st)
            end
        end
        return L1Block(out)
    end

    new_sites = Symbol[s for s in ir.sites if !(s in promote_set)]
    new_site_targets = Dict{Symbol,BindingId}(s => ir.site_targets[s] for s in new_sites)
    new_ir = L1Model(
        ir.mod,
        new_args,
        new_sites,
        new_site_targets,
        new_bindings,
        filter_blk(ir.body),
        ir.has_return,
    )
    new_arg_syms = Symbol[new_bindings[a].name for a in new_args]
    disp_body = _drop_sites_ast(body(m), promote_set)
    return Model(getmodule(m), new_arg_syms, disp_body, new_ir)
end

function _stmt_defined_ids(st::L1Stmt)::Set{BindingId}
    out = Set{BindingId}()
    if st isa L1Site
        push!(out, st.target)
    elseif st isa L1Assign
        push!(out, st.lhs)
    elseif st isa L1SetIndex && st.arr isa L1Var
        push!(out, (st.arr::L1Var).id)
    elseif st isa L1If
        for s in st.then_body.stmts
            union!(out, _stmt_defined_ids(s))
        end
        for s in st.else_body.stmts
            union!(out, _stmt_defined_ids(s))
        end
    elseif st isa L1For || st isa L1While
        for s in st.body.stmts
            union!(out, _stmt_defined_ids(s))
        end
    end
    return out
end

function _stmt_read_ids(st::L1Stmt)::Set{BindingId}
    out = Set{BindingId}()
    _collect_read_bindings_stmt!(out, st)
    return out
end

"""
    prior(m::Model, sites::Symbol...) -> Model
    prior(mc::ModelClosure, sites::Symbol...) -> ModelClosure
    prior(post::ModelPosterior[, sites::Symbol...]) -> ModelClosure

Extract the minimal upstream submodel required to generate `sites` (or all
unobserved latent sites of `post::ModelPosterior` when `sites` are omitted),
retaining only ancestor statements and required arguments and returning a
`NamedTuple` `(; s₁, s₂, ...)`.
"""
function prior(m::Model, sites::Symbol...)
    ir = model_ir(m)::L1Model
    target_list = Symbol[s for s in sites]
    for s in target_list
        haskey(ir.site_targets, s) ||
            throw(ArgumentError("Site `:$s` is not a top-level stochastic site of model (available: $(ir.sites))"))
    end

    needed = Set{BindingId}(ir.site_targets[s] for s in target_list)
    stmts = ir.body.stmts
    keep_flags = falses(length(stmts))

    for i in length(stmts):-1:1
        st = stmts[i]
        st isa L1Return && continue
        defs = _stmt_defined_ids(st)
        if !isdisjoint(defs, needed)
            keep_flags[i] = true
            union!(needed, _stmt_read_ids(st))
        end
    end

    kept_stmts = L1Stmt[stmts[i] for i in eachindex(stmts) if keep_flags[i]]
    ret_nt = _make_l1_namedtuple(
        target_list,
        L1Expr[L1Var(ir.site_targets[s]) for s in target_list],
    )
    push!(kept_stmts, L1Return(ret_nt, SourceRef(:prior, 0)))

    kept_args = BindingId[a for a in ir.args if a in needed]
    kept_sites = Symbol[]
    kept_site_targets = Dict{Symbol,BindingId}()
    for st in kept_stmts
        if st isa L1Site
            sym = st.path.segments[1]
            if !haskey(kept_site_targets, sym)
                push!(kept_sites, sym)
                kept_site_targets[sym] = st.target
            end
        end
    end

    new_ir = L1Model(
        ir.mod,
        kept_args,
        kept_sites,
        kept_site_targets,
        copy(ir.bindings),
        L1Block(kept_stmts),
        true,
    )
    kept_arg_syms = Symbol[ir.bindings[a].name for a in kept_args]
    dropped_for_disp = Set{Symbol}(s for s in ir.sites if !(s in Set(kept_sites)))
    upstream_ast = _drop_sites_ast(dropreturn(body(m)), dropped_for_disp)
    nt_ret_ex = Expr(:tuple, Expr(:parameters, target_list...))
    disp_body = Expr(:block, upstream_ast.args..., Expr(:return, nt_ret_ex))
    return Model(getmodule(m), kept_arg_syms, disp_body, new_ir)
end

prior(mc::ModelClosure, sites::Symbol...) = prior(model(mc), sites...)(argvals(mc))
prior(post::ModelPosterior, sites::Symbol...) = prior(model(post), sites...)(argvals(post))
function prior(post::ModelPosterior)
    m = model(post)
    ir = model_ir(m)::L1Model
    obs_keys = keys(observations(post))
    latent_sites = Symbol[s for s in ir.sites if !(s in obs_keys)]
    return prior(m, latent_sites...)(argvals(post))
end

"""
    compose_models(prior_part, simulator::Model) -> Model

Compose a `NamedTuple`-returning `prior_part` (`Model`, `ModelClosure`, or measure)
with a downstream `simulator` `Model` (inverse to splitting a model into
[`prior`](@ref) and [`predictive`](@ref)).
"""
compose_models(prior_part, simulator::Model) = parameterize(simulator, prior_part)

###############################################################################
# 2. Causal `intervene` transformation (Pearl's `do`-operator)

"""
    intervene(m::Model; kwargs...) -> Model
    intervene(mc::ModelClosure; kwargs...) -> ModelClosure

Apply a causal `do`-intervention to `m` (or `mc`), replacing the generating
mechanism of each specified site `s`:
- `intervene(m; x = 2.0)` replaces `x ~ ...` with deterministic assignment `x = 2.0`
  (severing incoming arrows into `x` while leaving upstream latents unconditioned
  and propagating `x = 2.0` to all downstream children);
- `intervene(m; x = dist)` (where `dist isa AbstractMeasure`) replaces `x ~ ...`
  with `x ~ dist`;
- `intervene(m; x = policy_model)` (where `policy_model isa Model`) wires
  `policy_model`'s named arguments strictly from variables defined **upstream** of `x`
  and replaces `x ~ ...` with `x ~ policy_model(...)`.
"""
function intervene(m::Model; kwargs...)
    isempty(kwargs) && return m
    ir = model_ir(m)::L1Model
    iv_dict = Dict{Symbol,Any}(k => v for (k, v) in kwargs)
    for k in keys(iv_dict)
        haskey(ir.site_targets, k) ||
            throw(ArgumentError("Cannot intervene on `:$k`: not a stochastic site of model (available: $(ir.sites))"))
    end

    # Populate `name_to_bid` incrementally in topological statement order so policy
    # models can only depend on model arguments and variables defined upstream!
    name_to_bid = Dict{Symbol,BindingId}()
    for a in ir.args
        name_to_bid[ir.bindings[a].name] = a
    end

    removed_sites = Set{Symbol}()

    function rewrite_blk(blk::L1Block)::L1Block
        out = L1Stmt[]
        for st in blk.stmts
            if st isa L1Assign
                push!(out, st)
                bname = ir.bindings[st.lhs].name
                bname !== Symbol("") && (name_to_bid[bname] = st.lhs)
            elseif st isa L1Site && length(st.path.segments) == 1 && haskey(iv_dict, st.path.segments[1])
                st.optic isa L1IdentityOptic ||
                    throw(ArgumentError("`intervene` requires an identity-optic site, got `$(st.path)`"))
                sym = st.path.segments[1]
                val = iv_dict[sym]
                if val isa Model
                    pargs = arguments(val)
                    call_kws = Pair{Symbol,L1Expr}[]
                    for pa in pargs
                        haskey(name_to_bid, pa) ||
                            throw(ArgumentError("Policy model argument `:$pa` not found upstream of `:$sym`"))
                        push!(call_kws, pa => L1Var(name_to_bid[pa]))
                    end
                    push!(
                        out,
                        L1Site(
                            st.path,
                            st.target,
                            st.optic,
                            L1Measure(:call, L1Lit(val), call_kws, L1Expr[]),
                            st.src,
                        ),
                    )
                elseif val isa AbstractMeasure
                    push!(out, L1Site(st.path, st.target, st.optic, L1Lit(val), st.src))
                else
                    push!(removed_sites, sym)
                    push!(out, L1Assign(st.target, L1Lit(val), st.src))
                end
                name_to_bid[sym] = st.target
            elseif st isa L1Site
                push!(out, st)
                length(st.path.segments) == 1 && (name_to_bid[st.path.segments[1]] = st.target)
            elseif st isa L1If
                saved = copy(name_to_bid)
                tb = rewrite_blk(st.then_body)
                copy!(name_to_bid, saved)
                eb = rewrite_blk(st.else_body)
                copy!(name_to_bid, saved)
                push!(out, L1If(st.cond, tb, eb, st.src))
            elseif st isa L1For
                saved = copy(name_to_bid)
                fb = rewrite_blk(st.body)
                copy!(name_to_bid, saved)
                push!(out, L1For(st.ivar, st.state_var, st.domain, fb, st.inbounds, st.src))
            elseif st isa L1While
                saved = copy(name_to_bid)
                wb = rewrite_blk(st.body)
                copy!(name_to_bid, saved)
                push!(out, L1While(st.cond, wb, st.src))
            else
                push!(out, st)
            end
        end
        return L1Block(out)
    end

    new_body = rewrite_blk(ir.body)
    new_sites = Symbol[s for s in ir.sites if !(s in removed_sites)]
    new_site_targets = Dict{Symbol,BindingId}(s => ir.site_targets[s] for s in new_sites)
    new_ir = L1Model(
        ir.mod,
        copy(ir.args),
        new_sites,
        new_site_targets,
        copy(ir.bindings),
        new_body,
        ir.has_return,
    )
    function _intervene_ast(ast)
        leaf(x) = x
        function branch(f, head, args)
            if head === :call && length(args) == 3 && args[1] === :~ && args[2] isa Symbol && haskey(iv_dict, args[2])
                sym = args[2]
                v = iv_dict[sym]
                if v isa Model
                    p_kws = Expr[Expr(:kw, pa, pa) for pa in arguments(v)]
                    return :($sym ~ $v(; $(p_kws...)))
                elseif v isa AbstractMeasure
                    return :($sym ~ $v)
                else
                    return :($sym = $(QuoteNode(v)))
                end
            end
            return Expr(head, map(f, args)...)
        end
        return foldast(leaf, branch)(ast) |> MacroTools.flatten
    end
    disp_body = _intervene_ast(body(m))
    return Model(getmodule(m), arguments(m), disp_body, new_ir)
end

function intervene(mc::ModelClosure; kwargs...)
    m_iv = intervene(model(mc); kwargs...)
    return m_iv(argvals(mc))
end

###############################################################################
# 3. Type-stable functional sequential Bayesian updating (`foldl` & `accumulate`)

struct _AffineProbe
    a::Float64
    b::Float64
end
const _IDENTITY_PROBE = _AffineProbe(1.0, 0.0)

Base.:+(p::_AffineProbe, c::Real) = _AffineProbe(p.a, p.b + Float64(c))
Base.:+(c::Real, p::_AffineProbe) = _AffineProbe(p.a, Float64(c) + p.b)
Base.:-(p::_AffineProbe, c::Real) = _AffineProbe(p.a, p.b - Float64(c))
Base.:-(c::Real, p::_AffineProbe) = _AffineProbe(-p.a, Float64(c) - p.b)
Base.:-(p::_AffineProbe) = _AffineProbe(-p.a, -p.b)
Base.:*(p::_AffineProbe, c::Real) = _AffineProbe(p.a * Float64(c), p.b * Float64(c))
Base.:*(c::Real, p::_AffineProbe) = _AffineProbe(Float64(c) * p.a, Float64(c) * p.b)
Base.:/(p::_AffineProbe, c::Real) = _AffineProbe(p.a / Float64(c), p.b / Float64(c))

struct _VecProbe <: AbstractVector{Float64} end
Base.size(::_VecProbe) = (1,)
Base.getindex(::_VecProbe, ::Int) = 1.0

struct _NoProbe end

# Categorical constructor overload on `_VecProbe` so `p -> Categorical(p)` probes without throwing
Categorical(p::_VecProbe) = _ProbedCategorical()
struct _ProbedCategorical end

@inline _wrap_step_result(post, ev::Float64, ::Val{true}) = post
@inline _wrap_step_result(post, ev::Float64, ::Val{false}) = MeasureBase.weightedmeasure(ev, post)

function _sym_likelihood_kernel(likelihood, x_var::MTS.Variable)
    res = try
        likelihood(x_var)
    catch
        nothing
    end
    if res isa ModelClosure
        return _collapse_multi_stage_return(return_measure_sym(res))
    elseif res isa AbstractMeasure || res isa MTS.SymTerm
        return MTS.tosym(res)
    end
    return nothing
end

function _disintegrate_single_step_sym(prior_sym, x_var::MTS.Variable, lik_sym, obs; theories = MTS.DEFAULT_THEORY_NAMES)
    if prior_sym isa MTS.LogWeight && !(prior_sym.logpotential isa MTS.Lambda)
        inner = _disintegrate_single_step_sym(prior_sym.base, x_var, lik_sym, obs; theories)
        return MTS.simplify(MTS.LogWeight(prior_sym.logpotential, inner); theories)
    end
    j_sym = MTS.Joint(prior_sym, MTS.Lambda(x_var, lik_sym), :tuple)
    return MTS.simplify(MTS.Conditioned(j_sym, 2, obs); theories)
end

@noinline function _bayesian_update_symbolic_or_opaque(
    src_prior::AbstractMeasure,
    likelihood,
    observation,
    ::Val{Norm},
    theories,
) where {Norm}
    prior_sym = try
        MTS.tosym(src_prior)
    catch
        nothing
    end
    xv = MTS.variable(:θ)
    lik_sym = _sym_likelihood_kernel(likelihood, xv)
    if prior_sym isa MTS.SymTerm && lik_sym !== nothing
        unnorm = _disintegrate_single_step_sym(prior_sym, xv, lik_sym, observation; theories)
        out_sym = Norm ? MTS.simplify(MTS.Normalize(unnorm); theories) : unnorm
        return MTS.materialize(out_sym)
    end
    weighted = MeasureBase.mintegrate_exp(θ -> DensityInterface.logdensityof(likelihood(θ), observation), src_prior)
    return Norm ? LinearAlgebra.normalize(weighted) : weighted
end

# Type-stable conjugate fast paths for `Beta`, `Normal`, `Dirichlet`, and `WeightedMeasure`
function _bayesian_update_val(
    prior_m::MeasureTheory.Beta,
    likelihood,
    observation::Union{Bool,Integer},
    norm_v::Val{Norm},
    theories,
) where {Norm}
    pr = try
        likelihood(_IDENTITY_PROBE)
    catch
        _NoProbe()
    end
    pars = MeasureBase.paramsof(prior_m)
    if haskey(pars, :α) && haskey(pars, :β)
        a = Float64(pars.α)
        b = Float64(pars.β)
        if pr isa MeasureTheory.Bernoulli && MeasureBase.paramsof(pr) == (p = _IDENTITY_PROBE,) &&
           (observation isa Bool || observation == 0 || observation == 1)
            k = (observation == true || observation == 1) ? 1 : 0
            ev = log(k == 1 ? a / (a + b) : b / (a + b))
            return _wrap_step_result(MeasureTheory.Beta(a + k, b + (1 - k)), ev, norm_v)
        elseif pr isa MeasureTheory.Binomial && haskey(MeasureBase.paramsof(pr), :n) &&
               get(MeasureBase.paramsof(pr), :p, nothing) == _IDENTITY_PROBE
            n = Int(MeasureBase.paramsof(pr).n)
            k = Int(observation)
            ev = Float64(DensityInterface.logdensityof(MeasureTheory.BetaBinomial(n, a, b), k))
            return _wrap_step_result(MeasureTheory.Beta(a + k, b + (n - k)), ev, norm_v)
        end
    end
    return _bayesian_update_symbolic_or_opaque(prior_m, likelihood, observation, norm_v, theories)
end

function _bayesian_update_val(
    prior_m::MeasureTheory.Normal,
    likelihood,
    observation::Real,
    norm_v::Val{Norm},
    theories,
) where {Norm}
    pr = try
        likelihood(_IDENTITY_PROBE)
    catch
        _NoProbe()
    end
    if pr isa MeasureTheory.Normal
        kp = MeasureBase.paramsof(pr)
        if haskey(kp, :μ) && kp.μ isa _AffineProbe && haskey(kp, :σ) && kp.σ isa Real
            μ0, σ0 = _normal_μ_σ(prior_m)
            m0 = Float64(μ0)
            v0 = Float64(σ0)^2
            a = kp.μ.a
            c = kp.μ.b
            σ2 = Float64(kp.σ)^2
            y = Float64(observation)
            S = a * a * v0 + σ2
            innov = y - (a * m0 + c)
            ev = -0.5 * (log(2π) + log(S) + (innov * innov) / S)
            K = (v0 * a) / S
            m_post = m0 + K * innov
            v_post = max(1e-30, (1.0 - K * a) * v0)
            return _wrap_step_result(MeasureTheory.Normal(m_post, sqrt(v_post)), ev, norm_v)
        end
    end
    return _bayesian_update_symbolic_or_opaque(prior_m, likelihood, observation, norm_v, theories)
end

function _bayesian_update_val(
    prior_m::MeasureTheory.Dirichlet,
    likelihood,
    observation::Integer,
    norm_v::Val{Norm},
    theories,
) where {Norm}
    pr = try
        likelihood(_VecProbe())
    catch
        _NoProbe()
    end
    pars = MeasureBase.paramsof(prior_m)
    if pr isa _ProbedCategorical && haskey(pars, :α)
        α_old = pars.α
        k = Int(observation)
        1 <= k <= length(α_old) || throw(ArgumentError("Categorical observation $k out of bounds 1:$(length(α_old))"))
        tot = sum(Float64, α_old)
        ev = log(Float64(α_old[k]) / tot)
        α_new = Float64[i == k ? Float64(α_old[i]) + 1.0 : Float64(α_old[i]) for i in eachindex(α_old)]
        return _wrap_step_result(MeasureTheory.Dirichlet(α_new), ev, norm_v)
    end
    return _bayesian_update_symbolic_or_opaque(prior_m, likelihood, observation, norm_v, theories)
end

function _bayesian_update_val(
    prior_m::MeasureBase.WeightedMeasure,
    likelihood,
    observation,
    ::Val{true},
    theories,
)
    return _bayesian_update_val(prior_m.base, likelihood, observation, Val(true), theories)
end

function _bayesian_update_val(
    prior_m::MeasureBase.WeightedMeasure,
    likelihood,
    observation,
    ::Val{false},
    theories,
)
    step = _bayesian_update_val(prior_m.base, likelihood, observation, Val(false), theories)
    lw0 = Float64(prior_m.logweight)
    if step isa MeasureBase.WeightedMeasure
        return MeasureBase.weightedmeasure(lw0 + Float64(step.logweight), step.base)
    end
    return MeasureBase.weightedmeasure(lw0, step)
end

function _bayesian_update_val(
    prior_m::AbstractMeasure,
    likelihood,
    observation,
    norm_v::Val{Norm},
    theories,
) where {Norm}
    src = prior_m isa ModelClosure ? return_measure(prior_m) : prior_m
    src !== prior_m && return _bayesian_update_val(src, likelihood, observation, norm_v, theories)
    return _bayesian_update_symbolic_or_opaque(src, likelihood, observation, norm_v, theories)
end

struct _BayesianUpdater{L,Norm,Th} <: Function
    likelihood::L
    theories::Th
end

@inline (u::_BayesianUpdater{L,Norm,Th})(prior_m::AbstractMeasure, obs) where {L,Norm,Th} =
    _bayesian_update_val(prior_m, u.likelihood, obs, Val(Norm), u.theories)

"""
    bayesian_update(prior::AbstractMeasure, likelihood, observation; normalize::Bool = true)
    bayesian_update(likelihood; normalize::Bool = true)

Perform a single Bayesian conditioning update of measure `prior` with `observation`
under kernel `likelihood(θ) -> measure`:
- When `normalize = true` (default), returns the concrete normalized posterior measure
  (`Beta`, `Normal`, or `Dirichlet` with concrete type stability across `foldl` and `accumulate`!).
- When `normalize = false`, preserves the exact unnormalized `WeightedMeasure`
  carrying accumulated marginal log-evidence (extractable via [`normalize_and_mass`](@ref)).

The curried form `bayesian_update(likelihood; normalize)` returns a type-stable
two-argument reducer ready for `Base.foldl` and `Base.accumulate`.
"""
function bayesian_update(
    prior_m::AbstractMeasure,
    likelihood,
    observation;
    normalize::Bool = true,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    return normalize ?
           _bayesian_update_val(prior_m, likelihood, observation, Val(true), theories) :
           _bayesian_update_val(prior_m, likelihood, observation, Val(false), theories)
end

bayesian_update(likelihood; normalize::Bool = true, theories = MTS.DEFAULT_THEORY_NAMES) =
    _BayesianUpdater{typeof(likelihood),normalize,typeof(theories)}(likelihood, theories)

function normalize_and_mass(μ::AbstractMeasure)
    return (LinearAlgebra.normalize(μ), MeasureBase.massof(μ))
end

###############################################################################
# 4. Bayesian channel inversion & forward kernel chaining

function _eval_kernel(k, x)
    if k isa Model
        args = arguments(k)
        length(args) == 1 ||
            throw(ArgumentError("Channel `Model` must take a single argument, got $args"))
        return k(NamedTuple{(args[1],)}((x,)))
    end
    return k(x)
end

"""
    push_kernel(source, channel)

Push prior measure `source` forward through stochastic kernel `channel` (`x ~ source;
y ~ channel(x); return y`), returning the marginal output law `μ K` (collapsed
analytically when `MeasureTheory.Symbolic` discovers a closed form, and returning
a symbolic `SymTerm` when `source` contains free symbolic variables).
"""
function push_kernel(source, channel)
    src_sym = if source isa MTS.SymTerm
        source
    elseif source isa ModelClosure
        _collapse_multi_stage_return(return_measure_sym(source))
    else
        MTS.tosym(_coerce_measure(source))
    end
    xv = MTS.variable(:x)
    ky_raw = _eval_kernel(channel, xv)
    ky_sym = ky_raw isa ModelClosure ? _collapse_multi_stage_return(return_measure_sym(ky_raw)) : MTS.tosym(ky_raw)
    tr_v = MTS.variable(:tr)
    j_sym = MTS.Joint(
        MTS.NamedProduct((:x,), Any[src_sym]),
        MTS.Lambda(tr_v, MTS.NamedProduct((:y,), Any[MTS.substitute(ky_sym, xv => MTS.symfield(tr_v, :x))])),
        :merge,
    )
    plan = _collapse_multi_stage_return(MTS.SymPushforward(MTS.Lambda(tr_v, MTS.symfield(tr_v, :y)), j_sym))
    !isempty(MTS.freevars(plan)) && return plan
    return _materialize_return_plan(plan)
end

"""
    chain_kernels(k1, k2)

Chain two stochastic kernels `X -> Y` (`k1`) and `Y -> Z` (`k2`) in left-to-right
Kleisli order (`x -> push_kernel(k1(x), k2)`), collapsing intermediate state `Y`
symbolically when possible.
"""
function chain_kernels(k1, k2)
    return x -> push_kernel(_eval_kernel(k1, x), k2)
end

const compose_kernels = chain_kernels

"""
    invert(channel, source)

Compute the Bayesian inverse kernel `channel†_source : y -> P(X | Y = y)` of
stochastic `channel` (`Model` or callable `x -> measure`) relative to prior
measure `source`. Satisfies the reverse chaining identity
`invert(chain_kernels(K, L), μ)(z) == chain_kernels(invert(L, push_kernel(μ, K)), invert(K, μ))(z)`.
"""
function invert(channel, source)
    src_m = source isa ModelClosure ? return_measure(source) : _coerce_measure(source)
    return y -> begin
        mc = observe(prior = src_m, sensor = x -> _eval_kernel(channel, x))
        if y isa MTS.SymTerm
            dis = MTS.simplify(MTS.Disintegrate(trace_measure_sym(mc), :y))
            if dis isa MTS.Lambda
                unnorm_y = MTS.beta_reduce(MTS.Apply(dis, y))
                norm_y = MTS.simplify(MTS.Normalize(unnorm_y))
                if norm_y isa MTS.NamedProduct && length(norm_y.names) == 1
                    return norm_y.factors[1]
                end
                return MTS.simplify(MTS.Marginal(norm_y, :x))
            end
        end
        return marginal(mc | (y = y,), :x)
    end
end

###############################################################################
# 5. Submodel marginalization & Rao–Blackwellized collapse (`CompoundNormal`, `collapse`)

"""
    CompoundNormal(μ, τ, σ, n)

Exact marginal distribution of a Normal random-effects group
`θ ~ Normal(μ, τ); y ~ Normal(θ, σ)^n` after integrating out `θ`:

    Y ~ N(μ 1_n, σ² I_n + τ² 1_n 1_nᵀ).

Evaluates `logdensityof` and `rand` in `O(n)` time and `O(1)` auxiliary memory
via the matrix determinant lemma and Sherman–Morrison–Woodbury identity without
materializing or factoring an `n × n` covariance matrix.
"""
struct CompoundNormal{Tμ<:Real,Tτ<:Real,Tσ<:Real} <: AbstractMeasure
    μ::Tμ
    τ::Tτ
    σ::Tσ
    n::Int
end

MeasureBase.massof(d::CompoundNormal) = (d.τ > 0 && d.σ > 0 && d.n >= 0) ? 1.0 : 0.0
MeasureBase.basemeasure(d::CompoundNormal) = MeasureBase.Lebesgue(MeasureBase.ℝ)^d.n

function MeasureBase.insupportof(d::CompoundNormal, y::AbstractVector{<:Real})
    return length(y) == d.n && d.τ > 0 && d.σ > 0 && all(isfinite, y)
end
MeasureBase.insupportof(::CompoundNormal, _) = false

function _compound_normal_logd(d::CompoundNormal, y::AbstractVector)
    n = d.n
    T = promote_type(typeof(float(d.μ)), typeof(float(d.τ)), typeof(float(d.σ)), float(eltype(y)))
    length(y) == n || return T(-Inf)
    (d.τ > 0 && d.σ > 0) || return T(-Inf)
    n == 0 && return zero(T)

    μ = d.μ
    σ2 = d.σ * d.σ
    τ2 = d.τ * d.τ

    s1 = zero(T)
    s2 = zero(T)
    @inbounds for i in 1:n
        δ = y[i] - μ
        s1 += δ
        s2 += δ * δ
    end
    denom = σ2 + n * τ2
    logdet_Σ = (n - 1) * log(σ2) + log(denom)
    quad = s2 / σ2 - (τ2 * (s1 * s1)) / (σ2 * denom)
    return -T(0.5) * (n * T(log(2π)) + logdet_Σ + quad)
end

MeasureBase.logdensity_def(d::CompoundNormal, y::AbstractVector) = _compound_normal_logd(d, y)
MeasureBase.logdensityof_impl(d::CompoundNormal, y::AbstractVector) = _compound_normal_logd(d, y)
MeasureBase.logdensityof_impl(::CompoundNormal, _) = -Inf

function _draw_compound_normal(rng::Random.AbstractRNG, d::CompoundNormal)
    θ = Float64(d.μ) + Float64(d.τ) * randn(rng)
    s = Float64(d.σ)
    return Float64[θ + s * randn(rng) for _ in 1:d.n]
end

@inline MeasureBase.rand_impl(ctx::MeasureBase.GenContext, d::CompoundNormal) =
    _draw_compound_normal(MeasureBase.get_rng(ctx), d)
Base.rand(rng::Random.AbstractRNG, ::Type, d::CompoundNormal) = _draw_compound_normal(rng, d)
Base.rand(rng::Random.AbstractRNG, d::CompoundNormal) = _draw_compound_normal(rng, d)
Base.rand(d::CompoundNormal) = _draw_compound_normal(Random.default_rng(), d)
MeasureBase.testvalue(::Type{T}, d::CompoundNormal) where {T} = zeros(T <: Real ? T : Float64, d.n)
MeasureTheory.as(d::CompoundNormal) = TV.as(Array, asℝ, d.n)
MeasureTheory.SymbolicCodegen.tosym(d::CompoundNormal) =
    MTS.Dist(CompoundNormal, MTS.KwArg[], Any[d.μ, d.τ, d.σ, d.n])

function Base.show(io::IO, d::CompoundNormal)
    print(io, "CompoundNormal(μ = ", d.μ, ", τ = ", d.τ, ", σ = ", d.σ, ", n = ", d.n, ")")
end

function Base.:(==)(a::CompoundNormal, b::CompoundNormal)
    return a.μ == b.μ && a.τ == b.τ && a.σ == b.σ && a.n == b.n
end

function _match_replicated_normal_group(m::Model, site::Symbol)
    sem = model_semantics(m)
    sem.has_residual && return nothing
    length(sem.site_order) == 2 || return nothing
    sem.site_order[1] == SitePath(site) || return nothing
    out_sym = sem.site_order[2].segments[1]
    length(sem.site_order[2].segments) == 1 || return nothing

    ret_b = sem.return_map.body
    (ret_b isa MTS.GetField && ret_b.obj === sem.return_map.vars[1] && ret_b.field === out_sym) ||
        return nothing

    flat = _flatten_merge_stages(sem.trace_measure)
    flat === nothing && return nothing
    stages, vars = flat
    length(stages) == 2 || return nothing
    θ_var = vars[site]
    d1 = stages[1].second
    d2 = stages[2].second
    (d1 isa MTS.Dist && d1.ctor === MeasureTheory.Normal) || return nothing
    (d2 isa MTS.Power && d2.base isa MTS.Dist && (d2.base::MTS.Dist).ctor === MeasureTheory.Normal) ||
        return nothing
    k1 = _dist_kw_map(d1)
    k2 = _dist_kw_map(d2.base::MTS.Dist)
    (get(k2, :μ, nothing) === θ_var && haskey(k1, :σ) && haskey(k2, :σ)) || return nothing
    μ_ex = get(k1, :μ, 0.0)
    τ_ex = k1[:σ]
    σ_ex = k2[:σ]
    n_ex = d2.dims
    (θ_var in MTS.freevars(σ_ex) || θ_var in MTS.freevars(n_ex)) && return nothing
    return (; sem, out_sym, μ_ex, τ_ex, σ_ex, n_ex)
end

struct CollapsedModel{M<:Model,F_marg,F_rec} <: Function
    original::M
    site::Symbol
    marginal_fn::F_marg
    reconstruct_fn::F_rec
end

(cm::CollapsedModel)(; kwargs...) = cm.marginal_fn((; kwargs...))
function (cm::CollapsedModel)(args...)
    if any(a -> a isa MTS.SymTerm, args)
        A = argstype(cm.original)
        nt = length(args) == 1 && args[1] isa NamedTuple ? args[1] : A(args)
        return cm.marginal_fn(nt)
    end
    A = argstype(cm.original)
    if length(args) == 1 && args[1] isa NamedTuple
        return cm.marginal_fn(args[1])
    end
    return cm.marginal_fn(A(args))
end

function Base.show(io::IO, cm::CollapsedModel)
    print(io, "CollapsedModel(", cm.site, " marginalized from ", convert(Expr, cm.original), ")")
end

function _eval_sym_or_mat(ex, env::Dict{MTS.Variable,Any})
    out = ex
    for (v, val) in env
        out = MTS.substitute(out, v => val)
    end
    isempty(MTS.freevars(out)) && return MTS.materialize(out)
    return out
end

"""
    collapse(m::Model, site::Symbol) -> (collapsed_model, reconstruct)

Analytically marginalize private latent `site` out of submodel `m`, returning:
1. `collapsed_model`: a callable drop-in replacement (`<: Function`) for `m`
   (returning low-rank [`CompoundNormal`](@ref) for Normal random effects,
   `BetaBinomial` for Beta–Binomial, and collapsed `Normal` for Gaussian hierarchies);
2. `reconstruct(args_nt, y_obs)`: the exact Rao–Blackwellized conditional
   reconstruction kernel `P(site | args, y = y_obs)` as a normalized measure.
"""
function collapse(m::Model, site::Symbol)
    rep = _match_replicated_normal_group(m, site)
    if rep !== nothing
        marg_fn = nt -> begin
            env = Dict{MTS.Variable,Any}(v => getproperty(nt, k) for (k, v) in rep.sem.arg_vars if haskey(nt, k))
            μ_v = _eval_sym_or_mat(rep.μ_ex, env)
            τ_v = _eval_sym_or_mat(rep.τ_ex, env)
            σ_v = _eval_sym_or_mat(rep.σ_ex, env)
            n_v = _eval_sym_or_mat(rep.n_ex, env)
            if μ_v isa MTS.SymTerm || τ_v isa MTS.SymTerm || σ_v isa MTS.SymTerm || n_v isa MTS.SymTerm
                return MTS.Dist(CompoundNormal, MTS.KwArg[], Any[μ_v, τ_v, σ_v, n_v])
            end
            return CompoundNormal(μ_v, τ_v, σ_v, Int(n_v))
        end
        rec_fn = (nt, y_obs::AbstractVector{<:Real}) -> begin
            env = Dict{MTS.Variable,Any}(v => getproperty(nt, k) for (k, v) in rep.sem.arg_vars if haskey(nt, k))
            μ_v = _eval_sym_or_mat(rep.μ_ex, env)
            τ_v = _eval_sym_or_mat(rep.τ_ex, env)
            σ_v = _eval_sym_or_mat(rep.σ_ex, env)
            n_v = length(y_obs)
            prec_prior = inv(τ_v * τ_v)
            prec_lik = n_v / (σ_v * σ_v)
            prec_post = prec_prior + prec_lik
            mean_post = (prec_prior * μ_v + sum(y_obs) / (σ_v * σ_v)) / prec_post
            return MeasureTheory.Normal(mean_post, inv(sqrt(prec_post)))
        end
        return (CollapsedModel(m, site, marg_fn, rec_fn), rec_fn)
    end

    sem = model_semantics(m)
    out_sites = Symbol[p.segments[1] for p in sem.site_order if p != SitePath(site) && length(p.segments) == 1]
    only_out = length(out_sites) == 1 ? out_sites[1] : nothing

    marg_fn_gen = nt -> return_measure(m(nt); collapse = true)
    rec_fn_gen = (nt, y_obs) -> begin
        obs_nt = y_obs isa NamedTuple ? y_obs :
                 (only_out !== nothing ? NamedTuple{(only_out,)}((y_obs,)) :
                  throw(ArgumentError("Pass observed NamedTuple for multi-output model reconstruction")))
        return marginal(m(nt) | obs_nt, site)
    end
    return (CollapsedModel(m, site, marg_fn_gen, rec_fn_gen), rec_fn_gen)
end

###############################################################################
# 6. Predictive measures (`y_rep`) & Box's-loop predictive checks (`predictive`)

struct EmpiricalDrawsMeasure{V<:AbstractVector} <: AbstractMeasure
    draws::V
end

MeasureBase.massof(::EmpiricalDrawsMeasure) = 1.0
@inline MeasureBase.rand_impl(ctx::MeasureBase.GenContext, e::EmpiricalDrawsMeasure) =
    e.draws[rand(MeasureBase.get_rng(ctx), 1:length(e.draws))]
Base.rand(rng::Random.AbstractRNG, ::Type, e::EmpiricalDrawsMeasure) =
    e.draws[rand(rng, 1:length(e.draws))]
Base.rand(rng::Random.AbstractRNG, e::EmpiricalDrawsMeasure) =
    e.draws[rand(rng, 1:length(e.draws))]
Base.rand(e::EmpiricalDrawsMeasure) = rand(Random.default_rng(), e)

struct PredictiveMeasure{Joint,P<:AbstractMeasure,S<:Model,A<:NamedTuple,OK} <: AbstractMeasure
    param_measure::P
    simulator::S
    pred_args::A
    obs_keys::OK
    has_return::Bool
end

MeasureBase.massof(::PredictiveMeasure) = 1.0

function _draw_predictive(
    rng::Random.AbstractRNG,
    pp::PredictiveMeasure{Joint},
) where {Joint}
    θ_nt = rand(rng, pp.param_measure)
    sim_mc = pp.simulator(merge(pp.pred_args, θ_nt))
    y_rep = if pp.has_return
        predict(rng, sim_mc)
    else
        tr = rand(rng, sim_mc)
        length(pp.obs_keys) == 1 ? getproperty(tr, pp.obs_keys[1]) :
        NamedTuple{pp.obs_keys}(Tuple(getproperty(tr, k) for k in pp.obs_keys))
    end
    return Joint ? (; θ = θ_nt, y_rep = y_rep) : y_rep
end

@inline MeasureBase.rand_impl(ctx::MeasureBase.GenContext, pp::PredictiveMeasure) =
    _draw_predictive(MeasureBase.get_rng(ctx), pp)
Base.rand(rng::Random.AbstractRNG, ::Type, pp::PredictiveMeasure) =
    _draw_predictive(rng, pp)
Base.rand(rng::Random.AbstractRNG, pp::PredictiveMeasure) =
    _draw_predictive(rng, pp)
Base.rand(pp::PredictiveMeasure) = _draw_predictive(Random.default_rng(), pp)
Base.rand(rng::Random.AbstractRNG, pp::PredictiveMeasure, n::Integer) =
    [_draw_predictive(rng, pp) for _ in 1:n]
Base.rand(pp::PredictiveMeasure, n::Integer) = rand(Random.default_rng(), pp, n)

function Base.show(io::IO, pp::PredictiveMeasure{Joint}) where {Joint}
    mode = Joint ? "joint = true" : "y_rep"
    print(io, "PredictiveMeasure(", mode, ", args = ", keys(pp.pred_args), ")")
end

# 1D stepping-out + shrinkage slice update along ray `u_cur + s * dir`
function _slice_step_ray!(
    rng::Random.AbstractRNG,
    u_cur::Vector{Float64},
    u_prop::Vector{Float64},
    dir::Vector{Float64},
    lp_cur::Float64,
    w_step::Float64,
    logpost_fn,
)::Float64
    logy = lp_cur - Random.randexp(rng)
    L = -w_step * rand(rng)
    R = L + w_step
    d = length(u_cur)

    steps_l = 0
    while steps_l < 10
        @inbounds for i in 1:d
            u_prop[i] = u_cur[i] + L * dir[i]
        end
        if logpost_fn(u_prop) > logy
            L -= w_step
            steps_l += 1
        else
            break
        end
    end
    steps_r = 0
    while steps_r < 10
        @inbounds for i in 1:d
            u_prop[i] = u_cur[i] + R * dir[i]
        end
        if logpost_fn(u_prop) > logy
            R += w_step
            steps_r += 1
        else
            break
        end
    end

    while true
        s_try = L + rand(rng) * (R - L)
        @inbounds for i in 1:d
            u_prop[i] = u_cur[i] + s_try * dir[i]
        end
        lp_new = logpost_fn(u_prop)
        if lp_new >= logy
            copyto!(u_cur, u_prop)
            return lp_new
        elseif s_try < 0.0
            L = s_try
        else
            R = s_try
        end
        if abs(R - L) < 1e-13
            copyto!(u_prop, u_cur)
            return lp_cur
        end
    end
end

# 1D coordinate shrinkage slice update on `u_cur[j]`
function _slice_step_coord!(
    rng::Random.AbstractRNG,
    u_cur::Vector{Float64},
    u_prop::Vector{Float64},
    j::Int,
    lp_cur::Float64,
    w_step::Float64,
    logpost_fn,
)::Float64
    logy = lp_cur - Random.randexp(rng)
    xj = u_cur[j]
    L = xj - w_step * rand(rng)
    R = L + w_step
    copyto!(u_prop, u_cur)

    steps_l = 0
    while steps_l < 10
        u_prop[j] = L
        if logpost_fn(u_prop) > logy
            L -= w_step
            steps_l += 1
        else
            break
        end
    end
    steps_r = 0
    while steps_r < 10
        u_prop[j] = R
        if logpost_fn(u_prop) > logy
            R += w_step
            steps_r += 1
        else
            break
        end
    end

    while true
        x_new = L + rand(rng) * (R - L)
        u_prop[j] = x_new
        lp_new = logpost_fn(u_prop)
        if lp_new >= logy
            u_cur[j] = x_new
            return lp_new
        elseif x_new < xj
            L = x_new
        else
            R = x_new
        end
        if abs(R - L) < 1e-13
            u_prop[j] = xj
            return lp_cur
        end
    end
end

function _sample_continuous_slice(
    rng::Random.AbstractRNG,
    post::ModelPosterior,
    t,
    n_draws::Int,
    burnin::Int,
    thin::Int,
)
    d = TV.dimension(t)
    cld = compile_logdensity(post)

    function logpost(u::Vector{Float64})::Float64
        θ_nt, lj = TV.transform_and_logjac(t, u)
        lp = is_staged(cld) ? Float64(cld(θ_nt)) : Float64(DensityInterface.logdensityof(post, θ_nt))
        return isfinite(lp) ? (lp + lj) : -Inf
    end

    u_cur = zeros(Float64, d)
    lp_cur = logpost(u_cur)
    for _ in 1:48
        u_try = 0.5 .* randn(rng, d)
        lp_try = logpost(u_try)
        if lp_try > lp_cur
            u_cur = u_try
            lp_cur = lp_try
        end
    end
    isfinite(lp_cur) || throw(ArgumentError("Could not locate a finite-density starting point for posterior"))

    total_iters = burnin + thin * n_draws
    draws = Vector{typeof(TV.transform(t, u_cur))}(undef, n_draws)
    out_idx = 0
    u_prop = similar(u_cur)
    dir = zeros(Float64, d)
    η = zeros(Float64, d)

    # Welford warmup covariance accumulator (frozen strictly at `iter == burnin`!)
    cov_start = div(burnin, 2)
    n_cov = 0
    mean_u = zeros(Float64, d)
    M2_u = zeros(Float64, d, d)
    delta1 = zeros(Float64, d)
    delta2 = zeros(Float64, d)
    L_cov = Matrix{Float64}(LinearAlgebra.I, d, d)
    has_L = false

    for iter in 1:total_iters
        # Random-direction hit-and-run slice update(s) (covariance-preconditioned post-warmup)
        n_rays = (d >= 2) ? 2 : 0
        for _ in 1:n_rays
            Random.randn!(rng, η)
            if has_L
                LinearAlgebra.mul!(dir, L_cov, η)
            else
                copyto!(dir, η)
                nrm = LinearAlgebra.norm(dir)
                nrm > 0 && (dir ./= nrm)
            end
            lp_cur = _slice_step_ray!(rng, u_cur, u_prop, dir, lp_cur, 1.5, logpost)
        end

        # Coordinate-wise shrinkage slice sweep
        for j in 1:d
            w_j = has_L ? max(0.25, 1.5 * sqrt(max(1e-6, sum(abs2, @view L_cov[j, :])))) : 1.0
            lp_cur = _slice_step_coord!(rng, u_cur, u_prop, j, lp_cur, w_j, logpost)
        end

        # Update empirical covariance in second half of burn-in, freeze at `iter == burnin`
        if iter > cov_start && iter <= burnin
            n_cov += 1
            @. delta1 = u_cur - mean_u
            @. mean_u += delta1 / n_cov
            @. delta2 = u_cur - mean_u
            @inbounds for c in 1:d, r in 1:d
                M2_u[r, c] += delta1[r] * delta2[c]
            end
            if iter == burnin && n_cov >= max(12, d + 2)
                Σ_emp = M2_u ./ (n_cov - 1)
                for i in 1:d
                    Σ_emp[i, i] += 1e-3
                end
                ch = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Σ_emp); check = false)
                if LinearAlgebra.issuccess(ch)
                    L_cov = Matrix(ch.L)
                    has_L = true
                end
            end
        elseif iter > burnin && ((iter - burnin) % thin == 0)
            out_idx += 1
            draws[out_idx] = TV.transform(t, u_cur)
        end
    end
    return draws
end

function _sample_mixed_or_discrete(
    rng::Random.AbstractRNG,
    post::ModelPosterior,
    latent_sites::Vector{Symbol},
    n_draws::Int,
    burnin::Int,
    thin::Int,
)
    m = model(post)
    av = argvals(post)
    prior_all = prior(m, latent_sites...)(av)

    disc_syms = Symbol[]
    disc_supps = Vector{Vector{Any}}()
    for s in latent_sites
        mm = try
            marginal(prior_all, s)
        catch
            nothing
        end
        supp = mm isa AbstractMeasure ? _finite_discrete_support(mm) : nothing
        if supp !== nothing
            push!(disc_syms, s)
            push!(disc_supps, Any[v for v in supp])
        end
    end
    isempty(disc_syms) &&
        throw(ArgumentError("Could not determine TransformVariables bijection or finite discrete support for latent sites $latent_sites"))

    disc_set = Set{Symbol}(disc_syms)
    cont_syms = Symbol[s for s in latent_sites if !(s in disc_set)]
    lat_tup = Tuple(latent_sites)
    disc_pos_of = Dict{Symbol,Int}(s => i for (i, s) in enumerate(disc_syms))
    cld = compile_logdensity(post)

    @inline function eval_post_nt(nt::NamedTuple)::Float64
        lp = is_staged(cld) ? Float64(cld(nt)) : Float64(DensityInterface.logdensityof(post, nt))
        return isfinite(lp) ? lp : -Inf
    end

    # Pure finite-discrete posterior: exact enumeration when state space <= 10,000!
    if isempty(cont_syms)
        card = prod(length, disc_supps)
        if card <= 10_000
            combos = collect(Iterators.product(disc_supps...))
            nts = [NamedTuple{Tuple(disc_syms)}(Tuple(c)) for c in combos]
            # Reorder fields to `lat_tup`
            ordered_nts = [NamedTuple{lat_tup}(Tuple(getproperty(nt, k) for k in lat_tup)) for nt in nts]
            lps = Float64[eval_post_nt(nt) for nt in ordered_nts]
            max_lp = maximum(lps)
            isfinite(max_lp) || throw(ArgumentError("Discrete posterior has zero support everywhere"))
            ws = Float64[isfinite(lp) ? exp(lp - max_lp) : 0.0 for lp in lps]
            ws ./= sum(ws)
            return [ordered_nts[_sample_categorical(rng, ws)] for _ in 1:n_draws]
        end
    end

    t_cont = isempty(cont_syms) ? nothing : MeasureTheory.as(prior(m, cont_syms...)(av))
    d_c = t_cont === nothing ? 0 : TV.dimension(t_cont)

    function assemble_nt(cont_nt::NamedTuple, disc_vals::Vector{Any})
        vals = ntuple(length(lat_tup)) do idx
            k = lat_tup[idx]
            haskey(disc_pos_of, k) ? disc_vals[disc_pos_of[k]] : getproperty(cont_nt, k)
        end
        return NamedTuple{lat_tup}(vals)
    end

    # Initialize continuous & discrete coordinates
    disc_cur = Any[supp[div(length(supp) + 1, 2)] for supp in disc_supps]
    u_cur = zeros(Float64, d_c)
    function logpost_u(u::Vector{Float64})::Float64
        if t_cont === nothing
            return eval_post_nt(assemble_nt(NamedTuple(), disc_cur))
        end
        c_nt, lj = TV.transform_and_logjac(t_cont, u)
        lp = eval_post_nt(assemble_nt(c_nt, disc_cur))
        return isfinite(lp) ? (lp + lj) : -Inf
    end

    lp_cur = logpost_u(u_cur)
    for _ in 1:48
        u_try = 0.5 .* randn(rng, d_c)
        disc_try = Any[supp[rand(rng, 1:length(supp))] for supp in disc_supps]
        saved_d = copy(disc_cur)
        copyto!(disc_cur, disc_try)
        lp_try = logpost_u(u_try)
        if lp_try > lp_cur
            u_cur = u_try
            lp_cur = lp_try
        else
            copyto!(disc_cur, saved_d)
        end
    end
    isfinite(lp_cur) || throw(ArgumentError("Could not locate a finite-density starting point for mixed posterior"))

    sample_nt0 = assemble_nt(t_cont === nothing ? NamedTuple() : TV.transform(t_cont, u_cur), disc_cur)
    draws = Vector{typeof(sample_nt0)}(undef, n_draws)
    out_idx = 0
    total_iters = burnin + thin * n_draws
    u_prop = similar(u_cur)
    dir = zeros(Float64, d_c)

    for iter in 1:total_iters
        # 1. Continuous slice updates given current discrete sites
        if d_c > 0
            if d_c >= 2
                Random.randn!(rng, dir)
                nrm = LinearAlgebra.norm(dir)
                nrm > 0 && (dir ./= nrm)
                lp_cur = _slice_step_ray!(rng, u_cur, u_prop, dir, lp_cur, 1.2, logpost_u)
            end
            for j in 1:d_c
                lp_cur = _slice_step_coord!(rng, u_cur, u_prop, j, lp_cur, 1.0, logpost_u)
            end
        end

        # 2. Exact full-conditional Categorical Gibbs update on each discrete site!
        c_nt_cur, lj_cur = t_cont === nothing ? (NamedTuple(), 0.0) : TV.transform_and_logjac(t_cont, u_cur)
        for idx_d in eachindex(disc_syms)
            supp = disc_supps[idx_d]
            K = length(supp)
            lps = Vector{Float64}(undef, K)
            max_lp = -Inf
            for k in 1:K
                disc_cur[idx_d] = supp[k]
                v = eval_post_nt(assemble_nt(c_nt_cur, disc_cur))
                lps[k] = isfinite(v) ? (v + lj_cur) : -Inf
                lps[k] > max_lp && (max_lp = lps[k])
            end
            probs = Vector{Float64}(undef, K)
            s_p = 0.0
            @inbounds for k in 1:K
                pk = isfinite(lps[k]) ? exp(lps[k] - max_lp) : 0.0
                probs[k] = pk
                s_p += pk
            end
            probs ./= s_p
            chosen = _sample_categorical(rng, probs)
            disc_cur[idx_d] = supp[chosen]
            lp_cur = lps[chosen]
        end

        if iter > burnin && ((iter - burnin) % thin == 0)
            out_idx += 1
            c_out = t_cont === nothing ? NamedTuple() : TV.transform(t_cont, u_cur)
            draws[out_idx] = assemble_nt(c_out, disc_cur)
        end
    end
    return draws
end

"""
    sample([rng::AbstractRNG], post::ModelPosterior, nsamples::Integer = 1_000;
           burnin::Integer = max(400, div(nsamples, 2)), thin::Integer = 1) -> Vector{<:NamedTuple}
    sample([rng::AbstractRNG], mc::ModelClosure, nsamples::Integer = 1_000) -> Vector{<:NamedTuple}

Draw `nsamples` typed posterior `NamedTuple` samples from `post` (or prior trace
draws from `mc`) without boilerplate:
- **Exact analytical sampling**: when `normalize(post)` admits a closed-form
  representation (conjugate Beta–Binomial, Dirichlet–Categorical, Normal–Normal, or
  multivariate affine-Gaussian DAG), draws `nsamples` exact i.i.d. samples.
- **Continuous posteriors**: transforms constrained parameters automatically via
  `MeasureTheory.as`, compiles the target density with [`compile_logdensity`](@ref),
  and runs covariance-preconditioned hit-and-run + coordinate shrinkage slice sampling.
- **Mixed discrete + continuous posteriors**: automatically alternates exact
  full-conditional Categorical Gibbs updates on finite-support discrete sites
  (e.g. switchpoints `τ ~ Categorical(...)`) with continuous slice updates.

Extension backends (such as `SampleChainsDynamicHMC` via `sample(post, DynamicHMCConfig())`)
extend `Tilde.sample` with backend-specific configurations.
"""
function sample(
    rng::Random.AbstractRNG,
    post::ModelPosterior,
    nsamples::Integer = 1_000;
    burnin::Integer = max(400, div(Int(nsamples), 2)),
    thin::Integer = 1,
)
    n = Int(nsamples)
    n >= 1 || throw(ArgumentError("nsamples must be >= 1, got $n"))
    b_in = max(0, Int(burnin))
    th = max(1, Int(thin))

    # 1. Exact analytical posterior fast path
    exact_np = try
        np = LinearAlgebra.normalize(post)
        rand(FixedRNG(), np)
        np
    catch
        nothing
    end
    if exact_np !== nothing
        d1 = rand(rng, exact_np)
        out = Vector{typeof(d1)}(undef, n)
        out[1] = d1
        for i in 2:n
            out[i] = rand(rng, exact_np)
        end
        return out
    end

    m = model(post)
    ir = model_ir(m)::L1Model
    obs_keys = keys(observations(post))
    latent_sites = Symbol[s for s in ir.sites if !(s in obs_keys)]
    isempty(latent_sites) && return fill(NamedTuple(), n)

    prior_mc = prior(m, latent_sites...)(argvals(post))
    t_all = try
        MeasureTheory.as(prior_mc)
    catch
        nothing
    end

    if t_all !== nothing
        return _sample_continuous_slice(rng, post, t_all, n, b_in, th)
    end
    return _sample_mixed_or_discrete(rng, post, latent_sites, n, b_in, th)
end

sample(post::ModelPosterior, nsamples::Integer = 1_000; kwargs...) =
    sample(Random.default_rng(), post, nsamples; kwargs...)

sample(rng::Random.AbstractRNG, mc::ModelClosure, nsamples::Integer = 1_000) =
    [rand(rng, mc) for _ in 1:Int(nsamples)]

sample(mc::ModelClosure, nsamples::Integer = 1_000) =
    sample(Random.default_rng(), mc, nsamples)

sample(rng::Random.AbstractRNG, μ::AbstractMeasure, nsamples::Integer = 1_000) =
    [rand(rng, μ) for _ in 1:Int(nsamples)]

sample(μ::AbstractMeasure, nsamples::Integer = 1_000) =
    sample(Random.default_rng(), μ, nsamples)

function _sample_posterior_draws_fallback(
    post::ModelPosterior,
    latent_sites::Vector{Symbol},
    n_draws::Int,
    rng::Random.AbstractRNG,
)
    return EmpiricalDrawsMeasure(sample(rng, post, n_draws))
end

function predictive(mc::ModelClosure; new_args...)
    mc_eval = isempty(new_args) ? mc : model(mc)(merge(argvals(mc), values(new_args)))
    ir = model_ir(model(mc_eval))::L1Model
    if ir.has_return
        return return_measure(mc_eval; collapse = true)
    elseif length(ir.sites) == 1
        return marginal(mc_eval, ir.sites[1])
    else
        return mc_eval
    end
end

function predictive(
    post::ModelPosterior,
    posterior_draws::AbstractVector{<:NamedTuple};
    joint::Bool = false,
    new_args...,
)
    !isempty(posterior_draws) || throw(ArgumentError("posterior_draws must be non-empty"))
    m = model(post)
    ir = model_ir(m)::L1Model
    obs_keys = keys(observations(post))
    latent_sites = Symbol[s for s in ir.sites if !(s in obs_keys)]
    sim = isempty(latent_sites) ? m : predictive(m, latent_sites...)
    pred_args = isempty(new_args) ? argvals(post) : merge(argvals(post), values(new_args))
    return PredictiveMeasure{joint,EmpiricalDrawsMeasure{typeof(posterior_draws)},typeof(sim),typeof(pred_args),typeof(obs_keys)}(
        EmpiricalDrawsMeasure(posterior_draws),
        sim,
        pred_args,
        obs_keys,
        ir.has_return,
    )
end

function predictive(
    post::ModelPosterior;
    joint::Bool = false,
    n_draws::Int = 1_500,
    rng::Random.AbstractRNG = Random.Xoshiro(0),
    new_args...,
)
    m = model(post)
    ir = model_ir(m)::L1Model
    obs_keys = keys(observations(post))
    latent_sites = Symbol[s for s in ir.sites if !(s in obs_keys)]
    sim = isempty(latent_sites) ? m : predictive(m, latent_sites...)
    pred_args = isempty(new_args) ? argvals(post) : merge(argvals(post), values(new_args))

    if isempty(latent_sites)
        rm = return_measure(sim(pred_args); collapse = true)
        return joint ? MappedMeasure(y -> (; θ = NamedTuple(), y_rep = y), rm) : rm
    end

    # Try exact closed-form parameter posterior first
    exact_param_post = try
        np = LinearAlgebra.normalize(post)
        # Verify `np` is actually samplable (not an unmaterializable weighted symbolic measure)
        rand(FixedRNG(), np)
        np
    catch
        nothing
    end

    # When `joint == false`, check if composing `exact_param_post` with `sim` collapses analytically!
    if !joint && exact_param_post !== nothing && (ir.has_return || length(obs_keys) == 1)
        sim_ret = if ir.has_return
            sim
        else
            y_k = obs_keys[1]
            Model(
                getmodule(sim),
                arguments(sim),
                Expr(:block, body(sim).args..., Expr(:return, y_k)),
            )
        end
        composed_mc = parameterize(sim_ret, exact_param_post)(pred_args)
        collapsed = try
            return_measure(composed_mc; collapse = true)
        catch
            nothing
        end
        if collapsed !== nothing && !(collapsed isa MappedMeasure) && !(collapsed isa MeasureTheory.For)
            return collapsed
        end
    end

    param_post = exact_param_post !== nothing ?
                 exact_param_post :
                 _sample_posterior_draws_fallback(post, latent_sites, n_draws, rng)

    return PredictiveMeasure{joint,typeof(param_post),typeof(sim),typeof(pred_args),typeof(obs_keys)}(
        param_post,
        sim,
        pred_args,
        obs_keys,
        ir.has_return,
    )
end

###############################################################################
# 7. Compilation & sufficient-statistic plan introspection (`explain_logdensity`)

"""
    explain_logdensity(cm::AbstractConditionalModel; kwargs...)

Compile `cm` with [`compile_logdensity`](@ref) and return a structured diagnostic
summary `(; is_staged, inlined_sites, observed_sites, latent_sites, trace_measure,
stage1_summaries, eval_guards, eval_expr, eval_complexity)` showing how Tilde and
`MeasureTheory.Symbolic` inline nested submodels, separate data from parameters,
discover sufficient-statistic monoid reductions, and emit the `STAGE_EVAL` plan.
"""
function explain_logdensity(cm::AbstractConditionalModel; kwargs...)
    sem = model_semantics(cm)
    cld = compile_logdensity(cm; kwargs...)
    obs = observations(cm)
    obs_paths = SitePath[p for p in sem.site_order if _extract_path_val(obs, p) !== nothing]
    lat_paths = SitePath[p for p in sem.site_order if _extract_path_val(obs, p) === nothing]

    if !is_staged(cld)
        return (;
            is_staged = false,
            inlined_sites = copy(sem.site_order),
            observed_sites = obs_paths,
            latent_sites = lat_paths,
            trace_measure = sem.trace_measure,
            stage1_summaries = Pair{MTS.Variable,Any}[],
            eval_guards = Any[],
            eval_expr = nothing,
            eval_complexity = :fallback_loop,
        )
    end

    plan = staged_plan(cld)::MTS.StagedPlan
    s1 = Pair{MTS.Variable,Any}[b.first => b.second for b in plan.model_args_bindings]
    append!(s1, Pair{MTS.Variable,Any}[b.first => b.second for b in plan.condition_bindings])

    has_loop_in_eval = _expr_has_reduction(plan.eval_expr)
    return (;
        is_staged = true,
        inlined_sites = copy(sem.site_order),
        observed_sites = obs_paths,
        latent_sites = lat_paths,
        trace_measure = _bind_model_args(sem.trace_measure, sem, cm),
        stage1_summaries = s1,
        num_summaries = length(cld.summaries),
        eval_guards = copy(plan.eval_guards),
        eval_expr = plan.eval_expr,
        eval_complexity = has_loop_in_eval ? :data_dependent : :constant_time_O1,
    )
end

function _expr_has_reduction(t)::Bool
    (t isa MTS.Reduction || t isa MTS.GuardedReduction) && return true
    if t isa MTS.SymTerm && TI.isexpr(t)
        return any(_expr_has_reduction, TI.arguments(t))
    end
    return false
end

export predictive, prior, compose_models, intervene
export bayesian_update
export push_kernel, chain_kernels, compose_kernels, invert
export CompoundNormal, collapse
export explain_logdensity
