# First-class model & kernel transformations:
# - Syntactic/IR refactoring: `predictive`, `prior`, `compose_models`
# - Causal mechanism replacement: `intervene` (contrasted with `condition` / `|`)
# - Functional sequential inference: `bayesian_update` (for `foldl` & `accumulate`)
# - Bayesian kernel inversion & composition: `invert`, `compose_kernels`, `push_kernel`
# - Submodel marginalization & Rao–Blackwellization: `CompoundNormal`, `collapse`, `marginalize`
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

Transform a Tilde `Model` by promoting the stochastic sites `sites` into explicit
model arguments and dropping their `~` sampling statements, returning a new
first-class `Model` representing the downstream simulator given `sites`.

Note: `predictive` is a syntactic/structural refactoring (turning random sites into
inputs without conditioning upstream latents on `sites`' likelihoods), distinct
from Bayesian conditioning `mc | obs`.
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

Extract the minimal upstream submodel of `m` required to generate `sites`,
retaining only the model arguments and ancestor statements on which `sites`
depend and returning a `NamedTuple` `(; s₁, s₂, ...)` of `sites`.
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
  `policy_model`'s named arguments from upstream variables in `m` and replaces
  `x ~ ...` with `x ~ policy_model(...)`.
"""
function intervene(m::Model; kwargs...)
    isempty(kwargs) && return m
    ir = model_ir(m)::L1Model
    iv_dict = Dict{Symbol,Any}(k => v for (k, v) in kwargs)
    for k in keys(iv_dict)
        haskey(ir.site_targets, k) ||
            throw(ArgumentError("Cannot intervene on `:$k`: not a stochastic site of model (available: $(ir.sites))"))
    end

    # Map variable names available at top level to their `BindingId`s (for policy `Model` wiring)
    name_to_bid = Dict{Symbol,BindingId}()
    for a in ir.args
        name_to_bid[ir.bindings[a].name] = a
    end
    for (s, bid) in ir.site_targets
        name_to_bid[s] = bid
    end

    removed_sites = Set{Symbol}()

    function rewrite_blk(blk::L1Block)::L1Block
        out = L1Stmt[]
        for st in blk.stmts
            if st isa L1Assign
                bname = ir.bindings[st.lhs].name
                bname !== Symbol("") && (name_to_bid[bname] = st.lhs)
                push!(out, st)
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
            elseif st isa L1If
                push!(out, L1If(st.cond, rewrite_blk(st.then_body), rewrite_blk(st.else_body), st.src))
            elseif st isa L1For
                push!(out, L1For(st.ivar, st.state_var, st.domain, rewrite_blk(st.body), st.inbounds, st.src))
            elseif st isa L1While
                push!(out, L1While(st.cond, rewrite_blk(st.body), st.src))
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
# 3. Functional sequential Bayesian updating (`foldl` & `accumulate`)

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
    # Pull scalar `LogWeight(c, base)` outside so conjugate base measures continue collapsing across `foldl`!
    if prior_sym isa MTS.LogWeight && !(prior_sym.logpotential isa MTS.Lambda)
        inner = _disintegrate_single_step_sym(prior_sym.base, x_var, lik_sym, obs; theories)
        return MTS.simplify(MTS.LogWeight(prior_sym.logpotential, inner); theories)
    end

    # Beta(a, b) + Bernoulli(p) exact evidence-preserving conjugate step
    if prior_sym isa MTS.Dist && prior_sym.ctor === MeasureTheory.Beta &&
       lik_sym isa MTS.Dist && lik_sym.ctor === MeasureTheory.Bernoulli
        pkws = _dist_kw_map(prior_sym)
        lkws = _dist_kw_map(lik_sym)
        if haskey(pkws, :α) && haskey(pkws, :β) && get(lkws, :p, nothing) === x_var &&
           (obs isa Bool || (obs isa Integer && (obs == 0 || obs == 1)))
            a, b = Float64(pkws[:α]), Float64(pkws[:β])
            k = obs == true || obs == 1 ? 1 : 0
            ev = log(k == 1 ? a / (a + b) : b / (a + b))
            post_b = MTS.tosym(MeasureTheory.Beta(a + k, b + 1 - k))
            return MTS.LogWeight(ev, post_b)
        end
    end

    # Delegate 2-stage tuple `Conditioned(Joint(prior, x -> lik(x)), 2, obs)` to `MeasureTheory.Symbolic`
    # (handles Beta-Binomial, 1D Normal-Normal, AND general nonconjugate `LogWeight(x -> logd(lik(x), obs), prior)`!)
    j_sym = MTS.Joint(prior_sym, MTS.Lambda(x_var, lik_sym), :tuple)
    return MTS.simplify(MTS.Conditioned(j_sym, 2, obs); theories)
end

"""
    bayesian_update(prior::AbstractMeasure, likelihood, observation; normalize::Bool = true)
    bayesian_update(likelihood; normalize::Bool = true)

Perform a single Bayesian conditioning update of measure `prior` with `observation`
under kernel `likelihood(θ) -> measure`:
- When `normalize = true` (default), returns the normalized posterior measure
  (e.g. `Beta(a + y, b + 1 - y)` or `Normal(μ_post, σ_post)` in closed form when conjugate).
- When `normalize = false`, preserves the exact unnormalized measure (`WeightedMeasure`
  carrying accumulated marginal log-evidence, extractable via [`normalize_and_mass`](@ref)).

The curried form `bayesian_update(likelihood; normalize)` returns a two-argument
reducer `(prior, obs) -> bayesian_update(prior, likelihood, obs; normalize)` ready
for `Base.foldl` and `Base.accumulate`.
"""
function bayesian_update(
    prior_m::AbstractMeasure,
    likelihood,
    observation;
    normalize::Bool = true,
    theories = MTS.DEFAULT_THEORY_NAMES,
)
    src_prior = prior_m isa ModelClosure ? return_measure(prior_m) : prior_m
    prior_sym = try
        MTS.tosym(src_prior)
    catch
        nothing
    end
    xv = MTS.variable(:θ)
    lik_sym = _sym_likelihood_kernel(likelihood, xv)

    if prior_sym isa MTS.SymTerm && lik_sym !== nothing
        unnorm = _disintegrate_single_step_sym(prior_sym, xv, lik_sym, observation; theories)
        out_sym = normalize ? MTS.simplify(MTS.Normalize(unnorm); theories) : unnorm
        return MTS.materialize(out_sym)
    end

    # General opaque kernel fallback via `MeasureBase.mintegrate_exp`
    weighted = MeasureBase.mintegrate_exp(θ -> DensityInterface.logdensityof(likelihood(θ), observation), src_prior)
    return normalize ? LinearAlgebra.normalize(weighted) : weighted
end

bayesian_update(likelihood; normalize::Bool = true, theories = MTS.DEFAULT_THEORY_NAMES) =
    (prior_m, obs) -> bayesian_update(prior_m, likelihood, obs; normalize, theories)

function normalize_and_mass(μ::AbstractMeasure)
    return (LinearAlgebra.normalize(μ), MeasureBase.massof(μ))
end

###############################################################################
# 4. Bayesian channel inversion & kernel composition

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
    src_sym = source isa MTS.SymTerm ? source : MTS.tosym(_coerce_measure(source))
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
    compose_kernels(k1, k2)

Compose two stochastic kernels `X -> Y` (`k1`) and `Y -> Z` (`k2`) in forward
Kleisli order (`x -> push_kernel(k1(x), k2)`), collapsing intermediate variable `Y`
symbolically when possible.
"""
function compose_kernels(k1, k2)
    return x -> push_kernel(_eval_kernel(k1, x), k2)
end

"""
    invert(channel, source)

Compute the Bayesian inverse kernel `channel†_source : y -> P(X | Y = y)` of
stochastic `channel` (`Model` or callable `x -> measure`) relative to prior
measure `source`. Satisfies the reverse composition law
`invert(compose_kernels(K, L), μ)(z) == compose_kernels(invert(L, push_kernel(μ, K)), invert(K, μ))(z)`.
"""
function invert(channel, source)
    src_m = _coerce_measure(source)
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
        return marginal_posterior(mc | (y = y,), :x)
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

    # Σ = σ² I + τ² 11ᵀ
    # log|Σ| = (n - 1) log(σ²) + log(σ² + n τ²)
    # (y - μ1)ᵀ Σ⁻¹ (y - μ1) = (∑(y_i - μ)²) / σ² - τ² (∑(y_i - μ))² / (σ² (σ² + n τ²))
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

function Base.show(io::IO, d::CompoundNormal)
    print(io, "CompoundNormal(μ = ", d.μ, ", τ = ", d.τ, ", σ = ", d.σ, ", n = ", d.n, ")")
end

# Detect if a 2-site `ModelSemantics` represents replicated Normal random effects
# `site ~ Normal(μ_ex, τ_ex); out ~ Normal(site, σ_ex)^n_ex; return out`.
function _match_replicated_normal_group(m::Model, site::Symbol)
    sem = model_semantics(m)
    sem.has_residual && return nothing
    length(sem.site_order) == 2 || return nothing
    sem.site_order[1] == SitePath(site) || return nothing
    out_sym = sem.site_order[2].segments[1]
    length(sem.site_order[2].segments) == 1 || return nothing

    # Return map must return `tr.<out_sym>`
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

struct CollapsedModel{M<:Model,F_marg,F_rec}
    original::M
    site::Symbol
    marginal_fn::F_marg
    reconstruct_fn::F_rec
end

(cm::CollapsedModel)(; kwargs...) = cm.marginal_fn((; kwargs...))
function (cm::CollapsedModel)(args...)
    A = argstype(cm.original)
    if length(args) == 1 && args[1] isa NamedTuple
        return cm.marginal_fn(args[1])
    end
    return cm.marginal_fn(A(args))
end

function Base.show(io::IO, cm::CollapsedModel)
    print(io, "CollapsedModel(", cm.site, " marginalized from ", convert(Expr, cm.original), ")")
end

"""
    collapse(m::Model, site::Symbol) -> (collapsed_model, reconstruct)

Analytically marginalize private latent `site` out of submodel `m`, returning:
1. `collapsed_model`: a callable drop-in replacement for `m` (accepting the exact
   same positional and keyword arguments as `m` and returning the collapsed marginal
   measure, including low-rank [`CompoundNormal`](@ref) for Normal random effects,
   `BetaBinomial` for Beta–Binomial, and collapsed `Normal` for Gaussian hierarchies);
2. `reconstruct(args_nt, y_obs)`: the exact conditional reconstruction kernel
   `P(site | args, y = y_obs)` as a normalized measure!
"""
function collapse(m::Model, site::Symbol)
    rep = _match_replicated_normal_group(m, site)
    if rep !== nothing
        marg_fn = nt -> begin
            env = Dict{MTS.Variable,Any}(v => getproperty(nt, k) for (k, v) in rep.sem.arg_vars if haskey(nt, k))
            μ_v = MTS.materialize(rep.μ_ex, env)
            τ_v = MTS.materialize(rep.τ_ex, env)
            σ_v = MTS.materialize(rep.σ_ex, env)
            n_v = Int(MTS.materialize(rep.n_ex, env))
            return CompoundNormal(μ_v, τ_v, σ_v, n_v)
        end
        rec_fn = (nt, y_obs::AbstractVector{<:Real}) -> begin
            env = Dict{MTS.Variable,Any}(v => getproperty(nt, k) for (k, v) in rep.sem.arg_vars if haskey(nt, k))
            μ_v = Float64(MTS.materialize(rep.μ_ex, env))
            τ_v = Float64(MTS.materialize(rep.τ_ex, env))
            σ_v = Float64(MTS.materialize(rep.σ_ex, env))
            n_v = length(y_obs)
            prec_prior = 1.0 / (τ_v * τ_v)
            prec_lik = n_v / (σ_v * σ_v)
            prec_post = prec_prior + prec_lik
            mean_post = (prec_prior * μ_v + sum(Float64, y_obs) / (σ_v * σ_v)) / prec_post
            return MeasureTheory.Normal(mean_post, 1.0 / sqrt(prec_post))
        end
        return (CollapsedModel(m, site, marg_fn, rec_fn), rec_fn)
    end

    # General symbolic collapse via `return_measure` + `marginal_posterior`
    sem = model_semantics(m)
    out_sites = Symbol[p.segments[1] for p in sem.site_order if p != SitePath(site) && length(p.segments) == 1]
    only_out = length(out_sites) == 1 ? out_sites[1] : nothing

    marg_fn_gen = nt -> return_measure(m(nt); collapse = true)
    rec_fn_gen = (nt, y_obs) -> begin
        obs_nt = y_obs isa NamedTuple ? y_obs :
                 (only_out !== nothing ? NamedTuple{(only_out,)}((y_obs,)) :
                  throw(ArgumentError("Pass observed NamedTuple for multi-output model reconstruction")))
        return marginal_posterior(m(nt) | obs_nt, site)
    end
    return (CollapsedModel(m, site, marg_fn_gen, rec_fn_gen), rec_fn_gen)
end

"""
    marginalize(m::Model, site::Symbol)

Return the collapsed callable model `first(collapse(m, site))` with private latent
`site` analytically integrated out.
"""
marginalize(m::Model, site::Symbol) = first(collapse(m, site))

###############################################################################
# 6. Compilation & sufficient-statistic plan introspection (`explain_logdensity`)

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

    # Check if any data-length reduction remains in `plan.eval_expr`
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
export push_kernel, compose_kernels, invert
export CompoundNormal, CollapsedModel, collapse, marginalize
export explain_logdensity
