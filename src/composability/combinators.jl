# Composable higher-order model, function, circuit, kernel, and projective
# infinite-process combinators.

import LinearAlgebra

_coerce_measure(m::Model) = isempty(arguments(m)) ? m() :
    throw(ArgumentError("Model has unapplied arguments $(arguments(m)); pass `m(args...)` instead"))
_coerce_measure(m::AbstractMeasure) = m

@inline function _sample_value(rng::Random.AbstractRNG, d)
    return d isa ModelClosure ? predict(rng, d) : rand(rng, d)
end

function _eval_component_measure(c)
    c isa ModelClosure && _single_identity_return_site(c) === nothing && hasreturn(c) isa HasReturn &&
        return return_measure(c)
    return c
end

###############################################################################
# 1. Higher-order measurement & errors-in-variables models

"""
    observe

Higher-order observation `@model (prior, sensor)` that draws `x ~ prior`,
passes `x` through stochastic kernel `y ~ sensor(x)`, and returns `y`.
Because `observe` returns a first-class measure (`ModelClosure`), it can be
applied to distributions, mixtures, models, or recursively to itself.
"""
const observe = @model (prior, sensor) begin
    x ~ prior
    y ~ sensor(x)
    return y
end

"""
    errors_in_variables

Generic errors-in-variables combinator `@model (xprior, measurement, response)`
separating predictor population structure (`x ~ xprior`), noisy predictor
measurement (`xobs ~ measurement(x)`), and the response mechanism (`y ~ response(x)`).
"""
const errors_in_variables = @model (xprior, measurement, response) begin
    x ~ xprior
    xobs ~ measurement(x)
    y ~ response(x)
    return (; xobs, y)
end

###############################################################################
# 2. `parameterize(model, prior)` — lifting fixed parameters to measures

function _infer_parameter_names(prior_m::AbstractMeasure)::Tuple{Vararg{Symbol}}
    if prior_m isa ModelClosure
        ir_p = model_ir(model(prior_m))::L1Model
        if !ir_p.has_return
            return Tuple(ir_p.sites)
        end
        sem_p = model_semantics(prior_m)
        if !sem_p.has_residual && sem_p.return_map.body isa MTS.NamedTupleTerm
            return (sem_p.return_map.body::MTS.NamedTupleTerm).names
        end
        pv = predict(FixedRNG(), prior_m)
        pv isa NamedTuple && return keys(pv)
    elseif prior_m isa MeasureBase.Dirac && prior_m.x isa NamedTuple
        return keys(prior_m.x)
    elseif prior_m isa MeasureBase.ProductMeasure && MeasureBase.marginals(prior_m) isa NamedTuple
        return keys(MeasureBase.marginals(prior_m))
    end
    tv = MeasureBase.testvalue(prior_m)
    tv isa NamedTuple && return keys(tv)
    throw(ArgumentError("`parameterize` expects `prior` to produce a NamedTuple of parameters, got $(typeof(tv))"))
end

function _fresh_prior_site_sym(ir_m::L1Model)::Symbol
    used = Set{Symbol}(ir_m.sites)
    for b in values(ir_m.bindings)
        push!(used, b.name)
    end
    !(:θ in used) && return :θ
    k = 1
    while true
        cand = k == 1 ? :θ_prior : Symbol(:θ_prior_, k)
        !(cand in used) && return cand
        k += 1
    end
end

"""
    parameterize(m::Model, prior) -> Model

Lift a subset (or all) of `m`'s arguments into stochastic parameters drawn from
`prior` (a `NamedTuple`-valued measure, `ModelClosure`, 0-argument `Model`, or
`Dirac((; ...))`), returning a new first-class `Model` over the remaining arguments
that preserves all of `m`'s stochastic site names and return structure.
"""
function parameterize(m::Model, prior)
    prior_m = _coerce_measure(prior)
    θ_names = _infer_parameter_names(prior_m)
    θ_set = Set{Symbol}(θ_names)
    ir_m = model_ir(m)::L1Model
    m_args = arguments(m)

    bindings = copy(ir_m.bindings)
    max_id = isempty(bindings) ? 0 : maximum(b.id for b in keys(bindings))
    θ_sym = _fresh_prior_site_sym(ir_m)
    θ_bid = BindingId(max_id + 1)
    bindings[θ_bid] = BindingMeta(θ_bid, θ_sym, :local, nothing, false, 0, false, false, false, true, true)

    src = SourceRef(:parameterize, 0)
    s_θ = L1Site(SitePath(θ_sym), θ_bid, L1IdentityOptic(), L1Lit(prior_m), src)

    outer_arg_ids = BindingId[]
    outer_args = Symbol[]
    unpack_stmts = L1Stmt[]
    unpacked_syms = Symbol[]

    for aid in ir_m.args
        bm = bindings[aid]
        aname = bm.name
        if aname in θ_set
            bindings[aid] = BindingMeta(
                aid, aname, :local, bm.mod, bm.has_type_decl, bm.lambda_id,
                false, false, bm.is_captured, true, !bm.is_assigned,
            )
            push!(
                unpack_stmts,
                L1Assign(
                    aid,
                    L1Call(
                        L1Global(GlobalRef(Base, :getproperty)),
                        L1Expr[L1Var(θ_bid), L1Lit(aname)],
                    ),
                    src,
                ),
            )
            push!(unpacked_syms, aname)
        else
            push!(outer_arg_ids, aid)
            push!(outer_args, aname)
        end
    end

    new_sites = Symbol[θ_sym, ir_m.sites...]
    new_site_targets = copy(ir_m.site_targets)
    new_site_targets[θ_sym] = θ_bid
    new_stmts = L1Stmt[s_θ, unpack_stmts..., ir_m.body.stmts...]
    ir = L1Model(
        getmodule(m),
        outer_arg_ids,
        new_sites,
        new_site_targets,
        bindings,
        L1Block(new_stmts),
        ir_m.has_return,
    )

    m_disp = display_body(body(m), getmodule(m))
    m_disp_stmts = Meta.isexpr(m_disp, :block) ? m_disp.args : Any[m_disp]
    disp_prefix = Any[:($θ_sym ~ $(prior_m))]
    if !isempty(unpacked_syms)
        unpack_lhs = Expr(:tuple, Expr(:parameters, unpacked_syms...))
        push!(disp_prefix, :($unpack_lhs = $θ_sym))
    end
    disp_body = Expr(:block, disp_prefix..., m_disp_stmts...)
    return Model(getmodule(m), outer_args, disp_body, ir)
end

###############################################################################
# 3. Algebraic combinators on distributions over functions

const _ADD_FUNCTIONS_MODEL = @model (F, G) begin
    f ~ F
    g ~ G
    return x -> f(x) + g(x)
end

const _MULTIPLY_FUNCTIONS_MODEL = @model (F, G) begin
    f ~ F
    g ~ G
    return x -> f(x) * g(x)
end

const _COMPOSE_FUNCTIONS_MODEL = @model (F, G) begin
    f ~ F
    g ~ G
    return x -> f(g(x))
end

const _SHIFT_FUNCTIONS_MODEL = @model (F, offset) begin
    f ~ F
    return x -> f(x - offset)
end

const _SCALE_FUNCTIONS_MODEL = @model (F, c) begin
    f ~ F
    return x -> c * f(x)
end

"""
    add_functions(F, G)

Pointwise sum `(f + g)(x) = f(x) + g(x)` of two independent random-function
models or measures `F` and `G` (distinct from `F + G`, which denotes measure
superposition rather than pushforward pointwise addition).
"""
add_functions(F, G) = _ADD_FUNCTIONS_MODEL(_coerce_measure(F), _coerce_measure(G))

"""
    multiply_functions(F, G)

Pointwise product `(f * g)(x) = f(x) * g(x)` of two independent random-function
models or measures `F` and `G`.
"""
multiply_functions(F, G) = _MULTIPLY_FUNCTIONS_MODEL(_coerce_measure(F), _coerce_measure(G))

"""
    compose_functions(F, G)

Function composition `(f ∘ g)(x) = f(g(x))` of two random-function models or measures.
"""
compose_functions(F, G) = _COMPOSE_FUNCTIONS_MODEL(_coerce_measure(F), _coerce_measure(G))

"""
    shift_functions(F, offset)

Horizontal shift `x -> f(x - offset)` of a random-function model or measure `F`.
"""
shift_functions(F, offset) = _SHIFT_FUNCTIONS_MODEL(_coerce_measure(F), offset)
shift_functions(offset::Real) = F -> shift_functions(F, offset)

"""
    scale_functions(F, c)

Vertical scale `x -> c * f(x)` of a random-function model or measure `F`.
"""
scale_functions(F, c) = _SCALE_FUNCTIONS_MODEL(_coerce_measure(F), c)
scale_functions(c::Real) = F -> scale_functions(F, c)

function _default_derivative(f, x::Real)
    h = cbrt(eps(float(typeof(x)))) * max(one(float(x)), abs(float(x)))
    return (f(x + h) - f(x - h)) / (2 * h)
end

const _DIFF_FUNCTIONS_MODEL = @model (F, diff_op) begin
    f ~ F
    return x -> diff_op(f, x)
end

"""
    differentiate_functions(F; diff_op = _default_derivative)

Transform a distribution over differentiable functions `F` into the distribution
over their derivatives `x -> f'(x)` (pass `diff_op = ForwardDiff.derivative` for
exact automatic differentiation).
"""
differentiate_functions(F; diff_op = _default_derivative) =
    _DIFF_FUNCTIONS_MODEL(_coerce_measure(F), diff_op)

###############################################################################
# 4. Exchangeability combinator

const _EXCHANGEABLE_MODEL = @model (population, n) begin
    μ ~ population
    x ~ μ^n
    return x
end

"""
    exchangeable(population, n)

Draw a random probability measure `μ ~ population` and generate `n` conditionally
i.i.d. draws `x ~ μ^n` (a De Finetti exchangeable sequence). Repeated application
yields arbitrarily deep multilevel hierarchical models without specialized syntax.
"""
exchangeable(population, n::Integer) = _EXCHANGEABLE_MODEL(_coerce_measure(population), n)

###############################################################################
# 5. Discrete `Categorical` measure & Probabilistic Circuit combinators

struct CategoricalMeasure{V<:AbstractVector{<:Real}} <: AbstractMeasure
    probs::V

    function CategoricalMeasure(probs::V) where {V<:AbstractVector{<:Real}}
        !isempty(probs) || throw(ArgumentError("Categorical requires a non-empty probability vector"))
        all(p -> p >= 0, probs) || throw(ArgumentError("Categorical probabilities must be nonnegative"))
        s = sum(probs)
        isapprox(s, one(s); rtol = 1e-6, atol = 1e-8) ||
            throw(ArgumentError("Categorical probabilities must sum to 1, got $s"))
        return new{V}(probs)
    end
end

"""
    Categorical(probs)

Probability measure over integer categories `1:length(probs)` with probability
vector `probs` (`sum(probs) ≈ 1`), base measure `CountingBase()`, exact
`ForwardDiff`-compatible `logdensityof`, and `rand`.
"""
Categorical(probs::AbstractVector{<:Real}) = CategoricalMeasure(probs)

MeasureBase.massof(::CategoricalMeasure) = 1.0
MeasureBase.basemeasure(::CategoricalMeasure) = MeasureBase.CountingBase()
MeasureBase.insupportof(d::CategoricalMeasure, k) =
    k isa Integer && 1 <= k <= length(d.probs) && d.probs[k] > 0

function MeasureBase.logdensity_def(d::CategoricalMeasure, k::Integer)
    T = float(eltype(d.probs))
    (1 <= k <= length(d.probs) && d.probs[k] > 0) || return T(-Inf)
    return log(float(d.probs[k]))
end

function MeasureBase.logdensityof_impl(d::CategoricalMeasure, k)
    T = float(eltype(d.probs))
    k isa Integer || return T(-Inf)
    return MeasureBase.logdensity_def(d, k)
end

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, d::CategoricalMeasure)
    return _sample_categorical(MeasureBase.get_rng(ctx), d.probs)
end

function _sample_categorical(rng::Random.AbstractRNG, probs::AbstractVector{<:Real})::Int
    u = rand(rng)
    cum = 0.0
    n = length(probs)
    @inbounds for i in 1:(n - 1)
        cum += Float64(Static.dynamic(probs[i]))
        u <= cum && return i
    end
    return n
end

Base.rand(rng::Random.AbstractRNG, ::Type, d::CategoricalMeasure) = _sample_categorical(rng, d.probs)
Base.rand(rng::Random.AbstractRNG, d::CategoricalMeasure) = _sample_categorical(rng, d.probs)
Base.rand(d::CategoricalMeasure) = _sample_categorical(Random.default_rng(), d.probs)
MeasureBase.testvalue(::Type, ::CategoricalMeasure) = 1

function Base.show(io::IO, d::CategoricalMeasure)
    print(io, "Categorical(", d.probs, ")")
end

function Base.:(==)(a::CategoricalMeasure, b::CategoricalMeasure)
    return a.probs == b.probs
end

struct CircuitMixture{W<:AbstractVector{<:Real},C<:AbstractVector} <: AbstractMeasure
    weights::W
    components::C

    function CircuitMixture(weights::W, components::C) where {W<:AbstractVector{<:Real},C<:AbstractVector}
        length(weights) == length(components) ||
            throw(ArgumentError("mixture weights and components must have the same length"))
        !isempty(weights) || throw(ArgumentError("mixture requires at least one component"))
        all(w -> w >= 0, weights) || throw(ArgumentError("mixture weights must be nonnegative"))
        s = sum(weights)
        isapprox(s, one(s); rtol = 1e-6, atol = 1e-8) ||
            throw(ArgumentError("mixture weights must sum to 1, got $s"))
        coerced = [_coerce_measure(c) for c in components]
        return new{W,typeof(coerced)}(weights, coerced)
    end
end

"""
    mixture(weights, components)

Construct a convex mixture `∑_k weights[k] * components[k]` of measures or models,
supporting generative sampling, exact `ForwardDiff`-compatible `logdensityof`
(respecting mutual singularity of continuous Lebesgue densities vs discrete point-mass
atoms), `basemeasure`, `as`, and algebraic factorization via [`simplify_circuit`](@ref).
"""
mixture(weights::AbstractVector{<:Real}, components::AbstractVector) =
    CircuitMixture(weights, components)

function MeasureBase.massof(m::CircuitMixture)
    acc = 0.0
    for (w, c) in zip(m.weights, m.components)
        w == 0 && continue
        mc = Static.dynamic(MeasureBase.massof(_eval_component_measure(c)))
        mc isa MeasureBase.AbstractUnknownMass && return mc
        acc += Float64(w) * Float64(mc)
    end
    return acc
end

function MeasureBase.basemeasure(m::CircuitMixture)
    bs = Any[]
    for (w, c) in zip(m.weights, m.components)
        w > 0 || continue
        b = MeasureBase.rootmeasure(_eval_component_measure(c))
        any(existing -> existing == b, bs) || push!(bs, b)
    end
    isempty(bs) && return MeasureBase.rootmeasure(_eval_component_measure(m.components[1]))
    length(bs) == 1 && return bs[1]
    acc = bs[1]
    for i in 2:length(bs)
        acc = MeasureBase.superpose(acc, bs[i])
    end
    return acc
end

function MeasureTheory.as(m::CircuitMixture)
    t_first = nothing
    for (w, c) in zip(m.weights, m.components)
        w > 0 || continue
        cm = _eval_component_measure(c)
        cm isa MeasureBase.Dirac && throw(ArgumentError("Mixture with point-mass Dirac atom has no smooth TransformVariables bijection"))
        tc = MeasureTheory.as(cm)
        if t_first === nothing
            t_first = tc
        elseif tc != t_first
            throw(ArgumentError("Mixture components have incompatible domain transforms ($t_first vs $tc)"))
        end
    end
    return t_first === nothing ? MeasureTheory.as(_eval_component_measure(m.components[1])) : t_first
end

function MeasureBase.insupportof(m::CircuitMixture, x)
    return any(i -> m.weights[i] > 0 && MeasureBase.insupportof(_eval_component_measure(m.components[i]), x) == true, eachindex(m.weights))
end

function _has_atom_at(m::CircuitMixture, x)
    return any(i -> m.weights[i] > 0 && _has_atom_at(_eval_component_measure(m.components[i]), x), eachindex(m.weights))
end

function _mixture_logd(m::CircuitMixture, x)
    # Radon–Nikodym separation: if any active component has a discrete atom at `x`,
    # the dominating measure `λ_diffuse + ∑ δ_a` assigns point mass 1 to `{x}` while
    # diffuse components assign measure 0 to `{x}`, so only atomic-at-`x` components contribute!
    atom_mode = _has_atom_at(m, x)
    Tw = float(eltype(m.weights))
    acc = Tw(-Inf)
    have_any = false
    for i in eachindex(m.weights)
        wi = m.weights[i]
        wi > 0 || continue
        ci = _eval_component_measure(m.components[i])
        if atom_mode && !_has_atom_at(ci, x)
            continue
        end
        li = DensityInterface.logdensityof(ci, x)
        term = log(float(wi)) + li
        if !have_any
            acc = term
            have_any = true
        else
            acc = MeasureTheory.LogExpFunctions.logaddexp(acc, term)
        end
    end
    return acc
end

MeasureBase.logdensity_def(m::CircuitMixture, x) = _mixture_logd(m, x)
MeasureBase.logdensityof_impl(m::CircuitMixture, x) = _mixture_logd(m, x)

function _log_cdf_le(m::CircuitMixture, x::Real)
    Tw = float(eltype(m.weights))
    acc = Tw(-Inf)
    have = false
    for i in eachindex(m.weights)
        wi = m.weights[i]
        wi > 0 || continue
        ci = _eval_component_measure(m.components[i])
        term = log(float(wi)) + _log_cdf_le(ci, x)
        acc = have ? MeasureTheory.LogExpFunctions.logaddexp(acc, term) : term
        have = true
    end
    return acc
end

function _log_ccdf_ge(m::CircuitMixture, x::Real)
    Tw = float(eltype(m.weights))
    acc = Tw(-Inf)
    have = false
    for i in eachindex(m.weights)
        wi = m.weights[i]
        wi > 0 || continue
        ci = _eval_component_measure(m.components[i])
        term = log(float(wi)) + _log_ccdf_ge(ci, x)
        acc = have ? MeasureTheory.LogExpFunctions.logaddexp(acc, term) : term
        have = true
    end
    return acc
end

function _draw_mixture(rng::Random.AbstractRNG, m::CircuitMixture)
    k = _sample_categorical(rng, m.weights)
    return _sample_value(rng, m.components[k])
end

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, m::CircuitMixture)
    return _draw_mixture(MeasureBase.get_rng(ctx), m)
end

Base.rand(rng::Random.AbstractRNG, ::Type, m::CircuitMixture) = _draw_mixture(rng, m)
Base.rand(rng::Random.AbstractRNG, m::CircuitMixture) = _draw_mixture(rng, m)
Base.rand(m::CircuitMixture) = _draw_mixture(Random.default_rng(), m)
Base.rand(rng::Random.AbstractRNG, m::CircuitMixture, n::Integer) = [_draw_mixture(rng, m) for _ in 1:n]
Base.rand(m::CircuitMixture, n::Integer) = rand(Random.default_rng(), m, n)
MeasureBase.testvalue(::Type{T}, m::CircuitMixture) where {T} =
    MeasureBase.testvalue(T, _eval_component_measure(m.components[1]))

MeasureTheory.SymbolicCodegen.tosym(m::CircuitMixture) =
    MTS.Superpose(Any[MTS.Scale(m.weights[i], MTS.tosym(_eval_component_measure(m.components[i]))) for i in eachindex(m.weights)])

function Base.show(io::IO, m::CircuitMixture)
    print(io, "mixture(", m.weights, ", ", m.components, ")")
end

struct CircuitProduct{L<:AbstractMeasure,R<:AbstractMeasure} <: AbstractMeasure
    left::L
    right::R
end

"""
    independent(left, right)

Construct a decomposable independent product `(; x = left, y = right)` of two
measures or probabilistic circuits, supporting generative sampling, factorized
`logdensityof`, `basemeasure`, `as`, decomposable [`marginal`](@ref), and
distributive factorization via [`simplify_circuit`](@ref).
"""
independent(left, right) =
    CircuitProduct(_eval_component_measure(_coerce_measure(left)), _eval_component_measure(_coerce_measure(right)))

MeasureBase.massof(p::CircuitProduct) = MeasureBase.massof(p.left) * MeasureBase.massof(p.right)
MeasureBase.basemeasure(p::CircuitProduct) =
    MeasureBase.productmeasure((x = MeasureBase.basemeasure(p.left), y = MeasureBase.basemeasure(p.right)))
MeasureTheory.as(p::CircuitProduct) =
    TV.as((x = MeasureTheory.as(p.left), y = MeasureTheory.as(p.right)))

function MeasureBase.insupportof(p::CircuitProduct, xy::NamedTuple)
    (haskey(xy, :x) && haskey(xy, :y)) || return false
    return (MeasureBase.insupportof(p.left, xy.x) == true) && (MeasureBase.insupportof(p.right, xy.y) == true)
end
MeasureBase.insupportof(::CircuitProduct, _) = false

_has_atom_at(p::CircuitProduct, xy::NamedTuple) =
    haskey(xy, :x) && haskey(xy, :y) && _has_atom_at(p.left, xy.x) && _has_atom_at(p.right, xy.y)
_has_atom_at(::CircuitProduct, _) = false

function _prod_logd(p::CircuitProduct, xy::NamedTuple)
    (haskey(xy, :x) && haskey(xy, :y)) || return -Inf
    lx = DensityInterface.logdensityof(p.left, xy.x)
    (isinf(lx) && signbit(lx)) && return lx
    return lx + DensityInterface.logdensityof(p.right, xy.y)
end
MeasureBase.logdensity_def(p::CircuitProduct, xy::NamedTuple) = _prod_logd(p, xy)
MeasureBase.logdensityof_impl(p::CircuitProduct, xy::NamedTuple) = _prod_logd(p, xy)
MeasureBase.logdensityof_impl(::CircuitProduct, _) = -Inf

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, p::CircuitProduct)
    rng = MeasureBase.get_rng(ctx)
    return (x = _sample_value(rng, p.left), y = _sample_value(rng, p.right))
end

Base.rand(rng::Random.AbstractRNG, ::Type, p::CircuitProduct) =
    (x = _sample_value(rng, p.left), y = _sample_value(rng, p.right))
Base.rand(rng::Random.AbstractRNG, p::CircuitProduct) =
    (x = _sample_value(rng, p.left), y = _sample_value(rng, p.right))
Base.rand(p::CircuitProduct) = rand(Random.default_rng(), p)
Base.rand(rng::Random.AbstractRNG, p::CircuitProduct, n::Integer) = [rand(rng, p) for _ in 1:n]
Base.rand(p::CircuitProduct, n::Integer) = rand(Random.default_rng(), p, n)
MeasureBase.testvalue(::Type{T}, p::CircuitProduct) where {T} =
    (x = MeasureBase.testvalue(T, p.left), y = MeasureBase.testvalue(T, p.right))

MeasureTheory.SymbolicCodegen.tosym(p::CircuitProduct) =
    MTS.NamedProduct((:x, :y), Any[MTS.tosym(p.left), MTS.tosym(p.right)])

function Base.show(io::IO, p::CircuitProduct)
    print(io, "independent(", p.left, ", ", p.right, ")")
end

function Base.:(==)(a::CircuitProduct, b::CircuitProduct)
    return a.left == b.left && a.right == b.right
end

function Base.:(==)(a::CircuitMixture, b::CircuitMixture)
    return a.weights == b.weights && a.components == b.components
end

"""
    simplify_circuit(m)

Apply measure-algebraic distributive factorization to probabilistic circuits built
from [`mixture`](@ref) and [`independent`](@ref):
- `∑_k w_k (μ_k ⊗ ν)  ==>  (∑_k w_k μ_k) ⊗ ν` (common right factor),
- `∑_k w_k (μ ⊗ ν_k)  ==>  μ ⊗ (∑_k w_k ν_k)` (common left factor),
- single-component mixture `mixture([1.0], [c]) ==> c`, and recursive bottom-up simplification.
"""
function simplify_circuit(m::CircuitProduct)
    return CircuitProduct(simplify_circuit(m.left), simplify_circuit(m.right))
end

function simplify_circuit(m::CircuitMixture)
    simp_cs = [simplify_circuit(c) for c in m.components]
    length(simp_cs) == 1 && return simp_cs[1]
    if all(c -> c isa CircuitProduct, simp_cs)
        prods = CircuitProduct[c::CircuitProduct for c in simp_cs]
        r1 = prods[1].right
        l1 = prods[1].left
        if all(p -> MTS.tosym(p.right) == MTS.tosym(r1), prods)
            left_mix = simplify_circuit(CircuitMixture(m.weights, [p.left for p in prods]))
            return CircuitProduct(left_mix, r1)
        elseif all(p -> MTS.tosym(p.left) == MTS.tosym(l1), prods)
            right_mix = simplify_circuit(CircuitMixture(m.weights, [p.right for p in prods]))
            return CircuitProduct(l1, right_mix)
        end
    end
    return CircuitMixture(m.weights, simp_cs)
end

simplify_circuit(m) = m

function marginalize_circuit(p::CircuitProduct, keep::Symbol)
    if keep === :x
        mr = Float64(Static.dynamic(MeasureBase.massof(p.right)))
        return mr == 1.0 ? p.left : MeasureBase.weightedmeasure(log(mr), p.left)
    elseif keep === :y
        ml = Float64(Static.dynamic(MeasureBase.massof(p.left)))
        return ml == 1.0 ? p.right : MeasureBase.weightedmeasure(log(ml), p.right)
    end
    throw(ArgumentError("CircuitProduct coordinates are :x and :y, got :$keep"))
end

function marginalize_circuit(m::CircuitMixture, keep::Symbol)
    return CircuitMixture(m.weights, [marginalize_circuit(c, keep) for c in m.components])
end

function marginal(c::Union{CircuitProduct,CircuitMixture}, site; kwargs...)
    site isa Symbol || throw(ArgumentError("Circuit marginal expects a Symbol coordinate, got $site"))
    return marginalize_circuit(c, site)
end

###############################################################################
# 6. Markov chains, autoregressive sequence generators & kernel interpolation

struct MarkovChainMeasure{I<:AbstractMeasure,K} <: AbstractMeasure
    initial::I
    transition::K
    n::Int

    function MarkovChainMeasure(initial::I, transition::K, n::Integer) where {I<:AbstractMeasure,K}
        n >= 1 || throw(ArgumentError("markov_chain length n must be >= 1, got $n"))
        return new{I,K}(initial, transition, Int(n))
    end
end

"""
    markov_chain(initial, transition, n)

Construct a first-order Markov trajectory measure of length `n`: `x[1] ~ initial`
and `x[t] ~ transition(x[t - 1])` for `t = 2:n`. Works identically for discrete
finite-state chains, linear-Gaussian chains, and nonlinear transitions, and
lowers symbolically to `MeasureTheory.Symbolic.Scan`.
"""
markov_chain(initial, transition, n::Integer) =
    MarkovChainMeasure(_coerce_measure(initial), transition, n)

MeasureBase.massof(mc::MarkovChainMeasure) = MeasureBase.massof(_eval_component_measure(mc.initial))
MeasureBase.basemeasure(mc::MarkovChainMeasure) =
    MeasureBase.basemeasure(_eval_component_measure(mc.initial))^mc.n

function MeasureBase.insupportof(mc::MarkovChainMeasure, xs::AbstractVector)
    length(xs) == mc.n || return false
    MeasureBase.insupportof(_eval_component_measure(mc.initial), xs[1]) == true || return false
    @inbounds for t in 2:mc.n
        MeasureBase.insupportof(_eval_component_measure(_eval_kernel_step(mc.transition, xs[t - 1])), xs[t]) == true ||
            return false
    end
    return true
end
MeasureBase.insupportof(::MarkovChainMeasure, _) = false

function _eval_kernel_step(k, x)
    if k isa Model
        args = arguments(k)
        length(args) == 1 && return k(NamedTuple{(args[1],)}((x,)))
    end
    return k(x)
end

function _mc_logd(mc::MarkovChainMeasure, xs::AbstractVector)
    length(xs) == mc.n || return -Inf
    ℓ = DensityInterface.logdensityof(_eval_component_measure(mc.initial), xs[1])
    (isinf(ℓ) && signbit(ℓ)) && return ℓ
    @inbounds for t in 2:mc.n
        ℓ += DensityInterface.logdensityof(_eval_component_measure(_eval_kernel_step(mc.transition, xs[t - 1])), xs[t])
        (isinf(ℓ) && signbit(ℓ)) && return ℓ
    end
    return ℓ
end
MeasureBase.logdensity_def(mc::MarkovChainMeasure, xs::AbstractVector) = _mc_logd(mc, xs)
MeasureBase.logdensityof_impl(mc::MarkovChainMeasure, xs::AbstractVector) = _mc_logd(mc, xs)
MeasureBase.logdensityof_impl(::MarkovChainMeasure, _) = -Inf

function _draw_mc(rng::Random.AbstractRNG, mc::MarkovChainMeasure)
    x1 = _sample_value(rng, mc.initial)
    xs = Vector{typeof(x1)}(undef, mc.n)
    xs[1] = x1
    @inbounds for t in 2:mc.n
        xs[t] = _sample_value(rng, _eval_kernel_step(mc.transition, xs[t - 1]))
    end
    return xs
end

@inline MeasureBase.rand_impl(ctx::MeasureBase.GenContext, mc::MarkovChainMeasure) =
    _draw_mc(MeasureBase.get_rng(ctx), mc)
Base.rand(rng::Random.AbstractRNG, ::Type, mc::MarkovChainMeasure) = _draw_mc(rng, mc)
Base.rand(rng::Random.AbstractRNG, mc::MarkovChainMeasure) = _draw_mc(rng, mc)
Base.rand(mc::MarkovChainMeasure) = _draw_mc(Random.default_rng(), mc)

function MeasureBase.testvalue(::Type{T}, mc::MarkovChainMeasure) where {T}
    v1 = MeasureBase.testvalue(T, _eval_component_measure(mc.initial))
    out = Vector{typeof(v1)}(undef, mc.n)
    out[1] = v1
    for t in 2:mc.n
        out[t] = MeasureBase.testvalue(T, _eval_component_measure(_eval_kernel_step(mc.transition, out[t - 1])))
    end
    return out
end

MeasureTheory.as(mc::MarkovChainMeasure) = TV.as(Array, MeasureTheory.as(_eval_component_measure(mc.initial)), mc.n)

function MeasureTheory.SymbolicCodegen.tosym(mc::MarkovChainMeasure)
    init_sym = MTS.tosym(_eval_component_measure(mc.initial))
    mc.n == 1 && return MTS.Power(init_sym, 1)
    tv = MTS.variable(:t)
    xv = MTS.variable(:x_prev)
    step_sym = try
        res = _eval_kernel_step(mc.transition, xv)
        res isa ModelClosure ? _collapse_multi_stage_return(return_measure_sym(res)) : MTS.tosym(res)
    catch
        MTS.SymCall(mc.transition, Any[xv])
    end
    return MTS.Scan(init_sym, MTS.Lambda((tv, xv), step_sym), 2:(mc.n))
end

struct AutoregressiveMeasure{K,P<:AbstractVector} <: AbstractMeasure
    kernel::K
    prefix::P
    n::Int

    function AutoregressiveMeasure(kernel::K, prefix::P, n::Integer) where {K,P<:AbstractVector}
        n >= 0 || throw(ArgumentError("autoregressive length n must be >= 0, got $n"))
        return new{K,P}(kernel, prefix, Int(n))
    end
end

"""
    autoregressive(kernel, prefix, n)

Construct an autoregressive sequence measure generating `n` tokens `x₁, ..., x_n`
where each `x_t ~ kernel(vcat(prefix, x_{1:t-1}))`, with exact `ForwardDiff`-compatible
sequence `logdensityof` `∑_{t=1}^n log p(x_t | prefix, x_{<t})`.
"""
autoregressive(kernel, prefix::AbstractVector, n::Integer) =
    AutoregressiveMeasure(kernel, prefix, n)

MeasureBase.massof(::AutoregressiveMeasure) = 1.0
function MeasureBase.basemeasure(ar::AutoregressiveMeasure)
    d1 = _eval_component_measure(ar.kernel(ar.prefix))
    return MeasureBase.basemeasure(d1)^ar.n
end

function MeasureBase.insupportof(ar::AutoregressiveMeasure, xs::AbstractVector)
    length(xs) == ar.n || return false
    CT = promote_type(eltype(ar.prefix), eltype(xs))
    ctx = Vector{CT}(undef, length(ar.prefix))
    copyto!(ctx, ar.prefix)
    for x in xs
        MeasureBase.insupportof(_eval_component_measure(ar.kernel(ctx)), x) == true || return false
        push!(ctx, x)
    end
    return true
end
MeasureBase.insupportof(::AutoregressiveMeasure, _) = false

function _ar_logd(ar::AutoregressiveMeasure, xs::AbstractVector)
    length(xs) == ar.n || return -Inf
    ar.n == 0 && return 0.0
    CT = promote_type(eltype(ar.prefix), eltype(xs))
    ctx = Vector{CT}(undef, length(ar.prefix))
    copyto!(ctx, ar.prefix)
    ℓ1 = DensityInterface.logdensityof(_eval_component_measure(ar.kernel(ctx)), xs[1])
    (isinf(ℓ1) && signbit(ℓ1)) && return ℓ1
    push!(ctx, xs[1])
    ℓ = ℓ1
    for t in 2:ar.n
        x = xs[t]
        ℓ += DensityInterface.logdensityof(_eval_component_measure(ar.kernel(ctx)), x)
        (isinf(ℓ) && signbit(ℓ)) && return ℓ
        push!(ctx, x)
    end
    return ℓ
end
MeasureBase.logdensity_def(ar::AutoregressiveMeasure, xs::AbstractVector) = _ar_logd(ar, xs)
MeasureBase.logdensityof_impl(ar::AutoregressiveMeasure, xs::AbstractVector) = _ar_logd(ar, xs)
MeasureBase.logdensityof_impl(::AutoregressiveMeasure, _) = -Inf

function _draw_ar(rng::Random.AbstractRNG, ar::AutoregressiveMeasure)
    ar.n == 0 && return similar(ar.prefix, 0)
    x1 = _sample_value(rng, ar.kernel(collect(ar.prefix)))
    CT = promote_type(eltype(ar.prefix), typeof(x1))
    ctx = Vector{CT}(undef, length(ar.prefix) + 1)
    copyto!(ctx, 1, ar.prefix, 1, length(ar.prefix))
    ctx[end] = x1
    out = Vector{typeof(x1)}(undef, ar.n)
    out[1] = x1
    for t in 2:ar.n
        xt = _sample_value(rng, ar.kernel(ctx))
        out[t] = xt
        push!(ctx, xt)
    end
    return out
end

@inline MeasureBase.rand_impl(ctx::MeasureBase.GenContext, ar::AutoregressiveMeasure) =
    _draw_ar(MeasureBase.get_rng(ctx), ar)
Base.rand(rng::Random.AbstractRNG, ::Type, ar::AutoregressiveMeasure) = _draw_ar(rng, ar)
Base.rand(rng::Random.AbstractRNG, ar::AutoregressiveMeasure) = _draw_ar(rng, ar)
Base.rand(ar::AutoregressiveMeasure) = _draw_ar(Random.default_rng(), ar)

"""
    interpolate_kernels(k1, k2, λ)

Construct a convexly interpolated stochastic kernel
`context -> mixture([w, 1 - w], [k1(context), k2(context)])`, where `λ` may be
either a constant weight `0 <= λ <= 1` or a context-dependent function
`λ(context) -> weight`.
"""
function interpolate_kernels(k1, k2, λ::Real)
    0 <= λ <= 1 || throw(ArgumentError("interpolation weight λ must be in [0, 1], got $λ"))
    w = [λ, one(λ) - λ]
    return ctx -> CircuitMixture(w, [k1(ctx), k2(ctx)])
end

function interpolate_kernels(k1, k2, λ_fn::Function)
    return ctx -> begin
        w = λ_fn(ctx)
        0 <= w <= 1 || throw(ArgumentError("context weight λ(ctx) must be in [0, 1], got $w"))
        CircuitMixture([w, one(w) - w], [k1(ctx), k2(ctx)])
    end
end

###############################################################################
# 7. Projective infinite stochastic collections (`InfiniteIID`, `InfiniteGaussianProcess`)

mutable struct MemoizedSequence{S,RNG<:Random.AbstractRNG}
    const source::S
    const rng::RNG
    const cache::Dict{Int,Any}
end

"""
    InfiniteIID(base)

Projective measure `base^(⊗ ℕ)` over infinite sequences with i.i.d. marginals `base`
(well-defined by Kolmogorov's extension theorem via its finite-dimensional projections
[`project_finite`](@ref)). Sampling draws a lazy memoized sequence that materializes
only the finite set of queried coordinates.
"""
struct InfiniteIID{M<:AbstractMeasure} <: AbstractMeasure
    base::M
end

function Base.getindex(seq::MemoizedSequence{<:InfiniteIID}, i::Integer)
    idx = Int(i)
    return get!(seq.cache, idx) do
        _sample_value(seq.rng, seq.source.base)
    end
end

MeasureBase.massof(inf::InfiniteIID) =
    MeasureBase.massof(_eval_component_measure(inf.base)) == 1 ? 1.0 : MeasureBase.UnknownMass()

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, inf::InfiniteIID)
    sub_rng = Random.Xoshiro(rand(MeasureBase.get_rng(ctx), UInt64))
    return MemoizedSequence(inf, sub_rng, Dict{Int,Any}())
end

Base.rand(rng::Random.AbstractRNG, ::Type, inf::InfiniteIID) =
    MemoizedSequence(inf, Random.Xoshiro(rand(rng, UInt64)), Dict{Int,Any}())
Base.rand(rng::Random.AbstractRNG, inf::InfiniteIID) =
    MemoizedSequence(inf, Random.Xoshiro(rand(rng, UInt64)), Dict{Int,Any}())
Base.rand(inf::InfiniteIID) = rand(Random.default_rng(), inf)

"""
    InfiniteGaussianProcess(mean_fn, kernel_fn; nugget = 1e-10)

Projective Gaussian process over index domain `ℤ` (or `ℝ`), specified by its
consistent finite-dimensional `MvNormal` marginals at any queried index vector.
Sampling returns a persistent memoized callable / indexable realization that
updates an incremental Cholesky factor in `O(k²)` per newly queried coordinate.
"""
struct InfiniteGaussianProcess{MF,KF} <: AbstractMeasure
    mean_fn::MF
    kernel_fn::KF
    nugget::Float64

    function InfiniteGaussianProcess(mean_fn::MF, kernel_fn::KF; nugget::Real = 1e-10) where {MF,KF}
        nugget >= 0 || throw(ArgumentError("nugget must be >= 0, got $nugget"))
        return new{MF,KF}(mean_fn, kernel_fn, Float64(nugget))
    end
end

mutable struct MemoizedGPRealization{GP<:InfiniteGaussianProcess,RNG<:Random.AbstractRNG} <: Function
    const gp::GP
    const rng::RNG
    const xs::Vector{Float64}
    const fs::Vector{Float64}
    const means::Vector{Float64}
    L::Matrix{Float64}
    const z_std::Vector{Float64}
end

function _new_gp_realization(gp::InfiniteGaussianProcess, rng::Random.AbstractRNG)
    return MemoizedGPRealization(gp, rng, Float64[], Float64[], Float64[], zeros(Float64, 0, 0), Float64[])
end

function _eval_gp_at!(r::MemoizedGPRealization, x_raw::Real)::Float64
    x = Float64(x_raw)
    for (k, xk) in enumerate(r.xs)
        xk == x && return r.fs[k]
    end
    m_x = Float64(r.gp.mean_fn(x))
    k_xx = Float64(r.gp.kernel_fn(x, x)) + r.gp.nugget
    n = length(r.xs)
    if n == 0
        s = sqrt(max(0.0, k_xx))
        z1 = randn(r.rng)
        val = m_x + s * z1
        push!(r.xs, x)
        push!(r.fs, val)
        push!(r.means, m_x)
        push!(r.z_std, z1)
        r.L = fill(max(s, 1e-15), 1, 1)
        return val
    end
    # Forward-substitute `L * w = k_nx` in O(n²)
    w = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        acc = Float64(r.gp.kernel_fn(r.xs[i], x))
        for j in 1:(i - 1)
            acc -= r.L[i, j] * w[j]
        end
        w[i] = acc / r.L[i, i]
    end
    cond_mean = m_x + LinearAlgebra.dot(w, r.z_std)
    rem_var = max(0.0, k_xx - LinearAlgebra.dot(w, w))
    s_new = sqrt(rem_var)
    z_new = randn(r.rng)
    val = cond_mean + s_new * z_new

    L_new = zeros(Float64, n + 1, n + 1)
    L_new[1:n, 1:n] .= r.L
    L_new[n + 1, 1:n] .= w
    L_new[n + 1, n + 1] = max(s_new, 1e-15)
    r.L = L_new
    push!(r.xs, x)
    push!(r.fs, val)
    push!(r.means, m_x)
    push!(r.z_std, z_new)
    return val
end

(r::MemoizedGPRealization)(x::Real) = _eval_gp_at!(r, x)
Base.getindex(r::MemoizedGPRealization, i::Real) = _eval_gp_at!(r, i)

MeasureBase.massof(::InfiniteGaussianProcess) = 1.0

@inline function MeasureBase.rand_impl(ctx::MeasureBase.GenContext, gp::InfiniteGaussianProcess)
    sub_rng = Random.Xoshiro(rand(MeasureBase.get_rng(ctx), UInt64))
    return _new_gp_realization(gp, sub_rng)
end

Base.rand(rng::Random.AbstractRNG, ::Type, gp::InfiniteGaussianProcess) =
    _new_gp_realization(gp, Random.Xoshiro(rand(rng, UInt64)))
Base.rand(rng::Random.AbstractRNG, gp::InfiniteGaussianProcess) =
    _new_gp_realization(gp, Random.Xoshiro(rand(rng, UInt64)))
Base.rand(gp::InfiniteGaussianProcess) = rand(Random.default_rng(), gp)

"""
    project_finite(inf::InfiniteIID, indices::AbstractVector{<:Integer})
    project_finite(gp::InfiniteGaussianProcess, indices::AbstractVector{<:Real})

Symbolically project an infinite stochastic collection onto the finite set of
distinct coordinates demanded by `indices`, returning `(; distinct_indices, measure, slot_map)`
where `length(distinct_indices) <= length(indices)` and `slot_map[t]` gives the
active parameter slot for `indices[t]`.
"""
function project_finite(inf::InfiniteIID, indices::AbstractVector{<:Integer})
    distinct = Int[]
    pos_of = Dict{Int,Int}()
    slot_map = Vector{Int}(undef, length(indices))
    for (t, raw_i) in enumerate(indices)
        idx = Int(raw_i)
        slot = get!(pos_of, idx) do
            push!(distinct, idx)
            length(distinct)
        end
        slot_map[t] = slot
    end
    finite_m = MeasureBase.powermeasure(_eval_component_measure(inf.base), length(distinct))
    return (; distinct_indices = distinct, measure = finite_m, slot_map)
end

function project_finite(gp::InfiniteGaussianProcess, indices::AbstractVector{<:Real})
    distinct = Float64[]
    pos_of = Dict{Float64,Int}()
    slot_map = Vector{Int}(undef, length(indices))
    for (t, raw_x) in enumerate(indices)
        x = Float64(raw_x)
        slot = get!(pos_of, x) do
            push!(distinct, x)
            length(distinct)
        end
        slot_map[t] = slot
    end
    k = length(distinct)
    μ = Float64[Float64(gp.mean_fn(x)) for x in distinct]
    Σ = Matrix{Float64}(undef, k, k)
    for i in 1:k
        Σ[i, i] = Float64(gp.kernel_fn(distinct[i], distinct[i])) + gp.nugget
        for j in 1:(i - 1)
            v = Float64(gp.kernel_fn(distinct[i], distinct[j]))
            Σ[i, j] = v
            Σ[j, i] = v
        end
    end
    return (; distinct_indices = distinct, measure = MeasureTheory.MvNormal(μ = μ, Σ = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Σ))), slot_map)
end

# Internal helper retained for convenience; finite `@model` projection uses `project_finite` directly
function project_conjugate_bernoulli(
    inf::InfiniteIID{<:MeasureTheory.Beta},
    indices::AbstractVector{<:Integer},
    observations::AbstractVector{Bool},
)
    length(indices) == length(observations) ||
        throw(ArgumentError("indices and observations must have equal length"))
    pars = MeasureBase.paramsof(inf.base)
    α0 = Float64(pars.α)
    β0 = Float64(pars.β)
    proj = project_finite(inf, indices)
    k = length(proj.distinct_indices)
    s_counts = zeros(Int, k)
    f_counts = zeros(Int, k)
    for (t, y) in enumerate(observations)
        slot = proj.slot_map[t]
        if y
            s_counts[slot] += 1
        else
            f_counts[slot] += 1
        end
    end

    lb0 = MeasureTheory.SpecialFunctions.logbeta(α0, β0)
    log_ev = 0.0
    post_dict = Dict{Int,MeasureTheory.Beta{(:α, :β),Tuple{Float64,Float64}}}()
    counts_dict = Dict{Int,NamedTuple{(:successes, :failures),Tuple{Int,Int}}}()
    for (slot, j) in enumerate(proj.distinct_indices)
        sj = s_counts[slot]
        fj = f_counts[slot]
        log_ev += MeasureTheory.SpecialFunctions.logbeta(α0 + sj, β0 + fj) - lb0
        post_dict[j] = MeasureTheory.Beta(α0 + sj, β0 + fj)
        counts_dict[j] = (successes = sj, failures = fj)
    end

    posterior_at(i::Integer) = get(post_dict, Int(i), MeasureTheory.Beta(α0, β0))
    return (;
        distinct_indices = proj.distinct_indices,
        counts = counts_dict,
        log_evidence = log_ev,
        evidence = exp(log_ev),
        active_posteriors = post_dict,
        posterior_at = posterior_at,
    )
end

export observe, errors_in_variables, parameterize
export add_functions, multiply_functions, compose_functions
export shift_functions, scale_functions, differentiate_functions
export exchangeable
export Categorical
export mixture, independent, simplify_circuit
export markov_chain, autoregressive, interpolate_kernels
export InfiniteIID, InfiniteGaussianProcess, project_finite
