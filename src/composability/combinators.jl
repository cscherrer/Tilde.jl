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
    observe(prior = d, sensor = f)

Draw `x` from `prior`, and return a measurement `y ~ sensor(x)`. The result is a distribution like any
other, so it can be the prior of another `observe`.

```jldoctest
julia> return_measure(observe(prior = Normal(0, 3), sensor = x -> Normal(x, 4)))
Normal(μ = 0.0, σ = 5.0)
```
"""
const observe = @model (prior, sensor) begin
    x ~ prior
    y ~ sensor(x)
    return y
end

"""
    errors_in_variables(xprior, measurement, response)

A regression where the inputs are also measured with error. The true inputs are `x ~ xprior`, you see
`xobs ~ measurement(x)`, and the outputs are `y ~ response(x)`.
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

Give some of the arguments of `m` a prior. `prior` is a model or distribution that returns a
`NamedTuple`, and its names say which arguments to replace. The result is a model of the arguments
that are left.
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

The distribution of `x -> f(x) + g(x)`, where `f` and `g` are independent draws from the random
functions `F` and `G`. This isn't the same as `F + G`, which adds the two measures.
"""
add_functions(F, G) = _ADD_FUNCTIONS_MODEL(_coerce_measure(F), _coerce_measure(G))

"""
    multiply_functions(F, G)

The distribution of `x -> f(x) * g(x)`, where `f` and `g` are independent draws from the random
functions `F` and `G`.
"""
multiply_functions(F, G) = _MULTIPLY_FUNCTIONS_MODEL(_coerce_measure(F), _coerce_measure(G))

"""
    compose_functions(F, G)

The distribution of `x -> f(g(x))`, where `f` and `g` are independent draws from the random functions
`F` and `G`.
"""
compose_functions(F, G) = _COMPOSE_FUNCTIONS_MODEL(_coerce_measure(F), _coerce_measure(G))

"""
    shift_functions(F, offset)

Move the random function `F` sideways: `x -> f(x - offset)`.
"""
shift_functions(F, offset) = _SHIFT_FUNCTIONS_MODEL(_coerce_measure(F), offset)
shift_functions(offset::Real) = F -> shift_functions(F, offset)

"""
    scale_functions(F, c)

Multiply the random function `F` by a constant: `x -> c * f(x)`.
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
    differentiate_functions(F; diff_op)

The distribution of the derivative `f'`, where `f` is a draw from the random function `F`. For
automatic differentiation, use `diff_op = ForwardDiff.derivative`.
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

Draw a distribution `μ ~ population`, and then draw `n` values from it: `x ~ μ^n`. Because they share
`μ`, the values tell you about each other.
"""
exchangeable(population, n::Integer) = _EXCHANGEABLE_MODEL(_coerce_measure(population), n)

###############################################################################
# 5. Probabilistic circuit combinators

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

struct CircuitProduct{L<:AbstractMeasure,R<:AbstractMeasure} <: AbstractMeasure
    left::L
    right::R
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

# A mixture of circuits stays a circuit, so that `simplify_circuit` can factor it
mixture(weights::AbstractVector, components::AbstractVector{<:Union{CircuitProduct,CircuitMixture}}) =
    CircuitMixture(weights, components)
mixture(weights::AbstractVector, components::AbstractVector{<:Union{Model,ModelClosure}}) =
    mixture(weights, [return_measure(_coerce_measure(c)) for c in components])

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

"""
    independent(left, right)

Two independent variables together, as `(; x = left, y = right)`. With [`mixture`](@ref), you can build
trees of these, which are called probabilistic circuits.

```jldoctest
julia> marginal(independent(Beta(2, 2), Normal(0, 1)), :x)
Beta(α = 2, β = 2)
```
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

Factor out the parts that the branches of a [`mixture`](@ref) have in common. If every branch is
`independent(μₖ, ν)` with the same `ν`, the result is `independent(mixture of μₖ, ν)`.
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

function simplify_circuit(m::MeasureBase.SuperpositionMeasure)
    length(m.components) == 1 || return m
    c = only(m.components)
    return c isa MeasureBase.WeightedMeasure && iszero(c.logweight) ? simplify_circuit(c.base) : m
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
# 6. Markov chains

# MeasureTheory's `markov_chain`, with models as the initial measure or as the transition

struct _ModelKernel{M<:Model} <: Function
    model::M
end
(k::_ModelKernel)(x) = return_measure(_eval_kernel_step(k.model, x))
(k::_ModelKernel)(x::MTS.SymTerm) =
    MTS.untraced(() -> _collapse_multi_stage_return(return_measure_sym(_eval_kernel_step(k.model, x))))

_eval_kernel_step(k::Model, x) =
    length(arguments(k)) == 1 ? k(NamedTuple{Tuple(arguments(k))}((x,))) : k(x)

markov_chain(initial::AbstractMeasure, transition::Model, n::Integer) =
    markov_chain(initial, _ModelKernel(transition), n)
markov_chain(initial::ModelClosure, transition, n::Integer) =
    markov_chain(return_measure(initial), transition, n)
markov_chain(initial::ModelClosure, transition::Model, n::Integer) =
    markov_chain(return_measure(initial), transition, n)
markov_chain(initial::ModelClosure, transition::AbstractMeasure, n::Integer) =
    markov_chain(return_measure(initial), transition, n)
markov_chain(initial::Model, transition, n::Integer) =
    markov_chain(_coerce_measure(initial), transition, n)
markov_chain(initial::Model, transition::Model, n::Integer) =
    markov_chain(_coerce_measure(initial), transition, n)
markov_chain(transition::Model, initial::AbstractMeasure, n::Integer) =
    markov_chain(initial, transition, n)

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
export independent, simplify_circuit
