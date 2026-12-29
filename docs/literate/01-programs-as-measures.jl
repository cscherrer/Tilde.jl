# # Programs as Measure Algebra
#
# Most probabilistic programming languages identify a program with a *normalized
# probability density*. Tilde instead compiles each `@model` into an algebraic
# **measure expression** in `MeasureTheory.Symbolic`, where improper measures,
# mass-preserving projections, and singular pushforwards obey exact equations.

using Tilde
import MeasureTheory.Symbolic as MTS
using Random: Xoshiro

# ## 1. Unifying `For` Combinators and Imperative `for` Loops
#
# Whether you write a functional `For(1:n) do i ... end` combinator or an
# imperative `for i in 1:n; y[i] ~ ...; end` loop, Tilde proves loop independence
# and lowers both programs to alpha-identical `IndexedProduct` expressions:

m_combinator = @model (μ, σ, n) begin
    y ~ For(1:n) do i
        Normal(μ[i], σ)
    end
    return y
end

m_imperative = @model (μ, σ, n) begin
    y = zeros(n)
    for i in 1:n
        y[i] ~ Normal(μ[i], σ)
    end
    return y
end

μ_vec = [1.0, -0.5, 2.0, 0.25]
sym_comb = MTS.simplify(return_measure_sym(m_combinator(μ_vec, 1.5, 4)))
sym_loop = MTS.simplify(return_measure_sym(m_imperative(μ_vec, 1.5, 4)))

(MTS.alphaequiv(sym_comb, sym_loop), sym_loop)

# Because the binder `i` is mathematically transparent rather than trapped inside
# an opaque Julia closure, `MeasureTheory.Symbolic` can project onto a finite
# subset of coordinates without materializing unused indices, or collapse an
# `i`-invariant loop directly to a `PowerMeasure` (`Normal(m0, σ)^n`):

proj_13 = marginal_measure(m_imperative(μ_vec, 1.5, 4), :y; indices = (1, 3))

#-

m_iid_loop = @model (m0, σ, n) begin
    y = zeros(n)
    for i in 1:n
        y[i] ~ Normal(m0, σ)
    end
    return y
end

return_measure(m_iid_loop(2.0, 0.5, 100))

# By contrast, when a loop carries stochastic state from `y[i - 1]`, Tilde
# recognizes the sequential dependence and lowers it to a `Scan` trajectory
# rather than an independent product:

m_markov = @model (σ, n) begin
    y = zeros(n)
    y[1] ~ Normal(0.0, σ)
    for i in 2:n
        y[i] ~ Normal(0.8 * y[i - 1], σ)
    end
    return y
end

only(model_semantics(m_markov).trace_measure.factors)

# ## 2. Mass-Preserving Projection & Improper Measures
#
# In a general measure calculus, projecting out an unused coordinate multiplies
# by its total mass: $(\pi_X)_*(\mu \otimes \nu) = \nu(Y)\,\mu$. Naive dead-code
# elimination would silently turn an improper `Lebesgue()` factor into a
# unit-mass distribution. Tilde preserves exact mass:

m_improper = @model begin
    x ~ Normal()
    y ~ Lebesgue()
    return x
end

m_normalized = @model begin
    x ~ Normal()
    y ~ Exponential(1.0)
    return x
end

(
    improper_return = MTS.simplify(return_measure_sym(m_improper())),
    improper_mass = massof(return_measure(m_improper())),
    normalized_return = return_measure(m_normalized()),
    normalized_mass = massof(return_measure(m_normalized())),
)

# When a projected variable depends on an earlier latent `θ` through an
# unnormalized measure $K(\theta)$, eliminating `x` induces a new potential
# $Z(K(\theta))$ on `θ` — the foundational mechanism behind marginal-likelihood
# accumulation:

m_dependent_mass = @model begin
    θ ~ Normal(0.0, 1.0)
    x ~ weightedmeasure(θ, Exponential(1.0))
    return θ
end

ret_θ = return_measure(m_dependent_mass())
(
    symbolic = MTS.simplify(return_measure_sym(m_dependent_mass())),
    logd_at_1_5 = logdensityof(ret_θ, 1.5),
    expected = logdensityof(Normal(0.0, 1.0), 1.5) + 1.5,
)

# ## 3. Variable Sharing `(x, x)` vs Independence `(x, y)`
#
# Returning `(x, x)` pushes a 1D `Normal()` forward onto the diagonal of $\mathbb{R}^2$
# (mutually singular with 2D Lebesgue measure!), whereas drawing `x` and `y`
# independently produces $\mathcal{N}(0,1) \otimes \mathcal{N}(0,1)$:

m_shared = @model begin
    x ~ Normal()
    return (x, x)
end

m_indep = @model begin
    x ~ Normal()
    y ~ Normal()
    return (x, y)
end

s_sym = MTS.simplify(return_measure_sym(m_shared()))
i_sym = MTS.simplify(return_measure_sym(m_indep()))
leb2 = MTS.Product(Lebesgue(), Lebesgue())

(
    shared_term = s_sym,
    indep_term = i_sym,
    shared_singular_wrt_leb2 = MTS.is_mutually_singular(s_sym, leb2),
    indep_singular_wrt_leb2 = MTS.is_mutually_singular(i_sym, leb2),
    sample_shared = rand(Xoshiro(1), return_measure(m_shared())),
    sample_indep = rand(Xoshiro(1), return_measure(m_indep())),
)
