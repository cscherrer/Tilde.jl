# Property-based tests (Supposition.jl): laws that must hold for every model, parameter and data set,
# checked on random and edge-case inputs. The other test files check particular values.
#
# Run a deeper soak with e.g. `TILDE_PROPERTY_EXAMPLES=5000`.
module PropertyTests

using Test
using Supposition
using Supposition: Data
using Tilde
using ForwardDiff
using LinearAlgebra: dot
using Random: Xoshiro
import TransformVariables as TV

const EXAMPLES = parse(Int, get(ENV, "TILDE_PROPERTY_EXAMPLES", "100"))

"Argument list drawn from `gens`"
struct Args <: Data.Possibility{Vector{Any}}
    gens::Vector{Any}
end
Data.produce!(tc::Supposition.TestCase, args::Args) = Any[Data.produce!(tc, g) for g in args.gens]

"""
    check(law, name, gens...; examples = EXAMPLES, broken = false)

Assert that `law(x₁, x₂, ...)` holds for values drawn from `gens`, inside a testset called `name`.
Pass `broken = true` for a known defect: the test then fails once the defect is fixed.

As in MeasureTheory's property tests, the types of `law` and `gens` are hidden from the compiler,
so that Supposition's engine is not recompiled for each property.
"""
function check(@nospecialize(law), name::AbstractString, @nospecialize(gens::Data.Possibility...);
        examples::Int = EXAMPLES, broken::Bool = false)
    args, hidden = Args(Any[gens...]), Ref{Any}(law)
    @testset "$name" begin
        @check max_examples = examples db = false broken = broken function property(x = args)
            hidden[](x...)::Bool
        end
    end
end

###############################################################################
# Generators. `between` and `positive` are uniform on a linear / logarithmic grid, and shrink toward `lo`.

const GRID = 2^20
between(lo, hi) = map(i -> lo + (hi - lo) * (i / GRID), Data.Integers(0, GRID))
positive(lo, hi) = map(i -> exp(log(lo) + (log(hi) - log(lo)) * (i / GRID)), Data.Integers(0, GRID))
vectors(g, lo, hi = lo) = Data.Vectors(g; min_size = lo, max_size = hi)
matrices(g, ns, ps) = Data.bind(ns) do n
    Data.bind(p -> map(v -> reshape(v, n, p), vectors(g, n * p)), ps)
end

const location = between(-5.0, 5.0)
const scale = positive(0.1, 10.0)
const probability = between(0.01, 0.99)
const seed = Data.Integers(0, 2^30)
const data = vectors(location, 0, 12)
# Arbitrary IEEE floats, with the classic boundaries drawn often
const any_real =
    Data.Floats{Float64}(; infs = true, nans = true) |
    Data.SampledFrom([0.0, -0.0, 1.0, nextfloat(0.0), floatmin(), floatmax(), -floatmax(), Inf, -Inf, NaN])

approx(a, b; rtol = 1e-9, atol = 1e-9) = a == b || isapprox(a, b; rtol, atol)
throws_argument_error(f) =
    try
        f()
        false
    catch e
        e isa ArgumentError || rethrow()
        true
    end

###############################################################################
# Models. The first three are one model, written in the three ways Tilde offers.

const normal_loop = @model n begin
    μ ~ Normal(0.0, 3.0)
    σ ~ Exponential(1.0)
    for i in 1:n
        y[i] ~ Normal(μ, σ)
    end
end
const normal_for = @model n begin
    μ ~ Normal(0.0, 3.0)
    σ ~ Exponential(1.0)
    y ~ For(i -> Normal(μ, σ), 1:n)
end
const normal_power = @model n begin
    μ ~ Normal(0.0, 3.0)
    σ ~ Exponential(1.0)
    y ~ Normal(μ, σ)^n
end
const SPELLINGS = ("for loop" => normal_loop, "For" => normal_for, "power" => normal_power)

const gamma_power = @model n begin
    a ~ Exponential(1.0)
    b ~ Exponential(1.0)
    y ~ Gamma(k = a, λ = b)^n
end
const poisson_exposure = @model t begin
    λ ~ Exponential(1.0)
    for i in eachindex(t)
        y[i] ~ Poisson(t[i] * λ)
    end
end
const regression = @model X begin
    β ~ Normal(0.0, 5.0)^size(X, 2)
    σ ~ Exponential(1.0)
    for i in axes(X, 1)
        y[i] ~ Normal(dot(view(X, i, :), β), σ)
    end
end
const grouped = @model (G, group) begin
    θ ~ Normal(0.0, 2.0)^G
    σ ~ Exponential(1.0)
    for i in eachindex(group)
        y[i] ~ Normal(θ[group[i]], σ)
    end
end
const ar1 = @model n begin
    ρ ~ Uniform(-1.0, 1.0)
    σ ~ Exponential(1.0)
    y = zeros(n)
    y[1] ~ Normal(0.0, σ)
    for t in 2:n
        y[t] ~ Normal(ρ * y[t-1], σ)
    end
end
# The same, without allocating `y`
const ar1_bare = @model n begin
    ρ ~ Uniform(-1.0, 1.0)
    σ ~ Exponential(1.0)
    y[1] ~ Normal(0.0, σ)
    for t in 2:n
        y[t] ~ Normal(ρ * y[t-1], σ)
    end
end
const latent_pairs = @model n begin
    σ ~ Exponential(1.0)
    for i in 1:n
        x[i] ~ Normal(0.0, σ)
        y[i] ~ Normal(x[i], 1.0)
    end
end
const beta_binomial = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
end
const normal_normal = @model (m, s, τ) begin
    μ ~ Normal(m, s)
    y ~ Normal(μ, τ)
    return y
end
const mixed_support = @model begin
    p ~ Uniform()
    σ ~ Exponential(1.0)
    x ~ Normal(0.0, σ)
    k ~ Bernoulli(p)
end
const confounded = @model (a, b) begin
    u ~ Normal(0.0, 1.0)
    x ~ Normal(a * u, 1.0)
    y ~ Normal(b * x + u, 1.0)
    return y
end
const hmm = @model (init, step, n) begin
    x ~ markov_chain(init, step, n)
    y ~ For(t -> Normal(x[t], 0.4), 1:n)
    return (; x, y)
end

normal_reference(μ, σ, y) =
    logdensityof(Normal(0.0, 3.0), μ) + logdensityof(Exponential(1.0), σ) +
    sum(v -> logdensityof(Normal(μ, σ), v), y; init = 0.0)

function beta_binomial_law(a, b, n, k, p)
    post = beta_binomial(a, b, n) | (; k)
    updated = marginal(post, :p)
    updated isa Beta || return false
    (; α, β) = MeasureBase.paramsof(updated)
    # Count failures exactly. Adding n to b first can round away part of b,
    # so allow roundoff in that shape while checking the evidence separately.
    return α == a + k && isapprox(β, b + (n - k); rtol = 1e-12) &&
        approx(logdensityof(post, (; p)), log_evidence(post) + logdensityof(updated, p))
end

###############################################################################

@testset "Property tests" begin
    @testset "Densities" begin
        @testset "$name" for (name, m) in SPELLINGS
            check("the density is the sum over sites", location, scale, data) do μ, σ, y
                approx(logdensityof(m(length(y)), (; μ, σ, y)), normal_reference(μ, σ, y))
            end
            check("conditioning on data is the joint density at the data", location, scale, data) do μ, σ, y
                mc = m(length(y))
                logdensityof(mc | (; y), (; μ, σ)) == logdensityof(mc, (; μ, σ, y))
            end
            check("data of the wrong length is an error", Data.Integers(0, 12), data) do n, y
                n == length(y) || throws_argument_error(() -> logdensityof(m(n) | (; y), (μ = 0.3, σ = 1.0)))
            end
            check("a scale outside the support is -Inf", location, scale, data) do μ, σ, y
                logdensityof(m(length(y)) | (; y), (; μ, σ = -σ)) == -Inf
            end
        end
        check("allocating an array makes no difference", between(-0.99, 0.99), scale, vectors(location, 1, 12)) do ρ, σ, y
            logdensityof(ar1(length(y)), (; ρ, σ, y)) == logdensityof(ar1_bare(length(y)), (; ρ, σ, y))
        end
        check("any floats at all: -Inf outside the support, never NaN, never an error",
            any_real, any_real, any_real, Data.Booleans()) do p, σ, x, k
            θ = (; p, σ, x, k)
            ℓ = logdensityof(mixed_support(), θ)
            insupportof(mixed_support(), θ) ? !isnan(ℓ) : ℓ == -Inf
        end
    end

    @testset "Sampling and transforms" begin
        check("draws are in the support, with finite density", seed) do s
            θ = rand(Xoshiro(s), mixed_support())
            insupportof(mixed_support(), θ) && isfinite(logdensityof(mixed_support(), θ))
        end
        check("the same seed gives the same draw", seed, Data.Integers(0, 6)) do s, n
            rand(Xoshiro(s), normal_for(n)) == rand(Xoshiro(s), normal_for(n))
        end
        @testset "$name" for (name, m) in SPELLINGS
            check("`as` maps onto the support, and inverts", vectors(location, 2), data) do u, y
                post = m(length(y)) | (; y)
                t = as(post)
                θ = TV.transform(t, u)
                insupportof(post, θ) && approx(TV.inverse(t, θ), u; rtol = 1e-7, atol = 1e-7)
            end
        end
    end

    @testset "compile_logdensity agrees with logdensityof" begin
        agrees(post, θ; kwargs...) = approx(compile_logdensity(post)(θ), logdensityof(post, θ); kwargs...)

        @testset "Normal, $name" for (name, m) in SPELLINGS
            check("values", location, scale, data) do μ, σ, y
                agrees(m(length(y)) | (; y), (; μ, σ))
            end
            check("a scale outside the support", location, scale, data) do μ, σ, y
                compile_logdensity(m(length(y)) | (; y))((; μ, σ = -σ)) == -Inf
            end
            check("gradients", location, scale, data) do μ, σ, y
                post = m(length(y)) | (; y)
                cld = compile_logdensity(post)
                approx(ForwardDiff.gradient(v -> cld((μ = v[1], σ = v[2])), [μ, σ]),
                    ForwardDiff.gradient(v -> logdensityof(post, (μ = v[1], σ = v[2])), [μ, σ]); rtol = 1e-8)
            end
            check("recondition is a fresh compile", location, scale, vectors(Data.Vectors(location; min_size = 5, max_size = 5), 2)) do μ, σ, ys
                θ = (; μ, σ)
                cld = recondition(compile_logdensity(m(5) | (; y = ys[1])), (; y = ys[2]))
                approx(cld(θ), compile_logdensity(m(5) | (; y = ys[2]))(θ))
            end
        end
        check("Gamma, with any sign of data", scale, scale, vectors(between(-1.0, 20.0), 0, 8)) do a, b, y
            agrees(gamma_power(length(y)) | (; y), (; a, b))
        end
        check("Poisson with exposures", scale, vectors(scale, 5), vectors(Data.Integers(0, 30), 5)) do λ, t, y
            agrees(poisson_exposure(t) | (; y), (; λ))
        end
        # Includes rank-deficient `X`, and more columns than rows
        check("regression", matrices(location, Data.Integers(1, 6), Data.Integers(1, 4)), scale, seed) do X, σ, s
            rng = Xoshiro(s)
            agrees(regression(X) | (; y = randn(rng, size(X, 1))), (; β = randn(rng, size(X, 2)), σ); rtol = 1e-8)
        end
        check("grouped means, with empty groups", vectors(Data.Integers(1, 4), 1, 12), vectors(location, 4), scale, seed) do group, θ, σ, s
            agrees(grouped((G = 4, group = group)) | (; y = randn(Xoshiro(s), length(group))), (; θ, σ))
        end
        check("AR(1)", between(-0.99, 0.99), scale, vectors(location, 1, 12)) do ρ, σ, y
            agrees(ar1(length(y)) | (; y), (; ρ, σ)) && agrees(ar1_bare(length(y)) | (; y), (; ρ, σ))
        end
        check("a latent value for each datum", scale, vectors(Data.Vectors(location; min_size = 5, max_size = 5), 2)) do σ, xy
            agrees(latent_pairs(5) | (; y = xy[2]), (; σ, x = xy[1]))
        end
    end

    @testset "Bayes' rule" begin
        # A single success leaves the failure shape unchanged.
        @test beta_binomial_law(nextfloat(0.1), nextfloat(0.1), 1, 1, 0.01)
        check("Beta-Binomial posterior and evidence", scale, scale, Data.Integers(1, 30), seed, probability) do a, b, n, s, p
            beta_binomial_law(a, b, n, rand(Xoshiro(s), 0:n), p)
        end
        check("Normal-Normal: joint = evidence × posterior", location, scale, scale, location, location) do m, s, τ, y, μ
            post = normal_normal(m, s, τ) | (; y)
            approx(log_evidence(post), logdensityof(Normal(m, hypot(s, τ)), y); rtol = 1e-8, atol = 1e-8) &&
                approx(logdensityof(post, (; μ)), log_evidence(post) + logdensityof(marginal(post, :μ), μ); rtol = 1e-8, atol = 1e-8)
        end
        check("updating one datum at a time, in any order, is the batch update", scale, scale,
            vectors(Data.Booleans(), 0, 12)) do a, b, bits
            update = bayesian_update(p -> Bernoulli(p))
            post(xs) = MeasureBase.paramsof(foldl(update, xs; init = Beta(a, b)))
            k, n = count(bits), length(bits)
            all(xs -> approx(collect(post(xs)), [a + k, b + (n - k)]), (bits, reverse(bits)))
        end
        check("hidden Markov evidence is the sum over paths", vectors(probability, 3), vectors(between(0.0, 3.0), 3)) do (q, p1, p2), y
            w, P = [q, 1 - q], [p1 1-p1; p2 1-p2]
            step = i -> i == 1 ? Categorical([p1, 1 - p1]) : Categorical([p2, 1 - p2])
            paths = [log(w[a]) + log(P[a, b]) + log(P[b, c]) +
                     sum(logdensityof(Normal(x, 0.4), v) for (x, v) in zip((a, b, c), y)) for a in 1:2, b in 1:2, c in 1:2]
            top = maximum(paths)
            approx(log_evidence(hmm(Categorical(w), step, 3) | (; y)), top + log(sum(exp, paths .- top)); rtol = 1e-8, atol = 1e-8)
        end
    end

    @testset "Closure under composition" begin
        check("combinators treat a model as its return measure", location, scale, scale, probability, location) do m, s, τ, w, x
            c, d = normal_normal(m, s, τ), Normal(m, hypot(s, τ))
            other = Normal(1.0, 2.0)
            same(a, b) = approx(logdensityof(a, x), logdensityof(b, x); rtol = 1e-8, atol = 1e-8)
            same(return_measure(c), d) &&
                same(contaminate(c, other, w), contaminate(d, other, w)) &&
                same(zero_inflate(c, w), zero_inflate(d, w)) &&
                same(mixture([w, 1 - w], [c, c]), d) &&
                same(censor(c, -2.0, 2.0), censor(d, -2.0, 2.0))
        end
        check("intervening on x cuts the arrow from u; conditioning does not", location, location, location) do a, b, x
            done = MeasureBase.paramsof(return_measure(intervene(confounded; x)(a, b)))
            seen = MeasureBase.paramsof(return_measure(confounded(a, b) | (; x)))
            # u | x ~ Normal(a x / (1 + a²), 1 / √(1 + a²))
            approx(done.μ, b * x) && approx(done.σ, sqrt(2.0)) &&
                approx(seen.μ, b * x + a * x / (1 + a^2)) && approx(seen.σ, sqrt(1 + 1 / (1 + a^2)))
        end
        check("kernel composition is associative, and inversion reverses it", location, scale, scale, scale, location) do m, s, τ₁, τ₂, y
            source, K, L = Normal(m, s), x -> Normal(x, τ₁), x -> Normal(x, τ₂)
            params(d) = collect(MeasureBase.paramsof(d))
            whole = push_kernel(source, compose_kernels(K, L))
            steps = push_kernel(push_kernel(source, K), L)
            direct = invert(compose_kernels(K, L), source)(y)
            reverse = compose_kernels(invert(L, push_kernel(source, K)), invert(K, source))(y)
            approx(params(whole), params(steps)) && approx(params(direct), params(reverse); rtol = 1e-7, atol = 1e-7)
        end
    end
end

end # module
