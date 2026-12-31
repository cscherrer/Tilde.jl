using Test
using Tilde
using ForwardDiff
using LinearAlgebra: cholesky, Diagonal, logdet, normalize, Symmetric
using Random: Xoshiro

_test_allocs(f, x) = @allocated f(x)

const _TEST_ONE_FLIP = @model population begin
    μ ~ population
    z ~ μ
    return z
end

_test_coins = @model begin
    p ~ Beta(2, 3)
    return Bernoulli(p)
end
const _TEST_LITERAL_POWER = @model begin
    coin ~ _test_coins()
    x ~ coin^12
    return sum(x)
end

# Measures that hold their parameter inside an object, where symbolic algebra can't see it
struct _TestOwnNormal{T} <: MeasureBase.AbstractMeasure
    μ::T
end
MeasureBase.basemeasure(::_TestOwnNormal) = Lebesgue()
MeasureBase.logdensity_def(d::_TestOwnNormal, x::Real) = logdensityof(Normal(d.μ, 5.0), x)
MeasureBase.insupportof(::_TestOwnNormal, ::Real) = true
_test_rounded(w) = Normal(w, 5.0) |> round_to(1)
_test_censored(w) = Normal(w, 5.0) |> censor(0.0, 100.0)
_test_missing(w) = Normal(w, 5.0) |> missing_at_random(0.1)
_test_shifted(w) = For(i -> _TestOwnNormal(w + i), 1:2)

# The same submodel, named in three ways
const _TEST_PARTIAL_LINE = @model x begin
    α ~ Normal(0.0, 1.0)
    y ~ For(xi -> Normal(α + xi, 0.5), x)
    return y
end
_test_partial_line = _TEST_PARTIAL_LINE
const _TEST_PARTIAL_CONST = @model x begin
    shift ~ Normal(0.0, 0.001)
    part ~ _TEST_PARTIAL_LINE(x .+ shift)
    return part
end
const _TEST_PARTIAL_GLOBAL = @model x begin
    shift ~ Normal(0.0, 0.001)
    part ~ _test_partial_line(x .+ shift)
    return part
end
const _TEST_PARTIAL_PASSED = @model (x, sub) begin
    shift ~ Normal(0.0, 0.001)
    part ~ sub(x .+ shift)
    return part
end
const _TEST_PARTIAL_ONLY = @model x begin
    part ~ _test_partial_line(x)
end

const _TEST_FRESH_S = @model (population, n) begin
    x ~ For(1:n) do i
        _TEST_ONE_FLIP(population)
    end
    return sum(x)
end

const _TEST_SCHOOL_POP = @model μ_d begin
    μ_s ~ Normal(μ_d, 0.5)
    return Normal(μ_s, 0.2)
end

const _TEST_DIST_POP = @model begin
    μ_d ~ Normal(0.0, 1.0)
    return return_measure(exchangeable(_TEST_SCHOOL_POP(μ_d), 6))
end

const _TEST_NOISE15 = @model (μ, σ) begin
    y ~ Normal(μ, σ)
    return y
end

const _TEST_MEAS15 = @model (sensor, value) begin
    y ~ sensor(value)
    return y
end

const _TEST_LINE15 = @model begin
    α ~ Normal()
    β ~ Normal()
    return x -> α + β * x
end

const _TEST_OBS15 = @model (f, sensor, x) begin
    y ~ For(x) do xi
        _TEST_MEAS15(sensor = sensor, value = f(xi))
    end
    return y
end

const _TEST_REG15 = @model (functions, x) begin
    f ~ functions
    σ ~ Exponential()
    sensor = μ -> _TEST_NOISE15(; μ, σ)
    y ~ _TEST_OBS15(; f, sensor, x)
    return y
end

@testset "Closure under composition (Examples 1–20)" begin
    @testset "1. Higher-order observe & recursive self-application" begin
        m1 = observe(prior = Normal(0.0, 1.0), sensor = x -> Normal(x, 0.1))
        @test isapprox(MeasureBase.paramsof(return_measure(m1)).σ, sqrt(1.01); rtol = 1e-13)

        mix_prior = mixture([0.3, 0.7], [Normal(-1.0, 0.5), Normal(2.0, 0.5)])
        m_mix = observe(prior = mix_prior, sensor = x -> Normal(x, 0.2))
        @test predict(Xoshiro(1), m_mix) isa Float64

        m_self = observe(
            prior = observe(
                prior = Normal(0.0, 1.0),
                sensor = x -> Normal(x, 0.1),
            ),
            sensor = x -> Normal(x, 0.2),
        )
        rm = return_measure(m_self)
        @test rm isa Normal
        @test isapprox(MeasureBase.paramsof(rm).μ, 0.0; atol = 1e-14)
        @test isapprox(MeasureBase.paramsof(rm).σ, sqrt(1.0 + 0.1^2 + 0.2^2); rtol = 1e-13)

        # Joint distribution of intermediate and final observations
        jm = marginal(m_self, (:x, :y), :y)
        @test jm isa MvNormal
        @test isapprox(Matrix(MeasureBase.paramsof(jm).Σ), [1.01 1.01; 1.01 1.05]; rtol = 1e-12)

        # Posteriors over original latent (:x, :x) and first sensor reading (:x, :y)
        y_val = 0.9
        post = m_self | (y = y_val,)
        p_x0 = marginal(post, (:x, :x))
        p_x1 = marginal(post, (:x, :y))
        p_joint_post = marginal(post, (:x, :x), (:x, :y))
        @test p_joint_post isa MvNormal
        @test isapprox(MeasureBase.paramsof(p_x0).μ, y_val * (1.0 / 1.05); rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(p_x0).σ, sqrt(1.0 - 1.0 / 1.05); rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(p_x1).μ, y_val * (1.01 / 1.05); rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(p_x1).σ, sqrt(1.01 - 1.01^2 / 1.05); rtol = 1e-12)
        @test isapprox(log_evidence(post), logdensityof(Normal(0.0, sqrt(1.05)), y_val); rtol = 1e-12)
    end

    @testset "MeasureTheory's combinators accept models" begin
        # `m(μ)` returns y ~ Normal(μ, √2)
        m = @model μ begin
            z ~ Normal(μ, 1.0)
            y ~ Normal(z, 1.0)
            return y
        end
        m0 = @model begin
            z ~ Normal(0.3, 1.0)
            y ~ Normal(z, 1.0)
            return y
        end
        d = Normal(0.3, sqrt(2.0))
        o = Normal(2.0, 1.0)
        ld(μ) = logdensityof(μ, 0.7)
        for c in (m(0.3), m0)
            @test ld(contaminate(c, o, 0.6)) ≈ ld(contaminate(d, o, 0.6))
            @test ld(contaminate(o, c, 0.6)) ≈ ld(contaminate(o, d, 0.6))
            @test ld(contaminate(c, c, 0.6)) ≈ ld(d)
            @test ld(o |> contaminate(c, 0.6)) ≈ ld(contaminate(o, d, 0.6))
            @test ld(zero_inflate(c, 0.2)) ≈ ld(zero_inflate(d, 0.2))
            @test ld(missing_at_random(c, 0.2)) ≈ ld(missing_at_random(d, 0.2))
            @test ld(censor(c, -1.0, 1.0)) ≈ ld(censor(d, -1.0, 1.0))
            @test ld(truncated(c, -1.0, 1.0)) ≈ ld(truncated(d, -1.0, 1.0))
            @test ld(mixture([0.4, 0.6], [c, c])) ≈ ld(d)
            @test logdensityof(markov_chain(c, x -> Normal(x, 1.0), 2), [0.2, 0.5]) ≈
                  logdensityof(d, 0.2) + logdensityof(Normal(0.2, 1.0), 0.5)
        end
        # A model as the transition: x[t] ~ Normal(x[t-1], √2)
        steps = markov_chain(Normal(), m, 3)
        @test logdensityof(steps, [0.2, 0.5, 0.1]) ≈
              logdensityof(Normal(), 0.2) + logdensityof(Normal(0.2, sqrt(2.0)), 0.5) + logdensityof(Normal(0.5, sqrt(2.0)), 0.1)
        @test rand(Xoshiro(1), steps) isa Vector{Float64}
        # ... which keeps its closed form
        ssm = @model (step, n) begin
            x ~ markov_chain(Normal(), step, n)
            y ~ For(t -> Normal(x[t], 0.4), 1:n)
            return (; x, y)
        end
        ys = [0.2, 0.5, 0.1]
        @test log_evidence(ssm(m, 3) | (; y = ys)) ≈ log_evidence(ssm(x -> Normal(x, sqrt(2.0)), 3) | (; y = ys))
    end

    @testset "Functions that branch on a latent value" begin
        pri = Categorical([0.25, 0.75])
        k = i -> i == 1 ? Normal(-1.0, 0.5) : Normal(2.0, 0.5)
        y = -0.8
        m = @model (pri, k) begin
            i ~ pri
            y ~ k(i)
            return y
        end
        # Tilde can't sum out `i` here yet. It must say so, and not use one branch for every `i`.
        @test_throws ArgumentError logdensityof(return_measure(m(pri, k)), y)
        @test_throws ArgumentError logdensityof(push_kernel(pri, k), y)
        @test log_evidence(m(pri, k) | (; y)) isa MeasureBase.AbstractUnknownMass
        @test logdensityof(m(pri, k), (i = 1, y = y)) ≈ log(0.25) + logdensityof(k(1), y)

        # The same function as the transition of a chain
        P = [0.8 0.2; 0.3 0.7]
        tr = i -> i == 1 ? Categorical([0.8, 0.2]) : Categorical([0.3, 0.7])
        hmm = @model (tr, n) begin
            x ~ markov_chain(Categorical([0.5, 0.5]), tr, n)
            y ~ For(t -> Normal(x[t], 0.4), 1:n)
            return (; x, y)
        end
        ys = [0.9, 2.1, 1.8]
        mass = sum(
            0.5 * P[a, b] * P[b, c] * exp(sum(logdensityof(Normal(s, 0.4), v) for (s, v) in zip((a, b, c), ys)))
            for a in 1:2, b in 1:2, c in 1:2
        )
        @test log_evidence(hmm(tr, 3) | (; y = ys)) ≈ log(mass)
    end

    @testset "round_to and quantize compose with censor" begin
        # The atoms of each composition carry all of the mass
        r = censor(round_to(Normal(0.2, 1.0), 0.5), -1.0, 1.0)
        @test sum(exp(logdensityof(r, x)) for x in -1.0:0.5:1.0) ≈ 1
        q = censor(quantize(Normal(0.2, 1.0), [-2.0, 0.0, 2.0]), -1.0, 1.5)
        @test sum(exp(logdensityof(q, x)) for x in (-1.0, 1.0, 1.5)) ≈ 1
        rc = round_to(censor(Normal(0.2, 1.0), -1.0, 1.0), 0.5)
        @test sum(exp(logdensityof(rc, x)) for x in -1.0:0.5:1.0) ≈ 1
    end

    @testset "2. Distribution decorators, non-commutativity, censor vs truncated" begin
        c_norm = return_measure(contaminate(Normal(0.0, 1.0), Normal(0.0, 10.0), 0.05))
        @test logdensityof(c_norm, 0.5) ≈
              log(0.95 * exp(logdensityof(Normal(0.0, 1.0), 0.5)) + 0.05 * exp(logdensityof(Normal(0.0, 10.0), 0.5)))

        zi_pois = zero_inflate(Poisson(3.0), 0.2)
        @test count(==(0), [predict(Xoshiro(i), zi_pois) for i in 1:400]) > 80

        an = return_measure(add_noise(Normal(1.0, 2.0), Normal(-0.5, 3.0)))
        @test an isa Normal
        @test isapprox(MeasureBase.paramsof(an).μ, 0.5; rtol = 1e-13)
        @test isapprox(MeasureBase.paramsof(an).σ, sqrt(13.0); rtol = 1e-13)

        qz = quantize(Normal(0.0, 2.0), [-2.0, 0.0, 2.0])
        q_draws = rand(Xoshiro(3), qz, 100)
        @test issubset(Set(q_draws), Set([-2.0, -1.0, 1.0, 2.0]))

        # Pipeline composition producing continuous/quantized/atomic/missing outcomes
        sensor =
            Normal(50.0, 25.0) |>
            contaminate(Normal(50.0, 150.0), 0.1) |>
            round_to(0.1) |>
            censor(0.0, 100.0) |>
            missing_at_random(0.08)
        draws = rand(Xoshiro(42), sensor^1000)
        @test any(ismissing, draws)
        nonmiss = Float64[v for v in draws if !ismissing(v)]
        @test all(v -> 0.0 <= v <= 100.0, nonmiss)
        @test any(v -> v == 0.0 || v == 100.0, nonmiss)

        mar_n = missing_at_random(Normal(0.0, 1.0), 0.15)
        @test massof(mar_n) == 1.0
        @test logdensityof(mar_n, missing) ≈ log(0.15)
        @test logdensityof(mar_n, 0.4) ≈ log(0.85) + logdensityof(Normal(0.0, 1.0), 0.4)

        # Non-commutativity of round_to and censor
        d1 = censor(round_to(Dirac(0.55), 1), 0, 10)
        d2 = round_to(censor(Dirac(0.55), 0.6, 9.4), 1)
        # At x = 0.45: round_to(1) -> 0, censor(0,10) -> 0; censor(0.6, 9.4) -> 0.6, round_to(1) -> 1!
        @test rand(censor(round_to(Dirac(0.45), 1), 0, 10)) == 0
        @test rand(round_to(censor(Dirac(0.45), 0.6, 9.4), 1)) == 1

        # Censoring vs Truncation
        tr_n = truncated(Normal(0.0, 1.0), -1.0, 1.0)
        @test massof(tr_n) == 1.0
        @test logdensityof(tr_n, 2.0) == -Inf
        @test logdensityof(tr_n, 0.0) > logdensityof(Normal(0.0, 1.0), 0.0)
        cs_n = censor(Normal(0.0, 1.0), -1.0, 1.0)
        @test any(x -> abs(x) == 1.0, rand(Xoshiro(5), cs_n^200))
        @test !any(x -> abs(x) == 1.0, rand(Xoshiro(5), tr_n^200))
    end

    @testset "3 & 4. Errors-in-variables & parameterize with Dirac collapse" begin
        reg = @model (x, α, β, σ) begin
            y ~ For(x) do xi
                Normal(α + β * xi, σ)
            end
            return y
        end

        eiv = errors_in_variables(
            xprior = Normal(0.0, 1.0)^4,
            measurement = x -> For(x) do xi
                Normal(xi, 0.2)
            end,
            response = x -> reg(x = x, α = 0.5, β = 1.5, σ = 0.3),
        )
        obs_eiv = predict(Xoshiro(9), eiv)
        post_eiv = eiv | (xobs = obs_eiv.xobs, y = obs_eiv.y)
        @test isfinite(logdensityof(post_eiv, (x = zeros(4),)))

        # `parameterize`: independent, hierarchical, and Dirac collapse
        p_fam = @model (m0, s0) begin
            α ~ Normal(m0, s0)
            β ~ Normal(m0, s0)
            σ ~ Exponential(1.0)
            return (; α, β, σ)
        end
        hyper = @model begin
            m0 ~ Normal(0.0, 1.0)
            s0 ~ Exponential(1.0)
            return (; m0, s0)
        end
        hier_prior = parameterize(p_fam, hyper)
        hier_reg = parameterize(reg, hier_prior)
        xs = [-1.0, 0.0, 1.0, 2.0]
        @test length(predict(Xoshiro(11), hier_reg(xs))) == 4

        dirac_reg = parameterize(reg, Dirac((α = 1.0, β = 2.0, σ = 0.5)))
        y_vec = [0.9, 1.1, 2.8, 5.1]
        @test logdensityof(return_measure(dirac_reg(xs)), y_vec) ≈
              logdensityof(return_measure(reg(xs, 1.0, 2.0, 0.5)), y_vec)
    end

    @testset "5 & 6. Random functions, marginal(..., :f), and function algebra" begin
        rline = @model begin
            α ~ Normal(0.0, 2.0)
            β ~ Normal(0.0, 2.0)
            return x -> α + β * x
        end
        rquad = @model begin
            a ~ Normal(0.0, 1.0)
            b ~ Normal(0.0, 1.0)
            c ~ Normal(0.0, 1.0)
            return x -> a + b * x + c * x^2
        end
        nobs = @model (functions, x, σ) begin
            f ~ functions
            y ~ For(x) do xi
                Normal(f(xi), σ)
            end
            return y
        end

        xs = collect(range(-1.5, 1.5; length = 25))
        ys = 2.0 .- 0.5 .* xs
        prior_fns = marginal(nobs(functions = rline(), x = xs, σ = 0.05), :f)
        @test isfinite(rand(Xoshiro(11), prior_fns)(1.0))
        post_fns = marginal(nobs(functions = rline(), x = xs, σ = 0.05) | (y = ys,), :f)
        f_samples = rand(Xoshiro(12), post_fns, 150)
        mean_pred = sum(f(2.0) for f in f_samples) / length(f_samples)
        @test isapprox(mean_pred, 1.0; atol = 0.06)

        # Feed posterior functions measure downstream
        fut = nobs(functions = post_fns, x = [2.0, 3.0], σ = 0.05)
        fut_y = predict(Xoshiro(13), fut)
        @test isapprox(fut_y[1], 1.0; atol = 0.25)

        # Algebraic combinators on random functions
        f_sum = predict(Xoshiro(14), add_functions(rline(), rquad()))
        f_prod = predict(Xoshiro(14), multiply_functions(rline(), rquad()))
        f_comp = predict(Xoshiro(14), compose_functions(rline(), shift_functions(rquad(), 0.5)))
        f_scaled = predict(Xoshiro(14), scale_functions(rline(), 3.0))
        f_deriv = predict(Xoshiro(14), differentiate_functions(rline(); diff_op = ForwardDiff.derivative))
        @test f_sum(1.2) isa Float64
        @test f_prod(1.2) isa Float64
        @test f_comp(1.2) isa Float64
        @test f_scaled(1.2) isa Float64
        @test isapprox(f_deriv(0.0), f_deriv(4.0); rtol = 1e-12)
    end

    @testset "7, 8 & 9. Models returning measures, sharing vs resampling, multilevel exchangeable" begin
        rcoin = @model (a, b) begin
            p ~ Beta(a, b)
            return Bernoulli(p)
        end
        c_draw = rand(Xoshiro(15), return_measure(rcoin(2.0, 3.0)))
        @test c_draw isa Bernoulli

        shared_s = @model (population, n) begin
            μ ~ population
            x ~ μ^n
            return sum(x)
        end
        fresh_s = _TEST_FRESH_S

        @test return_measure(shared_s(rcoin(2.0, 3.0), 15)) == BetaBinomial(15, 2.0, 3.0)
        @test return_measure(fresh_s(rcoin(2.0, 3.0), 15)) == Binomial(15, 0.4)

        # Multilevel exchangeability via repeated `exchangeable`
        districts = exchangeable(_TEST_DIST_POP(), 3)
        hier_draw = predict(Xoshiro(16), districts)
        @test length(hier_draw) == 3
        @test all(g -> length(g) == 6, hier_draw)
    end

    @testset "10–14. Model transformations: predictive, prior, foldl, decisions, invert, intervene" begin
        # 10. predictive + prior + compose_models + distinction from conditioning
        m_lin = @model x begin
            α ~ Normal(0.0, 1.0)
            β ~ Normal(0.0, 1.0)
            σ ~ Exponential(1.0)
            y ~ For(x) do xi
                Normal(α + β * xi, σ)
            end
            return y
        end
        sim = predictive(m_lin, :α, :β, :σ)
        pri = prior(m_lin, :α, :β, :σ)
        @test isempty(arguments(pri))
        @test arguments(sim) == [:x, :α, :β, :σ]
        recomb = compose_models(pri, sim)
        xs = [0.0, 1.0, 2.0]
        ys = [0.5, 1.5, 2.5]
        @test logdensityof(recomb(xs) | (y = ys,), (θ = (α = 0.5, β = 1.0, σ = 0.4),)) ≈
              logdensityof(m_lin(xs) | (y = ys,), (α = 0.5, β = 1.0, σ = 0.4))

        # 11. foldl & accumulate sequential Bayesian updating
        obs_bits = [true, false, true, true, true]
        traj = accumulate(bayesian_update(p -> Bernoulli(p)), obs_bits; init = Beta(2.0, 3.0))
        @test length(traj) == 5
        @test traj[end] == Beta(6.0, 4.0)
        unnorm_seq = foldl(bayesian_update(p -> Bernoulli(p); normalize = false), obs_bits; init = Beta(2.0, 3.0))
        p_norm, ev_mass = normalize_and_mass(unnorm_seq)
        @test p_norm == Beta(6.0, 4.0)
        @test ev_mass ≈ exp(logdensityof(BetaBinomial(5, 2.0, 3.0), 4)) / binomial(5, 4)

        # 12. Decision composition
        inv_model = @model (demand, stock) begin
            d ~ demand
            sold = min(stock, d)
            waste = stock - sold
            return 10 * sold - 3 * stock - waste
        end
        prof = return_measure(inv_model(demand = BetaBinomial(50, 4.0, 6.0), stock = 20))
        @test isfinite(expectation(identity, prof))
        @test 0.0 <= prob_of(<(0), prof) <= 1.0
        @test quantile_of(prof, 0.05) <= expectation(identity, prof) <= quantile_of(prof, 0.95)

        # 13. Bayesian channel inversion & reverse composition law `(KL)†_μ == L†_{μK} ∘ K†_μ`
        src = Normal(0.5, 1.2)
        K_ch = x -> Normal(x, 0.35)
        L_ch = y -> Normal(y, 0.65)
        d_dir = invert(compose_kernels(K_ch, L_ch), src)(1.8)
        d_fac = compose_kernels(invert(L_ch, push_kernel(src, K_ch)), invert(K_ch, src))(1.8)
        @test isapprox(MeasureBase.paramsof(d_dir).μ, MeasureBase.paramsof(d_fac).μ; rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(d_dir).σ, MeasureBase.paramsof(d_fac).σ; rtol = 1e-12)

        # Prior dependence of stochastic inversion
        d_other_prior = invert(K_ch, Normal(5.0, 0.2))(1.8)
        @test MeasureBase.paramsof(d_other_prior).μ != MeasureBase.paramsof(invert(K_ch, src)(1.8)).μ

        # 14. condition vs causal intervene
        m_causal = @model begin
            u ~ Normal(0.0, 1.0)
            x ~ Normal(u, 1.0)
            y ~ Normal(2 * x + u, 1.0)
            return y
        end
        d_cond = return_measure(m_causal() | (x = 2.0,))
        d_do = return_measure(intervene(m_causal; x = 2.0)())
        @test isapprox(MeasureBase.paramsof(d_cond).μ, 5.0; rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(d_cond).σ, sqrt(1.5); rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(d_do).μ, 4.0; rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(d_do).σ, sqrt(2.0); rtol = 1e-12)

        # Policy intervention
        pol = @model u begin
            a ~ Normal(-0.5 * u, 0.5)
            return a
        end
        d_pol = return_measure(intervene(m_causal; x = pol)())
        # x = -0.5 u + 0.5 ε₁ => y = 2(-0.5 u + 0.5 ε₁) + u + ε₂ = ε₁ + ε₂ ~ N(0, sqrt(2))!
        @test isapprox(MeasureBase.paramsof(d_pol).μ, 0.0; atol = 1e-12)
        @test isapprox(MeasureBase.paramsof(d_pol).σ, sqrt(2.0); rtol = 1e-12)
    end

    @testset "15–20. Zero-cost CAS compilation, statespace, collapse, circuits, LMs, InfiniteIID" begin
        # 15. 5-layer deeply composed linear regression -> 0-byte O(1) sufficient stats
        line_m = _TEST_LINE15
        reg_m = _TEST_REG15

        xs = collect(range(-1.0, 1.0; length = 500))
        ys = 0.6 .+ 1.3 .* xs .+ 0.25 .* randn(Xoshiro(21), 500)
        post15 = reg_m(functions = line_m(), x = xs) | (y = ys,)
        cld15 = compile_logdensity(post15)
        exp15 = explain_logdensity(post15)
        @test is_staged(cld15)
        @test exp15.eval_complexity === :constant_time_O1
        p15 = (f = (α = 0.6, β = 1.3), σ = 0.25)
        @test isapprox(cld15(p15), logdensityof(post15, p15); rtol = 1e-11)
        cld15(p15)
        @test _test_allocs(cld15, p15) == 0
        # Differentiable with ForwardDiff too!
        g_α = ForwardDiff.derivative(a -> cld15((f = (α = a, β = 1.3), σ = 0.25)), 0.6)
        g_α_ref = ForwardDiff.derivative(a -> logdensityof(post15, (f = (α = a, β = 1.3), σ = 0.25)), 0.6)
        @test isapprox(g_α, g_α_ref; rtol = 1e-10)

        # 16. Generic statespace across discrete, Gaussian, and nonlinear components
        ssm = @model (initial, transition, observation, n) begin
            x ~ markov_chain(initial, transition, n)
            y ~ For(1:n) do t
                observation(x[t])
            end
            return (; x, y)
        end
        hmm = ssm(
            initial = Categorical([0.5, 0.5]),
            transition = i -> Categorical(i == 1 ? [0.8, 0.2] : [0.3, 0.7]),
            observation = i -> Normal(i == 1 ? -1.0 : 1.0, 0.4),
            n = 5,
        )
        h_draw = predict(Xoshiro(22), hmm)
        @test isfinite(logdensityof(hmm | (y = h_draw.y,), (x = h_draw.x,)))

        nl_ssm = ssm(
            initial = Normal(0.0, 0.5),
            transition = x -> Normal(sin(x), 0.2),
            observation = x -> Poisson(exp(x)),
            n = 5,
        )
        nl_draw = predict(Xoshiro(23), nl_ssm)
        @test isfinite(logdensityof(nl_ssm | (y = nl_draw.y,), (x = nl_draw.x,)))

        # 17. Submodel marginalization (`collapse(group, :θ)` -> `CompoundNormal`)
        grp = @model (μ, τ, σ, n) begin
            θ ~ Normal(μ, τ)
            y ~ Normal(θ, σ)^n
            return y
        end
        c_grp, recon = collapse(grp, :θ)
        cn = c_grp(μ = 1.2, τ = 0.6, σ = 0.9, n = 4)
        @test cn isa CompoundNormal
        yg = [1.0, 1.5, 0.8, 1.3]
        Σ_ref = 0.9^2 .* [i == j ? 1.0 : 0.0 for i in 1:4, j in 1:4] .+ 0.6^2 .* ones(4, 4)
        @test isapprox(
            logdensityof(cn, yg),
            logdensityof(MvNormal(μ = fill(1.2, 4), Σ = cholesky(Symmetric(Σ_ref))), yg);
            rtol = 1e-12,
        )
        rec_post = recon((μ = 1.2, τ = 0.6, σ = 0.9, n = 4), yg)
        @test isapprox(
            MeasureBase.paramsof(rec_post).μ,
            MeasureBase.paramsof(marginal(grp(1.2, 0.6, 0.9, 4) | (y = yg,), :θ)).μ;
            rtol = 1e-12,
        )

        # 18. Probabilistic circuits & distributive factorization
        c_raw = mixture(
            [0.25, 0.75],
            [
                independent(Normal(-1.0, 0.8), Exponential(1.5)),
                independent(Normal(2.0, 0.8), Exponential(1.5)),
            ],
        )
        c_simp = simplify_circuit(c_raw)
        @test c_simp isa Tilde.CircuitProduct
        @test logdensityof(c_raw, (x = 0.4, y = 0.9)) ≈ logdensityof(c_simp, (x = 0.4, y = 0.9))
        @test logdensityof(marginal(c_simp, :y), 0.9) ≈ logdensityof(Exponential(1.5), 0.9)

        # 19. Language models: local vs global sequence mixtures & foldl prequential MDL
        k1 = ctx -> Categorical(ctx[end] == 1 ? [0.9, 0.1] : [0.2, 0.8])
        k2 = _ -> Categorical([0.5, 0.5])
        loc_ar = autoregressive(interpolate_kernels(k1, k2, 0.6), [1], 3)
        glob_ar = mixture([0.6, 0.4], [autoregressive(k1, [1], 3), autoregressive(k2, [1], 3)])
        # For n = 1, local and global mixtures coincide; for n = 3 they diverge!
        loc_1 = autoregressive(interpolate_kernels(k1, k2, 0.6), [1], 1)
        glob_1 = mixture([0.6, 0.4], [autoregressive(k1, [1], 1), autoregressive(k2, [1], 1)])
        @test logdensityof(loc_1, [1]) ≈ logdensityof(glob_1, [1])
        @test abs(logdensityof(loc_ar, [1, 1, 1]) - logdensityof(glob_ar, [1, 1, 1])) > 1e-3

        α0_lm = [1.0, 1.0, 1.0]
        seq_lm = [2, 2, 3, 1, 2]
        dir_post, dir_mass = normalize_and_mass(
            foldl(bayesian_update(Categorical; normalize = false), seq_lm; init = Dirichlet(α0_lm)),
        )
        lg = MeasureTheory.SpecialFunctions.loggamma
        αp = MeasureBase.paramsof(dir_post).α
        @test -log(dir_mass) ≈ -((sum(lg, αp) - lg(sum(αp))) - (sum(lg, α0_lm) - lg(sum(α0_lm))))

        # 20. Infinite stochastic object (`InfiniteIID` & `InfiniteGaussianProcess`)
        inf_coins = InfiniteIID(Beta(2.0, 2.0))
        idxs = [1, 37, 1, 1_000_000_000, 37]
        obs_b = [true, false, true, true, true]
        proj_inf = project_finite(inf_coins, idxs)
        @test proj_inf.distinct_indices == [1, 37, 1_000_000_000]
        slot_pms = [
            normalize_and_mass(
                foldl(
                    bayesian_update(Bernoulli; normalize = false),
                    Bool[obs_b[t] for t in eachindex(idxs) if proj_inf.slot_map[t] == s];
                    init = Beta(2.0, 2.0),
                ),
            )
            for s in eachindex(proj_inf.distinct_indices)
        ]
        # Exact grouped Beta-Bernoulli marginal probability:
        #   j=1 (s=2,f=0): B(4,2)/B(2,2) = 3/10; j=37 (s=1,f=1): 1/5; j=10^9 (s=1,f=0): 1/2 => 0.03!
        @test isapprox(prod(pm[2] for pm in slot_pms), 0.03; rtol = 1e-13)
        @test slot_pms[1][1] == Beta(4.0, 2.0)
        @test slot_pms[2][1] == Beta(3.0, 3.0)
        @test slot_pms[3][1] == Beta(3.0, 2.0)

        # Correlated infinite Gaussian process consumed by the exact same finite index query!
        igp = InfiniteGaussianProcess(_ -> 0.0, (x, y) -> exp(-0.5 * (x - y)^2))
        gp_draw = rand(Xoshiro(30), igp)
        v1 = gp_draw[1]
        v37 = gp_draw[37]
        @test gp_draw[1] == v1     # persistent memoization!
        @test gp_draw[37] == v37
        gp_proj = project_finite(igp, [1.0, 2.0, 1.0])
        @test length(gp_proj.distinct_indices) == 2
        @test gp_proj.measure isa MvNormal
    end

    @testset "Edge cases, MeasureBase contracts, AD, type stability & predictive" begin
        @testset "$how submodel, only partly observed" for (how, sub_line) in (
            "a `const`" => x -> _TEST_PARTIAL_CONST(x),
            "a global" => x -> _TEST_PARTIAL_GLOBAL(x),
            "a passed" => x -> _TEST_PARTIAL_PASSED(x, _TEST_PARTIAL_LINE),
        )
            x = [-1.0, 0.0, 1.0, 2.0]
            y = [0.2, 1.1, 2.3, 3.0]
            post = sub_line(x) | (part = (; y),)
            θ = (shift = 0.1, part = (α = 1.2,))
            whole = (shift = 0.1, part = (; α = 1.2, y))
            @test logdensityof(post, θ) ≈ logdensityof(sub_line(x), whole)
            @test compile_logdensity(post)(θ) ≈ logdensityof(sub_line(x), whole)
            @test keys(MeasureBase.testvalue(post).part) == (:α,)

            # `α` is in the draws and `y` isn't
            draws = sample(Xoshiro(1), post, 4_000)
            @test keys(draws[1]) == (:shift, :part)
            @test keys(draws[1].part) == (:α,)
            # With `shift` near 0 this is a conjugate update with precision 1 + 4 / 0.25
            mean(xs) = sum(xs) / length(xs)
            sd(xs) = sqrt(mean(abs2.(xs .- mean(xs))))
            v = inv(1 + 4 / 0.25)
            m = v * sum(y .- x) / 0.25
            αs = [d.part.α for d in draws]
            @test mean(αs) ≈ m atol = 0.02
            @test sd(αs) ≈ sqrt(v) atol = 0.02

            # New data must come from the sampled `α`, not from its prior
            for pred in (predictive(post, draws), predictive(post))
                y1 = first.(rand(Xoshiro(2), pred, 4_000))
                @test mean(y1) ≈ m - 1 atol = 0.05
                @test sd(y1) ≈ sqrt(v + 0.25) atol = 0.05
            end
        end

        @testset "the posterior uses the data when a measure hides its parameter" begin
            named = [
                (@model begin
                    w ~ Normal(70.0, 20.0)
                    y ~ _test_rounded(w)
                end) => 90,
                (@model begin
                    w ~ Normal(70.0, 20.0)
                    y ~ _test_censored(w)
                end) => 90.0,
                (@model begin
                    w ~ Normal(70.0, 20.0)
                    y ~ _test_missing(w)
                end) => 90.0,
                (@model begin
                    w ~ Normal(70.0, 20.0)
                    y ~ _test_shifted(w)
                end) => [90.0, 92.0],
                (@model begin
                    w ~ Normal(70.0, 20.0)
                    y ~ _TestOwnNormal(w)
                end) => 90.0,
                (@model begin
                    w ~ Normal(70.0, 20.0)
                    y ~ censor(Normal(w, 5.0), 0.0, 100.0)
                end) => 90.0,
                (@model n begin
                    w ~ Normal(70.0, 20.0)
                    y ~ _test_rounded(w)^n
                end) => [90, 92],
            ]
            grid = 0.0:0.05:140.0
            for (m, y) in named
                post = (isempty(arguments(m)) ? m() : m(2)) | (; y)
                p = [exp(logdensityof(post, (; w))) for w in grid]
                m_exact = sum(grid .* p) / sum(p)
                ws = [d.w for d in sample(Xoshiro(1), post, 2_000)]
                @test sum(ws) / length(ws) ≈ m_exact atol = 0.6
            end

            # Updating a prior and inverting a kernel trace the likelihood too
            exact(w) = logdensityof(Normal(70.0, 20.0), w) + logdensityof(_test_rounded(w), 90)
            updated = bayesian_update(_test_rounded; normalize = false)(Normal(70.0, 20.0), 90)
            @test logdensityof(updated, 85.0) - logdensityof(updated, 60.0) ≈ exact(85.0) - exact(60.0)
            pushed = rand(Xoshiro(1), push_kernel(Normal(70.0, 20.0), _test_rounded)^2_000)
            m = sum(pushed) / 2_000
            @test m ≈ 70 atol = 2
            @test sqrt(sum(abs2, pushed .- m) / 2_000) ≈ sqrt(20^2 + 5^2) atol = 1.5
        end

        @testset "marginals can be sampled when there's no closed form" begin
            heavy = @model begin
                w ~ Normal(70.0, 20.0)
                y ~ StudentT(3.0, w, 5.0)
            end
            grid = 0.0:0.05:140.0
            for (channel, y) in ((w -> StudentT(3.0, w, 5.0), 90.0), (_test_rounded, 90))
                p = [exp(logdensityof(Normal(70.0, 20.0), w) + logdensityof(channel(w), y)) for w in grid]
                m_exact = sum(grid .* p) / sum(p)
                measures = Any[invert(channel, Normal(70.0, 20.0))(y)]
                channel === _test_rounded || push!(measures, marginal(heavy() | (; y), :w))
                for μ in measures
                    ws = [rand(Xoshiro(i), μ) for i in 1:4_000]
                    @test sum(ws) / length(ws) ≈ m_exact atol = 1
                end
            end
        end

        @testset "a literal power is the same as any other power" begin
            coins = @model begin
                p ~ Beta(2, 3)
                return Bernoulli(p)
            end
            literal = @model coins begin
                coin ~ coins
                x ~ coin^12
                return sum(x)
            end
            variable = @model (coins, n) begin
                coin ~ coins
                x ~ coin^n
                return sum(x)
            end
            _test_same(a, b) = a isa BetaBinomial && all(k -> logdensityof(a, k) ≈ logdensityof(b, k), 0:12)
            @test _test_same(return_measure(literal(coins())), return_measure(variable(coins(), 12)))
            @test _test_same(return_measure(_TEST_LITERAL_POWER()), BetaBinomial(12, 2, 3))
        end

        @testset "a flat prior can have a proper posterior" begin
            flat = @model begin
                μ ~ Lebesgue()
                y ~ Normal(μ, 1.0)
            end
            μs = [d.μ for d in sample(Xoshiro(1), flat() | (y = 2.0,), 4_000)]
            m = sum(μs) / 4_000
            @test m ≈ 2 atol = 0.06
            @test sqrt(sum(abs2, μs .- m) / 4_000) ≈ 1 atol = 0.05
            @test_throws Exception rand(flat())
        end

        @testset "a submodel inside `For` costs nothing extra" begin
            m = @model (sensor, σ, x) begin
                α ~ Normal(0.0, 1.0)
                y ~ For(xi -> sensor(α + xi, σ), x)
                return y
            end
            x = collect(1.0:100.0)
            post = m(_TEST_NOISE15, 0.5, x) | (y = x .+ 0.1,)
            @test @inferred(logdensityof(post, (α = 0.2,))) isa Float64
            _test_ld_allocs(p, α) = @allocated logdensityof(p, (; α))
            _test_ld_allocs(post, 0.2)
            @test _test_ld_allocs(post, 0.2) == 0
        end

        @testset "exact posteriors for linear models of a vector" begin
            rng = Xoshiro(1)
            x = randn(rng, 7)
            y = 1.0 .+ 2.0 .* x .+ randn(rng, 7)
            s = 0.5 .+ rand(rng, 7)
            by_for = @model (x, s) begin
                α ~ Normal(0.5, 2.0)
                β ~ Normal(0.0, 3.0)
                y ~ For(i -> Normal(α + β * x[i] / 2 - 1, s[i]), eachindex(x))
            end
            by_loop = @model (x, s) begin
                α ~ Normal(0.5, 2.0)
                β ~ Normal(0.0, 3.0)
                for i in eachindex(x)
                    y[i] ~ Normal(α + β * x[i] / 2 - 1, s[i])
                end
            end
            # The textbook answer, from the joint distribution of `(α, β, y)`
            A = [ones(7) x ./ 2]
            V0 = Diagonal([4.0, 9.0])
            V_y = Symmetric(A * V0 * A' + Diagonal(s .^ 2))
            r = y .- A * [0.5, 0.0] .+ 1
            mean_ = [0.5, 0.0] + V0 * A' * (V_y \ r)
            cov_ = V0 - V0 * A' * (V_y \ (A * V0))
            evidence = -0.5 * (7 * log(2π) + logdet(V_y) + r' * (V_y \ r))
            for m in (by_for, by_loop)
                post = m(x, s) | (; y)
                for (k, site) in enumerate((:α, :β))
                    d = marginal(post, site)
                    @test d isa Normal
                    @test d.μ ≈ mean_[k] && d.σ ≈ sqrt(cov_[k, k])
                end
                @test log_evidence(post) ≈ evidence
                draws = sample(Xoshiro(2), post, 20_000)
                @test mean(d.β for d in draws) ≈ mean_[2] atol = 0.05
            end

            # A mean observed many times, with an unknown parent and another scalar observation
            tree = @model n begin
                m ~ Normal(0.0, 1.0)
                μ ~ Normal(m, 1.0)
                z ~ Normal(m, 1.0)
                y ~ Normal(μ, 1.0)^n
            end
            post = tree(7) | (; y, z = 0.3)
            V = Symmetric([1.0 1 1; 1 2 1; 1 1 2])   # of (m, μ, z)
            A = [zeros(7) ones(7) zeros(7); 0 0 1]
            V_o = Symmetric(A * V * A' + Diagonal([ones(7); 0]))
            o = [y; 0.3]
            @test marginal(post, :m).μ ≈ (V * A' * (V_o \ o))[1]
            @test marginal(post, :μ).σ^2 ≈ (V - V * A' * (V_o \ (A * V)))[2, 2]
            @test log_evidence(post) ≈ -0.5 * (8 * log(2π) + logdet(V_o) + o' * (V_o \ o))
        end

        @testset "a nonlinear function isn't mistaken for a linear one" begin
            steep = @model begin
                β ~ Normal(0.0, 1.0)
                return x -> abs(β) * x
            end
            m = @model (F, x) begin
                f ~ F
                y ~ For(xi -> Normal(f(xi), 1.0), x)
            end
            post = m(steep(), [1.0, 2.0, 3.0]) | (y = [-1.0, -2.0, -3.0],)
            f = marginal(post, :f)
            slopes = [rand(Xoshiro(i), f)(1.0) for i in 1:2_000]
            # The slope has to be positive, and the data is as negative as can be
            grid = 0:0.001:5
            w = [exp(-b^2 / 2 - sum(abs2, [1, 2, 3] .+ b .* [1, 2, 3]) / 2) for b in grid]
            @test mean(slopes) ≈ sum(w .* grid) / sum(w) atol = 0.01

            unknown_noise = @model x begin
                β ~ Normal(0.0, 1.0)
                σ ~ Exponential(1.0)
                y ~ For(xi -> Normal(β * xi, σ), x)
            end
            @test !(marginal(unknown_noise([1.0, 2.0]) | (y = [1.0, 2.0],), :β) isa Normal)
        end

        @testset "`predictive` works without a `return`" begin
            coin = @model n begin
                p ~ Beta(2, 2)
                heads ~ Binomial(n, p)
            end
            @test predictive(coin(10) | (heads = 7,); n = 5) == BetaBinomial(5, 9, 5)
            iid = @model n begin
                μ ~ Normal(0.0, 1.0)
                y ~ Normal(μ, 1.0)^n
            end
            y_rep = rand(predictive(iid(3) | (y = [1.0, 2.0, 3.0],)))
            @test y_rep isa AbstractVector{Float64} && length(y_rep) == 3
        end

        @testset "a marginal without a closed form is a set of draws" begin
            heavy = @model begin
                μ ~ Normal(0, 1)
                τ ~ Exponential(1)
                y ~ StudentT(3, μ, τ)
            end
            post = heavy() | (y = 2.0,)
            @test repr(marginal(post, :μ)) == "EmpiricalDrawsMeasure(1500 draws)"
            @test rand(marginal(post, :μ)) isa Float64
            @test rand(Xoshiro(1), marginal(post, :μ), 5) isa Vector{Float64}
            @test rand(marginal(post, :μ, :τ)) isa Tuple{Float64,Float64}
        end

        @testset "a partly observed submodel as the only site" begin
            x = [-1.0, 0.0, 1.0, 2.0]
            y = [0.2, 1.1, 2.3, 3.0]
            post = _TEST_PARTIAL_ONLY(x) | (part = (; y),)
            αs = [d.part.α for d in sample(Xoshiro(1), post, 4_000)]
            @test sum(αs) / length(αs) ≈ inv(17) * sum(y .- x) / 0.25 atol = 0.02
            # The compiler can't see into a global that isn't `const`
            @test_throws "Declare that submodel `const`" normalize(post)
        end

        @testset "a measure made of draws prints their number, not the draws" begin
            post = (@model x begin
                α ~ Normal(0.0, 2.0)
                σ ~ Exponential(1.0)
                y ~ For(xi -> Normal(α + xi, σ), x)
            end)([-1.0, 0.0, 1.0]) | (y = [0.1, 1.0, 2.2],)
            s = string(marginal(post, :α))
            @test occursin("1500 draws", s)
            @test length(s) < 200
        end

        # (a) `@inferred` type stability of `accumulate(bayesian_update(...), ...)` (never Vector{Any}!)
        t_beta = @inferred accumulate(bayesian_update(p -> Bernoulli(p)), [true, false, true]; init = Beta(2.0, 2.0))
        @test eltype(t_beta) <: Beta
        @test eltype(t_beta) !== Any
        t_norm = @inferred accumulate(bayesian_update(θ -> Normal(2 * θ - 1.0, 0.5)), [0.4, 1.1]; init = Normal(0.0, 1.0))
        @test eltype(t_norm) <: Normal
        t_dir = @inferred accumulate(bayesian_update(Categorical), [1, 3, 2]; init = Dirichlet([1.0, 1.0, 1.0]))
        @test eltype(t_dir) <: Dirichlet

        # (b) 5-stage sensor pipeline exact `logdensityof` & `insupportof` summing to 1.0 + nested MissingAtRandom
        sensor5 =
            Normal(25.0, 8.0) |>
            contaminate(Normal(90.0, 25.0), 0.10) |>
            round_to(0.5) |>
            censor(0.0, 100.0) |>
            missing_at_random(0.05)
        @test logdensityof(sensor5, missing) ≈ log(0.05)
        @test isfinite(logdensityof(sensor5, 25.0))
        @test isfinite(logdensityof(sensor5, 0.0))
        @test isfinite(logdensityof(sensor5, 100.0))
        @test !MeasureBase.insupportof(sensor5, 25.3)
        @test logdensityof(sensor5, 25.3) == -Inf
        @test !MeasureBase.insupportof(censor(Normal(), -1.0, 1.0), 999.0)
        tot_mass = exp(logdensityof(sensor5, missing)) + sum(exp(logdensityof(sensor5, g)) for g in 0.0:0.5:100.0)
        @test isapprox(tot_mass, 1.0; atol = 1e-12)

        mar_nested = missing_at_random(missing_at_random(Normal(), 0.1), 0.2)
        @test logdensityof(mar_nested, missing) ≈ log(0.28)
        @test MeasureBase.insupportof(missing_at_random(missing_at_random(Normal(), 0.1), 0.0), missing)

        # (c) Radon–Nikodym separation on continuous + Dirac mixture & `basemeasure` / `as` / `ForwardDiff`
        mix_atom = mixture([0.8, 0.2], [Normal(0.0, 0.01), Dirac(0.0)])
        @test logdensityof(mix_atom, 0.0) ≈ log(0.2)
        @test logdensityof(mix_atom, 0.05) ≈ log(0.8) + logdensityof(Normal(0.0, 0.01), 0.05)
        mix_cont = mixture([0.4, 0.6], [Normal(-1.0, 0.5), Normal(2.0, 0.8)])
        @test MeasureBase.basemeasure(mix_cont) == MeasureBase.rootmeasure(Normal())
        @test MeasureBase.logdensity_def(mix_cont, 0.3) + logdensityof(MeasureBase.basemeasure(mix_cont), 0.3) ≈
              logdensityof(mix_cont, 0.3)
        @test MeasureTheory.as(mix_cont) == Tilde.asℝ
        prod_ci = independent(Normal(), Exponential())
        @test MeasureBase.basemeasure(prod_ci) isa MeasureBase.ProductMeasure

        g_mix = ForwardDiff.gradient(
            v -> logdensityof(mixture([v[1], 1 - v[1]], [Normal(v[2], 1.0), Normal(2.0, 1.0)]), v[3]),
            [0.3, -1.0, 0.4],
        )
        @test all(isfinite, g_mix)

        ar_diff = autoregressive(_ -> Normal(0.0, 1.0), [0.0], 3)
        g_ar = ForwardDiff.gradient(v -> logdensityof(ar_diff, v), [0.2, -0.4, 0.7])
        @test g_ar ≈ [-0.2, 0.4, -0.7]

        # (d) Conditioning `@model` sites drawn from `zero_inflate`, `contaminate`, and `add_noise`
        m_zi = @model (λ, p) begin
            y ~ zero_inflate(Poisson(λ), p)
        end
        @test logdensityof(m_zi(3.0, 0.2) | (y = 0,), (;)) ≈ log(0.2 + 0.8 * exp(-3.0))
        m_an = @model μ begin
            y ~ add_noise(Normal(μ, 1.0), Normal(0.0, 0.5))
        end
        @test logdensityof(m_an(1.0) | (y = 1.2,), (;)) ≈ logdensityof(Normal(1.0, sqrt(1.25)), 1.2)

        # (e) Nested `normalize` trace hierarchy + `logdensityof` + `marginal` scalar fallback
        m_nest = observe(prior = observe(prior = Normal(0.0, 1.0), sensor = x -> Normal(x, 0.1)), sensor = x -> Normal(x, 0.2))
        p_nest = m_nest | (y = 0.85,)
        np_nest = normalize(p_nest)
        dr_nest = rand(Xoshiro(1), np_nest)
        @test dr_nest isa NamedTuple && dr_nest.x isa NamedTuple
        @test isfinite(logdensityof(np_nest, dr_nest))
        @test isfinite(logdensityof(p_nest, dr_nest))
        @test marginal(np_nest, (:x, :x)) isa Normal

        rline_m = @model begin
            α ~ Normal(0.0, 1.0)
            β ~ Normal(0.0, 1.0)
            return x -> α + β * x
        end
        scalar_fn_obs = @model (fns, x0) begin
            f ~ fns
            y ~ Normal(f(x0), 0.2)
            return y
        end
        pf_scalar = marginal(scalar_fn_obs(rline_m(), 1.5) | (y = 2.0,), :f)
        @test isfinite(rand(Xoshiro(2), pf_scalar)(1.5))

        # (f) `parameterize` non-`:y` sites, `prior` preserving `L1SetIndex`, `intervene` scope guard, `invert` transforming source
        counts_m = @model (x, α) begin
            counts ~ Poisson(exp(α * x))
            return counts
        end
        α_pri = @model begin
            α ~ Normal(0.0, 1.0)
            return (; α)
        end
        p_counts = parameterize(counts_m, α_pri)
        @test isfinite(logdensityof(p_counts(0.5) | (counts = 2,), (θ = (α = 0.3,),)))
        shown_pc = sprint(show, p_counts)
        @test !occursin("local ", shown_pc) && !occursin("apply_type", shown_pc)

        mut_m = @model n begin
            α ~ Normal(0.0, 1.0)
            μ = zeros(n)
            for i in 1:n
                μ[i] = α + i
            end
            y ~ For(1:n) do i
                Normal(μ[i], 0.1)
            end
            return y
        end
        pri_y = prior(mut_m, :y)
        draw_py = predict(Xoshiro(3), pri_y(3))
        @test length(draw_py.y) == 3 && draw_py.y[3] - draw_py.y[1] > 1.0

        bad_pol = @model y begin
            a ~ Normal(y, 1.0)
            return a
        end
        seq_m = @model begin
            x ~ Normal(0.0, 1.0)
            y ~ Normal(x, 1.0)
        end
        @test_throws ArgumentError intervene(seq_m; x = bad_pol)

        ballistic_src = (@model begin
            v ~ Normal(10.0, 0.5)
            return v - 4.9 * 1.0^2
        end)()
        inv_b = invert(h -> Normal(h, 0.2), ballistic_src)(5.3)
        @test inv_b isa Normal

        # (g) 3-arg `+`, `Dirac` in conditioned Gaussian DAG, 2D `For(3, 4)`, closure hash distinction in `storage.jl`
        m_3plus = @model begin
            u ~ Normal(1.0, 0.5)
            v ~ Normal(2.0, 0.5)
            y ~ Normal(u + v + 1.0, 0.5)
            return y
        end
        rm_3p = return_measure(m_3plus())
        @test rm_3p isa Normal && isapprox(MeasureBase.paramsof(rm_3p).μ, 4.0; rtol = 1e-12)

        m_dirac_dag = @model begin
            c ~ Dirac(2.0)
            x ~ Normal(c, 1.0)
            y ~ Normal(x + c, 1.0)
            return y
        end
        @test marginal(m_dirac_dag() | (y = 5.0,), :x) isa Normal

        m_grid2d = @model begin
            z ~ For(3, 4) do i, j
                Normal(i + j, 0.1)
            end
        end
        @test size(rand(Xoshiro(5), m_grid2d()).z) == (3, 4)

        # Two interventions with different captured constants in `censor` must not hash-collide!
        iv_c1 = intervene(seq_m; x = censor(Normal(), 0.0, 1.0))
        iv_c2 = intervene(seq_m; x = censor(Normal(), -5.0, 5.0))
        @test iv_c1 != iv_c2

        # (h) Exact `statespace` HMM & Kalman `log_evidence` verified against brute-force / MvNormal
        ssm_ev = @model (initial, transition, observation, n) begin
            x ~ markov_chain(initial, transition, n)
            y ~ For(1:n) do t
                observation(x[t])
            end
            return (; x, y)
        end
        π_ev = [0.6, 0.4]
        P_ev = [0.8 0.2; 0.3 0.7]
        y_ev = [-0.9, -1.1, 1.2]
        hmm_ev_post = ssm_ev(
            initial = Categorical(π_ev),
            transition = s -> Categorical(vec(P_ev[s, :])),
            observation = s -> Normal(s == 1 ? -1.0 : 1.0, 0.5),
            n = 3,
        ) | (y = y_ev,)
        # Brute-force sum over all 2^3 = 8 state sequences
        bf_mass = sum(
            π_ev[s1] * P_ev[s1, s2] * P_ev[s2, s3] *
            exp(logdensityof(Normal(s1 == 1 ? -1.0 : 1.0, 0.5), y_ev[1])) *
            exp(logdensityof(Normal(s2 == 1 ? -1.0 : 1.0, 0.5), y_ev[2])) *
            exp(logdensityof(Normal(s3 == 1 ? -1.0 : 1.0, 0.5), y_ev[3]))
            for s1 in 1:2, s2 in 1:2, s3 in 1:2
        )
        @test isapprox(log_evidence(hmm_ev_post), log(bf_mass); rtol = 1e-12)

        lg_ev_post = ssm_ev(
            initial = Normal(0.0, 1.0),
            transition = x -> Normal(0.8 * x, 0.5),
            observation = x -> Normal(1.5 * x, 0.4),
            n = 3,
        ) | (y = y_ev,)
        # Exact 3-step covariance of X: Var(X1)=1, Var(X2)=0.64+0.25=0.89, Var(X3)=0.64*0.89+0.25=0.8196
        Σ_x3 = [1.0 0.8 0.64; 0.8 0.89 0.8*0.89; 0.64 0.8*0.89 0.8196]
        Σ_y3 = (1.5^2) .* Σ_x3 .+ (0.4^2) .* [i == j ? 1.0 : 0.0 for i in 1:3, j in 1:3]
        @test isapprox(
            log_evidence(lg_ev_post),
            logdensityof(MvNormal(μ = zeros(3), Σ = cholesky(Symmetric(Σ_y3))), y_ev);
            rtol = 1e-12,
        )

        # (i) `predictive` multiple dispatch (`ModelClosure` prior predictive, `ModelPosterior` `y_rep`, and `joint = true`)
        coin_ppc = @model (a, b, n) begin
            p ~ Beta(a, b)
            k ~ Binomial(n, p)
            return k
        end
        @test predictive(coin_ppc(2.0, 6.0, 20)) == BetaBinomial(20, 2.0, 6.0)
        @test predictive(coin_ppc(2.0, 6.0, 20); n = 50) == BetaBinomial(50, 2.0, 6.0)
        @test prior(coin_ppc(2.0, 6.0, 20) | (k = 5,)) isa Tilde.ModelClosure
        pp_bb = predictive(coin_ppc(2.0, 6.0, 20) | (k = 5,); n = 200)
        @test pp_bb == BetaBinomial(200, 7.0, 21.0)

        y_zi = [0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 2, 5, 3, 4, 0, 0, 4, 3, 2, 5]
        m_plain_p = @model n begin
            logλ ~ Normal(0.8, 1.0)
            y ~ Poisson(exp(logλ))^n
            return y
        end
        m_zip_p = @model n begin
            logλ ~ Normal(0.8, 1.0)
            p0 ~ Beta(2.0, 2.0)
            y ~ zero_inflate(Poisson(exp(logλ)), p0)^n
            return y
        end
        pp_plain = predictive(m_plain_p(length(y_zi)) | (y = y_zi,); n_draws = 500, rng = Xoshiro(7))
        pp_zip = predictive(m_zip_p(length(y_zi)) | (y = y_zi,); n_draws = 500, rng = Xoshiro(8))
        zf(v) = count(==(0), v) / length(v)
        @test prob_of(r -> zf(r) >= zf(y_zi), pp_plain; rng = Xoshiro(9), n_draws = 500) < 0.02
        @test 0.1 < prob_of(r -> zf(r) >= zf(y_zi), pp_zip; rng = Xoshiro(10), n_draws = 500) < 0.9

        pp_j = predictive(m_plain_p(length(y_zi)) | (y = y_zi,); joint = true, n_draws = 200, rng = Xoshiro(11))
        dj = rand(Xoshiro(12), pp_j)
        @test haskey(dj, :θ) && haskey(dj, :y_rep)

        # (j) Battery-included `sample(rng, post, N)`: analytical fast path, continuous StudentT/Eight-Schools, and mixed discrete+continuous change-point
        exact_draws = sample(Xoshiro(40), coin_ppc(2.0, 6.0, 20) | (k = 5,), 200)
        @test length(exact_draws) == 200 && eltype(exact_draws) !== Any

        rob_m = @model x begin
            α ~ Normal(0.0, 4.0)
            β ~ Normal(0.0, 4.0)
            σ ~ Exponential(1.0)
            y ~ For(x) do xi
                StudentT(3.0, α + β * xi, σ)
            end
            return y
        end
        xs_r = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
        ys_r = [0.5, 1.0, 1.5, 2.0, 2.5, 12.0] # outlier at end!
        dr_rob = sample(Xoshiro(41), rob_m(xs_r) | (y = ys_r,), 400; burnin = 200)
        @test eltype(dr_rob) !== Any && 0.5 < sum(d.β for d in dr_rob) / length(dr_rob) < 1.6

        cp_mini = @model T begin
            τ ~ Categorical(fill(1.0 / T, T))
            early ~ Exponential(1.0)
            late ~ Exponential(1.0)
            y ~ For(1:T) do t
                Poisson(t <= τ ? early : late)
            end
            return y
        end
        y_cp_mini = [5, 4, 6, 5, 5, 1, 0, 1, 0, 1]
        dr_cp = sample(Xoshiro(42), cp_mini(10) | (y = y_cp_mini,), 400; burnin = 150)
        @test eltype(dr_cp) !== Any
        @test 4 <= sort([d.τ for d in dr_cp])[200] <= 6
    end
end
