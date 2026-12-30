using Test
using Tilde
using ForwardDiff
using LinearAlgebra: cholesky, Symmetric, normalize
using Random: Xoshiro

_test_allocs(f, x) = @allocated f(x)

const _TEST_ONE_FLIP = @model population begin
    μ ~ population
    z ~ μ
    return z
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
        jm = joint_marginal(m_self, (:x, :y), :y)
        @test jm isa MvNormal
        @test isapprox(Matrix(MeasureBase.paramsof(jm).Σ), [1.01 1.01; 1.01 1.05]; rtol = 1e-12)

        # Posteriors over original latent (:x, :x) and first sensor reading (:x, :y)
        y_val = 0.9
        post = m_self | (y = y_val,)
        p_x0 = marginal_posterior(post, (:x, :x))
        p_x1 = marginal_posterior(post, (:x, :y))
        @test isapprox(MeasureBase.paramsof(p_x0).μ, y_val * (1.0 / 1.05); rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(p_x0).σ, sqrt(1.0 - 1.0 / 1.05); rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(p_x1).μ, y_val * (1.01 / 1.05); rtol = 1e-12)
        @test isapprox(MeasureBase.paramsof(p_x1).σ, sqrt(1.01 - 1.01^2 / 1.05); rtol = 1e-12)
        @test isapprox(log_evidence(post), logdensityof(Normal(0.0, sqrt(1.05)), y_val); rtol = 1e-12)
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
        draws = rand(Xoshiro(42), sensor, 1000)
        @test any(ismissing, draws)
        nonmiss = Float64[v for v in draws if !ismissing(v)]
        @test all(v -> 0.0 <= v <= 100.0, nonmiss)
        @test any(v -> v == 0.0 || v == 100.0, nonmiss)

        mar_n = missing_at_random(Normal(0.0, 1.0), 0.15)
        @test massof(mar_n) ≈ 1.0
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
        @test any(x -> abs(x) == 1.0, rand(Xoshiro(5), cs_n, 200))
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

    @testset "5 & 6. Random functions, posterior_return, and function algebra" begin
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
        post_fns = posterior_return(nobs(functions = rline(), x = xs, σ = 0.05) | (y = ys,), :f)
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
            MeasureBase.paramsof(marginal_posterior(grp(1.2, 0.6, 0.9, 4) | (y = yg,), :θ)).μ;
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
        @test c_simp isa CircuitProduct
        @test logdensityof(c_raw, (x = 0.4, y = 0.9)) ≈ logdensityof(c_simp, (x = 0.4, y = 0.9))
        @test logdensityof(marginalize_circuit(c_simp, :y), 0.9) ≈ logdensityof(Exponential(1.5), 0.9)

        # 19. Language models: local vs global sequence mixtures
        k1 = ctx -> Categorical(ctx[end] == 1 ? [0.9, 0.1] : [0.2, 0.8])
        k2 = _ -> Categorical([0.5, 0.5])
        loc_ar = autoregressive(interpolate_kernels(k1, k2, 0.6), [1], 3)
        glob_ar = mixture([0.6, 0.4], [autoregressive(k1, [1], 3), autoregressive(k2, [1], 3)])
        # For n = 1, local and global mixtures coincide; for n = 3 they diverge!
        loc_1 = autoregressive(interpolate_kernels(k1, k2, 0.6), [1], 1)
        glob_1 = mixture([0.6, 0.4], [autoregressive(k1, [1], 1), autoregressive(k2, [1], 1)])
        @test logdensityof(loc_1, [1]) ≈ logdensityof(glob_1, [1])
        @test abs(logdensityof(loc_ar, [1, 1, 1]) - logdensityof(glob_ar, [1, 1, 1])) > 1e-3

        # 20. Infinite stochastic object (`InfiniteIID` & `InfiniteGaussianProcess`)
        inf_coins = InfiniteIID(Beta(2.0, 2.0))
        idxs = [1, 37, 1, 1_000_000_000, 37]
        obs_b = [true, false, true, true, true]
        q_inf = project_conjugate_bernoulli(inf_coins, idxs, obs_b)
        @test q_inf.distinct_indices == [1, 37, 1_000_000_000]
        # Exact grouped Beta-Bernoulli marginal probability:
        #   j=1 (s=2,f=0): B(4,2)/B(2,2) = (1/20)/(1/6) = 3/10
        #   j=37 (s=1,f=1): B(3,3)/B(2,2) = (1/30)/(1/6) = 1/5
        #   j=10^9 (s=1,f=0): B(3,2)/B(2,2) = (1/12)/(1/6) = 1/2
        #   Product = (3/10) * (1/5) * (1/2) = 0.03!
        @test isapprox(q_inf.evidence, 0.03; rtol = 1e-13)
        @test q_inf.posterior_at(1) == Beta(4.0, 2.0)
        @test q_inf.posterior_at(37) == Beta(3.0, 3.0)
        @test q_inf.posterior_at(1_000_000_000) == Beta(3.0, 2.0)
        @test q_inf.posterior_at(999) == Beta(2.0, 2.0)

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
end
