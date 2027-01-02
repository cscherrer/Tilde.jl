# End-to-end tests for all five mandatory P3 vertical acceptance slices (A–E),
# query-directed trace-vs-return extraction, link canonicalization overflow safety,
# and 0-byte staged relative log-density (`logdensity_rel`).

using Test
using Tilde
using LinearAlgebra: normalize
using Random
import ForwardDiff
import MeasureTheory.Symbolic as MTS

_measure_rel_allocs(a, b, x) = @allocated logdensity_rel(a, b, x)

@testset "P3 Vertical Acceptance Slices (A–E)" begin
    @testset "Slice A: Transparent independent products (`For` vs `for`)" begin
        m_for_comb = @model (μ, σ, n) begin
            y ~ For(1:n) do i
                Normal(μ[i], σ)
            end
            return y
        end

        m_for_loop = @model (μ, σ, n) begin
            y = zeros(n)
            for i in 1:n
                y[i] ~ Normal(μ[i], σ)
            end
            return y
        end

        # 1. Open symbolic lowering produces alpha-equivalent `IndexedProduct` terms!
        sem_comb = model_semantics(m_for_comb)
        sem_loop = model_semantics(m_for_loop)
        μ_sym, σ_sym, n_sym = MTS.variable(:μ), MTS.variable(:σ), MTS.variable(:n)
        sub1 = Dict(
            sem_comb.arg_vars[:μ] => μ_sym,
            sem_comb.arg_vars[:σ] => σ_sym,
            sem_comb.arg_vars[:n] => n_sym,
        )
        sub2 = Dict(
            sem_loop.arg_vars[:μ] => μ_sym,
            sem_loop.arg_vars[:σ] => σ_sym,
            sem_loop.arg_vars[:n] => n_sym,
        )
        ip1 = MTS.simplify(MTS.substitute(MTS.SymPushforward(sem_comb.return_map, sem_comb.trace_measure), sub1))
        ip2 = MTS.simplify(MTS.substitute(MTS.SymPushforward(sem_loop.return_map, sem_loop.trace_measure), sub2))
        @test ip1 isa MTS.IndexedProduct
        @test ip2 isa MTS.IndexedProduct
        @test MTS.alphaequiv(ip1, ip2)
        @test MTS.alphacanonicalize(ip1) == MTS.alphacanonicalize(ip2)
        @test MTS.freevars(ip1) == Set([μ_sym, σ_sym, n_sym])

        # 2. Finite subset projection on concrete closure `(1, 3)`
        μ_vec = [1.0, -2.0, 3.5, 0.25]
        proj_13 = marginal(m_for_loop(μ_vec, 1.2, 4), :y; indices = (1, 3))
        @test logdensityof(proj_13, (0.8, 3.1)) ≈
              logdensityof(Normal(1.0, 1.2), 0.8) + logdensityof(Normal(3.5, 1.2), 3.1)

        # 3. `i`-invariant body simplifies from `IndexedProduct` to `PowerMeasure` (`d^n`)!
        m_iid_loop = @model (m0, σ, n) begin
            y = zeros(n)
            for i in 1:n
                y[i] ~ Normal(m0, σ)
            end
            return y
        end
        ret_iid_sym = MTS.simplify(return_measure_sym(m_iid_loop(2.0, 0.5, 6)))
        @test ret_iid_sym == MTS.Power(Normal(2.0, 0.5), 6)
        ret_iid = return_measure(m_iid_loop(2.0, 0.5, 6))
        @test ret_iid isa MeasureBase.PowerMeasure
        @test logdensityof(ret_iid, ones(6)) ≈ logdensityof(Normal(2.0, 0.5)^6, ones(6))
    end

    @testset "Slice B: Mass-preserving projection (improper, normalized, and dependent)" begin
        # 1. Improper unused measure retains infinite mass!
        m_improper = @model begin
            x ~ Normal()
            y ~ Lebesgue()
            return x
        end
        @test massof(m_improper()) == Inf
        ret_imp = return_measure(m_improper())
        @test massof(ret_imp) == Inf
        @test MTS.simplify(return_measure_sym(m_improper())) == MTS.Scale(Inf, Normal())

        # 2. Normalized unused measure simplifies to `Normal()` with unit mass
        m_prob = @model begin
            x ~ Normal()
            y ~ Exponential(1.0)
            return x
        end
        @test massof(m_prob()) == 1
        ret_prob = return_measure(m_prob())
        @test ret_prob == Normal()
        @test massof(ret_prob) == 1

        # 3. Dependent unnormalized kernel `x ~ weightedmeasure(θ, Exponential(1.0))` weights `θ` by `exp(θ)`!
        m_dep = @model begin
            θ ~ Normal(0.0, 1.0)
            x ~ weightedmeasure(θ, Exponential(1.0))
            return θ
        end
        ret_dep_sym = MTS.simplify(return_measure_sym(m_dep()))
        @test ret_dep_sym isa MTS.LogWeight
        ret_dep = return_measure(m_dep())
        @test logdensityof(ret_dep, 1.25) ≈ logdensityof(Normal(0.0, 1.0), 1.25) + 1.25
    end

    @testset "Slice C: Sharing `(x, x)` vs independence `(x, y)`" begin
        m_shared = @model begin
            x ~ Normal()
            return (x, x)
        end

        m_indep = @model begin
            x ~ Normal()
            y ~ Normal()
            return (x, y)
        end

        sym_shared = MTS.simplify(return_measure_sym(m_shared()))
        sym_indep = MTS.simplify(return_measure_sym(m_indep()))
        leb2 = MTS.Product(Lebesgue(), Lebesgue())

        @test sym_shared isa MTS.SymPushforward
        @test sym_indep isa MTS.Product
        @test !MTS.alphaequiv(sym_shared, sym_indep)

        # Diagonal pushforward is mutually singular w.r.t. 2D Lebesgue; independent product is equivalent
        @test MTS.is_mutually_singular(sym_shared, leb2) === true
        @test MTS.is_dominated_by(sym_shared, leb2) === false
        @test MTS.is_mutually_singular(sym_indep, leb2) === false
        @test MTS.reference_relation(sym_indep, leb2) === MTS.REL_EQUIVALENT

        rng = Random.Xoshiro(101)
        d_shared = return_measure(m_shared())
        d_indep = return_measure(m_indep())
        s_draw = rand(rng, d_shared)
        i_draw = rand(rng, d_indep)
        @test s_draw[1] == s_draw[2]
        @test i_draw[1] != i_draw[2]
        @test logdensityof(d_indep, (0.4, -0.9)) ≈
              logdensityof(Normal(), 0.4) + logdensityof(Normal(), -0.9)
    end

    @testset "Slice D: Evidence-preserving Beta-Binomial conditioning" begin
        m_bb = @model (a, b, n) begin
            p ~ Beta(a, b)
            k ~ Binomial(n, p)
        end

        a, b, n, k_obs = 2.5, 3.5, 12, 5
        mc = m_bb(a, b, n)
        post = mc | (k = k_obs,)

        # 1. Marginal distribution of `k` -> `BetaBinomial(n, a, b)`
        marg_k = marginal(mc, :k)
        @test marg_k == BetaBinomial(n, a, b)

        # 2. Exact log evidence & mass of conditioned model
        expected_log_ev = logdensityof(BetaBinomial(n, a, b), k_obs)
        @test log_evidence(post) ≈ expected_log_ev
        @test massof(post) ≈ exp(expected_log_ev)

        # 3. Normalized posterior -> `Beta(a + k, b + n - k)`
        norm_p_scalar = marginal(post, :p)
        @test norm_p_scalar == Beta(a + k_obs, b + n - k_obs)
        @test normalize(post; unwrap_single = true) == Beta(a + k_obs, b + n - k_obs)

        norm_p_nt, ev_mass = normalize_and_mass(post)
        @test ev_mass ≈ exp(expected_log_ev)
        @test normalize(post) == norm_p_nt
        p_draw = rand(Random.Xoshiro(7), norm_p_nt)
        @test p_draw isa NamedTuple{(:p,)}
        @test 0.0 <= p_draw.p <= 1.0

        # 4. Unnormalized posterior retains exact evidence weight (`log(evidence) + logpdf(Beta_post, p)`)
        unnorm_p = marginal(post, :p; normalize = false)
        @test trace_measure(post; unwrap_single = true) == unnorm_p
        p_test = 0.37
        @test logdensityof(unnorm_p, p_test) ≈
              logdensityof(Beta(a, b), p_test) + logdensityof(Binomial(n, p_test), k_obs)
        @test logdensityof(unnorm_p, p_test) ≈
              expected_log_ev + logdensityof(Beta(a + k_obs, b + n - k_obs), p_test)
    end

    @testset "Slice E: Simple Gaussian marginalization with query/trace-sensitive extraction" begin
        m_gauss = @model (m, s, t) begin
            x ~ Normal(m, s)
            y ~ Normal(x, t)
            return y
        end

        mc = m_gauss(1.5, 2.0, 3.0)

        # 1. Return-value extraction (`required_sites = :none`, `collapse = true`) eliminates `x`!
        plan_collapsed = query_plan(
            mc,
            ExecutionContext(required_sites = :none, query_kind = :return_value),
        )
        @test plan_collapsed isa MTS.Dist
        @test plan_collapsed.ctor === Normal
        d_ret = return_measure(mc; collapse = true)
        @test d_ret == Normal(μ = 1.5, σ = sqrt(13.0))
        @test logdensityof(d_ret, 2.1) ≈ logdensityof(Normal(1.5, sqrt(13.0)), 2.1)

        # 2. Trace-preserving extraction (`required_sites = (:x, :y)`, `query_kind = :trace`) retains `(x, y)`!
        plan_trace = query_plan(
            mc,
            ExecutionContext(required_sites = (:x, :y), query_kind = :trace),
        )
        @test plan_trace isa MTS.Joint
        tr_draw = rand(Random.Xoshiro(19), mc)
        @test keys(tr_draw) == (:x, :y)

        # 3. With `collapse = false`, `x` is drawn first and then `y`, as in the model itself
        plan_gen = query_plan(
            mc,
            ExecutionContext(required_sites = (:x,), query_kind = :return_value, collapse = false),
        )
        @test !(plan_gen isa MTS.Dist)
        d_gen = return_measure(mc; collapse = false)
        @test all(rand(Random.Xoshiro(seed), d_gen) == rand(Random.Xoshiro(seed), mc).y for seed in 1:20)
        @test rand(Random.Xoshiro(1), d_gen) != rand(Random.Xoshiro(1), d_ret)

        # 4. Exact Gaussian disintegration / reconstruction kernel `x | y`
        post_xy = mc | (y = 2.2,)
        x_given_y = marginal(post_xy, :x)
        @test x_given_y == Normal(μ = (1.5 * 9.0 + 2.2 * 4.0) / 13.0, σ = sqrt(36.0 / 13.0))
        @test log_evidence(post_xy) ≈ logdensityof(Normal(1.5, sqrt(13.0)), 2.2)
    end

    @testset "Link canonicalization overflow safety & 0-byte staged logdensity_rel" begin
        # Extreme linear predictor `η = 50.0`: naive `1 / (1 + exp(-50.0))` rounds to `1.0` in Float64
        # (giving `-Inf` at `y = false`), whereas Tilde's P3 link canonicalization rewrites to `logitp = η`!
        m_link = @model η begin
            s ~ Normal(0.0, exp(-500.0))
            y ~ Bernoulli(1 / (1 + exp(-η)))
            c ~ Poisson(exp(-500.0))
        end
        post_link = m_link(50.0) | (y = false, c = 0)
        ℓ_extreme = logdensityof(post_link, (s = 0.0,))
        @test isfinite(ℓ_extreme)
        @test ℓ_extreme ≈ logdensityof(Normal(μ = 0.0, logσ = -500.0), 0.0) - 50.0

        # Staged `logdensity_rel` cancels improper `Lebesgue()` at compile time and allocates 0 bytes!
        m_target = @model y_obs begin
            α ~ Lebesgue()
            β ~ Normal(0.0, 10.0)
            y ~ Normal(α + β, 1.0)
        end
        m_prop = @model begin
            α ~ Lebesgue()
            β ~ Normal(2.0, 0.8)
        end
        t_post = m_target(2.5) | (y = 2.5,)
        p_mc = m_prop()
        pt = (α = 1.2, β = 1.4)

        @test logdensity_rel(t_post, p_mc, pt) ≈
              logdensityof(Normal(2.6, 1.0), 2.5) + logdensity_rel(Normal(0.0, 10.0), Normal(2.0, 0.8), 1.4)
        _measure_rel_allocs(t_post, p_mc, pt)
        @test _measure_rel_allocs(t_post, p_mc, pt) == 0

        # Differentiable with ForwardDiff at 0 bytes too!
        g_β = ForwardDiff.derivative(b -> logdensity_rel(t_post, p_mc, (α = 1.2, β = b)), 1.4)
        @test g_β ≈ ForwardDiff.derivative(
            b -> logdensityof(Normal(1.2 + b, 1.0), 2.5) + logdensity_rel(Normal(0.0, 10.0), Normal(2.0, 0.8), b),
            1.4,
        )
    end
end
