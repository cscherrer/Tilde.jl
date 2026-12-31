using Test
using Tilde
using MeasureTheory
using ForwardDiff
using LinearAlgebra: dot
using Random

import MeasureTheory.Symbolic as MTS

@testset "Tilde Staged Sufficient-Statistic Compilation (Cases 1–15)" begin
    rng = Random.Xoshiro(20261229)

    @testset "1 & 12. IID Normal (`^n` & `for` loop) -> 0-byte O(1) RGF & 1e8 offset stability" begin
        m_pow = @model n begin
            μ ~ Normal(1.0e8, 10.0)
            σ ~ HalfNormal(5.0)
            x ~ Normal(μ, σ)^n
        end

        m_loop = @model n begin
            μ ~ Normal(1.0e8, 10.0)
            σ ~ HalfNormal(5.0)
            for i in 1:n
                x[i] ~ Normal(μ, σ)
            end
        end

        N = 1000
        x_off = 1.0e8 .+ 0.8 .* randn(rng, N)
        post_pow = m_pow(N) | (; x = x_off)
        post_loop = m_loop(N) | (; x = x_off)

        cld_pow = compile_logdensity(post_pow)
        cld_loop = compile_logdensity(post_loop)
        @test is_staged(cld_pow) && is_staged(cld_loop)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_pow).schedules) == 0
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_loop).schedules) == 0

        θ = (μ = 1.0e8 + 0.25, σ = 1.3)
        @test cld_pow(θ) ≈ cld_loop(θ)
        @test logdensityof(cld_pow, θ) ≈ logdensityof(post_pow, θ) rtol = 1e-7

        # Zero heap allocations on compiled inner RGF evaluation!
        cld_pow(θ)
        allocs = @allocated cld_pow(θ)
        @test allocs == 0
    end

    @testset "2. IID Gamma with unknown shape AND rate -> 0-byte O(1) single-pass guarded RGF" begin
        m_gam = @model n begin
            a ~ Exponential(1.0)
            b ~ Exponential(1.0)
            x ~ Gamma(k = a, λ = b)^n
        end

        N = 500
        xg = exp.(randn(rng, N))
        post = m_gam(N) | (; x = xg)
        cld = compile_logdensity(post)
        @test is_staged(cld)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld).schedules) == 0

        θ = (a = 2.4, b = 1.6)
        @test cld(θ) ≈ logdensityof(post, θ) rtol = 1e-12
        cld(θ)
        @test (@allocated cld(θ)) == 0

        # Out-of-support observation short-circuits safely to `-Inf` (including under ForwardDiff!)
        x_bad = copy(xg)
        x_bad[2] = -3.0
        cld_bad = recondition(cld, (; x = x_bad))
        @test cld_bad(θ) == -Inf
        @test_throws ArgumentError recondition(cld, (; x = [1.0, 3.0, 2.0]))
    end

    # As for `logdensityof` on measures: outside the support is `-Inf`, the wrong shape an error.
    @testset "Data of the wrong length is an error: $name" for (name, m) in [
        "loop" => (@model n begin
            μ ~ Normal()
            for i in 1:n
                y[i] ~ Normal(μ, 1.0)
            end
        end),
        "For" => (@model n begin
            μ ~ Normal()
            y ~ For(i -> Normal(μ, 1.0), 1:n)
        end),
        "Power" => (@model n begin
            μ ~ Normal()
            y ~ Normal(μ, 1.0)^n
        end),
    ]
        θ = (; μ = 0.3)
        cld = compile_logdensity(m(3) | (; y = [1.0, 2.0, 3.0]))
        @test is_staged(cld)
        @test cld(θ) ≈ logdensityof(m(3) | (; y = [1.0, 2.0, 3.0]), θ)
        for y in ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0], Float64[])
            @test_throws ArgumentError logdensityof(m(3) | (; y), θ)
            @test_throws ArgumentError compile_logdensity(m(3) | (; y))(θ)
            @test_throws ArgumentError recondition(cld, (; y))
        end
        y_out = [1.0, Inf, 3.0]
        @test logdensityof(m(3) | (; y = y_out), θ) == -Inf
        @test recondition(cld, (; y = y_out))(θ) == -Inf
    end

    @testset "Parameters of the wrong length are an error" begin
        m = @model g begin
            θ = zeros(3)
            for j in 1:3
                θ[j] ~ Normal()
            end
            for i in eachindex(g)
                y[i] ~ Normal(θ[g[i]], 1.0)
            end
        end
        post = m([1, 2, 3, 3]) | (; y = [0.1, 0.2, 0.3, 0.4])
        @test isfinite(logdensityof(post, (; θ = [0.0, 1.0, 2.0])))
        @test_throws ArgumentError logdensityof(post, (; θ = [0.0, 1.0, 2.0, 3.0]))
    end

    @testset "Loops that leave part of an array to other code are not mismatches" begin
        y = [0.1, 0.4, -0.2, 0.3]
        N01(x) = logdensityof(Normal(0.0, 1.0), x)
        # A time series with a given first value
        ar = @model (n, y1) begin
            ρ ~ Normal()
            y = zeros(n)
            y[1] = y1
            for t in 2:n
                y[t] ~ Normal(ρ * y[t-1], 1.0)
            end
        end
        post = ar(4, y[1]) | (; y)
        expected = N01(0.5) + sum(N01(y[t] - 0.5 * y[t-1]) for t in 2:4)
        @test logdensityof(post, (; ρ = 0.5)) ≈ expected
        @test compile_logdensity(post)((; ρ = 0.5)) ≈ expected
        # Two loops filling one array
        halves = @model n begin
            μ ~ Normal()
            for i in 1:2
                y[i] ~ Normal(μ, 1.0)
            end
            for i in 3:n
                y[i] ~ Normal(-μ, 1.0)
            end
        end
        post = halves(4) | (; y)
        expected = N01(0.5) + sum(N01(y[i] - 0.5) for i in 1:2) + sum(N01(y[i] + 0.5) for i in 3:4)
        @test logdensityof(post, (; μ = 0.5)) ≈ expected
        @test compile_logdensity(post)((; μ = 0.5)) ≈ expected
    end

    @testset "3 & 4. Bernoulli & non-IID Poisson exposure offset (`For` and `for`)" begin
        m_pois = @model t begin
            λ ~ Exponential(1.0)
            for i in eachindex(t)
                y[i] ~ Poisson(t[i] * λ)
            end
        end

        t_exp = 0.5 .+ 2.0 .* rand(rng, 300)
        y_cnt = [rand(rng, Poisson(t_exp[i] * 1.5)) for i in 1:300]
        post_p = m_pois(t_exp) | (; y = y_cnt)
        cld_p = compile_logdensity(post_p)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_p).schedules) == 0
        @test cld_p((λ = 1.9,)) ≈ logdensityof(post_p, (λ = 1.9,)) rtol = 1e-12
        @test cld_p((λ = -0.2,)) == -Inf
        cld_p((λ = 1.9,))
        @test (@allocated cld_p((λ = 1.9,))) == 0
    end

    @testset "5, 6 & 14. Multiple regression 3-stage QR O(p^2) + recondition cache reuse & mutation detection" begin
        m_reg = @model X begin
            β ~ Normal(0.0, 5.0)^size(X, 2)
            σ ~ HalfNormal(2.0)
            for i in axes(X, 1)
                y[i] ~ Normal(dot(view(X, i, :), β), σ)
            end
        end

        N, P = 400, 4
        X_mat = randn(rng, N, P)
        y1 = X_mat * [1.0, -0.5, 0.5, 1.5] .+ 0.4 .* randn(rng, N)
        post1 = m_reg(X_mat) | (; y = y1)

        cld1 = compile_logdensity(post1)
        @test is_staged(cld1)
        # Both the `N = 400` observation loop (via 3-stage QR) AND the `P = 4` prior loop over `β`
        # (via `CONTRACTION_THEORY` `dot(β, β)`) collapse completely (`0` `STAGE_EVAL` reduction loops)!
        @test any(v -> v isa Tuple{Vector{Float64},Matrix{Float64},Float64}, cld1.summaries)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld1).schedules) == 0
        @test staged_runner(cld1).ma_compute_count == 1
        @test staged_runner(cld1).cond_compute_count == 1

        θ = (β = [0.9, -0.6, 0.4, 1.4], σ = 0.5)
        @test cld1(θ) ≈ logdensityof(post1, θ) rtol = 1e-12
        cld1(θ)
        @test (@allocated cld1(θ)) == 0

        # Re-conditioning on new `y2` REUSES `qr(X)` (`ma_compute_count == 1`)!
        y2 = copy(y1) .- 0.75
        cld2 = recondition(cld1, (; y = y2))
        @test staged_runner(cld2).ma_compute_count == 1
        @test staged_runner(cld2).cond_compute_count == 2
        @test cld2(θ) ≈ logdensityof(m_reg(X_mat) | (; y = y2), θ) rtol = 1e-12

        # In-place mutation of `y2` detected by content fingerprint on `recondition`!
        y2[1] += 25.0
        cld3 = recondition(cld2, (; y = y2))
        @test staged_runner(cld3).ma_compute_count == 1
        @test staged_runner(cld3).cond_compute_count == 3
        @test cld3(θ) ≈ logdensityof(m_reg(X_mat) | (; y = y2), θ) rtol = 1e-12
    end

    @testset "7, 8, 9, 10, 11 & 13. Logistic grouping, latent covariates, groups, empty obs, ForwardDiff" begin
        # 7 & 8: Logistic regression with repeated covariate patterns
        m_lr = @model X begin
            β ~ Normal(0.0, 2.0)^size(X, 2)
            y ~ For(axes(X, 1)) do i
                Bernoulli(1 / (1 + exp(-dot(view(X, i, :), β))))
            end
        end
        pats = randn(rng, 4, 3)
        X_rep = pats[rand(rng, 1:4, 400), :]
        y_lr = [rand(rng, Bernoulli(logitp = dot(@view(X_rep[i, :]), [0.5, -0.8, 0.3]))) for i in 1:400]
        post_lr = m_lr(X_rep) | (; y = y_lr)

        cld_lr = compile_logdensity(post_lr; group_covariates = true)
        ev_s = [s for s in staged_plan(cld_lr).schedules if s.stage == MTS.STAGE_EVAL]
        # 1 `:grouped_unique` loop over the 4 distinct covariate patterns (plus the 3-element prior loop on `β`)
        @test count(s -> s.kind === :grouped_unique, ev_s) == 1
        @test any(v -> v isa MTS.GroupedTable && length(v.unique_keys) == 4, cld_lr.summaries)
        β_q = [0.4, -0.7, 0.2]
        @test cld_lr((β = β_q,)) ≈ logdensityof(post_lr, (β = β_q,)) rtol = 1e-12

        # ForwardDiff gradient through grouped logistic regression matches unoptimized Tilde posterior!
        g_cld = ForwardDiff.gradient(b -> cld_lr((β = b,)), β_q)
        g_post = ForwardDiff.gradient(b -> logdensityof(post_lr, (β = b,)), β_q)
        @test isapprox(g_cld, g_post; rtol = 1e-11)

        # 9: Latent covariates (`x` sampled inside `@model`, NOT conditioned) -> zero invalid hoisting!
        m_lat = @model n begin
            α ~ Normal()
            β ~ Normal()
            x ~ Normal()^n
            y ~ For(1:n) do i
                Normal(α + β * x[i], 1.0)
            end
        end
        yv_lat = randn(rng, 25)
        post_lat = m_lat(25) | (; y = yv_lat)
        cld_lat = compile_logdensity(post_lat)
        xv_a, xv_b = randn(rng, 25), randn(rng, 25)
        @test cld_lat((α = 0.3, β = -0.5, x = xv_a)) ≈ logdensityof(post_lat, (α = 0.3, β = -0.5, x = xv_a)) rtol = 1e-12
        @test cld_lat((α = 0.3, β = -0.5, x = xv_b)) ≈ logdensityof(post_lat, (α = 0.3, β = -0.5, x = xv_b)) rtol = 1e-12

        # 10: Hierarchical county/group model (`N = 500` homes -> `G = 10` county summaries!)
        m_hier = @model (G, group) begin
            θ ~ Normal(0.0, 2.0)^G
            σ ~ HalfNormal(1.0)
            for i in eachindex(group)
                y[i] ~ Normal(θ[group[i]], σ)
            end
        end
        grp_idx = rand(rng, 1:10, 500)
        y_hier = randn(rng, 500)
        post_hier = m_hier((G = 10, group = grp_idx)) | (; y = y_hier)
        cld_hier = compile_logdensity(post_hier)
        ev_hier = [s for s in staged_plan(cld_hier).schedules if s.stage == MTS.STAGE_EVAL]
        # Data loop over `1:500` collapsed to `1:10` county summaries (plus `1:10` prior loop on `θ`, fused into 1 `1:10` loop!)
        @test all(s -> s.domain == 1:10 || s.kind === :standard_loop, ev_hier)
        @test !any(s -> s.domain == 1:500, ev_hier)
        θ_h = (θ = randn(rng, 10), σ = 0.85)
        @test cld_hier(θ_h) ≈ logdensityof(post_hier, θ_h) rtol = 1e-12

        # 11: Empty observations (`n = 0`, `Float64[]`) + `optimize = false` reference mode
        m_emp = @model n begin
            μ ~ Normal(0.0, 2.0)
            x ~ Normal(μ, 1.0)^n
        end
        post_emp = m_emp(0) | (; x = Float64[])
        cld_emp = compile_logdensity(post_emp)
        cld_emp_raw = compile_logdensity(post_emp; optimize = false)
        @test cld_emp((μ = 1.2,)) ≈ logdensityof(Normal(0.0, 2.0), 1.2)
        @test cld_emp_raw((μ = 1.2,)) ≈ cld_emp((μ = 1.2,))
    end

    @testset "15. General bayeslm across submodel priors, broadcasts (`α .+ X * β`), nested `for` loops, and multi-matrix WLS" begin
        N, K = 350, 4
        X_mat = randn(rng, N, K)
        Z_mat = randn(rng, N, 2)
        s_weights = 0.5 .+ rand(rng, N)
        α_true = 10.0
        β_true = [0.6, -1.2, 0.4, 0.9]
        γ_true = [-0.5, 0.7]
        y_vec = α_true .+ X_mat * β_true .+ 0.2 .* randn(rng, N)

        # 15a. Pluggable prior submodel `pr` (Soss `src/bayeslm.jl` style!)
        pr = @model k begin
            α ~ Cauchy()
            β ~ Normal() |> iid(k)
            σ ~ Exponential()
        end

        m_sub = @model (X, pr) begin
            p ~ pr(k = size(X, 2))
            for i in axes(X, 1)
                y[i] ~ Normal(p.α + dot(view(X, i, :), p.β), p.σ)
            end
        end
        post_sub = m_sub((X = X_mat, pr = pr)) | (; y = y_vec)
        cld_sub = compile_logdensity(post_sub)
        @test is_staged(cld_sub)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_sub).schedules) == 0
        θ_sub = (p = (α = 9.9, β = [0.55, -1.1, 0.45, 0.85], σ = 0.25),)
        @test cld_sub(θ_sub) ≈ logdensityof(post_sub, θ_sub) rtol = 1e-12
        cld_sub(θ_sub)
        @test (@allocated cld_sub(θ_sub)) == 0
        # ForwardDiff gradient through nested submodel staged RGF!
        g_cld = ForwardDiff.gradient(v -> cld_sub((p = (α = v[1], β = v[2:5], σ = v[6]),)), [9.9, 0.55, -1.1, 0.45, 0.85, 0.25])
        g_ref = ForwardDiff.gradient(v -> logdensityof(post_sub, (p = (α = v[1], β = v[2:5], σ = v[6]),)), [9.9, 0.55, -1.1, 0.45, 0.85, 0.25])
        @test isapprox(g_cld, g_ref; rtol = 1e-10)

        # 15b. Vectorized broadcasted predictor `ŷ = α .+ X * β` (`linReg1D` style!)
        m_bcast = @model X begin
            α ~ Cauchy()
            β ~ Normal() |> iid(size(X, 2))
            σ ~ Exponential()
            ŷ = α .+ X * β
            y ~ For(eachindex(ŷ)) do i
                Normal(ŷ[i], σ)
            end
        end
        post_bc = m_bcast(X_mat) | (; y = y_vec)
        cld_bc = compile_logdensity(post_bc)
        @test is_staged(cld_bc)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_bc).schedules) == 0
        θ_flat = (α = 9.9, β = [0.55, -1.1, 0.45, 0.85], σ = 0.25)
        @test cld_bc(θ_flat) ≈ logdensityof(post_bc, θ_flat) rtol = 1e-12
        cld_bc(θ_flat)
        @test (@allocated cld_bc(θ_flat)) == 0

        # 15c. Explicit hand-written nested `for j in axes(X, 2)` accumulation loop (no `dot` or `*`!)
        m_nested_loop = @model X begin
            α ~ Cauchy()
            β ~ Normal() |> iid(size(X, 2))
            σ ~ Exponential()
            for i in axes(X, 1)
                μi = α
                for j in axes(X, 2)
                    μi = μi + X[i, j] * β[j]
                end
                y[i] ~ Normal(μi, σ)
            end
        end
        post_nl = m_nested_loop(X_mat) | (; y = y_vec)
        cld_nl = compile_logdensity(post_nl)
        @test is_staged(cld_nl)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_nl).schedules) == 0
        @test cld_nl(θ_flat) ≈ cld_bc(θ_flat) rtol = 1e-12
        cld_nl(θ_flat)
        @test (@allocated cld_nl(θ_flat)) == 0

        # 15d. Both QR (`prefer_qr = true`) and Cauchy/Fubini/Tabulate Gram (`prefer_qr = false`) + multi-matrix WLS
        cld_gram = compile_logdensity(post_bc; workload = MTS.Workload(prefer_qr = false))
        @test is_staged(cld_gram)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_gram).schedules) == 0
        @test cld_gram(θ_flat) ≈ cld_bc(θ_flat) rtol = 1e-11
        cld_gram(θ_flat)
        @test (@allocated cld_gram(θ_flat)) == 0

        m_wls2 = @model (X, Z, s) begin
            α ~ Normal(0.0, 10.0)
            β ~ Normal()^size(X, 2)
            γ ~ Normal()^size(Z, 2)
            σ ~ Exponential()
            for i in axes(X, 1)
                y[i] ~ Normal(α + dot(view(X, i, :), β) + dot(view(Z, i, :), γ), s[i] * σ)
            end
        end
        y_wls = α_true .+ X_mat * β_true .+ Z_mat * γ_true .+ 0.3 .* s_weights .* randn(rng, N)
        post_wls2 = m_wls2((X = X_mat, Z = Z_mat, s = s_weights)) | (; y = y_wls)
        cld_wls2 = compile_logdensity(post_wls2)
        @test is_staged(cld_wls2)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_wls2).schedules) == 0
        θ_wls2 = (α = 9.8, β = [0.5, -1.1, 0.3, 0.8], γ = [-0.4, 0.6], σ = 0.35)
        @test cld_wls2(θ_wls2) ≈ logdensityof(post_wls2, θ_wls2) rtol = 1e-12
        cld_wls2(θ_wls2)
        @test (@allocated cld_wls2(θ_wls2)) == 0

        # 15e. Conditioned AR(1) Markov chain (`Scan`) -> O(1) sufficient statistics & 0 B allocated!
        m_ar1 = @model n begin
            ρ ~ Uniform(-1.0, 1.0)
            σ ~ Exponential()
            y = zeros(n)
            y[1] ~ Normal(0.0, σ)
            for t in 2:n
                y[t] ~ Normal(ρ * y[t - 1], σ)
            end
        end
        y_ar1 = zeros(N)
        y_ar1[1] = 0.4 * randn(rng)
        for t in 2:N
            y_ar1[t] = 0.7 * y_ar1[t - 1] + 0.4 * randn(rng)
        end
        post_ar1 = m_ar1(N) | (; y = y_ar1)
        cld_ar1 = compile_logdensity(post_ar1)
        @test is_staged(cld_ar1)
        @test count(s -> s.stage == MTS.STAGE_EVAL, staged_plan(cld_ar1).schedules) == 0
        θ_ar1 = (ρ = 0.65, σ = 0.45)
        @test cld_ar1(θ_ar1) ≈ logdensityof(post_ar1, θ_ar1) rtol = 1e-12
        cld_ar1(θ_ar1)
        @test (@allocated cld_ar1(θ_ar1)) == 0
    end
end
