using Test
using Tilde
using MeasureTheory
using ForwardDiff
using LinearAlgebra: dot
using Random

import MeasureTheory.Symbolic as MTS

# Whether the evaluation of `cld` is given arrays with `n` rows, the size of the data. If it
# isn't, the cost of an evaluation can't grow with the data. (Being given one doesn't mean
# that it loops over it: a grouped plan keeps the data to look up its groups.) Loops over the
# parameters, such as a prior on a coefficient vector, are fine.
holds_data(cld, n) = any(v -> v isa AbstractArray && size(v, 1) == n, Tilde.staged_summaries(cld))

# The README's regression, in five models. Model bodies look up other models as globals, so
# these are defined at the top level.
staging_noise = @model (μ, σ) begin
    y ~ Normal(μ, σ)
    return y
end
staging_measurement = @model (sensor, value) begin
    y ~ sensor(value)
    return y
end
staging_line = @model begin
    α ~ Normal()
    β ~ Normal()
    return x -> α + β * x
end
staging_observations = @model (f, sensor, x) begin
    y ~ For(x) do xi
        staging_measurement(; sensor, value = f(xi))
    end
    return y
end
staging_regression = @model (functions, x) begin
    f ~ functions
    σ ~ Exponential(1.0)
    y ~ staging_observations(f = f, sensor = (μ -> staging_noise(; μ, σ)), x = x)
    return y
end

# `compile_logdensity` used to catch every error from MeasureTheory, so a change to the
# MeasureTheory interface made every model quietly evaluate unstaged. These tests check
# that models MeasureTheory can stage are staged, and that a fallback says why.
@testset "compile_logdensity stages what MeasureTheory can stage" begin
    @testset "A regression written in five models" begin
        xs, ys = [0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 4.0, 7.0]
        post = staging_regression(functions = staging_line(), x = xs) | (y = ys,)
        cld = compile_logdensity(post)
        @test cld isa CompiledLogDensity
        @test is_staged(cld)
        @test fallback_reason(cld) === nothing
        @test explain_logdensity(post).is_staged

        θ = (f = (α = 1.0, β = 2.0), σ = 1.0)
        @test cld(θ) ≈ logdensityof(post, θ) rtol = 1e-12
        cld(θ)
        @test (@allocated cld(θ)) == 0

        v = [1.0, 2.0, 1.0]
        ℓ(density) = v -> logdensityof(density, (f = (α = v[1], β = v[2]), σ = v[3]))
        @test ForwardDiff.gradient(ℓ(cld), v) ≈ ForwardDiff.gradient(ℓ(post), v) rtol = 1e-10

        # Correcting the third response removes a penalty of 1 / (2σ²)
        ys2 = [1.0, 3.0, 5.0, 7.0]
        cld2 = recondition(cld, (y = ys2,))
        @test is_staged(cld2)
        post2 = staging_regression(functions = staging_line(), x = xs) | (y = ys2,)
        @test cld2(θ) ≈ logdensityof(post2, θ) rtol = 1e-12
        @test cld2(θ) - cld(θ) ≈ 0.5
    end

    @testset "A fallback says why" begin
        m = @model begin
            μ ~ Normal()
            k = 0
            while k < 2
                k += 1
            end
            y ~ Normal(μ, 1.0)
        end
        post = m() | (y = 1.0,)
        cld = compile_logdensity(post)
        @test cld isa FallbackCompiledLogDensity
        @test !is_staged(cld)
        @test occursin("while", fallback_reason(cld))
        @test explain_logdensity(post).fallback_reason == fallback_reason(cld)
        @test cld((μ = 0.3,)) ≈ logdensityof(post, (μ = 0.3,))
        @test fallback_reason(recondition(cld, m() | (y = 2.0,))) == fallback_reason(cld)
        # New data alone are enough, as for a staged density
        @test recondition(cld, (; y = 2.0))((μ = 0.3,)) ≈ logdensityof(m() | (; y = 2.0), (μ = 0.3,))
    end

    @testset "Removed keywords still work, with a deprecation" begin
        m = @model n begin
            μ ~ Normal()
            y ~ Normal(μ, 1.0)^n
        end
        post = m(3) | (y = [1.0, 2.0, 3.0],)
        cld = @test_deprecated compile_logdensity(post; stabilize = true, unroll_threshold = 16)
        @test is_staged(cld)
    end
end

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
        # The loop over the `N = 400` observations becomes a least-squares summary. What is left
        # loops over the `P = 4` coefficients only.
        @test any(v -> v isa MeasureTheory.SymbolicCodegen.LeastSquares, Tilde.staged_summaries(cld1))
        @test !holds_data(cld1, N)
        @test MTS.preparation_counts(staged_runner(cld1))[1] == 1
        @test MTS.preparation_counts(staged_runner(cld1))[2] == 1

        θ = (β = [0.9, -0.6, 0.4, 1.4], σ = 0.5)
        @test cld1(θ) ≈ logdensityof(post1, θ) rtol = 1e-12
        cld1(θ)
        @test (@allocated cld1(θ)) == 0

        # Re-conditioning on new `y2` reuses `qr(X)`: the first stage was computed once
        y2 = copy(y1) .- 0.75
        cld2 = recondition(cld1, (; y = y2))
        @test MTS.preparation_counts(staged_runner(cld2))[1] == 1
        @test MTS.preparation_counts(staged_runner(cld2))[2] == 2
        @test cld2(θ) ≈ logdensityof(m_reg(X_mat) | (; y = y2), θ) rtol = 1e-12

        # In-place mutation of `y2` detected by content fingerprint on `recondition`!
        y2[1] += 25.0
        cld3 = recondition(cld2, (; y = y2))
        @test MTS.preparation_counts(staged_runner(cld3))[1] == 1
        @test MTS.preparation_counts(staged_runner(cld3))[2] == 3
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
        # Counts for each of the 4 distinct covariate patterns
        @test any(v -> v isa AbstractVector{<:Real} && length(v) == 4, Tilde.staged_summaries(cld_lr))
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
        # The loop over 500 homes becomes one over the 10 county summaries
        @test is_staged(cld_hier)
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
        @test !holds_data(cld_sub, N)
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
        @test !holds_data(cld_bc, N)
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
        @test !holds_data(cld_nl, N)
        @test cld_nl(θ_flat) ≈ cld_bc(θ_flat) rtol = 1e-12
        cld_nl(θ_flat)
        @test (@allocated cld_nl(θ_flat)) == 0

        # 15d. Both QR (`prefer_qr = true`) and Cauchy/Fubini/Tabulate Gram (`prefer_qr = false`) + multi-matrix WLS
        cld_gram = compile_logdensity(post_bc; workload = MTS.Workload(prefer_qr = false))
        @test is_staged(cld_gram)
        @test !holds_data(cld_gram, N)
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
        @test !holds_data(cld_wls2, N)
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

@testset "`recondition` is the same as compiling again" begin
    through = @model f begin
        a ~ Normal()
        x ~ f(a)
    end
    unrelated = @model f begin
        a ~ Normal()
        x ~ Normal(a, 5)
    end
    from = @model d begin
        a ~ d
        x ~ Normal(a, 1)
    end
    part = @model c begin
        y ~ Normal(c, 1)
    end
    outer = @model p begin
        z ~ p
        x ~ Normal(z.y, 1)
    end
    two = @model begin
        a ~ Normal()
        b ~ Normal()
        x ~ Normal(a + b, 1)
    end
    times(c) = a -> Normal(c * a, 1)
    times_sum(v) = a -> Normal(sum(v) * a, 1)
    x = (; x = 0.5)
    pars = (; a = 1.0, b = 0.1, z = (; y = 0.2))
    @testset "$what" for (what, old, new) in (
        ("a function that captures another value", through(times(2.0)) | x, through(times(3.0)) | x),
        ("another function", through(times(2.0)) | x, through(a -> Normal(a, 2)) | x),
        ("another model", through(times(2.0)) | x, unrelated(times(2.0)) | x),
        ("a measure", from(Normal(0, 1)) | x, from(Normal(0, 3)) | x),
        ("a submodel", outer(part(1.0)) | x, outer(part(2.0)) | x),
        ("one more observed", two() | x, two() | (; x = 0.5, b = 2.0)),
        ("one less observed", two() | (; x = 0.5, b = 2.0), two() | x),
    )
        compiled = compile_logdensity(old)
        @test is_staged(compiled)
        @test compiled(pars) ≈ logdensityof(old, pars)
        again = recondition(compiled, new)
        @test is_staged(again)
        @test again(pars) ≈ logdensityof(new, pars)
        # And back
        @test recondition(again, old)(pars) ≈ logdensityof(old, pars)
    end
    @test recondition(compile_logdensity(two() | x), (; x = 0.5, b = 2.0))(pars) ≈
          logdensityof(two() | (; x = 0.5, b = 2.0), pars)
    all_pars = (; a = 1.0, b = 0.1, x = 0.5)
    @test recondition(compile_logdensity(two() | x), two())(all_pars) ≈ logdensityof(two(), all_pars)

    # A function can also capture an array that changes
    v = [1.0, 1.0]
    post = through(times_sum(v)) | x
    compiled = compile_logdensity(post)
    v .= 3.0
    @test recondition(compiled, post)(pars) ≈ logdensityof(post, pars)
    @test recondition(compiled, (; x = 0.7))(pars) ≈ logdensityof(through(times_sum(v)) | (; x = 0.7), pars)

    # The options stay the same
    unoptimized = compile_logdensity(through(times(2.0)) | x; optimize = false)
    @test !is_staged(recondition(unoptimized, through(times(3.0)) | x))

    # New data and numbers don't compile anything
    numbers = @model (s, n) begin
        a ~ Normal(0, s)
        x ~ Normal(a, 1)^n
    end
    for (old, new) in (
        (through(times(2.0)) | x, through(times(2.0)) | (; x = 0.7)),
        (through(times_sum(v)) | x, through(times_sum(v)) | (; x = 0.7)),
        (numbers(1.0, 2) | (; x = [0.1, 0.2]), numbers(2.0, 3) | (; x = [0.1, 0.2, 0.3])),
        (from(Normal(0, 1)) | x, from(Normal(0, 1)) | (; x = 0.7)),
    )
        compiled = compile_logdensity(old)
        again = recondition(compiled, new)
        @test staged_runner(again) === staged_runner(compiled)
        @test again(pars) ≈ logdensityof(new, pars)
    end
end
