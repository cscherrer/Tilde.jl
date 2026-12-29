# `Tilde.pdmp_functions`, from the ZigZagBoomerang + ForwardDiff extension.
using ForwardDiff
using ZigZagBoomerang
using LinearAlgebra: dot
using StableRNGs

# The logistic regression of `benchmarks/bouncy.jl`
zzb_lr = @model (At, y, σ) begin
    d, n = size(At)
    θ ~ Normal(σ = σ)^d
    for j in 1:n
        logitp = dot(view(At, :, j), θ)
        y[j] ~ Bernoulli(logitp = logitp)
    end
end

# Measured behind a function barrier, so only the call itself is counted
zzb_partial_allocs(F, x, i) = @allocated F.∂neglogp(x, i)
zzb_directional_allocs(F, x, v) = @allocated F.dneglogp(0.0, x, v)

@testset "ZigZagBoomerang extension" begin
    rng = StableRNG(1)
    n, d = 50, 4
    At = [ones(1, n); randn(rng, d - 1, n)]
    y = rand(rng, Bool, n)
    post = zzb_lr(At, y, 10.0) | (; y)
    F = Tilde.pdmp_functions(post)

    @test F.dim == d
    x = randn(rng, d)
    v = randn(rng, d)
    grad = -ForwardDiff.gradient(F.ℓ, x)
    @test F.ℓ(x) ≈ logdensityof(post, TV.transform(F.transform, x))

    @testset "gradient" begin
        g = similar(x)
        F.∇neglogp!(g, 0.0, x)
        @test g ≈ grad rtol = 1e-10
    end

    @testset "partials" begin
        for i in 1:d
            @test F.∂neglogp(x, i) ≈ grad[i] rtol = 1e-10
        end
        F.∂neglogp(x, 2)
        zzb_partial_allocs(F, x, 2)
        @test zzb_partial_allocs(F, x, 2) == 0
    end

    @testset "directional" begin
        value, deriv = F.dneglogp(0.0, x, v)
        @test value ≈ dot(grad, v) rtol = 1e-10
        @test value ≈ ForwardDiff.derivative(t -> -F.ℓ(x + t * v), 0.0)
        @test deriv ≈ dot(v, -ForwardDiff.hessian(F.ℓ, x) * v) rtol = 1e-10
        # `x` is already the position at time `t`
        @test F.dneglogp(0.5, x, v) == F.dneglogp(0.0, x, v)
        F.dneglogp(0.0, x, v)
        zzb_directional_allocs(F, x, v)
        @test zzb_directional_allocs(F, x, v) == 0
    end

    @testset "submodel with an array parameter" begin
        inner = @model begin
            β ~ Normal()^3
        end
        outer = @model inner begin
            a ~ inner()
            y ~ Normal(μ = sum(a.β))
        end
        H = Tilde.pdmp_functions(outer(inner = inner) | (y = 1.0,))
        z = randn(StableRNG(2), 3)
        g = -ForwardDiff.gradient(H.ℓ, z)
        @test H.∂neglogp(z, 3) ≈ g[3]
        zzb_partial_allocs(H, z, 3)
        # `logdensityof` on a model with a submodel allocates until P2 inlines concrete submodels
        @test_broken zzb_partial_allocs(H, z, 3) == 0
    end

    @testset "log-Jacobian" begin
        m = @model begin
            s ~ Exponential(λ = 1.0)
        end
        G = Tilde.pdmp_functions(m() | NamedTuple())
        z = [0.3]
        @test G.ℓ(z) ≈ logdensityof(m(), (s = exp(0.3),)) + 0.3
        @test G.∂neglogp(z, 1) ≈ -ForwardDiff.gradient(G.ℓ, z)[1]
    end

    @testset "array-argument latent site" begin
        rw = @model x begin
            x[1] ~ Normal()
            for j in 2:length(x)
                x[j] ~ Normal(μ = x[j-1])
            end
        end
        R = Tilde.pdmp_functions(rw(zeros(4)) | NamedTuple())
        z = [0.5, -1.0, 0.25, 1.5]
        g = -ForwardDiff.gradient(R.ℓ, z)
        for i in 1:4
            @test R.∂neglogp(z, i) ≈ g[i] rtol = 1e-10
        end
        R.∂neglogp(z, 2)
        zzb_partial_allocs(R, z, 2)
        @test zzb_partial_allocs(R, z, 2) == 0
    end
end
