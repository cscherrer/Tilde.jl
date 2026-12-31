# `subsample` rewrites a loop over the data into a loop over a batch of it.

using Test
using Tilde
using Random: Xoshiro
import ForwardDiff
mean(xs) = sum(xs) / length(xs)

const SS_LOOP = @model (group, C) begin
    α ~ Normal()
    β ~ Normal()^C
    for i in eachindex(group)
        η = α + β[group[i]]
        y[i] ~ Bernoulli(logitp = η)
    end
end

const SS_FOR = @model x begin
    α ~ Normal()
    β ~ Normal()
    y ~ For(x) do xi
        Normal(α + β * xi, 0.5)
    end
    return y
end

const SS_POWER = @model n begin
    μ ~ Normal()
    y ~ Normal(μ, 2.0)^n
end

# The loop starts at 2, so positions in the loop and indices of `y` differ
const SS_OFFSET = @model n begin
    μ ~ Normal()
    y[1] ~ Normal(μ, 3.0)
    for i in 2:n
        y[i] ~ Normal(μ, 1.0)
    end
end

const SS_CHAIN = @model n begin
    ρ ~ Normal()
    x[1] ~ Normal()
    for t in 2:n
        x[t] ~ Normal(ρ * x[t - 1], 1.0)
    end
end

const SS_SUM = @model n begin
    μ ~ Normal()
    s = 0.0
    for i in 1:n
        s += μ
        y[i] ~ Normal(s, 1.0)
    end
end

@testset "subsample" begin
    rng = Xoshiro(1)
    group = rand(rng, 1:3, 12)
    yb = rand(rng, Bool, 12)
    x = randn(rng, 12)
    yx = randn(rng, 12)

    cases = [
        (SS_LOOP, (; group, C = 3), yb, (α = 0.3, β = [0.1, -0.4, 0.8]), 12),
        (SS_FOR, (; x), yx, (α = 0.3, β = -0.7), 12),
        (SS_POWER, (; n = 12), yx, (μ = 0.4,), 12),
        (SS_OFFSET, (; n = 12), yx, (μ = 0.4,), 11),
    ]

    @testset "every iteration gives the full model" for (m, args, y, θ, N) in cases
        full = logdensityof(m(; args...) | (; y), θ)
        ss = subsample(m, :y)
        @test arguments(ss) == [arguments(m); :batch]
        for batch in (1:N, collect(1:N), collect(N:-1:1), (k for k in 1:N))
            @test logdensityof(ss(; args..., batch) | (; y), θ) ≈ full
        end
    end

    @testset "batches are unbiased" for (m, args, y, θ, N) in cases
        ss = subsample(m, :y)
        full = logdensityof(m(; args...) | (; y), θ)
        # Averaging over all pairs is the exact expectation over a random pair
        pairs = [[i, j] for i in 1:N for j in 1:N]
        @test mean([logdensityof(ss(; args..., batch) | (; y), θ) for batch in pairs]) ≈ full
    end

    @testset "gradients" begin
        ss = subsample(SS_FOR, :y)
        ℓ(m) = v -> logdensityof(m, (α = v[1], β = v[2]))
        full = ForwardDiff.gradient(ℓ(SS_FOR(x) | (; y = yx)), [0.3, -0.7])
        g = mean([ForwardDiff.gradient(ℓ(ss(; x, batch = [i]) | (; y = yx)), [0.3, -0.7]) for i in 1:12])
        @test g ≈ full
    end

    @testset "no allocation, and inferred" begin
        post = subsample(SS_LOOP, :y)(; group, C = 3, batch = [2, 5, 7]) | (; y = yb)
        θ = (α = 0.3, β = [0.1, -0.4, 0.8])
        f(post, θ) = @allocated logdensityof(post, θ)
        f(post, θ)
        @test f(post, θ) == 0
        @test @inferred(logdensityof(post, θ)) isa Float64
    end

    @testset "out of support is still -Inf" begin
        ss = subsample((@model n begin
            y ~ Exponential(1.0)^n
        end), :y)
        @test logdensityof(ss(; n = 3, batch = [1]) | (; y = [-1.0, 1.0, 1.0]), (;)) == -Inf
    end

    @testset "shows the rewritten loop" begin
        s = string(subsample(SS_LOOP, :y))
        @test occursin("@model (group, C, batch)", s)
        @test occursin("for i = view(eachindex(group), batch)", s)
        @test occursin("y[i] ~ reweight(Bernoulli(logitp = η), length(group) / length(batch))", s)
        @test occursin("batch", string(subsample(SS_FOR, :y)))
    end

    @testset "refuses what it can't do correctly" begin
        # Iterations that depend on each other
        @test_throws "depend on each other" subsample(SS_CHAIN, :x)
        @test_throws "depend on each other" subsample(SS_SUM, :y)
        @test_throws "not a site" subsample(SS_LOOP, :z)
        @test_throws "loop" subsample(SS_LOOP, :α)
        @test_throws "batch" subsample(subsample(SS_LOOP, :y), :y)

        ss = subsample(SS_FOR, :y)
        θ = (α = 0.3, β = -0.7)
        @test_throws ArgumentError logdensityof(ss(; x, batch = Int[]) | (; y = yx), θ)
        @test_throws BoundsError logdensityof(ss(; x, batch = [13]) | (; y = yx), θ)
        # The data must fit the whole loop, not just the batch
        @test_throws ArgumentError logdensityof(ss(; x, batch = [1]) | (; y = yx[1:5]), θ)
    end
end
