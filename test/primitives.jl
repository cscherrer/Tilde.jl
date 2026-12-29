# Tilde's primitives on MeasureBase 0.15's extension points.
using StableRNGs

@testset "Primitives" begin
    m = @model begin
        p ~ Uniform()
        x ~ Bernoulli(p)
    end

    @testset "out of support is -Inf" begin
        @test logdensityof(m(), (p = 1.5, x = true)) == -Inf
        # `Bernoulli(1.5)` itself throws at `false`
        @test logdensityof(m(), (p = 1.5, x = false)) == -Inf
        @test logdensityof(m(), (p = -0.5, x = true)) == -Inf
        @test logdensityof(m() | (x = false,), (p = 1.5,)) == -Inf

        nested = @model m begin
            a ~ m()
            y ~ Exponential(λ = a.p)
        end
        @test logdensityof(nested(m = m), (a = (p = -0.5, x = true), y = 1.0)) == -Inf

        @test (@inferred logdensityof(m(), (p = 0.3, x = true))) ≈ log(0.3)
        @test (@inferred logdensityof(m(), (p = 1.5, x = false))) == -Inf
        # A `Float32` site before a `Float64` one stays type-stable
        mixed = @model begin
            s ~ Exponential(λ = 1.0f0)
            a ~ Normal()
        end
        @test (@inferred logdensityof(mixed(), (s = 1.0f0, a = 0.0))) isa Float64
        @test (@inferred logdensityof(mixed(), (s = -1.0f0, a = 0.0))) === -Inf
    end

    @testset "insupportof" begin
        @test insupportof(m(), (p = 0.3, x = true))
        @test !insupportof(m(), (p = 1.5, x = true))
        @test !insupportof(m(), (p = 1.5, x = false))
        @test (@inferred insupportof(m(), (p = 0.3, x = true))) === true
        @test !insupportof(m() | (x = true,), (p = 1.5,))
    end

    @testset "rand with rng and precision" begin
        r = rand(StableRNG(1), Float32, m())
        @test r.p isa Float32
        @test rand(StableRNG(1), m()) == rand(StableRNG(1), m())
        @test rand(Float32, m()).p isa Float32
        @test (@inferred rand(StableRNG(1), m())).p isa Float64
        @test_throws ArgumentError rand(m() | (x = true,))
    end

    @testset "batches" begin
        r = rand(m()^5)
        @test r.p isa AbstractVector{Float64}
        @test length(r.p) == 5
        @test r.x isa AbstractVector{Bool}

        r32 = rand(StableRNG(1), Float32, m()^3)
        @test r32.p isa Vector{Float32}
        @test r32 == rand(StableRNG(1), Float32, m()^3)

        m2 = @model begin
            z ~ Normal()^3
        end
        rz = rand(m2()^4)
        @test size(rz.z) == (3, 4)
        @test size(rand(m2()^(4, 2)).z) == (3, 4, 2)

        # Batches of submodels are nested
        outer = @model m2 begin
            a ~ m2()
            b ~ Normal()
        end
        ro = rand(outer(m2 = m2)^4)
        @test size(ro.a.z) == (3, 4)
        @test size(ro.b) == (4,)

        # As for any MeasureBase measure
        @test_throws ArgumentError rand(m(), 5)
    end

    @testset "testvalue" begin
        @test testvalue(m()) isa NamedTuple
        @test testvalue(m()) == testvalue(m())
        @test testvalue(Float32, m()).p isa Float32
        @test keys(testvalue(m() | (x = true,))) == (:p,)
    end

    @testset "basemeasure" begin
        @test basemeasure(m()) isa ProductMeasure
        @test basemeasure(m() | (x = true,)) isa ProductMeasure
    end
end
