# Tilde's primitives on MeasureBase 0.15's extension points.
using MeasureBase: MeasureBase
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

    @testset "batches with array sites of random size" begin
        rag = @model begin
            n ~ Poisson(3.0)
            x ~ Normal()^(n + 1)
        end
        r = rand(StableRNG(1), rag()^4)
        @test r.n isa Vector
        @test length(r.x) == 4
        @test all(x -> x isa Vector{Float64}, r.x)
        @test length.(r.x) == r.n .+ 1
        @test !allequal(length, r.x)
    end

    @testset "batched_rand_impl sizes" begin
        m2 = @model begin
            z ~ Normal()^3
            p ~ Uniform()
        end
        ctx() = MeasureBase.GenContext{Float64}(StableRNG(1))

        # An empty size is a single variate
        one = MeasureBase.batched_rand_impl(ctx(), m2(), ())
        @test one == MeasureBase.rand_impl(ctx(), m2())
        @test one.z isa Vector{Float64}
        @test one.p isa Float64

        static_sz = (MeasureBase.static(4),)
        rs = MeasureBase.batched_rand_impl(ctx(), m2(), static_sz)
        @test rs == MeasureBase.batched_rand_impl(ctx(), m2(), (4,))
        @test size(rs.z) == (3, 4)
        @test size(rs.p) == (4,)
    end

    @testset "batch field types are inferred" begin
        ms = m()^5
        r = @inferred rand(StableRNG(1), ms)
        @test r isa @NamedTuple{p::Vector{Float64}, x::Vector{Bool}}

        mixed = @model begin
            z ~ Normal()^3
            p ~ Uniform()
        end
        ctx = MeasureBase.GenContext{Float64}(StableRNG(1))
        T = only(
            Base.return_types(
                MeasureBase.batched_rand_impl,
                typeof.((ctx, mixed(), (4,))),
            ),
        )
        # Whether array sizes match is only known at run time
        Z = Union{Matrix{Float64},Vector{Vector{Float64}}}
        @test T <: NamedTuple{(:z, :p),<:Tuple{Z,Vector{Float64}}}
    end

    @testset "testvalue" begin
        @test testvalue(m()) isa NamedTuple
        @test testvalue(m()) == testvalue(m())
        @test testvalue(Float32, m()).p isa Float32
        @test keys(testvalue(m() | (x = true,))) == (:p,)
    end

    @testset "`as` uses the observed values" begin
        # The loop doesn't say how to allocate `y`, and needn't, because `y` is observed
        loop = @model n begin
            μ ~ Normal()
            for i in 1:n
                y[i] ~ Normal(μ, 1.0)
            end
        end
        @test TV.dimension(as(loop(3) | (; y = [0.1, 0.2, 0.3]))) == 1

        # Later sites see the observed `k`, not a draw of it
        sized = @model begin
            k ~ Poisson(3.0)
            x ~ Normal()^k
        end
        @test TV.dimension(as(sized() | (; k = 7))) == 7

        # One site of a submodel is observed
        outer = @model inner begin
            a ~ inner
            z ~ Normal()^a.k
        end
        inner = @model begin
            s ~ Exponential(1.0)
            k ~ Poisson(3.0)
        end
        @test TV.dimension(as(outer(inner()) | (; a = (; k = 7)))) == 8
    end

    @testset "basemeasure" begin
        @test basemeasure(m()) isa ProductMeasure
        @test basemeasure(m() | (x = true,)) isa ProductMeasure
    end

    @testset "array and tuple site arguments" begin
        rw = @model x begin
            x[1] ~ Normal()
            for j in 2:length(x)
                x[j] ~ Normal(μ = x[j-1])
            end
        end

        x0 = zeros(3)
        mc = rw(x0)
        r1 = rand(StableRNG(1), mc)
        @test x0 == zeros(3)
        @test r1.x !== x0

        B = rand(StableRNG(1), mc^4).x
        @test size(B) == (3, 4)
        @test x0 == zeros(3)
        @test B[:, 1] != B[:, 2]

        rt = rand(StableRNG(1), rw((0.0, 0.0, 0.0))).x
        @test rt isa NTuple{3,Float64}
        @test all(!iszero, rt)

        xv = [1.0, 2.5, -0.5]
        expected_ℓ =
            logdensityof(Normal(), xv[1]) +
            logdensityof(Normal(μ = xv[1]), xv[2]) +
            logdensityof(Normal(μ = xv[2]), xv[3])
        @test logdensityof(mc, (; x = xv)) ≈ expected_ℓ
        @test logdensityof(mc | (; x = xv), NamedTuple()) ≈ expected_ℓ
        @test x0 == zeros(3)

        m2 = @model begin
            z ~ Normal()^3
        end
        @test isempty(rand(StableRNG(1), m2()^0).z)
    end
end

# `runmodel` binds its type parameters in the same scope as the model body
@testset "variables named like type parameters" begin
    m = @model N, T begin
        M ~ Normal()
        MC ~ Normal(μ = M)^N
        x ~ Normal(μ = T)
    end
    post = m(2, 0.0) | (; x = 0.0)
    pars = (; M = 0.0, MC = [0.0, 0.0])
    @test logdensityof(post, pars) ≈ 4 * logdensityof(Normal(), 0.0)
    @test keys(rand(m(2, 0.0))) == (:M, :MC, :x)

    for bad in (:(@model _ctx begin x ~ Normal() end), :(@model begin _pars ~ Normal() end))
        err = try
            macroexpand(@__MODULE__, bad)
            nothing
        catch e
            e isa LoadError ? e.error : e
        end
        @test err isa ArgumentError
        @test occursin("reserved", sprint(showerror, err))
    end
end

@testset "submodel logdensityof value" begin
    inner = @model begin
        β ~ Normal()^3
    end
    outer = @model inner begin
        s ~ Normal()
        a ~ inner()
        y ~ Normal(μ = s + sum(a.β))
    end
    post = outer(inner = inner) | (y = 1.0,)
    pars = (s = 0.2, a = (β = [0.1, 0.2, 0.3],))
    @test logdensityof(post, pars) ≈
          logdensityof(Normal(), 0.2) +
          logdensityof(Normal()^3, pars.a.β) +
          logdensityof(Normal(μ = 0.8), 1.0)
end
