# Lambdas, do-blocks, local functions and comprehensions in a model body are
# lifted to runtime-generated functions when `@model` runs, and are called
# through `Tilde.Closure`.
include("llvm_utils.jl")

# The twin of the lambdas in "comprehension and map are zero-overhead".
f1(a, x) = x^2 + a
f2(a, x) = x * a

module InnerMod
using Tilde

const inner = @model n begin
    z ~ Normal()^n
    s = sum([zi^2 for zi in z])
    return s
end

# `sq` exists only here, so the comprehension must resolve it in this module.
sq(x) = x^2

const inner_local = @model n begin
    z ~ Normal()^n
    return sum([sq(zi) for zi in z])
end
end

# The same body text in two modules, with different definitions of `scale`.
module ClosA
using Tilde
scale() = 1.0
const m = @model begin
    return sum(map(i -> i * scale(), 1:2)) + sum([scale() for _ in 1:1])
end
end

module ClosB
using Tilde
scale() = 100.0
const m = @model begin
    return sum(map(i -> i * scale(), 1:2)) + sum([scale() for _ in 1:1])
end
end

# The runtime-generated functions of the closures lifted from a model body.
function lifted_functions(x)
    x isa Tilde.RuntimeGeneratedFunctions.RuntimeGeneratedFunction && return Any[x]
    x isa Expr || return Any[]
    return reduce(vcat, map(lifted_functions, x.args); init = Any[])
end

# The exception a macro threw while `ex` was expanded.
function expansion_error(ex)
    try
        macroexpand(@__MODULE__, ex)
    catch err
        return err isa LoadError ? err.error : err
    end
    return nothing
end

@testset "Closures" begin
    @testset "comprehension and map are zero-overhead" begin
        m1 = @model xs begin
            a ~ Normal()
            c = sum([x^2 + a for x in xs])
            s = sum(map(x -> x * a, xs))
            y ~ Normal(μ = c + s)
        end

        m2 = @model xs begin
            a ~ Normal()
            c = sum(collect(Base.Generator(Base.Fix1(f1, a), xs)))
            s = sum(map(Base.Fix1(f2, a), xs))
            y ~ Normal(μ = c + s)
        end

        xs = randn(5)
        post1 = m1(xs) | (y = 1.0,)
        post2 = m2(xs) | (y = 1.0,)
        pars = (a = 0.3,)

        @test (@inferred logdensityof(post1, pars)) ≈ (@inferred logdensityof(post2, pars))
        @test normalized_llvm(logdensityof, (typeof(post1), typeof(pars))) ==
              normalized_llvm(logdensityof, (typeof(post2), typeof(pars)))
    end

    @testset "For with do-block" begin
        m = @model begin
            x ~ For(3) do j
                Normal(μ = j)
            end
        end

        @test logdensityof(m(), rand(m())) isa Float64
    end

    @testset "multi-iterator comprehension" begin
        m = @model begin
            return [i * j for i in 1:2, j in 1:3]
        end

        @test size(predict(m(), NamedTuple())) == (2, 3)
        @test predict(m(), NamedTuple()) == [i * j for i in 1:2, j in 1:3]
    end

    @testset "filtered comprehension" begin
        m = @model begin
            return [x for x in -2:2 if x > 0]
        end

        @test predict(m(), NamedTuple()) == [1, 2]
    end

    @testset "nested lambdas" begin
        m = @model begin
            return map(i -> sum(map(j -> i * j, 1:2)), 1:3)
        end

        @test predict(m(), NamedTuple()) == [3, 6, 9]
    end

    @testset "empty tuple in a body" begin
        # A lambda that captures nothing is built from an empty tuple.
        m = @model begin
            e = ()
            return (e, map(() -> 1, ()))
        end

        @test predict(m(), NamedTuple()) == ((), ())
    end

    @testset "named local function" begin
        m = @model k begin
            add_k(x) = x + k
            function twice(x)
                return 2x
            end
            return twice(add_k(1))
        end

        @test predict(m(10), NamedTuple()) == 22
    end

    @testset "submodel from another module with comprehension" begin
        outer = @model begin
            w ~ InnerMod.inner(3)
        end

        @test logdensityof(outer(), rand(outer())) isa Float64

        outer_local = @model begin
            w ~ InnerMod.inner_local(3)
        end

        @test logdensityof(outer_local(), rand(outer_local())) isa Float64
    end

    @testset "lambdas use their own module's globals" begin
        @test predict(ClosA.m(), NamedTuple()) == 4.0
        @test predict(ClosB.m(), NamedTuple()) == 400.0
    end

    @testset "expanding the same model twice gives one body" begin
        src = :(@model a begin
            y ~ Normal(μ = sum(map(x -> x * a, 1:3)))
        end)
        mod = Module(:ClosureTwice)
        Core.eval(mod, :(using Tilde))
        m1 = Core.eval(mod, src)
        m2 = Core.eval(mod, src)

        @test typeof(m1) === typeof(m2)
        @test m1.body === m2.body
        ℓ = Base.invokelatest(logdensityof, m2(2.0) | (y = 12.0,), NamedTuple())
        @test ℓ ≈ logdensityof(Normal(μ = 12.0), 12.0)

        # Two identical literals in this module.
        n1 = @model a begin
            return [x * a for x in 1:2]
        end
        n2 = @model a begin
            return [x * a for x in 1:2]
        end
        @test typeof(n1) === typeof(n2)
        @test predict(n2(3), NamedTuple()) == [3, 6]
    end

    @testset "setreturn lifts a lambda in the new return value" begin
        m = @model begin
            x ~ Normal()
        end
        m2 = setreturn(m, :(map(i -> i * x, 1:2)))

        @test predict(m2(), (x = 2.0,)) == [2.0, 4.0]
    end

    @testset "a closure holds only its captured values" begin
        m = @model a begin
            return map(x -> x * a, 1:2)
        end
        f = only(lifted_functions(m.body))

        @test isbits(Tilde.Closure(f, (1.0,)))
        @test sizeof(Tilde.Closure(f, (1.0,))) == sizeof(1.0)

        shown = sprint(show, m)
        @test occursin("->", shown)
        @test !occursin("RuntimeGeneratedFunction", shown)
    end

    @testset "~ inside lambda is rejected" begin
        ex = :(@model begin
            y = map(i -> (z ~ Normal()), 1:3)
        end)
        @test_throws Exception macroexpand(@__MODULE__, ex)
        err = expansion_error(ex)
        @test err isa ArgumentError
        @test occursin("inside a lambda", sprint(showerror, err))

        comprehension = :(@model begin
            y = [(z ~ Normal()) for i in 1:3]
        end)
        @test expansion_error(comprehension) isa ArgumentError
    end

    @testset "recursive local function is rejected" begin
        ex = :(@model begin
            fact(n) = n <= 1 ? 1 : n * fact(n - 1)
            return fact(3)
        end)
        err = expansion_error(ex)
        @test err isa ArgumentError
        @test occursin("fact", sprint(showerror, err))
    end
end
