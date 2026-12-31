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

# Globals used in the left-hand side of `~` and of indexed assignments, with
# different definitions in two modules.
module LhsA
using Tilde
const idx = 2
pick(i) = i + 1
const sampled = @model begin
    x = zeros(3)
    x[idx] ~ Normal()
    return x
end
const picked = @model begin
    x = zeros(3)
    x[pick(1)] ~ Normal()
    return x
end
const captured = @model begin
    x = zeros(3)
    x[idx] ~ Normal()
    return map(i -> i * idx, 1:2)
end
const assigned = @model begin
    x = zeros(3)
    x[idx] = 5.0
    x[pick(1)] += 1.0
    return x
end
end

module LhsB
using Tilde
const idx = 3
pick(i) = i + 2
const sampled = @model begin
    x = zeros(3)
    x[idx] ~ Normal()
    return x
end
const picked = @model begin
    x = zeros(3)
    x[pick(1)] ~ Normal()
    return x
end
const captured = @model begin
    x = zeros(3)
    x[idx] ~ Normal()
    return map(i -> i * idx, 1:2)
end
const assigned = @model begin
    x = zeros(3)
    x[idx] = 5.0
    x[pick(1)] += 1.0
    return x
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
        if Base.JLOptions().code_coverage == 0
            @test normalized_llvm(logdensityof, (typeof(post1), typeof(pars))) ==
                  normalized_llvm(logdensityof, (typeof(post2), typeof(pars)))
        else
            # `--code-coverage` injects counter stores into top-level `f1`/`f2`
            # (blocking SIMD vectorization) while stripped RGFs vectorize; compare
            # uninstrumented codegen in a `--code-coverage=none` subprocess.
            load_path = join(Base.load_path(), Sys.iswindows() ? ';' : ':')
            script = """
            using Tilde
            include($(repr(joinpath(@__DIR__, "llvm_utils.jl"))))
            f1(a, x) = x^2 + a
            f2(a, x) = x * a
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
            @assert Base.JLOptions().code_coverage == 0
            @assert normalized_llvm(logdensityof, (typeof(post1), typeof(pars))) ==
                    normalized_llvm(logdensityof, (typeof(post2), typeof(pars)))
            """
            cmd = addenv(
                `$(Base.julia_cmd()) --startup-file=no --code-coverage=none -e $script`,
                "JULIA_LOAD_PATH" => load_path,
            )
            @test success(cmd)
        end
    end

    @testset "For with do-block" begin
        m = @model begin
            x ~ For(3) do j
                Normal(μ = j)
            end
        end

        @test logdensityof(m(), rand(m())) isa Float64

        # Level 1 IR preserves transparent `L1Lambda` (params, captures, body, and fallback_rgf)
        ir = Tilde.model_ir(m)
        site = only(s for s in ir.body.stmts if s isa Tilde.L1Site)
        @test site.measure isa Tilde.L1Measure
        @test site.measure.head === :for
        lam = site.measure.args[1]
        @test lam isa Tilde.L1Lambda
        @test length(lam.params) == 1
        @test ir.bindings[lam.params[1]].name === :j
        @test isempty(lam.captures)
        @test lam.body isa Tilde.L1KwCall

        # Zero-allocation ForwardDiff.Dual logdensity on `d^n` and `For`
        m_pow_for = @model (xs, n) begin
            μ ~ Normal()
            y ~ Normal(μ, 1.0)^n
            z ~ For(1:n) do i
                Normal(μ + xs[i], 1.0)
            end
        end
        xs_pf = collect(1.0:20.0)
        obs_pf = (y = zeros(20), z = zeros(20))
        post_pf = m_pow_for(xs_pf, 20) | obs_pf
        dual_μ = Tilde.MeasureTheory.Symbolic !== nothing ? nothing : nothing
        import ForwardDiff
        dval = ForwardDiff.Dual(0.5, 1.0)
        @test logdensityof(post_pf, (μ = dval,)) ≈
              logdensityof(Normal(), dval) +
              sum(logdensityof(Normal(dval, 1.0), 0.0) for _ in 1:20) +
              sum(logdensityof(Normal(dval + xs_pf[i], 1.0), 0.0) for i in 1:20)
        alloc_pf = @allocated logdensityof(post_pf, (μ = dval,))
        @test alloc_pf == 0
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

    @testset "typed lambda argument captures local type variable" begin
        m = @model begin
            T = Float64
            f = (x::T) -> x + 1.0
            g = y -> ((z::T) -> z + y)(2.0)
            return (f(3.0), g(4.0))
        end

        @test predict(m(), NamedTuple()) == (4.0, 6.0)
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

    @testset "globals in a left-hand side use their own module's definitions" begin
        x = (x = [1.0, 2.0, 3.0],)
        @test predict(LhsA.sampled(), x) == [0.0, 2.0, 0.0]
        @test predict(LhsB.sampled(), x) == [0.0, 0.0, 3.0]
        @test predict(LhsA.picked(), x) == [0.0, 2.0, 0.0]
        @test predict(LhsB.picked(), x) == [0.0, 0.0, 3.0]
        @test predict(LhsA.captured(), x) == [2, 4]
        @test predict(LhsB.captured(), x) == [3, 6]
        @test predict(LhsA.assigned(), NamedTuple()) == [0.0, 6.0, 0.0]
        @test predict(LhsB.assigned(), NamedTuple()) == [0.0, 0.0, 6.0]
    end

    @testset "expanding the same model twice gives one body" begin
        # Two identical literals, each lifted to its own function objects.
        n1 = @model a begin
            return [x * a for x in 1:2]
        end
        n2 = @model a begin
            return [x * a for x in 1:2]
        end

        @test typeof(n1) === typeof(n2)
        @test n1.body === n2.body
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

        ret_typed = :(@model begin
            g()::Int = 1
            return g()
        end)
        @test expansion_error(ret_typed) isa ArgumentError

        where_fn = :(@model begin
            g(x::T) where {T} = 1
            return g(1)
        end)
        @test expansion_error(where_fn) isa ArgumentError
    end
end

@testset "Models print the way they are written" begin
    m = @model (x, σ) begin
        α ~ Normal(μ = 0.0, σ = 2.0)
        for i in eachindex(x)
            η = α + x[i]
            y[i] ~ Normal(η, σ)
        end
    end
    @test string(m) == """
    @model (x, σ) begin
        α ~ Normal(μ = 0.0, σ = 2.0)
        for i = eachindex(x)
            η = α + x[i]
            y[i] ~ Normal(η, σ)
        end
    end"""
    @test occursin("\n    α = 2.0\n", string(intervene(m; α = 2.0)))

    noise = @model (μ, σ) begin
        y ~ Normal(μ, σ)
    end
    outer = @model σ begin
        μ ~ Normal()
        z ~ noise(; μ, σ)
        w ~ noise(; μ = 1.0, σ)
    end
    @test occursin("(; μ, σ)", string(outer))
    @test occursin("(; μ = 1.0, σ)", string(outer))
    @test string(@model begin
        x ~ Normal()
    end) == "@model begin\n    x ~ Normal()\nend"

    # A function that came out of a model prints its source and what it uses
    line = @model begin
        α ~ Dirac(1.0)
        β ~ Dirac(2.0)
        return x -> α + β * x
    end
    f = predict(line())
    @test f(3.0) == 7.0
    @test repr(f) == "x -> α + β * x, with α = 1.0, β = 2.0"
    @test repr(MIME"text/plain"(), f) == repr(f)

    # Names that lowering made up aren't shown
    looped = @model (group, C) begin
        α ~ Normal(0, 1)
        β ~ Normal(0, 1)^C
        for i in eachindex(group)
            y[i] ~ Bernoulli(logitp = α + β[group[i]])
        end
    end
    @test occursin("y[i] ~ Bernoulli(logitp = α + β[group[i]])", repr(looped))
    @test !occursin("tmp", repr(looped))
end
