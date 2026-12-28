# Model bodies live in a per-module cache, keyed by a hash held in the model type.
import Pkg

module StoreA
using Tilde
scale() = 1.0
const m = @model begin
    x ~ Normal(μ = scale())
end
end

module StoreB
using Tilde
scale() = 100.0
const m = @model begin
    x ~ Normal(μ = scale())
end
end

# A package whose model is defined while precompiling, sampled from a fresh process.
function write_precompile_probe(dir)
    mkpath(joinpath(dir, "src"))
    write(
        joinpath(dir, "Project.toml"),
        """
        name = "PrecompileProbe"
        uuid = "5b0c8a52-6a0e-4a5e-9a55-2f4f3f0d9b1e"
        version = "0.1.0"

        [deps]
        Tilde = "73a6ac3c-4b34-4cca-a813-308f7589d80d"
        """,
    )
    write(
        joinpath(dir, "src", "PrecompileProbe.jl"),
        """
        module PrecompileProbe
        using Tilde

        const m = @model begin
            p ~ Uniform()
            x ~ Bernoulli(p)
        end
        end
        """,
    )
end

function run_julia(env, code)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$env -e $code`
    # `Pkg.test` restricts the load path of its children; give these the default one.
    cmd = addenv(cmd, "JULIA_LOAD_PATH" => nothing, "JULIA_PROJECT" => nothing)
    # A failure shows up as wrong output. Throwing instead would print the whole
    # environment, secrets included.
    readchomp(ignorestatus(cmd))
end

# Both calls run in the world of this function, older than anything they define.
function init_twice(mod)
    caches() = map((Symbol("#_TILDE_BODIES"), Symbol("#_RuntimeGeneratedFunctions_cache"))) do name
        Base.invokelatest(getglobal, mod, name)
    end
    Tilde.init_module!(mod)
    first_caches = caches()
    Tilde.init_module!(mod)
    return first_caches, caches()
end

function sample_precompiled_probe()
    pkg = mktempdir()
    env = mktempdir()
    write_precompile_probe(pkg)

    run_julia(
        env,
        """
        using Pkg
        Pkg.develop([
            Pkg.PackageSpec(path = $(repr(pkgdir(Tilde)))),
            Pkg.PackageSpec(path = $(repr(pkg))),
        ])
        Pkg.add(url = "https://github.com/JuliaMath/MeasureTheory.jl", rev = "cs-dev")
        using PrecompileProbe
        """,
    )

    run_julia(
        env,
        """
        id = Base.identify_package("PrecompileProbe")
        println(Base.isprecompiled(id))
        using PrecompileProbe
        println(rand(PrecompileProbe.m()).x isa Bool)
        """,
    )
end

@testset "Model storage" begin
    @testset "body round-trips through the type" begin
        m = @model begin
            p ~ Uniform()
        end

        @test Tilde.body(typeof(m)) == m.body
        @test Tilde.getmodule(typeof(m)) === @__MODULE__
        @test Tilde.type2model(typeof(m)).body == m.body
    end

    @testset "distinct bodies, distinct types" begin
        m1 = @model begin
            p ~ Uniform()
        end
        m2 = @model begin
            p ~ Normal()
        end

        @test typeof(m1) !== typeof(m2)
    end

    @testset "identical bodies on different lines share a type" begin
        m1 = @model begin
            params ~ (@model begin
                p ~ Uniform()
            end)()
        end
        m2 = @model begin
            params ~ (@model begin
                p ~ Uniform()
            end)()
        end

        @test typeof(m1) === typeof(m2)
        @test Tilde.body(typeof(m2)) == m2.body
    end

    @testset "`init_module!` is idempotent" begin
        @test Tilde.init_module!(StoreA) === nothing
        @test Tilde.body(typeof(StoreA.m)) == StoreA.m.body

        before, after = init_twice(Module(:StoreTwice))
        @test before[1] === after[1]
        @test before[2] === after[2]
    end

    @testset "a hash collision is an error" begin
        ex = :(begin
            z ~ Normal()
        end)
        other = :(begin
            z ~ Uniform()
        end)
        Tilde.init_module!(@__MODULE__)
        cache = Base.invokelatest(getglobal, @__MODULE__, Symbol("#_TILDE_BODIES"))
        cache[Tilde.body_id(ex)] = other

        @test_throws "hash collision" Tilde.register_body!(@__MODULE__, ex)

        delete!(cache, Tilde.body_id(ex))
    end

    @testset "same body text in two modules uses each module's globals" begin
        @test abs(rand(StoreA.m()).x) < 20
        @test abs(rand(StoreB.m()).x - 100) < 20
    end

    @testset "model in a module created at run time samples" begin
        mod = Module(:StoreRuntime)
        Core.eval(mod, :(using Tilde))
        Core.eval(mod, :(offset() = 100.0))
        Core.eval(mod, :(const m = @model begin
            x ~ Normal(μ = offset())
        end))

        x = Base.invokelatest(() -> rand(getglobal(mod, :m)()).x)
        @test abs(x - 100) < 20
    end

    @testset "model in a precompiled package samples" begin
        @test sample_precompiled_probe() == "true\ntrue"
    end
end
