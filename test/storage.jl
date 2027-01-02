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

# Packages used to check what survives precompilation. `PrecompileProbe` only
# registers bodies in its own module; `DerivedProbe` derives a model from one of
# `PrecompileProbe`'s at top level.
const TILDE_UUID = "73a6ac3c-4b34-4cca-a813-308f7589d80d"
const PROBE_UUID = "5b0c8a52-6a0e-4a5e-9a55-2f4f3f0d9b1e"
const DERIVED_UUID = "8e2d4a31-0c7f-4f0b-8a43-6b1d9c2e7f54"

const PROBE_SOURCE = """
const m = @model begin
    p ~ Uniform()
    x ~ Bernoulli(p)
end

const returning = @model begin
    p ~ Uniform()
    return p
end

# Derived in the module that is being compiled.
const derived = Tilde.dropreturn(@model begin
    q ~ Uniform()
    return q
end)

# Lifted closures, calling a function of this module.
scale() = 2.0
const lifted = @model n begin
    p ~ Uniform()
    return sum([p * i for i in 1:n]) + sum(map(i -> i * scale(), 1:n))
end

# Submodel referencing another top-level model in this precompiled module.
const composed = @model begin
    r ~ returning()
    y ~ Bernoulli(r)
end
"""

const DERIVED_SOURCE = """
using PrecompileProbe
const m2 = Tilde.dropreturn(PrecompileProbe.returning)
"""

function write_precompile_probe(dir, name, uuid, source; deps = ())
    mkpath(joinpath(dir, "src"))
    deplines = join(("$dep = \"$id\"\n" for (dep, id) in (("Tilde", TILDE_UUID), deps...)))
    write(
        joinpath(dir, "Project.toml"),
        "name = \"$name\"\nuuid = \"$uuid\"\nversion = \"0.1.0\"\n\n[deps]\n$deplines",
    )
    write(joinpath(dir, "src", "$name.jl"), "module $name\nusing Tilde\n$source\nend\n")
    return dir
end

function run_julia(env, code; errors = stderr)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$env -e $code`
    # `Pkg.test` restricts the load path of its children; give these the default one.
    cmd = addenv(
        cmd,
        "JULIA_LOAD_PATH" => nothing,
        "JULIA_PROJECT" => nothing,
        "JULIA_PKG_PRECOMPILE_AUTO" => "0",
    )
    # A failure shows up as wrong output. Throwing instead would print the whole
    # environment, secrets included.
    readchomp(pipeline(ignorestatus(cmd); stderr = errors))
end

# A temporary environment holding this Tilde (plus its local MeasureTheory/Metatheory checkouts) and `pkgs`.
function probe_env(pkgs...)
    env = mktempdir()
    # MeasureTheory loads Metatheory without binding its name, so look it up by its UUID.
    mt_mod = Base.loaded_modules[Base.PkgId(Base.UUID("e9d8d322-4543-424a-9be4-0cc815abe26c"), "Metatheory")]
    paths = [pkgdir(mt_mod), pkgdir(MeasureTheory), pkgdir(Tilde), pkgs...]
    run_julia(
        env,
        """
        using Pkg
        Pkg.develop([Pkg.PackageSpec(path = path) for path in $(repr(paths))])
        """,
    )
    return env
end

probe_package() =
    write_precompile_probe(mktempdir(), "PrecompileProbe", PROBE_UUID, PROBE_SOURCE)

# Both calls run in the world of this function, older than anything they define.
function init_twice(mod)
    caches() = map((
        Symbol("#_TILDE_BODIES"),
        Symbol("#_TILDE_IRS"),
        Symbol("#_RuntimeGeneratedFunctions_cache"),
    )) do name
        Base.invokelatest(getglobal, mod, name)
    end
    Tilde.init_module!(mod)
    first_caches = caches()
    Tilde.init_module!(mod)
    return first_caches, caches()
end

function sample_precompiled_probe()
    env = probe_env(probe_package())
    run_julia(env, "using PrecompileProbe")
    run_julia(
        env,
        """
        id = Base.identify_package("PrecompileProbe")
        println(Base.isprecompiled(id))
        using PrecompileProbe
        println(rand(PrecompileProbe.m()).x isa Bool)
        println(rand(PrecompileProbe.derived()).q isa Float64)
        # Deriving at run time, inside a function, is fine.
        using Tilde
        derive() = dropreturn(PrecompileProbe.returning)
        println(rand(derive()()).p isa Float64)
        # The lifted closures' functions survive precompilation.
        println(predict(PrecompileProbe.lifted(2), (p = 0.5,)) == 7.5)
        # Staging-time submodel inlining reads `L1Model` from the precompiled `#_TILDE_IRS` cache.
        println(logdensityof(PrecompileProbe.composed() | (y = true,), (r = (p = 0.25,),)) ≈ log(0.25))
        """,
    )
end

# What a fresh session reports when it loads and samples `DerivedProbe`.
function load_derived_probe()
    derived = write_precompile_probe(
        mktempdir(),
        "DerivedProbe",
        DERIVED_UUID,
        DERIVED_SOURCE;
        deps = (("PrecompileProbe", PROBE_UUID),),
    )
    env = probe_env(probe_package(), derived)
    errors = IOBuffer()
    run_julia(env, "using DerivedProbe; rand(DerivedProbe.m2())"; errors)
    return String(take!(errors))
end

@testset "Model storage" begin
    @testset "body round-trips through the type" begin
        m = @model begin
            p ~ Uniform()
        end

        @test isbits(m)
        @test sizeof(m) == 0
        @test isbits(m())
        @test isbits(m() | (p = 0.5,))
        @test propertynames(m) == (:args, :body)
        @test m.args == Symbol[]
        @test Tilde.body(typeof(m)) === m.body
        @test Tilde.getmodule(typeof(m)) === @__MODULE__
        @test Tilde.type2model(typeof(m)) === m
    end

    @testset "IR cache is lock-free and independent per module" begin
        mod = Module(:StoreIR)
        Tilde.init_module!(mod)
        id = UInt64(0x123456789abcdef0)
        Tilde.register_ir!(mod, id, (:test_ir, 42))
        @test Tilde.lookup_ir(mod, id) == (:test_ir, 42)
        # First registered IR wins, matching `register_body!`
        Tilde.register_ir!(mod, id, (:other_ir, 99))
        @test Tilde.lookup_ir(mod, id) == (:test_ir, 42)
        @test_throws "no model IR" Tilde.lookup_ir(mod, UInt64(0))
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
        @test before[3] === after[3]
    end

    @testset "a body can hold an array" begin
        m = @model begin
            v ~ Normal()^2
            y ~ Normal(v[1] + v[2], 1.0)
        end
        # Used to throw "hash collision", because the body didn't equal its own copy
        fixed = intervene(m; v = [1.0, 2.0])
        @test fixed === intervene(m; v = [1.0, 2.0])
        @test fixed !== intervene(m; v = [1.0, 3.0])
        @test logdensityof(fixed(), (; y = 0.5)) ≈ logdensityof(Normal(3.0, 1.0), 0.5)
    end

    @testset "a hash collision is an error" begin
        ex = :(begin
            z ~ Normal()
        end)
        other = :(begin
            z ~ Uniform()
        end)
        mod = Module(:StoreCollision)
        Tilde.init_module!(mod)
        cache = Base.invokelatest(getglobal, mod, Symbol("#_TILDE_BODIES"))
        Tilde.publish!(cache, Tilde.body_id(ex), other)

        @test_throws "hash collision" Tilde.register_body!(mod, ex)
    end

    # The program of a submodel gets its arguments by position
    @testset "models that differ only in their arguments" begin
        scaled = @model (μ, s) begin
            a ~ Normal(μ, s)
        end
        swapped = @model (s, μ) begin
            a ~ Normal(μ, s)
        end
        unused_first = @model (k, μ, s) begin
            a ~ Normal(μ, s)
        end
        unused_last = @model (μ, s, k) begin
            a ~ Normal(μ, s)
        end
        all_models = (scaled, swapped, unused_first, unused_last)
        @test allunique(typeof(m).parameters[3] for m in all_models)
        @test scaled === @model (μ, s) begin
            a ~ Normal(μ, s)
        end

        # As an argument of the outer model, so that one program can't be made for all of them
        outer = @model (sub, args) begin
            b ~ Normal()
            z ~ sub(; args..., μ = b)
        end
        closure = @model sub begin
            z ~ sub
        end
        by_name = @model (sub, t) begin
            b ~ Normal()
            z ~ sub(; μ = b, s = t)
        end
        by_position = @model (sub, t) begin
            b ~ Normal()
            z ~ sub(t, b)
        end
        θ = (; b = 0.1, z = (; a = 0.2))
        right = logdensityof(Normal(), 0.1) + logdensityof(Normal(0.1, 2.0), 0.2)
        for ℓ in (logdensityof, (m, x) -> compile_logdensity(m)(x))
            @test ℓ(by_name(scaled, 2.0), θ) ≈ right
            @test ℓ(by_name(swapped, 2.0), θ) ≈ right
            @test ℓ(by_position(swapped, 2.0), θ) ≈ right
            for (sub, args) in zip(all_models, ((; s = 2.0), (; s = 2.0), (; s = 2.0, k = 7.0), (; s = 2.0, k = 7.0)))
                @test ℓ(outer(sub, args), θ) ≈ right
                @test ℓ(closure(sub(; args..., μ = 0.1)), (; z = θ.z)) ≈ logdensityof(Normal(0.1, 2.0), 0.2)
            end
        end
        # `s` is so small that `a` is `μ`, and not the other way around
        @test rand(closure(swapped(; μ = 100.0, s = 1e-3))).z.a ≈ 100 atol = 1
    end

    @testset "a missing body is an informative error" begin
        @test_throws "no model body" Tilde.lookup_body(StoreA, UInt64(0))
    end

    @testset "reading a body does not wait for writers" begin
        id = Tilde.body_id(StoreA.m.body)
        lock(Tilde.BODIES_LOCK) do
            reader = Threads.@spawn Tilde.lookup_body(StoreA, id)
            @test timedwait(() -> istaskdone(reader), 30.0) === :ok
        end
    end

    @testset "a published snapshot is never mutated" begin
        mod = Module(:StoreSnapshot)
        Tilde.init_module!(mod)
        cache = Base.invokelatest(getglobal, mod, Symbol("#_TILDE_BODIES"))
        before = Tilde.snapshot(cache)
        id = Tilde.register_body!(mod, :(begin
            z ~ Normal()
        end))

        @test !haskey(before, id)
        @test haskey(Tilde.snapshot(cache), id)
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
        @test sample_precompiled_probe() == "true\ntrue\ntrue\ntrue\ntrue\ntrue"
    end

    @testset "deriving another package's model while precompiling is an error" begin
        report = load_derived_probe()
        @test occursin("the body would not be saved", report)
        @test !occursin("KeyError", report)
    end
end
