# Standalone tests for `src/frontend/lowering.jl`, the isolated adapter around
# `Base.JuliaLowering` and `Base.JuliaSyntax`.

module LoweringModprobe
scale_factor() = 42.0
end

@testset "JuliaLowering front-end adapter" begin
    @testset "unique BindingIds across shadowing, loops, and closures" begin
        ex = quote
            x = 1.0
            let x = 2.0
                y = x + 1.0
            end
            for i in 1:3
                f = v -> v + i + x
                x = f(1.0)
            end
            return x
        end
        ls = Tilde.lower_model_syntax(@__MODULE__, [:n], ex; source = LineNumberNode(100, Symbol("sample.jl")))
        @test ls.src == Tilde.SourceRef(Symbol("sample.jl"), 100)
        @test length(ls.arg_ids) == 1
        @test ls.bindings[ls.arg_ids[1]].name === :n
        @test ls.bindings[ls.arg_ids[1]].kind === :argument

        x_bindings = [b for b in values(ls.bindings) if b.name === :x && b.kind === :local]
        @test length(x_bindings) == 2
        @test x_bindings[1].id != x_bindings[2].id
        # One `x` is captured by `f` and reassigned in the loop; the `let`-shadowed `x` is not captured.
        @test any(b -> b.is_captured && !b.is_assigned_once, x_bindings)
        @test any(b -> !b.is_captured && b.is_assigned_once, x_bindings)
    end

    @testset "~ site tagging binds new locals and lowers x[end] without closures" begin
        ex = quote
            a ~ Normal(μ = scale_factor())
            arr[end] ~ Normal(μ = a)
            (tup, my_lens) ~ Normal()
            return arr
        end
        ls = Tilde.lower_model_syntax(LoweringModprobe, [:arr, :tup, :my_lens], ex)
        a_bins = [b for b in values(ls.bindings) if b.name === :a]
        @test length(a_bins) == 1
        @test only(a_bins).kind === :local
        @test only(a_bins).is_assigned

        sf_bins = [b for b in values(ls.bindings) if b.name === :scale_factor]
        @test length(sf_bins) == 1
        @test only(sf_bins).kind === :global
        @test only(sf_bins).mod === LoweringModprobe

        # `arr[end] ~ ...` lowers `end` to `top.lastindex` with zero inner lambdas
        lambdas = Tilde.JNode[]
        function collect_lambdas!(n::Tilde.JNode)
            n.head === :lambda && push!(lambdas, n)
            for c in n.children
                collect_lambdas!(c)
            end
        end
        collect_lambdas!(ls.root_lambda)
        @test length(lambdas) == 1 # only `root_lambda` itself!
    end

    @testset "property destructuring and type declarations are tracked" begin
        ex = quote
            s = 0
            s::Int = 2
            (; u) = (u = 10,)
            return (s, u)
        end
        ls = Tilde.lower_model_syntax(@__MODULE__, Symbol[], ex)
        s_bin = only([b for b in values(ls.bindings) if b.name === :s && b.kind === :local])
        u_bin = only([b for b in values(ls.bindings) if b.name === :u && b.kind === :local])
        @test s_bin.has_type_decl
        @test !u_bin.has_type_decl
        @test u_bin.id in ls.property_destruct_targets
        @test !(s_bin.id in ls.property_destruct_targets)
    end

    @testset "surface errors include file:line provenance" begin
        ln = LineNumberNode(77, Symbol("my_bad_model.jl"))

        # Embedded `LineNumberNode`s report their exact real file:line
        err_tilde = (@test_throws ArgumentError Tilde.lower_model_syntax(
            @__MODULE__,
            Symbol[],
            :(begin y = map(i -> (z ~ Normal()), 1:3) end);
            source = ln,
        )).value
        @test occursin("inside a lambda", err_tilde.msg)
        @test occursin("lowering.jl:", err_tilde.msg)

        # Line-stripped ASTs fall back to the supplied `source` LineNumberNode
        err_stripped = (@test_throws ArgumentError Tilde.lower_model_syntax(
            @__MODULE__,
            Symbol[],
            Base.remove_linenums!(:(begin y = map(i -> (z ~ Normal()), 1:3) end));
            source = ln,
        )).value
        @test occursin("my_bad_model.jl:77", err_stripped.msg)

        err_outer = (@test_throws ArgumentError Tilde.lower_model_syntax(
            @__MODULE__,
            Symbol[],
            :(begin i = 0; for outer i in 1:3; end end);
            source = ln,
        )).value
        @test occursin("for outer i", err_outer.msg)
        @test occursin("lowering.jl:", err_outer.msg)

        err_goto = (@test_throws ArgumentError Tilde.lower_model_syntax(
            @__MODULE__,
            Symbol[],
            :(begin @label a; @goto a end);
            source = ln,
        )).value
        @test occursin("@goto", err_goto.msg)
        @test occursin("lowering.jl:", err_goto.msg)

        err_arg_fn = (@test_throws ArgumentError Tilde.lower_model_syntax(
            @__MODULE__,
            [:g],
            :(begin g() = 1; return g() end);
            source = ln,
        )).value
        @test occursin("argument", err_arg_fn.msg)
    end
end
