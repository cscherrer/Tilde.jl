# Tests for Level 1 structured IR (`L1Model`) and `TermInterface.jl` v2 protocol.

import TermInterface as TI

function check_ti_roundtrip(node)
    if TI.isexpr(node)
        hd = TI.head(node)
        ch = TI.children(node)
        md = TI.metadata(node)
        rebuilt = TI.maketerm(typeof(node), hd, ch, md)
        @test rebuilt == node
        if TI.iscall(node)
            @test TI.operation(node) !== nothing
            @test TI.arity(node) == length(TI.arguments(node))
        end
        for c in ch
            check_ti_roundtrip(c)
        end
    end
end

@testset "Structured IR (Level 1)" begin
    @testset "sites, measures, loops, conditionals, and closures lower to L1Model" begin
        m = @model (At, y, σ) begin
            d, n = size(At)
            θ ~ Normal(σ = σ)^d
            @inbounds for j in 1:n
                if j == 1
                    y[j] ~ Bernoulli(logitp = sum([θ[k] * At[k, j] for k in 1:d]))
                else
                    y[j] ~ Bernoulli(logitp = 0.0)
                    continue
                end
            end
            k = 0
            while k < 2
                k += 1
                k == 2 && break
            end
            return θ
        end

        ir = Tilde.model_ir(m)
        @test ir isa Tilde.L1Model
        @test ir.sites == [:θ, :y]
        @test ir.has_return
        @test [ir.bindings[a].name for a in ir.args] == [:At, :y, :σ]

        # Check `@inbounds for` reconstructed as `L1For(..., inbounds = true)`
        fors = [s for s in ir.body.stmts if s isa Tilde.L1For]
        @test length(fors) == 1
        fl = only(fors)
        @test fl.inbounds
        @test ir.bindings[fl.ivar].name === :j

        # Check `θ ~ Normal(σ = σ)^d` reconstructed as structural `L1Measure(:power, ...)`
        sites = [s for s in ir.body.stmts if s isa Tilde.L1Site]
        @test length(sites) == 1
        θ_site = only(sites)
        @test θ_site.path == Tilde.SitePath(:θ)
        @test θ_site.optic isa Tilde.L1IdentityOptic
        @test θ_site.measure isa Tilde.L1Measure
        @test θ_site.measure.head === :power
        inner_m = θ_site.measure.args[1]
        @test inner_m isa Tilde.L1Measure
        @test inner_m.head === :call
        @test only(inner_m.kwargs).first === :σ

        # Check `while` reconstructed as `L1While`
        whiles = [s for s in ir.body.stmts if s isa Tilde.L1While]
        @test length(whiles) == 1

        # Verify `TermInterface` v2 round-trip across the entire `L1Block` tree!
        check_ti_roundtrip(ir.body)
    end

    @testset "optics (index, property, composed, end, dynamic) lower cleanly" begin
        m = @model (arr, obj, dyn_lens) begin
            arr[1] ~ Normal()
            arr[end] ~ Normal()
            obj.a[2] ~ Exponential(λ = 1.0)
            (arr, dyn_lens) ~ Normal()
        end

        ir = Tilde.model_ir(m)
        sites = [s for s in ir.body.stmts if s isa Tilde.L1Site]
        @test length(sites) == 4
        @test sites[1].optic isa Tilde.L1IndexOptic
        @test sites[2].optic isa Tilde.L1IndexOptic
        @test sites[3].optic isa Tilde.L1ComposedOptic
        @test sites[3].optic.inner == Tilde.L1PropertyOptic(:a)
        @test sites[3].optic.outer isa Tilde.L1IndexOptic
        @test sites[4].optic isa Tilde.L1DynamicOptic

        check_ti_roundtrip(ir.body)
    end

    @testset "dropreturn updates L1Model too" begin
        m = @model begin
            x ~ Normal()
            return 2x
        end
        @test Tilde.model_ir(m).has_return
        m2 = dropreturn(m)
        @test !Tilde.model_ir(m2).has_return
    end
end
