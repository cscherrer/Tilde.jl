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
        @test inner_m.head in (:call, :leaf_call)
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

    @testset "Staging-time concrete submodel inlining" begin
        inner = @model a begin
            β ~ Normal(μ = a)^3
        end
        outer = @model sub begin
            a ~ Normal()
            s ~ sub(a = a)
            y ~ Normal(μ = sum(s.β))
        end

        mc = outer(sub = inner)
        inlined = Tilde.inline_submodels(
            Tilde.model_ir(outer),
            Tilde.argvalstype(mc),
            NamedTuple{(:y,),Tuple{Float64}},
            NamedTuple{(:a, :s),Tuple{Float64,NamedTuple{(:β,),Tuple{Vector{Float64}}}}},
        )
        site_paths = [st.path for st in inlined.body.stmts if st isa Tilde.L1Site]
        @test site_paths == [
            Tilde.SitePath(:a),
            Tilde.SitePath((:s, :β)),
            Tilde.SitePath(:y),
        ]

        # Dynamic / abstract submodel falls back to an opaque site without throwing
        dyn = @model ms begin
            s ~ ms[1]()
            y ~ Normal(μ = s.x)
        end
        inner_scalar = @model begin
            x ~ Normal()
        end
        mc_dyn = dyn(ms = Any[inner_scalar])
        inlined_dyn = Tilde.inline_submodels(
            Tilde.model_ir(dyn),
            Tilde.argvalstype(mc_dyn),
            NamedTuple{(:y,),Tuple{Float64}},
            NamedTuple{(:s,),Tuple{NamedTuple{(:x,),Tuple{Float64}}}},
        )
        dyn_paths = [st.path for st in inlined_dyn.body.stmts if st isa Tilde.L1Site]
        @test dyn_paths == [Tilde.SitePath(:s), Tilde.SitePath(:y)]
        @test logdensityof(mc_dyn | (y = 0.5,), (s = (x = 0.2,),)) ≈
              logdensityof(Normal(), 0.2) + logdensityof(Normal(μ = 0.2), 0.5)
    end

    @testset "Level 2 loop classification and dead-write elimination" begin
        lr = @model (At, y, σ) begin
            d, n = size(At)
            θ ~ Normal(σ = σ)^d
            for j in 1:n
                y[j] ~ Bernoulli(logitp = θ[1] * At[1, j])
            end
        end
        post_lr = lr(ones(2, 4), trues(4), 1.0) | (y = trues(4),)
        l2_lr = Tilde.lower_to_l2(
            Tilde.model_ir(lr),
            Tilde.argvalstype(post_lr),
            Tilde.obstype(post_lr),
            NamedTuple{(:θ,),Tuple{Vector{Float64}}},
            Tilde.LogdensityConfig{typeof(logdensityof)},
        )
        map_loops = [st for st in l2_lr.body.stmts if st isa Tilde.L2MapLoop]
        @test length(map_loops) == 1
        y_site = only([st for st in only(map_loops).body.stmts if st isa Tilde.L2Site])
        @test y_site.source === Tilde.SRC_OBS
        @test !y_site.target_is_live
        @test !y_site.needs_target_update
        @test !l2_lr.needs_params_tuple

        # Autoregressive loop has loop-carried state (`x`) -> `L2UnfoldLoop`
        ar = @model x begin
            x[1] ~ Normal()
            for t in 2:length(x)
                x[t] ~ Normal(μ = 0.8 * x[t - 1])
            end
        end
        post_ar = ar(zeros(4)) | NamedTuple()
        l2_ar = Tilde.lower_to_l2(
            Tilde.model_ir(ar),
            Tilde.argvalstype(post_ar),
            Tilde.obstype(post_ar),
            NamedTuple{(:x,),Tuple{Vector{Float64}}},
            Tilde.LogdensityConfig{typeof(logdensityof)},
        )
        unfold_loops = [st for st in l2_ar.body.stmts if st isa Tilde.L2UnfoldLoop]
        @test length(unfold_loops) == 1
        @test [l2_ar.bindings[b].name for b in only(unfold_loops).carried] == [:x]

        # `x[end] ~ Normal()` and local-array `x = zeros(3); x[i] ~ Normal()` now work in `rand` and `logdensityof`!
        m_end = @model begin
            x = zeros(3)
            x[1] ~ Normal(μ = 1.0)
            x[end] ~ Normal(μ = 2.0)
            return x
        end
        draw_end = rand(m_end())
        @test length(draw_end.x) == 3
        @test draw_end.x[2] == 0.0
        @test logdensityof(m_end(), draw_end) ≈
              logdensityof(Normal(μ = 1.0), draw_end.x[1]) +
              logdensityof(Normal(μ = 2.0), draw_end.x[3])
    end
end
