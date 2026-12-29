using Test
using Tilde
import MeasureTheory.Symbolic as MTS

@testset "Semantic lowering to MeasureTheory.Symbolic (P3.2–P3.4)" begin
    @testset "Straight-line & dependent Joint lowering" begin
        m_bb = @model (a, b, n) begin
            p ~ Beta(a, b)
            k ~ Binomial(n, p)
        end
        sem = model_semantics(m_bb)
        @test !sem.has_residual
        @test sem.trace_measure isa MTS.Joint
        @test sem.trace_measure.combinator === :merge
        @test sem.site_order == [Tilde.SitePath(:p), Tilde.SitePath(:k)]

        mc = m_bb(2.0, 3.0, 10)
        @test MTS.simplify(MTS.Marginal(trace_measure_sym(mc), :k)) ==
              MTS.tosym(BetaBinomial(10, 2.0, 3.0))
    end

    @testset "For combinator vs independent for loop vs autoregressive Scan" begin
        m_comb = @model (μ, σ, n) begin
            y ~ For(1:n) do i
                Normal(μ[i], σ)
            end
            return y
        end

        m_loop = @model (μ, σ, n) begin
            y = zeros(n)
            for i in 1:n
                y[i] ~ Normal(μ[i], σ)
            end
            return y
        end

        μ_vec = [1.0, -0.5, 2.0, 0.25]
        r1 = MTS.simplify(return_measure_sym(m_comb(μ_vec, 1.5, 4)))
        r2 = MTS.simplify(return_measure_sym(m_loop(μ_vec, 1.5, 4)))
        @test r1 isa MTS.IndexedProduct
        @test r2 isa MTS.IndexedProduct
        @test MTS.alphaequiv(r1, r2)
        @test MTS.alphacanonicalize(r1) == MTS.alphacanonicalize(r2)

        # Autoregressive loop lowers to `MTS.Scan`, never `IndexedProduct`!
        m_ar = @model (σ, n) begin
            y = zeros(n)
            y[1] ~ Normal(0.0, σ)
            for i in 2:n
                y[i] ~ Normal(0.8 * y[i - 1], σ)
            end
            return y
        end
        sem_ar = model_semantics(m_ar)
        @test !sem_ar.has_residual
        @test sem_ar.trace_measure isa MTS.NamedProduct
        @test only(sem_ar.trace_measure.factors) isa MTS.Scan

        # Imperative `while` loop stays in `residual_stmts` (`has_residual == true`)
        m_while = @model begin
            x ~ Normal()
            k = 0
            while k < 2
                k += 1
            end
            return x + k
        end
        @test model_semantics(m_while).has_residual
    end

    @testset "Symbolic LogDensityRel and MeasureBase.logdensity_rel" begin
        target_m = @model y_obs begin
            α ~ Lebesgue()
            β ~ Normal(0.0, 10.0)
            y ~ Normal(α + β, 1.0)
        end
        prop_m = @model begin
            α ~ Lebesgue()
            β ~ Normal(2.0, 0.8)
        end

        post = target_m(2.5) | (y = 2.5,)
        prop = prop_m()
        pt = MTS.variable(:tr)
        rel_expr = symbolic_logdensity_rel(post, prop, pt)
        # Improper `α ~ Lebesgue()` cancels symbolically!
        @test !(rel_expr isa MTS.LogDensityRel)
        x_draw = (α = 1.2, β = 1.4)
        @test logdensity_rel(post, prop, x_draw) ≈
              logdensityof(Normal(1.2 + 1.4, 1.0), 2.5) +
              logdensity_rel(Normal(0.0, 10.0), Normal(2.0, 0.8), 1.4)
    end
end
