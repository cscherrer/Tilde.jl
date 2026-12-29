# P3 Measure IR, Query Extraction & Staged Codegen Benchmarks.
# Run from `benchmarks/`:
#
#   julia +rc --startup-file=no --project=. -e 'include("p3_rewrites.jl"); write_p3_benchmarks("results/p3-rewrites.md")'

using BenchmarkTools
using Dates: today
using ForwardDiff
using ForwardDiff: Dual
using LinearAlgebra: dot, normalize
using Random: Xoshiro
using Statistics: median
using Tilde
using ZigZagBoomerang

include("baseline.jl")

raw_mt_pow_for(μ_d, xs, y, z) =
    logdensityof(Normal(), μ_d) +
    logdensityof(Normal(μ_d, 1.0)^length(y), y) +
    logdensityof(For(i -> Normal(μ_d + xs[i], 1.0), 1:length(z)), z)

naive_logd_diff(μ, ν, x) = logdensityof(μ, x) - logdensityof(ν, x)

function p3_benchmarks()
    base = baseline_benchmarks()

    # 1. `PowerMeasure` & `For` ForwardDiff.Dual logdensity: Tilde P3 (0 B) vs raw MeasureBase/MeasureTheory
    n_pf = 100
    xs_pf = collect(range(-1.0, 1.0; length = n_pf))
    y_pf = randn(Xoshiro(10), n_pf)
    z_pf = randn(Xoshiro(11), n_pf)

    m_pow_for = @model (xs, n) begin
        μ ~ Normal()
        y ~ Normal(μ, 1.0)^n
        z ~ For(1:n) do i
            Normal(μ + xs[i], 1.0)
        end
    end
    post_pf = m_pow_for(xs_pf, n_pf) | (y = y_pf, z = z_pf)
    dμ = Dual(0.4, 1.0)
    pars_dual = (μ = dμ,)

    check_agreement("pow_for_dual", ForwardDiff.value(logdensityof(post_pf, pars_dual)), ForwardDiff.value(raw_mt_pow_for(dμ, xs_pf, y_pf, z_pf)))
    b_tilde_pf_dual = median(@benchmark logdensityof($post_pf, $pars_dual))
    b_raw_mt_pf_dual = median(@benchmark raw_mt_pow_for($dμ, $xs_pf, $y_pf, $z_pf))

    # 2. Collapsed 1D Gaussian return-value density/sampling vs uncollapsed 2-site generative trace (Slice E)
    m_gauss = @model (m, s, t) begin
        x ~ Normal(m, s)
        y ~ Normal(x, t)
        return y
    end
    mc_g = m_gauss(1.5, 2.0, 3.0)
    d_collapsed = return_measure(mc_g; collapse = true)
    rng_g = Xoshiro(77)
    b_rand_collapsed = median(@benchmark rand($rng_g, $d_collapsed))
    b_rand_trace = median(@benchmark rand($rng_g, $mc_g))

    # 3. Exact O(1) Beta-Binomial normalized posterior draw (Slice D)
    m_bb = @model (a, b, n) begin
        p ~ Beta(a, b)
        k ~ Binomial(n, p)
    end
    norm_bb = normalize(m_bb(2.5, 3.5, 50) | (k = 31,))
    b_rand_conj = median(@benchmark rand($rng_g, $norm_bb))

    # 4. Staged 0-byte `logdensity_rel` with symbolic prior cancellation vs full difference of logdensities
    m_is_target = @model begin
        α ~ Cauchy(0.0, 2.0)
        γ ~ StudentT(3.0, 0.0, 1.5)
        β ~ Normal(0.0, 3.0)
        y ~ Normal(0.2 * α - 0.1 * γ + β, 0.5)
    end
    m_is_prop = @model begin
        α ~ Cauchy(0.0, 2.0)
        γ ~ StudentT(3.0, 0.0, 1.5)
        β ~ Normal(1.3, 0.6)
    end
    post_is = m_is_target() | (y = 1.5,)
    prop_is = m_is_prop()
    pt_is = (α = 0.7, γ = -0.4, β = 1.25)

    check_agreement("logdensity_rel_is", logdensity_rel(post_is, prop_is, pt_is), naive_logd_diff(post_is, prop_is, pt_is))

    b_rel_staged = median(@benchmark logdensity_rel($post_is, $prop_is, $pt_is))
    b_rel_naive = median(@benchmark naive_logd_diff($post_is, $prop_is, $pt_is))

    return (;
        base,
        p3 = (;
            pow_for_dual_tilde = b_tilde_pf_dual,
            pow_for_dual_raw_mt = b_raw_mt_pf_dual,
            gaussian_rand_collapsed = b_rand_collapsed,
            gaussian_rand_full_trace = b_rand_trace,
            betabinom_exact_post_rand = b_rand_conj,
            logdensity_rel_staged_cancelled = b_rel_staged,
            logdensity_rel_naive_diff = b_rel_naive,
        ),
    )
end

function write_p3_benchmarks(path = joinpath(@__DIR__, "results", "p3-rewrites.md"))
    res = p3_benchmarks()
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        println(io, "# P3 Measure IR & Query Extraction Benchmarks\n")
        println(io, "- Julia: ", VERSION)
        println(io, "- Date: ", today())
        println(io, "- CPU: ", Sys.cpu_info()[1].model)
        println(io, "- Threads: ", Threads.nthreads())

        println(io, "\n## 1. P3 Symbolic & Staged Rewrite Benchmarks\n")
        println(io, "| benchmark | median time | memory (bytes) | allocations |")
        println(io, "|---|---:|---:|---:|")
        for (k, est) in pairs(res.p3)
            println(
                io,
                "| `", k, "` | ", BenchmarkTools.prettytime(time(est)),
                " | ", memory(est), " | ", allocs(est), " |",
            )
        end

        println(io, "\n## 2. P2 Baseline Regression Suite (`lr.data`, `d = 25, n = 1000`)\n")
        println(io, "| entry | median time | memory (bytes) | allocations |")
        println(io, "|---|---:|---:|---:|")
        for (name, est) in pairs(res.base)
            name in (:gap_logdensity, :gap_logdensity_mt) && continue
            println(
                io,
                "| `", name, "` | ", BenchmarkTools.prettytime(time(est)),
                " | ", memory(est), " | ", allocs(est), " |",
            )
        end
        println(io, "\n", baseline_notes(res.base))

        rel_speedup = round(time(res.p3.logdensity_rel_naive_diff) / time(res.p3.logdensity_rel_staged_cancelled); digits = 2)
        col_speedup = round(time(res.p3.gaussian_rand_full_trace) / time(res.p3.gaussian_rand_collapsed); digits = 2)
        println(
            io,
            "\nP3 summary: `pow_for_dual_tilde` allocates ",
            memory(res.p3.pow_for_dual_tilde), " bytes (vs ",
            memory(res.p3.pow_for_dual_raw_mt), " bytes / ",
            allocs(res.p3.pow_for_dual_raw_mt), " allocations in raw `MeasureBase._sum_leading_logd`). ",
            "Compile-time Radon–Nikodym prior cancellation (`logdensity_rel_staged_cancelled`) runs ",
            rel_speedup, "× faster than `logdensityof(target) - logdensityof(proposal)` at 0 bytes, ",
            "and collapsed Gaussian `return_measure` sampling runs ", col_speedup, "× faster than full-trace sampling.",
        )
    end
    return res
end
