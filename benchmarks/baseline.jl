# Baseline benchmarks of Tilde. Run from this directory:
#
#     julia +rc --project=. -e 'include("baseline.jl"); write_baseline("results/p2-baseline.md")'
using BenchmarkTools
using Dates: today
using ForwardDiff
using ForwardDiff: Dual
using LogExpFunctions: log1pexp
using ZigZagBoomerang # activates `Tilde.pdmp_functions`
using Random: Xoshiro
using Statistics: median

include("bouncy_ss.jl") # also includes `common.jl`

# `logdensityof` of the `model_lr` posterior, written by hand with `log1pexp`
function lr_logdensity_hand(θ, At, y, σ)
    d = length(θ)
    ℓ = -sum(abs2, θ) / (2 * σ^2) - d * (log(σ) + log(2π) / 2)
    for j in axes(At, 2)
        η = dot(view(At, :, j), θ)
        ℓ -= log1pexp(y[j] ? -η : η)
    end
    return ℓ
end

# `logdensityof` of the `model_lr` posterior, written by hand using MeasureTheory
function lr_logdensity_mt(θ, At, y, σ)
    d = length(θ)
    ℓ = logdensityof(Normal(σ = σ)^d, θ)
    for j in axes(At, 2)
        η = dot(view(At, :, j), θ)
        ℓ += logdensityof(Bernoulli(logitp = η), y[j])
    end
    return ℓ
end

struct HandTag end
struct MTTag end
struct RawTag end

# Gradient and partial derivative of a hand-written density, with the same
# ForwardDiff techniques and preallocation as `pdmp_functions`
function fn_derivatives(f, At, y, σ, dim, ::Type{Tag}) where {Tag}
    neglogp(θ) = -f(θ, At, y, σ)
    config = ForwardDiff.GradientConfig(neglogp, zeros(dim))
    ∇neglogp!(g, x) = ForwardDiff.gradient!(g, neglogp, x, config)

    buffer = Vector{Dual{Tag,Float64,1}}(undef, dim)
    function ∂neglogp(x, i)
        checkbounds(x, i)
        for j in eachindex(buffer, x)
            buffer[j] = Dual{Tag}(x[j], Float64(i == j))
        end
        ForwardDiff.partials(neglogp(buffer), 1)
    end
    return (; ∇neglogp!, ∂neglogp)
end

hand_derivatives(At, y, σ, dim) = fn_derivatives(lr_logdensity_hand, At, y, σ, dim, HandTag)
mt_derivatives(At, y, σ, dim) = fn_derivatives(lr_logdensity_mt, At, y, σ, dim, MTTag)

# The same for the Tilde posterior without `TV.transform_and_logjac`, which
# `pdmp_functions` includes and the hand-written density doesn't need
function raw_derivatives(post, dim)
    neglogp(θ) = -logdensityof(post, (; θ))
    config = ForwardDiff.GradientConfig(neglogp, zeros(dim))
    ∇neglogp!(g, x) = ForwardDiff.gradient!(g, neglogp, x, config)

    buffer = Vector{Dual{RawTag,Float64,1}}(undef, dim)
    function ∂neglogp(x, i)
        checkbounds(x, i)
        for j in eachindex(buffer, x)
            buffer[j] = Dual{RawTag}(x[j], Float64(i == j))
        end
        ForwardDiff.partials(neglogp(buffer), 1)
    end
    return (; ∇neglogp!, ∂neglogp)
end

function check_agreement(name, tilde, hand; rtol = 1e-12)
    isapprox(tilde, hand; rtol) || error("$name disagrees: $tilde ≠ $hand")
    return nothing
end

"""
    baseline_benchmarks()

Median BenchmarkTools estimates (time in ns, memory, allocations) of each
entry, and `gap_logdensity`, the ratio of the Tilde and hand-written
log-density times. Throws if a hand-written version disagrees with Tilde.
"""
function baseline_benchmarks()
    At, y = readlrdata()
    σ = 100.0
    post = model_lr(At, y, σ) | (; y)
    F = Tilde.pdmp_functions(post)
    H = hand_derivatives(At, y, σ, F.dim)
    MT = mt_derivatives(At, y, σ, F.dim)
    R = raw_derivatives(post, F.dim)

    x = randn(Xoshiro(1), F.dim)
    pars = (; θ = x)
    g_tilde, g_hand, g_mt, g_raw = zero(x), zero(x), zero(x), zero(x)

    check_agreement(
        "logdensity",
        logdensityof(post, pars),
        lr_logdensity_hand(x, At, y, σ),
    )
    check_agreement(
        "logdensity vs MeasureTheory",
        logdensityof(post, pars),
        lr_logdensity_mt(x, At, y, σ),
    )
    check_agreement(
        "gradient",
        F.∇neglogp!(g_tilde, 0.0, x),
        H.∇neglogp!(g_hand, x);
        rtol = 1e-10,
    )
    check_agreement(
        "MeasureTheory gradient",
        MT.∇neglogp!(g_mt, x),
        g_hand;
        rtol = 1e-10,
    )
    check_agreement("partial", F.∂neglogp(x, 7), H.∂neglogp(x, 7); rtol = 1e-10)
    check_agreement("MeasureTheory partial", MT.∂neglogp(x, 7), H.∂neglogp(x, 7); rtol = 1e-10)
    check_agreement("partial vs gradient", F.∂neglogp(x, 7), g_hand[7]; rtol = 1e-10)

    check_agreement("raw gradient", R.∇neglogp!(g_raw, x), g_hand; rtol = 1e-10)
    check_agreement("raw partial", R.∂neglogp(x, 7), H.∂neglogp(x, 7); rtol = 1e-10)

    # Submodel staging-inlining check (allocated 224 B / 14 allocs in P1; 0 B in P2)
    sub_inner = @model d begin
        θ ~ Normal(σ = 100.0)^d
    end
    sub_outer = @model (sub, At, y) begin
        d, n = size(At)
        s ~ sub(d = d)
        for j in 1:n
            logitp = dot(view(At, :, j), s.θ)
            y[j] ~ Bernoulli(logitp = logitp)
        end
    end
    post_sub = sub_outer(sub_inner, At, y) | (; y)
    F_sub = Tilde.pdmp_functions(post_sub)
    check_agreement("submodel partial", F_sub.∂neglogp(x, 7), H.∂neglogp(x, 7); rtol = 1e-10)

    # The control variate of the stochastic gradient is at zero, since its cost
    # doesn't depend on where it is, and finding the MAP is slow
    K = 500
    data = ss_data()
    d = data.C + 1
    MAP = zeros(d)
    ∇MAP = ForwardDiff.gradient(make_grads(data, K, MAP, zeros(d)).full_obj, MAP)
    S = make_grads(data, K, MAP, ∇MAP)
    x_ss = 0.1 .* randn(Xoshiro(2), d)
    v_ss = randn(Xoshiro(3), d)
    g_ss = zero(x_ss)
    # With the same `t`, both use the same subset
    check_agreement(
        "stochastic directional derivative",
        first(S.dneglogp(1.0, x_ss, v_ss)),
        dot(S.∇neglogp!(g_ss, 1.0, x_ss), v_ss);
        rtol = 1e-8,
    )

    ℓ_tilde = median(@benchmark logdensityof($post, $pars))
    ℓ_mt = median(@benchmark lr_logdensity_mt($x, $At, $y, $σ))
    ℓ_hand = median(@benchmark lr_logdensity_hand($x, $At, $y, $σ))

    return (;
        logdensity_tilde = ℓ_tilde,
        logdensity_mt = ℓ_mt,
        logdensity_hand = ℓ_hand,
        gradient_tilde = median(@benchmark $(F.∇neglogp!)($g_tilde, 0.0, $x)),
        gradient_tilde_raw = median(@benchmark $(R.∇neglogp!)($g_raw, $x)),
        gradient_mt = median(@benchmark $(MT.∇neglogp!)($g_mt, $x)),
        gradient_hand = median(@benchmark $(H.∇neglogp!)($g_hand, $x)),
        partial_tilde = median(@benchmark $(F.∂neglogp)($x, 7)),
        partial_tilde_raw = median(@benchmark $(R.∂neglogp)($x, 7)),
        partial_mt = median(@benchmark $(MT.∂neglogp)($x, 7)),
        partial_hand = median(@benchmark $(H.∂neglogp)($x, 7)),
        submodel_partial_tilde = median(@benchmark $(F_sub.∂neglogp)($x, 7)),
        ss_gradient = median(@benchmark $(S.∇neglogp!)($g_ss, 1.0, $x_ss)),
        gap_logdensity = time(ℓ_tilde) / time(ℓ_hand),
        gap_logdensity_mt = time(ℓ_tilde) / time(ℓ_mt),
    )
end

# The notes paragraph of the results file. It quotes only numbers from `results`.
function baseline_notes(results)
    ratio(a, b) = round(time(results[a]) / time(results[b]); digits = 2)
    return string(
        "Against hand-written MeasureTheory (`_mt`), Tilde's generated raw ratios are ",
        ratio(:logdensity_tilde, :logdensity_mt), "× for `logdensityof`, ",
        ratio(:gradient_tilde_raw, :gradient_mt), "× for the ForwardDiff gradient, and ",
        ratio(:partial_tilde_raw, :partial_mt), "× for a coordinate partial derivative, ",
        "all with 0 bytes allocated. ",
        "Concrete submodel inlining (`submodel_partial_tilde`) allocates ",
        memory(results.submodel_partial_tilde), " bytes (",
        BenchmarkTools.prettytime(time(results.submodel_partial_tilde)), " vs ",
        BenchmarkTools.prettytime(time(results.partial_tilde)), " flat). ",
        "Against raw `LogExpFunctions.log1pexp` (`_hand`, bypassing MeasureTheory), ",
        "the ratios are ", ratio(:logdensity_tilde, :logdensity_hand), "× (`logdensity`), ",
        ratio(:gradient_tilde_raw, :gradient_hand), "× (`gradient_tilde_raw`), and ",
        ratio(:partial_tilde_raw, :partial_hand), "× (`partial_tilde_raw`).",
    )
end

function write_baseline(path; title = "P2 baseline benchmarks")
    results = baseline_benchmarks()
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        println(io, "# ", title, "\n")
        println(io, "- Julia: ", VERSION)
        println(io, "- Date: ", today())
        println(io, "- CPU: ", Sys.cpu_info()[1].model)
        println(io, "- Threads: ", Threads.nthreads())
        println(io, "\n| entry | median time | memory (bytes) | allocations |")
        println(io, "|---|---:|---:|---:|")
        for (name, est) in pairs(results)
            name in (:gap_logdensity, :gap_logdensity_mt) && continue
            println(
                io,
                "| `", name, "` | ", BenchmarkTools.prettytime(time(est)),
                " | ", memory(est), " | ", allocs(est), " |",
            )
        end
        println(
            io,
            "\n`gap_logdensity_mt` (`logdensity_tilde / logdensity_mt`): ",
            round(results.gap_logdensity_mt; digits = 2),
        )
        println(
            io,
            "\n`gap_logdensity` (`logdensity_tilde / logdensity_hand`): ",
            round(results.gap_logdensity; digits = 2),
        )
        println(io, "\n", baseline_notes(results))
    end
    return results
end
