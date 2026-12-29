# Baseline benchmarks of P1. Run from this directory:
#
#     julia --project=. -e 'include("baseline.jl"); write_baseline("results/p1-baseline.md")'
using BenchmarkTools
using Dates: today
using ForwardDiff
using ForwardDiff: Dual
using LogExpFunctions: log1pexp
using ZigZagBoomerang # activates `Tilde.pdmp_functions`
using Random: Xoshiro
using Statistics: median

include("bouncy_ss.jl") # also includes `common.jl`

# `logdensityof` of the `model_lr` posterior, written by hand
function lr_logdensity_hand(θ, At, y, σ)
    d = length(θ)
    ℓ = -sum(abs2, θ) / (2 * σ^2) - d * (log(σ) + log(2π) / 2)
    for j in axes(At, 2)
        η = dot(view(At, :, j), θ)
        ℓ -= log1pexp(y[j] ? -η : η)
    end
    return ℓ
end

struct HandTag end
struct RawTag end

# Gradient and partial derivative of the hand-written density, with the same
# ForwardDiff techniques and preallocation as `pdmp_functions`
function hand_derivatives(At, y, σ, dim)
    neglogp(θ) = -lr_logdensity_hand(θ, At, y, σ)
    config = ForwardDiff.GradientConfig(neglogp, zeros(dim))
    ∇neglogp!(g, x) = ForwardDiff.gradient!(g, neglogp, x, config)

    buffer = Vector{Dual{HandTag,Float64,1}}(undef, dim)
    function ∂neglogp(x, i)
        checkbounds(x, i)
        for j in eachindex(buffer, x)
            buffer[j] = Dual{HandTag}(x[j], Float64(i == j))
        end
        ForwardDiff.partials(neglogp(buffer), 1)
    end
    return (; ∇neglogp!, ∂neglogp)
end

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
    R = raw_derivatives(post, F.dim)

    x = randn(Xoshiro(1), F.dim)
    pars = (; θ = x)
    g_tilde, g_hand, g_raw = zero(x), zero(x), zero(x)

    check_agreement(
        "logdensity",
        logdensityof(post, pars),
        lr_logdensity_hand(x, At, y, σ),
    )
    check_agreement(
        "gradient",
        F.∇neglogp!(g_tilde, 0.0, x),
        H.∇neglogp!(g_hand, x);
        rtol = 1e-10,
    )
    check_agreement("partial", F.∂neglogp(x, 7), H.∂neglogp(x, 7); rtol = 1e-10)
    check_agreement("partial vs gradient", F.∂neglogp(x, 7), g_hand[7]; rtol = 1e-10)

    check_agreement("raw gradient", R.∇neglogp!(g_raw, x), g_hand; rtol = 1e-10)
    check_agreement("raw partial", R.∂neglogp(x, 7), H.∂neglogp(x, 7); rtol = 1e-10)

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
    ℓ_hand = median(@benchmark lr_logdensity_hand($x, $At, $y, $σ))

    return (;
        logdensity_tilde = ℓ_tilde,
        logdensity_hand = ℓ_hand,
        gradient_tilde = median(@benchmark $(F.∇neglogp!)($g_tilde, 0.0, $x)),
        gradient_tilde_raw = median(@benchmark $(R.∇neglogp!)($g_raw, $x)),
        gradient_hand = median(@benchmark $(H.∇neglogp!)($g_hand, $x)),
        partial_tilde = median(@benchmark $(F.∂neglogp)($x, 7)),
        partial_tilde_raw = median(@benchmark $(R.∂neglogp)($x, 7)),
        partial_hand = median(@benchmark $(H.∂neglogp)($x, 7)),
        ss_gradient = median(@benchmark $(S.∇neglogp!)($g_ss, 1.0, $x_ss)),
        gap_logdensity = time(ℓ_tilde) / time(ℓ_hand),
    )
end

# The notes paragraph of the results file. It quotes only numbers from `results`.
function baseline_notes(results)
    ratio(a, b) = round(time(results[a]) / time(results[b]); digits = 2)
    name = argmax((:logdensity, :gradient, :partial)) do k
        time(results[Symbol(k, :_tilde)]) / time(results[Symbol(k, :_hand)])
    end
    tilde, hand = Symbol(name, :_tilde), Symbol(name, :_hand)
    cause =
        name === :logdensity ?
        "Hypothesis (not measured): the cause is the per-site `-Inf` branch." :
        "Hypothesis (not measured): most of the rest is in how ForwardDiff duals " *
        "pass through the generated model body and the MeasureTheory densities."
    return string(
        "The biggest Tilde vs hand-written gap is the ", name, " (",
        BenchmarkTools.prettytime(time(results[tilde])), " vs ",
        BenchmarkTools.prettytime(time(results[hand])), ", ", ratio(tilde, hand), "×). ",
        "`gradient_tilde` and `partial_tilde` include `TV.transform_and_logjac`, ",
        "which the hand-written and `logdensity` entries don't. Without it (the ",
        "`_raw` entries) the ratios to hand-written are ",
        ratio(:gradient_tilde_raw, :gradient_hand), "× for the gradient and ",
        ratio(:partial_tilde_raw, :partial_hand), "× for the partial. ", cause,
        " `ss_gradient` has no hand-written pair.",
    )
end

function write_baseline(path)
    results = baseline_benchmarks()
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        println(io, "# P1 baseline benchmarks\n")
        println(io, "- Julia: ", VERSION)
        println(io, "- Date: ", today())
        println(io, "- CPU: ", Sys.cpu_info()[1].model)
        println(io, "- Threads: ", Threads.nthreads())
        println(io, "\n| entry | median time | memory (bytes) | allocations |")
        println(io, "|---|---:|---:|---:|")
        for (name, est) in pairs(results)
            name === :gap_logdensity && continue
            println(
                io,
                "| `", name, "` | ", BenchmarkTools.prettytime(time(est)),
                " | ", memory(est), " | ", allocs(est), " |",
            )
        end
        println(
            io,
            "\n`gap_logdensity` (`logdensity_tilde / logdensity_hand`): ",
            round(results.gap_logdensity; digits = 2),
        )
        println(io, "\n", baseline_notes(results))
    end
    return results
end
