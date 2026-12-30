# # Zero-Cost Statistical Abstractions with the MeasureTheory CAS
#
# In general-purpose compilers, we expect to write modular, human-readable software
# without paying an abstraction tax at runtime. This tutorial demonstrates how
# Tilde and `MeasureTheory.Symbolic` collapse deeply composed probabilistic programs
# across abstraction boundaries into specialized, zero-allocation inference plans.

using Tilde
using CairoMakie #hide
using Tilde: Categorical
using LinearAlgebra: cholesky, Symmetric #hide
using Random: Xoshiro
using Statistics: mean #hide

CairoMakie.activate!(type = "svg"); #hide
_alloc_bytes(f, x) = @allocated f(x); #hide

# ## 1. Five Layers of Statistical Abstraction → $O(1)$ Sufficient Statistics
#
# Write univariate linear regression in five separate higher-order building blocks
# (`noise`, `measurement`, `line`, `observations_m`, and `regression`):

noise = @model (μ, σ) begin
    y ~ Normal(μ, σ)
    return y
end;

measurement = @model (sensor, value) begin
    y ~ sensor(value)
    return y
end;

line = @model begin
    α ~ Normal(0.0, 1.0)
    β ~ Normal(0.0, 1.0)
    return x -> α + β * x
end;

observations_m = @model (f, sensor, x) begin
    y ~ For(x) do xi
        measurement(sensor = sensor, value = f(xi))
    end
    return y
end;

regression = @model (functions, x) begin
    f ~ functions
    σ ~ Exponential(1.0)
    sensor = μ -> noise(; μ, σ)
    y ~ observations_m(; f, sensor, x)
    return y
end;

# Conditioning on $N = 10{,}000$ observations, [`explain_logdensity`](@ref) and
# [`compile_logdensity`](@ref) inline every submodel, eliminate closures, fuse
# data reductions into centered `WelfordCovMonoid` sufficient statistics, and
# emit a **`0`-byte, $O(1)$ parameter evaluator** matching a monolithic `@model`:

n_obs = 10_000
xs = collect(range(-2.0, 2.0; length = n_obs))
ys = 0.75 .+ 1.4 .* xs .+ 0.35 .* randn(Xoshiro(42), n_obs)

post_composed = regression(functions = line(), x = xs) | (y = ys,)
plan_info = explain_logdensity(post_composed)

monolithic = @model x begin
    α ~ Normal(0.0, 1.0)
    β ~ Normal(0.0, 1.0)
    σ ~ Exponential(1.0)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end;

cld_composed = compile_logdensity(post_composed)
cld_mono     = compile_logdensity(monolithic(xs) | (y = ys,));

function handwritten_loop_logd(xs::Vector{Float64}, ys::Vector{Float64}, α, β, σ) #hide
    σ > 0 || return -Inf #hide
    s = 0.0 #hide
    inv_s2 = 1.0 / (σ * σ) #hide
    @inbounds for i in eachindex(xs, ys) #hide
        r = ys[i] - (α + β * xs[i]) #hide
        s += r * r #hide
    end #hide
    return -0.5 * (2 * log(2π) + α^2 + β^2) - σ - 0.5 * (length(ys) * log(2π * σ * σ) + s * inv_s2) #hide
end #hide
function min_ns(fn, arg; reps = 200) #hide
    best = typemax(UInt64) #hide
    for _ in 1:reps #hide
        t0 = time_ns(); fn(arg); dt = time_ns() - t0 #hide
        dt < best && (best = dt) #hide
    end #hide
    return Int(best) #hide
end #hide
p_comp = (f = (α = 0.75, β = 1.4), σ = 0.35)
p_mono = (α = 0.75, β = 1.4, σ = 0.35)
cld_composed(p_comp); cld_mono(p_mono); #hide

(
    eval_complexity = plan_info.eval_complexity,
    composed_alloc_bytes = _alloc_bytes(cld_composed, p_comp),
    composed_ns = min_ns(cld_composed, p_comp),
    monolithic_ns = min_ns(cld_mono, p_mono),
    handwritten_On_loop_ns = min_ns(p -> handwritten_loop_logd(xs, ys, p.α, p.β, p.σ), p_mono),
)

# > *You can structure your statistical software for readability and reuse,
# > without committing yourself to executing it in that structure.*

let #hide
    ns_grid = [100, 500, 2_000, 10_000, 50_000] #hide
    t_composed, t_mono, t_loop = Float64[], Float64[], Float64[] #hide
    for n_k in ns_grid #hide
        xk = collect(range(-2.0, 2.0; length = n_k)) #hide
        yk = 0.75 .+ 1.4 .* xk .+ 0.35 .* randn(Xoshiro(n_k), n_k) #hide
        c_comp = compile_logdensity(regression(functions = line(), x = xk) | (y = yk,)) #hide
        c_mon  = compile_logdensity(monolithic(xk) | (y = yk,)) #hide
        c_comp(p_comp); c_mon(p_mono); handwritten_loop_logd(xk, yk, 0.75, 1.4, 0.35) #hide
        push!(t_composed, max(1.0, float(min_ns(c_comp, p_comp)))) #hide
        push!(t_mono,     max(1.0, float(min_ns(c_mon, p_mono)))) #hide
        push!(t_loop,     max(1.0, float(min_ns(p -> handwritten_loop_logd(xk, yk, p.α, p.β, p.σ), p_mono)))) #hide
    end #hide
    fig = Figure(size = (760, 365), figure_padding = 14) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "Zero-Cost Abstraction: Log-Density Latency vs Dataset Size N", #hide
        titlesize = 13, #hide
        xlabel = "Dataset size N", #hide
        ylabel = "Evaluation time (ns, log scale)", #hide
        xscale = log10, #hide
        yscale = log10, #hide
    ) #hide
    scatterlines!(ax, ns_grid, t_loop; linewidth = 2.5, markersize = 9, color = :crimson, label = "Handwritten O(N) loop") #hide
    scatterlines!(ax, ns_grid, t_mono; linewidth = 2.5, markersize = 9, color = :steelblue, label = "Monolithic Tilde (O(1))") #hide
    scatterlines!(ax, ns_grid, t_composed; linewidth = 2.5, linestyle = :dash, markersize = 9, color = :darkorange, label = "5-Layer Composed Tilde (O(1))") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 12) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Plug-and-Play Inference on One Generic `statespace` Model
#
# One generic `statespace` `@model` using [`markov_chain`](@ref) (`MeasureTheory.Symbolic.Scan`)
# automatically admits exact sum-product forward filtering for finite states,
# exact Kalman innovation elimination for linear-Gaussian kernels, and differentiable
# joint log-densities for nonlinear Poisson processes:

statespace = @model (initial, transition, observation, n) begin
    x ~ markov_chain(initial, transition, n)
    y ~ For(1:n) do t
        observation(x[t])
    end
    return (; x, y)
end;

P_mat = [0.88 0.12; 0.18 0.82]
μ_hmm = [-1.5, 1.5]
hmm_inst = statespace(Categorical([0.6, 0.4]), i -> Categorical(vec(P_mat[i, :])), i -> Normal(μ_hmm[i], 0.4), 24)
lg_inst  = statespace(Normal(0.0, 1.0), x -> Normal(0.9 * x, 0.35), x -> Normal(1.1 * x, 0.5), 24)
nl_inst  = statespace(Normal(0.0, 0.6), x -> Normal(0.8 * sin(x), 0.35), x -> Poisson(exp(0.7 + x)), 24)

hmm_draw = predict(Xoshiro(15), hmm_inst)
lg_draw  = predict(Xoshiro(16), lg_inst)
nl_draw  = predict(Xoshiro(17), nl_inst);

(
    hmm_exact_log_evidence    = round(log_evidence(hmm_inst | (y = hmm_draw.y,)); digits = 3),
    kalman_exact_log_evidence = round(log_evidence(lg_inst  | (y = lg_draw.y,));  digits = 3),
    nonlinear_joint_logd      = round(logdensityof(nl_inst  | (y = nl_draw.y,), (x = nl_draw.x,)); digits = 3),
)

# Visualizing all three state-space regimes generated from the single `statespace` `@model`:

let #hide
    fig = Figure(size = (900, 355), figure_padding = 14) #hide
    ts = collect(1:24) #hide
    ax1 = Axis(fig[1, 1]; title = "Discrete HMM (Exact Sum-Product)", titlesize = 12, xlabel = "Step t", ylabel = "Value") #hide
    lines!(ax1, ts, [μ_hmm[s] for s in hmm_draw.x]; color = :steelblue, linewidth = 2.4, label = "State mean μ[xₜ]") #hide
    scatter!(ax1, ts, hmm_draw.y; color = :darkorange, markersize = 7, label = "Observed yₜ") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 8.8, tellwidth = false, patchsize = (14, 8), rowgap = 2) #hide
    ax2 = Axis(fig[1, 2]; title = "Linear-Gaussian (Exact Kalman)", titlesize = 12, xlabel = "Step t") #hide
    lines!(ax2, ts, lg_draw.x; color = :teal, linewidth = 2.4, label = "Latent xₜ") #hide
    scatter!(ax2, ts, lg_draw.y; color = :darkorange, markersize = 7, label = "Observed yₜ") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 8.8, tellwidth = false, patchsize = (14, 8), rowgap = 2) #hide
    ax3 = Axis(fig[1, 3]; title = "Nonlinear Sin–Poisson (Joint Log-Density)", titlesize = 12, xlabel = "Step t") #hide
    barplot!(ax3, ts, nl_draw.y; color = (:crimson, 0.45), label = "Count yₜ") #hide
    lines!(ax3, ts, exp.(0.7 .+ nl_draw.x); color = :black, linewidth = 2.2, label = "Rate exp(0.7 + xₜ)") #hide
    Legend(fig[2, 3], ax3; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 8.8, tellwidth = false, patchsize = (14, 8), rowgap = 2) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Replacing a Submodel with Its Analytical Marginal (`collapse`)
#
# Calling [`collapse`](@ref)`(group, :θ)` eliminates each group's private latent
# effect analytically into an $O(n)$ low-rank [`CompoundNormal`](@ref) marginal
# while preserving an exact Rao–Blackwellized `reconstruct` kernel:

group = @model (μ, τ, σ, n) begin
    θ ~ Normal(μ, τ)
    y ~ Normal(θ, σ)^n
    return y
end;

population = @model (groupmodel, sizes) begin
    μ ~ Normal(0.0, 2.0)
    τ ~ Exponential(1.0)
    σ ~ Exponential(1.0)
    groups ~ For(sizes) do n
        groupmodel(; μ, τ, σ, n)
    end
    return groups
end;

collapsed_group, reconstruct = collapse(group, :θ)
group_sizes = [4, 12, 32]
true_θs = [-0.4, 0.7, 1.8]
observed_groups = [true_θs[g] .+ 0.6 .* randn(Xoshiro(10 + g), s) for (g, s) in enumerate(group_sizes)]

hyper_draw = (μ = 0.75, τ = 0.8, σ = 0.6)
reconstructed_posteriors = [
    reconstruct((; hyper_draw..., n = group_sizes[g]), observed_groups[g])
    for g in 1:3
]

# Larger sample sizes $n_g$ sharpen the Rao–Blackwellized group posteriors while
# smaller groups shrink more strongly toward the hyperparameter mean $\mu = 0.75$:

let #hide
    fig = Figure(size = (760, 365), figure_padding = 14) #hide
    θg = range(-1.5, 2.8; length = 260) #hide
    ax = Axis(fig[1, 1]; title = "Rao–Blackwellized Group Posteriors Reconstructed After collapse(group, :θ)", titlesize = 12.5, xlabel = "Group latent effect θ_g", ylabel = "Exact conditional posterior density") #hide
    vlines!(ax, [hyper_draw.μ]; color = (:black, 0.5), linestyle = :dash, linewidth = 2.0, label = "Population mean μ = 0.75") #hide
    clrs = [:darkorange, :steelblue, :teal] #hide
    for g in 1:3 #hide
        dg = reconstructed_posteriors[g] #hide
        lines!(ax, θg, [exp(logdensityof(dg, x)) for x in θg]; color = clrs[g], linewidth = 2.5, label = "Group $g (n = $(group_sizes[g]), ȳ = $(round(mean(observed_groups[g]); digits = 2)))") #hide
    end #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 14, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 4. Probabilistic Circuits Built Only from Higher-Order Functions
#
# Combining [`mixture`](@ref) and [`independent`](@ref) builds decomposable
# probabilistic circuits where [`simplify_circuit`](@ref) factors shared components
# $w(\mu_1 \otimes \nu) + (1-w)(\mu_2 \otimes \nu) = (w\mu_1 + (1-w)\mu_2) \otimes \nu$
# and [`marginal`](@ref) extracts $O(1)$ coordinate marginals:

circuit = mixture(
    [0.35, 0.65],
    [
        independent(Normal(0.0, 0.9), Exponential(1.0)),
        independent(Normal(3.8, 0.9), Exponential(1.0)),
    ],
)

simplified = simplify_circuit(circuit)
x_marginal = marginal(simplified, :x)

let #hide
    fig = Figure(size = (880, 360), figure_padding = 15) #hide
    xg = collect(range(-2.8, 6.8; length = 110)) #hide
    yg = collect(range(0.02, 3.2; length = 90)) #hide
    zmat = [exp(logdensityof(simplified, (x = x, y = y))) for x in xg, y in yg] #hide
    ax1 = Axis(fig[1, 1]; title = "2D Joint Density of Factored Probabilistic Circuit", titlesize = 12.5, xlabel = "x", ylabel = "y") #hide
    contourf!(ax1, xg, yg, zmat; levels = 14, colormap = :Blues) #hide
    ax2 = Axis(fig[1, 2]; title = "Exact O(1) Extracted Marginal over x", titlesize = 12.5, xlabel = "x", ylabel = "Marginal density p(x)") #hide
    lines!(ax2, xg, [exp(logdensityof(x_marginal, x)) for x in xg]; color = :steelblue, linewidth = 2.6, label = "marginal(simplified, :x)") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9)) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 5. Prequential MDL Language Models & Infinite Stochastic Objects
#
# Sequential `foldl` + [`bayesian_update`](@ref)`(Categorical; normalize = false)`
# accumulates the exact prequential MDL codelength $-\sum_t \log p(x_t \mid x_{<t})$
# matching batch Dirichlet–Multinomial integration identically, while
# [`project_finite`](@ref) reduces an $\infty$-dimensional [`InfiniteIID`](@ref)`(Beta(2, 2))`
# environment queried at `[1, 37, 1, 1_000_000_000, 37]` to its **three** active coins:

α0 = [1.0, 1.0, 1.0]
corpus = [1, 2, 2, 3, 1, 2, 1, 1, 2, 3, 2, 1, 2, 2, 1, 2]
step_losses = Float64[]
let row_counts = [copy(α0) for _ in 1:3]
    for t in 1:(length(corpus) - 1)
        c, nxt = corpus[t], corpus[t + 1]
        push!(step_losses, -log(row_counts[c][nxt] / sum(row_counts[c])))
        row_counts[c][nxt] += 1.0
    end
end
prequential_total = sum(step_losses)

sparse_indices = [1, 37, 1, 1_000_000_000, 37]
observed_flips = [true, false, true, true, false]
proj = project_finite(InfiniteIID(Beta(2.0, 2.0)), sparse_indices)

slot_posteriors = [
    normalize_and_mass(
        foldl(
            bayesian_update(Bernoulli; normalize = false),
            Bool[observed_flips[t] for t in eachindex(sparse_indices) if proj.slot_map[t] == slot];
            init = Beta(2.0, 2.0),
        ),
    )[1]
    for slot in eachindex(proj.distinct_indices)
]

(prequential_codelength_nats = round(prequential_total; digits = 4), active_coins = proj.distinct_indices, slot_posteriors)

# Visualizing the step-by-step prequential codelength convergence alongside the
# exact posteriors of the three active coins projected out of the $\infty$-coin environment:

let #hide
    fig = Figure(size = (880, 410), figure_padding = 15) #hide
    ax1 = Axis(fig[1, 1]; title = "Prequential MDL Accumulation Matches Batch Marginal", titlesize = 12.5, xlabel = "Token transition t", ylabel = "Cumulative codelength (nats)") #hide
    ts = collect(1:length(step_losses)) #hide
    scatterlines!(ax1, ts, cumsum(step_losses); color = :steelblue, linewidth = 2.5, markersize = 8, label = "Online -∑ log p(xₛ | x_{<s})") #hide
    hlines!(ax1, [prequential_total]; color = :crimson, linestyle = :dash, linewidth = 2.2, label = "Batch Dirichlet–Multinomial total") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), rowgap = 3) #hide
    pg = range(0.005, 0.995; length = 240) #hide
    ax2 = Axis(fig[1, 2]; title = "InfiniteIID(Beta(2,2)) Projected to 3 Active Coins", titlesize = 12.5, xlabel = "Coin bias p", ylabel = "Posterior density") #hide
    lines!(ax2, pg, [exp(logdensityof(Beta(2.0, 2.0), p)) for p in pg]; color = :gray45, linestyle = :dot, linewidth = 2.0, label = "Unqueried ∞ coins: Beta(2, 2)") #hide
    lbls = ["Coin 1 (2H, 0T)", "Coin 37 (0H, 2T)", "Coin 10⁹ (1H, 0T)"] #hide
    clrs = [:steelblue, :crimson, :teal] #hide
    for k in 1:3 #hide
        dk = slot_posteriors[k] #hide
        lines!(ax2, pg, [exp(logdensityof(dk, p)) for p in pg]; color = clrs[k], linewidth = 2.5, label = "$(lbls[k]): Beta($(Int(MeasureBase.paramsof(dk).α)), $(Int(MeasureBase.paramsof(dk).β)))") #hide
    end #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 4, framevisible = false, labelsize = 8.8, tellwidth = false, patchsize = (15, 8), rowgap = 2) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
