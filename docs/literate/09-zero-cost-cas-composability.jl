# # Zero-Cost Statistical Abstractions with the MeasureTheory CAS
#
# In general-purpose compilers, we expect to write modular, human-readable software
# without paying an abstraction tax at runtime. This tutorial demonstrates how
# Tilde and `MeasureTheory.Symbolic` collapse deeply composed probabilistic programs
# across abstraction boundaries into specialized, zero-allocation inference plans.

using Tilde
using CairoMakie
using Tilde: Categorical
using ForwardDiff
using LinearAlgebra: cholesky, Symmetric
using Random: Xoshiro

CairoMakie.activate!(type = "svg")

_alloc_bytes(f, x) = @allocated f(x)

# ## 1. Five Layers of Statistical Abstraction $\longrightarrow$ $O(1)$ Sufficient Statistics
#
# Let us write univariate linear regression in the most deliberately modular,
# higher-order style imaginable — five separate building blocks:
#
# 1. a parametric noise model `noise(μ, σ)`,
# 2. a generic sensor wrapper `measurement(sensor, value)`,
# 3. a random-function prior `line()`,
# 4. a higher-order indexed observation combinator `observations_m(f, sensor, x)`, and
# 5. an outer `regression(functions, x)` model binding a closure `sensor = μ -> noise(; μ, σ)`:

noise = @model (μ, σ) begin
    y ~ Normal(μ, σ)
    return y
end

measurement = @model (sensor, value) begin
    y ~ sensor(value)
    return y
end

line = @model begin
    α ~ Normal(0.0, 1.0)
    β ~ Normal(0.0, 1.0)
    return x -> α + β * x
end

observations_m = @model (f, sensor, x) begin
    y ~ For(x) do xi
        measurement(sensor = sensor, value = f(xi))
    end
    return y
end

regression = @model (functions, x) begin
    f ~ functions
    σ ~ Exponential(1.0)
    sensor = μ -> noise(; μ, σ)
    y ~ observations_m(; f, sensor, x)
    return y
end

# Condition on $N = 10{,}000$ data points and inspect what [`explain_logdensity`](@ref)
# and [`compile_logdensity`](@ref) discover across all five abstraction boundaries:

n_obs = 10_000
xs = collect(range(-2.0, 2.0; length = n_obs))
ys = 0.75 .+ 1.4 .* xs .+ 0.35 .* randn(Xoshiro(42), n_obs)

post_composed = regression(functions = line(), x = xs) | (y = ys,)
plan_info = explain_logdensity(post_composed)

(
    is_staged = plan_info.is_staged,
    inlined_sites = plan_info.inlined_sites,
    eval_complexity = plan_info.eval_complexity,
    num_precomputed_summaries = plan_info.num_summaries,
    eval_expr = plan_info.eval_expr,
)

# Notice what happened:
#
# 1. `inline_submodels` spliced `line()` and `observations_m(...)`.
# 2. Symbolic beta-reduction eliminated `f(xi)`, `measurement(...)`, and `sensor = μ -> noise(; μ, σ)`.
# 3. `MeasureTheory.Symbolic` recognized the indexed product of `Normal(α + β * x[i], σ)` measures,
#    fused the data reductions into a centered `WelfordCovMonoid` pass in Stage 1, and emitted
#    a **constant-time $O(1)$, `0`-byte Stage-2 parameter evaluator** independent of $N$!
#
# Let us compare all four implementations at $N = 10{,}000$:
# 1. Monolithic `@model`,
# 2. Our 5-layer deeply composed `@model`,
# 3. Handwritten $O(N)$ residual loop,
# 4. Handwritten $O(1)$ centered sufficient-statistic formula:

monolithic = @model x begin
    α ~ Normal(0.0, 1.0)
    β ~ Normal(0.0, 1.0)
    σ ~ Exponential(1.0)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end
post_mono = monolithic(xs) | (y = ys,)

cld_composed = compile_logdensity(post_composed)
cld_mono = compile_logdensity(post_mono)

function handwritten_loop_logd(xs::Vector{Float64}, ys::Vector{Float64}, α, β, σ)
    σ > 0 || return -Inf
    s = 0.0
    inv_s2 = 1.0 / (σ * σ)
    @inbounds for i in eachindex(xs, ys)
        r = ys[i] - (α + β * xs[i])
        s += r * r
    end
    ℓ_prior = -0.5 * (2 * log(2π) + α^2 + β^2) - σ
    return ℓ_prior - 0.5 * (length(ys) * log(2π * σ * σ) + s * inv_s2)
end

struct HandwrittenSuffStats
    n::Int
    xbar::Float64
    ybar::Float64
    sxx::Float64
    sxy::Float64
    syy::Float64
end

function build_handwritten_ss(xs::Vector{Float64}, ys::Vector{Float64})
    n = length(xs)
    xb = sum(xs) / n
    yb = sum(ys) / n
    sxx = sum((x - xb)^2 for x in xs)
    sxy = sum((xs[i] - xb) * (ys[i] - yb) for i in eachindex(xs, ys))
    syy = sum((y - yb)^2 for y in ys)
    return HandwrittenSuffStats(n, xb, yb, sxx, sxy, syy)
end

@inline function (ss::HandwrittenSuffStats)(α, β, σ)
    σ > 0 || return -Inf
    mean_resid = ss.ybar - (α + β * ss.xbar)
    rss = ss.syy - 2 * β * ss.sxy + β^2 * ss.sxx + ss.n * mean_resid^2
    ℓ_prior = -0.5 * (2 * log(2π) + α^2 + β^2) - σ
    return ℓ_prior - 0.5 * (ss.n * log(2π * σ * σ) + rss / (σ * σ))
end

hw_ss = build_handwritten_ss(xs, ys)
p_comp = (f = (α = 0.75, β = 1.4), σ = 0.35)
p_mono = (α = 0.75, β = 1.4, σ = 0.35)

# Warm up all evaluators
cld_composed(p_comp)
cld_mono(p_mono)
handwritten_loop_logd(xs, ys, 0.75, 1.4, 0.35)
hw_ss(0.75, 1.4, 0.35)

function min_ns(fn, arg; reps = 200)
    best = typemax(UInt64)
    for _ in 1:reps
        t0 = time_ns()
        fn(arg)
        dt = time_ns() - t0
        dt < best && (best = dt)
    end
    return Int(best)
end

(
    values_agree_to = maximum(abs, [
        cld_composed(p_comp) - hw_ss(0.75, 1.4, 0.35),
        cld_mono(p_mono) - hw_ss(0.75, 1.4, 0.35),
        handwritten_loop_logd(xs, ys, 0.75, 1.4, 0.35) - hw_ss(0.75, 1.4, 0.35),
    ]),
    composed_alloc_bytes = _alloc_bytes(cld_composed, p_comp),
    monolithic_alloc_bytes = _alloc_bytes(cld_mono, p_mono),
    composed_ns = min_ns(cld_composed, p_comp),
    monolithic_ns = min_ns(cld_mono, p_mono),
    handwritten_ss_ns = min_ns(p -> hw_ss(p.α, p.β, p.σ), p_mono),
    handwritten_On_loop_ns = min_ns(p -> handwritten_loop_logd(xs, ys, p.α, p.β, p.σ), p_mono),
)

# > *You can structure your statistical software for readability and reuse,
# > without committing yourself to executing it in that structure.*
#
# Plotting parameter-evaluation latency across dataset sizes $N \in [10^2, 5 \times 10^4]$
# confirms constant-time $O(1)$ scaling for both the 5-layer composed model and
# the monolithic model compared against the $O(N)$ residual loop:

let
    ns_grid = [100, 500, 2_000, 10_000, 50_000]
    t_composed = Float64[]
    t_mono = Float64[]
    t_loop = Float64[]

    for n_k in ns_grid
        xk = collect(range(-2.0, 2.0; length = n_k))
        yk = 0.75 .+ 1.4 .* xk .+ 0.35 .* randn(Xoshiro(n_k), n_k)
        c_comp = compile_logdensity(regression(functions = line(), x = xk) | (y = yk,))
        c_mon  = compile_logdensity(monolithic(xk) | (y = yk,))
        c_comp(p_comp)
        c_mon(p_mono)
        handwritten_loop_logd(xk, yk, 0.75, 1.4, 0.35)
        push!(t_composed, max(1.0, float(min_ns(c_comp, p_comp))))
        push!(t_mono,     max(1.0, float(min_ns(c_mon, p_mono))))
        push!(t_loop,     max(1.0, float(min_ns(p -> handwritten_loop_logd(xk, yk, p.α, p.β, p.σ), p_mono))))
    end

    fig = Figure(size = (760, 340))
    ax = Axis(
        fig[1, 1];
        title = "Zero-Cost Compositional Abstraction: Log-Density Latency vs Dataset Size N",
        xlabel = "Dataset size N",
        ylabel = "Evaluation time (ns, log scale)",
        xscale = log10,
        yscale = log10,
    )
    scatterlines!(ax, ns_grid, t_loop; linewidth = 2.5, markersize = 9, color = :crimson, label = "Handwritten O(N) loop")
    scatterlines!(ax, ns_grid, t_mono; linewidth = 2.5, markersize = 9, color = :steelblue, label = "Monolithic Tilde (O(1) staged)")
    scatterlines!(ax, ns_grid, t_composed; linewidth = 2.5, linestyle = :dash, markersize = 9, color = :darkorange, label = "5-Layer Composed Tilde (O(1) staged)")
    axislegend(ax; position = :lt)
    fig
end

# ## 2. Plug-and-Play Inference on One Generic `statespace` Model
#
# Write a single generic state-space model using [`markov_chain`](@ref):

statespace = @model (initial, transition, observation, n) begin
    x ~ markov_chain(initial, transition, n)
    y ~ For(1:n) do t
        observation(x[t])
    end
    return (; x, y)
end

# The reusable abstraction is `statespace`; the available inference plan arises
# from the algebra of the component kernels supplied as arguments:
#
# 1. **Finite latent states** (`Categorical` transitions) $\implies$ exact sum-product forward filtering.
# 2. **Linear-Gaussian kernels** (`Normal` transitions & emissions) $\implies$ exact Kalman elimination / sparse PDMP.
# 3. **Nonlinear non-Gaussian kernels** (`Normal(sin(x), q)` + `Poisson(exp(x))`) $\implies$ numerical joint density / SMC / MCMC:

π0 = [0.6, 0.4]
P_mat = [0.85 0.15; 0.2 0.8]
hmm_inst = statespace(
    initial = Categorical(π0),
    transition = i -> Categorical(vec(P_mat[i, :])),
    observation = i -> Normal(i == 1 ? -1.5 : 1.5, 0.4),
    n = 8,
)

lg_inst = statespace(
    initial = Normal(0.0, 1.0),
    transition = x -> Normal(0.9 * x, 0.3),
    observation = x -> Normal(1.1 * x, 0.5),
    n = 8,
)

nl_inst = statespace(
    initial = Normal(0.0, 0.5),
    transition = x -> Normal(sin(x), 0.25),
    observation = x -> Poisson(exp(x)),
    n = 8,
)

nl_sample = predict(Xoshiro(15), nl_inst)
(
    hmm_states = predict(Xoshiro(15), hmm_inst).x,
    lg_obs_round = round.(predict(Xoshiro(15), lg_inst).y; digits = 2),
    nonlinear_counts = nl_sample.y,
    nonlinear_conditioned_logd = round(logdensityof(nl_inst | (y = nl_sample.y,), (x = nl_sample.x,)); digits = 4),
)

# ## 3. Replacing a Submodel with Its Analytical Marginal (`collapse`)
#
# Consider a random-effects `group` submodel composed inside a generic `population`
# model that only observes each group's public return interface:

group = @model (μ, τ, σ, n) begin
    θ ~ Normal(μ, τ)
    y ~ Normal(θ, σ)^n
    return y
end

population = @model (groupmodel, sizes) begin
    μ ~ Normal(0.0, 2.0)
    τ ~ Exponential(1.0)
    σ ~ Exponential(1.0)
    groups ~ For(sizes) do n
        groupmodel(; μ, τ, σ, n)
    end
    return groups
end

# Calling [`collapse`](@ref)`(group, :θ)` eliminates the private latent `θ` analytically,
# recognizing the low-rank compound-symmetric marginal
# $Y \sim \mathcal{N}(\mu \mathbf{1}_n, \sigma^2 I_n + \tau^2 \mathbf{1}_n \mathbf{1}_n^\top)$
# ([`CompoundNormal`](@ref), evaluated in $O(n)$ via Sherman–Morrison–Woodbury without
# building an $n \times n$ matrix!) and returning the exact Rao–Blackwellized
# reconstruction kernel `reconstruct`:

collapsed_group, reconstruct = collapse(group, :θ)

group_sizes = [6, 10, 14]
observed_groups = [0.8 .+ 0.5 .* randn(Xoshiro(g), s) for (g, s) in enumerate(group_sizes)]
collapsed_post = population(groupmodel = collapsed_group, sizes = group_sizes) | (groups = observed_groups,)

hyper_draw = (μ = 0.75, τ = 0.5, σ = 0.6)
(
    collapsed_group_measure = collapsed_group(μ = 0.75, τ = 0.5, σ = 0.6, n = 6),
    hyperparameter_posterior_logd = logdensityof(collapsed_post, hyper_draw),
    reconstructed_theta_group1 = reconstruct((; hyper_draw..., n = 6), observed_groups[1]),
)

# ## 4. Probabilistic Circuits Built Only from Higher-Order Functions
#
# Combining [`mixture`](@ref) (sum nodes) and [`independent`](@ref) (decomposable
# product nodes) builds structured probabilistic circuits that simultaneously
# support generative sampling, exact log-density evaluation, $O(1)$ coordinate
# marginalization, and distributive factorization
# $w(\mu_1 \otimes \nu) + (1-w)(\mu_2 \otimes \nu) = (w\mu_1 + (1-w)\mu_2) \otimes \nu$
# via [`simplify_circuit`](@ref):

circuit = mixture(
    [0.3, 0.7],
    [
        independent(Normal(0.0, 1.0), Exponential(1.0)),
        independent(Normal(4.0, 1.0), Exponential(1.0)),
    ],
)

simplified = simplify_circuit(circuit)

(
    simplified_circuit = simplified,
    density_agreement = abs(
        logdensityof(circuit, (x = 1.2, y = 0.5)) -
        logdensityof(simplified, (x = 1.2, y = 0.5)),
    ),
    marginal_over_x = marginalize_circuit(simplified, :x),
)

# ## 5. Language Models as Composable Kernels & Prequential MDL
#
# Representing a language model as a stochastic kernel `context -> Categorical(probs)`
# turns kernel interpolation ([`interpolate_kernels`](@ref)) and sequence generation
# ([`autoregressive`](@ref)) into ordinary combinators — exposing the sharp scope
# difference between **token-level interpolation**
# $\prod_t [\lambda p_1(x_t \mid x_{<t}) + (1-\lambda) p_2(x_t \mid x_{<t})]$
# and **sequence-level mixture**
# $\lambda \prod_t p_1(x_t \mid x_{<t}) + (1-\lambda) \prod_t p_2(x_t \mid x_{<t})$:

bigram_lm = ctx -> Categorical(ctx[end] == 1 ? [0.8, 0.15, 0.05] : [0.1, 0.7, 0.2])
unigram_lm = _ -> Categorical([0.3, 0.4, 0.3])

generate = @model (lm, prefix, n) begin
    tokens ~ autoregressive(lm, prefix, n)
    return tokens
end

local_mixture = return_measure(generate(interpolate_kernels(bigram_lm, unigram_lm, 0.8), [1], 4))
global_mixture = mixture(
    [0.8, 0.2],
    [
        return_measure(generate(bigram_lm, [1], 4)),
        return_measure(generate(unigram_lm, [1], 4)),
    ],
)

tokens = [1, 2, 2, 3]
(
    local_logp = logdensityof(local_mixture, tokens),
    global_logp = logdensityof(global_mixture, tokens),
)

# For a Bayesian bigram model with conjugate `Dirichlet(α₀)` priors on each context
# row, integrating out the transition table in batch yields the exact same description
# length as sequentially updating the Dirichlet counts online and summing predictive
# code lengths $-\sum_t \log p(x_t \mid x_{<t})$:

α0 = [1.0, 1.0, 1.0]
prequential_bits, row_counts = let counts = Dict(c => copy(α0) for c in 1:3), bits = 0.0, ctx_tok = 1
    for x_t in [2, 2, 3, 1, 2, 1, 1, 2, 3, 2]
        α_c = counts[ctx_tok]
        bits += -log(α_c[x_t] / sum(α_c))
        α_c[x_t] += 1.0
        ctx_tok = x_t
    end
    (bits, counts)
end

lg = MeasureTheory.SpecialFunctions.loggamma
batch_codelength = sum(
    -((sum(lg, row_counts[c]) - lg(sum(row_counts[c]))) - (sum(lg, α0) - lg(sum(α0))))
    for c in 1:3
)

(
    online_prequential_codelength = prequential_bits,
    batch_marginal_codelength = batch_codelength,
    difference = abs(prequential_bits - batch_codelength),
)

# ## 6. Infinite Stochastic Objects Consumed by Finite Programs
#
# Finally, [`InfiniteIID`](@ref)`(Beta(2, 2))` represents a countably infinite
# collection of latent coin biases. A finite experiment querying sparse indices
# `[1, 37, 1, 1_000_000_000, 37]` touches only **three** distinct coins:

random_environment = @model begin
    coins ~ InfiniteIID(Beta(2.0, 2.0))
    return i -> Bernoulli(coins[i])
end

env_experiment = @model (environment, indices) begin
    f ~ environment
    y ~ For(indices) do i
        f(i)
    end
    return y
end

sparse_indices = [1, 37, 1, 1_000_000_000, 37]
observed_flips = [true, false, true, true, true]

# [`project_conjugate_bernoulli`](@ref) projects the $\infty$-dimensional prior onto
# the 3 active coordinates, groups repeated indices into counts $(s_j, f_j)$, and
# integrates out all three Beta latents in closed form
# $\prod_{j \in \{1, 37, 10^9\}} \frac{B(2 + s_j, 2 + f_j)}{B(2, 2)}$ — while swapping
# `InfiniteIID` for a correlated [`InfiniteGaussianProcess`](@ref) works with the
# exact same finite index-projection abstraction:

inf_result = project_conjugate_bernoulli(InfiniteIID(Beta(2.0, 2.0)), sparse_indices, observed_flips)

correlated_gp = InfiniteGaussianProcess(_ -> 0.0, (i, j) -> exp(-0.01 * (i - j)^2))
gp_projection = project_finite(correlated_gp, [1, 37, 1, 40, 37])

(
    sampled_sparse_run = predict(Xoshiro(8), env_experiment(random_environment(), sparse_indices)),
    active_distinct_indices = inf_result.distinct_indices,
    grouped_counts = inf_result.counts,
    exact_marginal_probability = inf_result.evidence,
    posterior_coin_1 = inf_result.posterior_at(1),
    posterior_coin_37 = inf_result.posterior_at(37),
    posterior_unqueried_coin_42 = inf_result.posterior_at(42),
    correlated_gp_active_dim = length(gp_projection.distinct_indices),
)
