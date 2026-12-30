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

_alloc_bytes(f, x) = @allocated f(x) #hide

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

# Condition on $N = 10{,}000$ data points and inspect what [`explain_logdensity`](@ref)
# and [`compile_logdensity`](@ref) discover across all five abstraction boundaries:

n_obs = 10_000
xs = collect(range(-2.0, 2.0; length = n_obs));
ys = 0.75 .+ 1.4 .* xs .+ 0.35 .* randn(Xoshiro(42), n_obs);

post_composed = regression(functions = line(), x = xs) | (y = ys,)
plan_info = explain_logdensity(post_composed);

(
    is_staged = plan_info.is_staged,
    inlined_sites = plan_info.inlined_sites,
    eval_complexity = plan_info.eval_complexity,
    num_precomputed_summaries = plan_info.num_summaries,
)

# Notice what happened:
#
# 1. `inline_submodels` spliced `line()` and `observations_m(...)`.
# 2. Symbolic beta-reduction eliminated `f(xi)`, `measurement(...)`, and `sensor = μ -> noise(; μ, σ)`.
# 3. `MeasureTheory.Symbolic` recognized the indexed product of `Normal(α + β * x[i], σ)` measures,
#    fused the data reductions into a centered `WelfordCovMonoid` pass in Stage 1, and emitted
#    a **constant-time $O(1)$, `0`-byte Stage-2 parameter evaluator** independent of $N$!
#
# Comparing all four implementations at $N = 10{,}000$ — our 5-layer composed `@model`,
# a monolithic `@model`, a handwritten $O(1)$ sufficient-statistic formula, and a
# handwritten $O(N)$ residual loop:

monolithic = @model x begin
    α ~ Normal(0.0, 1.0)
    β ~ Normal(0.0, 1.0)
    σ ~ Exponential(1.0)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end;
post_mono = monolithic(xs) | (y = ys,);

cld_composed = compile_logdensity(post_composed);
cld_mono = compile_logdensity(post_mono);

function handwritten_loop_logd(xs::Vector{Float64}, ys::Vector{Float64}, α, β, σ) #hide
    σ > 0 || return -Inf #hide
    s = 0.0 #hide
    inv_s2 = 1.0 / (σ * σ) #hide
    @inbounds for i in eachindex(xs, ys) #hide
        r = ys[i] - (α + β * xs[i]) #hide
        s += r * r #hide
    end #hide
    ℓ_prior = -0.5 * (2 * log(2π) + α^2 + β^2) - σ #hide
    return ℓ_prior - 0.5 * (length(ys) * log(2π * σ * σ) + s * inv_s2) #hide
end #hide
struct HandwrittenSuffStats #hide
    n::Int; xbar::Float64; ybar::Float64; sxx::Float64; sxy::Float64; syy::Float64 #hide
end #hide
function build_handwritten_ss(xs::Vector{Float64}, ys::Vector{Float64}) #hide
    n = length(xs); xb = sum(xs) / n; yb = sum(ys) / n #hide
    sxx = sum((x - xb)^2 for x in xs) #hide
    sxy = sum((xs[i] - xb) * (ys[i] - yb) for i in eachindex(xs, ys)) #hide
    syy = sum((y - yb)^2 for y in ys) #hide
    return HandwrittenSuffStats(n, xb, yb, sxx, sxy, syy) #hide
end #hide
@inline function (ss::HandwrittenSuffStats)(α, β, σ) #hide
    σ > 0 || return -Inf #hide
    mean_resid = ss.ybar - (α + β * ss.xbar) #hide
    rss = ss.syy - 2 * β * ss.sxy + β^2 * ss.sxx + ss.n * mean_resid^2 #hide
    ℓ_prior = -0.5 * (2 * log(2π) + α^2 + β^2) - σ #hide
    return ℓ_prior - 0.5 * (ss.n * log(2π * σ * σ) + rss / (σ * σ)) #hide
end #hide
function min_ns(fn, arg; reps = 200) #hide
    best = typemax(UInt64) #hide
    for _ in 1:reps #hide
        t0 = time_ns(); fn(arg); dt = time_ns() - t0 #hide
        dt < best && (best = dt) #hide
    end #hide
    return Int(best) #hide
end #hide
hw_ss = build_handwritten_ss(xs, ys) #hide
p_comp = (f = (α = 0.75, β = 1.4), σ = 0.35)
p_mono = (α = 0.75, β = 1.4, σ = 0.35)
cld_composed(p_comp); cld_mono(p_mono); handwritten_loop_logd(xs, ys, 0.75, 1.4, 0.35); hw_ss(0.75, 1.4, 0.35); #hide

(
    max_abs_discrepancy = maximum(abs, [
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
# Write a single generic state-space model using [`markov_chain`](@ref) (which
# lowers symbolically to `MeasureTheory.Symbolic.Scan`):

statespace = @model (initial, transition, observation, n) begin
    x ~ markov_chain(initial, transition, n)
    y ~ For(1:n) do t
        observation(x[t])
    end
    return (; x, y)
end

# The reusable abstraction is `statespace`; the inference algorithm arises from
# the algebra of the component kernels supplied as arguments:
#
# 1. **Finite latent states** (`Categorical` transitions) $\implies$ [`log_evidence`](@ref) runs exact sum-product forward filtering.
# 2. **Linear-Gaussian kernels** (`Normal` transitions & emissions) $\implies$ [`log_evidence`](@ref) runs exact Kalman innovation elimination.
# 3. **Nonlinear non-Gaussian kernels** (`Normal(sin(x), q)` + `Poisson(exp(x))`) $\implies$ full differentiable joint log-density for SMC / MCMC:

π0 = [0.6, 0.4]
P_mat = [0.85 0.15; 0.2 0.8]
μ_hmm = [-1.5, 1.5]
hmm_inst = statespace(
    initial = Categorical(π0),
    transition = i -> Categorical(vec(P_mat[i, :])),
    observation = i -> Normal(μ_hmm[i], 0.4),
    n = 8,
);

lg_inst = statespace(
    initial = Normal(0.0, 1.0),
    transition = x -> Normal(0.9 * x, 0.3),
    observation = x -> Normal(1.1 * x, 0.5),
    n = 8,
);

nl_inst = statespace(
    initial = Normal(0.0, 0.5),
    transition = x -> Normal(sin(x), 0.25),
    observation = x -> Poisson(exp(x)),
    n = 8,
);

hmm_draw = predict(Xoshiro(15), hmm_inst)
lg_draw  = predict(Xoshiro(16), lg_inst)
nl_draw  = predict(Xoshiro(17), nl_inst)

(
    hmm_exact_forward_log_evidence = round(log_evidence(hmm_inst | (y = hmm_draw.y,)); digits = 4),
    kalman_exact_log_evidence = round(log_evidence(lg_inst | (y = lg_draw.y,)); digits = 4),
    nonlinear_conditioned_logd = round(logdensityof(nl_inst | (y = nl_draw.y,), (x = nl_draw.x,)); digits = 4),
)

# ## 3. Replacing a Submodel with Its Analytical Marginal (`collapse`)
#
# Consider a random-effects `group` submodel composed inside a generic `population`
# model that only observes each group's public return interface:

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

# Calling [`collapse`](@ref)`(group, :θ)` eliminates the private latent `θ` analytically,
# recognizing the low-rank compound-symmetric marginal
# $Y \sim \mathcal{N}(\mu \mathbf{1}_n, \sigma^2 I_n + \tau^2 \mathbf{1}_n \mathbf{1}_n^\top)$
# ([`CompoundNormal`](@ref), evaluated in $O(n)$ via Sherman–Morrison–Woodbury without
# building an $n \times n$ matrix!) and returning the exact Rao–Blackwellized
# reconstruction kernel `reconstruct`:

collapsed_group, reconstruct = collapse(group, :θ)

group_sizes = [6, 10, 14]
observed_groups = [0.8 .+ 0.5 .* randn(Xoshiro(g), s) for (g, s) in enumerate(group_sizes)];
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
# marginalization via [`marginal_measure`](@ref), and distributive factorization
# $w(\mu_1 \otimes \nu) + (1-w)(\mu_2 \otimes \nu) = (w\mu_1 + (1-w)\mu_2) \otimes \nu$
# via [`simplify_circuit`](@ref):

circuit = mixture(
    [0.3, 0.7],
    [
        independent(Normal(0.0, 1.0), Exponential(1.0)),
        independent(Normal(4.0, 1.0), Exponential(1.0)),
    ],
);

simplified = simplify_circuit(circuit)

(
    density_agreement = abs(
        logdensityof(circuit, (x = 1.2, y = 0.5)) -
        logdensityof(simplified, (x = 1.2, y = 0.5)),
    ),
    marginal_over_x = marginal_measure(simplified, :x),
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
end;

local_mixture = return_measure(generate(interpolate_kernels(bigram_lm, unigram_lm, 0.8), [1], 4));
global_mixture = mixture(
    [0.8, 0.2],
    [
        return_measure(generate(bigram_lm, [1], 4)),
        return_measure(generate(unigram_lm, [1], 4)),
    ],
);

tokens = [1, 2, 2, 3]
(
    local_logp = logdensityof(local_mixture, tokens),
    global_logp = logdensityof(global_mixture, tokens),
)

# For a Bayesian bigram model with conjugate `Dirichlet(α₀)` priors on each context
# row, sequential updating via `foldl` + [`bayesian_update`](@ref)`(Categorical; normalize = false)`
# accumulates the exact prequential MDL codelength $-\sum_t \log p(x_t \mid x_{<t})$,
# matching the batch Dirichlet–Multinomial marginal codelength identically:

α0 = [1.0, 1.0, 1.0]
corpus = [1, 2, 2, 3, 1, 2, 1, 1, 2, 3, 2]
ctx_transitions = [Int[corpus[t + 1] for t in 1:(length(corpus) - 1) if corpus[t] == c] for c in 1:3]

row_posteriors_and_mass = [
    normalize_and_mass(
        foldl(bayesian_update(Categorical; normalize = false), tr_c; init = Dirichlet(α0)),
    )
    for tr_c in ctx_transitions
]

prequential_codelength = sum(-log(pm[2]) for pm in row_posteriors_and_mass)

lg = MeasureTheory.SpecialFunctions.loggamma
batch_codelength = sum(
    let α_post = MeasureBase.paramsof(row_posteriors_and_mass[c][1]).α
        -((sum(lg, α_post) - lg(sum(α_post))) - (sum(lg, α0) - lg(sum(α0))))
    end
    for c in 1:3
)

(
    row_1_posterior = row_posteriors_and_mass[1][1],
    foldl_prequential_codelength = prequential_codelength,
    batch_marginal_codelength = batch_codelength,
    difference = abs(prequential_codelength - batch_codelength),
)

# ## 6. Infinite Stochastic Objects Consumed by Finite Programs
#
# Finally, [`InfiniteIID`](@ref)`(Beta(2, 2))` represents a countably infinite
# collection of latent coin biases. A finite experiment querying sparse indices
# `[1, 37, 1, 1_000_000_000, 37]` touches only **three** distinct coins:

random_environment = @model begin
    coins ~ InfiniteIID(Beta(2.0, 2.0))
    return i -> Bernoulli(coins[i])
end;

env_experiment = @model (environment, indices) begin
    f ~ environment
    y ~ For(indices) do i
        f(i)
    end
    return y
end;

sparse_indices = [1, 37, 1, 1_000_000_000, 37]
observed_flips = [true, false, true, true, true]

# Projecting `InfiniteIID(Beta(2.0, 2.0))` onto the finite query footprint via
# [`project_finite`](@ref) reduces the $\infty$-dimensional model to the 3 active
# coordinates while retaining sharing across repeated indices, allowing conjugate
# `Beta`–`Bernoulli` updates via `foldl` to eliminate all three latents in closed form
# $\prod_{j \in \{1, 37, 10^9\}} \frac{B(2 + s_j, 2 + f_j)}{B(2, 2)}$ — and swapping
# `InfiniteIID` for a correlated [`InfiniteGaussianProcess`](@ref) uses the exact
# same `project_finite` interface:

proj = project_finite(InfiniteIID(Beta(2.0, 2.0)), sparse_indices)

slot_posteriors = [
    normalize_and_mass(
        foldl(
            bayesian_update(Bernoulli; normalize = false),
            Bool[observed_flips[t] for t in eachindex(sparse_indices) if proj.slot_map[t] == slot];
            init = Beta(2.0, 2.0),
        ),
    )
    for slot in eachindex(proj.distinct_indices)
]

correlated_gp = InfiniteGaussianProcess(_ -> 0.0, (i, j) -> exp(-0.01 * (i - j)^2))
gp_projection = project_finite(correlated_gp, [1, 37, 1, 40, 37]);

(
    sampled_sparse_run = predict(Xoshiro(8), env_experiment(random_environment(), sparse_indices)),
    active_distinct_indices = proj.distinct_indices,
    exact_marginal_probability = prod(pm[2] for pm in slot_posteriors),
    posterior_coin_1 = slot_posteriors[1][1],
    posterior_coin_37 = slot_posteriors[2][1],
    posterior_coin_1e9 = slot_posteriors[3][1],
    correlated_gp_active_dim = length(gp_projection.distinct_indices),
)
