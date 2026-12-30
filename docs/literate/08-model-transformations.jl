# # Model Transformations as Ordinary Functions
#
# Inheriting one of Soss.jl's signature ideas and pushing it much further through
# `MeasureTheory.Symbolic`, Tilde treats model transformations — refactoring,
# sequential conditioning, decision composition, Bayesian inversion, and causal
# interventions — as ordinary functions returning first-class models and measures.

using Tilde
using CairoMakie
using LinearAlgebra: normalize
using Random: Xoshiro

CairoMakie.activate!(type = "svg")

# ## 1. Refactoring a Model into `prior` and `predictive`
#
# Suppose someone wrote a self-contained Bayesian linear regression model:

full_model = @model x begin
    α ~ Normal(0.0, 2.0)
    β ~ Normal(0.0, 2.0)
    σ ~ Exponential(1.0)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end

# Just as we refactor a monolithic Julia function into smaller functions,
# [`predictive`](@ref) extracts the downstream simulator given `(:α, :β, :σ)` and
# [`prior`](@ref) extracts the minimal upstream parameter submodel (automatically
# dropping unused data arguments like `x`!):

simulator = predictive(full_model, :α, :β, :σ)
parameters_prior = prior(full_model, :α, :β, :σ)

(
    prior_args = arguments(parameters_prior),
    simulator_args = arguments(simulator),
)

# Recombining the pieces via [`compose_models`](@ref) recovers a model with the
# exact same joint density — and either piece can now be swapped or decorated
# independently:

reconstructed = compose_models(parameters_prior, simulator)

heavy_tailed_prior = @model begin
    α ~ Cauchy(0.0, 1.0)
    β ~ Cauchy(0.0, 1.0)
    σ ~ HalfCauchy(1.0)
    return (; α, β, σ)
end
robust_variant = compose_models(heavy_tailed_prior, simulator)

xs = [-1.0, 0.0, 1.0, 2.0]
ys = [0.2, 1.1, 2.3, 3.0]
(
    original_logd = logdensityof(full_model(xs) | (y = ys,), (α = 1.0, β = 1.0, σ = 0.5)),
    reconstructed_logd = logdensityof(reconstructed(xs) | (y = ys,), (θ = (α = 1.0, β = 1.0, σ = 0.5),)),
    robust_sample = round.(predict(Xoshiro(1), robust_variant(xs)); digits = 3),
)

# ### Syntactic `predictive` vs Bayesian Conditioning
#
# Turning a stochastic site into an argument (`predictive(m, :x)`) is **not**
# generally the same operation as conditioning on `x` (`m | (x = ...,)`): if `x`
# depends on an upstream latent `u`, conditioning updates `u` via `x`'s likelihood,
# whereas `predictive` simply fixes `x` as an input while leaving `u ~ prior`!

upstream_dep = @model begin
    u ~ Normal(0.0, 1.0)
    x ~ Normal(u, 1.0)
    y ~ Normal(x + u, 1.0)
    return y
end

(
    syntactic_predictive_at_x2 = return_measure(predictive(upstream_dep, :x)(2.0)),
    bayesian_conditioned_at_x2 = return_measure(upstream_dep() | (x = 2.0,)),
)

# ## 2. Sequential Bayesian Updating as `foldl` and `accumulate`
#
# Because [`bayesian_update`](@ref) maps `(prior_measure, observation) -> posterior_measure`,
# sequential Bayesian inference is literally `Base.foldl` — and tracking the entire
# trajectory of posteriors over streaming data is `Base.accumulate`:

observations_stream = [true, true, false, true, true, true, false, true]
likelihood(p) = Bernoulli(p)

posterior_trajectory = accumulate(
    bayesian_update(likelihood),
    observations_stream;
    init = Beta(2.0, 2.0),
)

# Passing `normalize = false` preserves the unnormalized measure at every step so
# [`normalize_and_mass`](@ref) recovers both the exact conjugate posterior *and*
# the exact accumulated marginal likelihood (evidence) of the sequence:

joint_evidence_measure = foldl(
    bayesian_update(likelihood; normalize = false),
    observations_stream;
    init = Beta(2.0, 2.0),
)

final_posterior, stream_evidence = normalize_and_mass(joint_evidence_measure)

# Swapping to a Gaussian location model (or a nonconjugate Student-$t$ prior) uses
# the exact same `foldl` call without changing a single character of the inference loop:

gauss_stream = [1.2, 0.9, 1.5, 1.1]
gauss_post, gauss_evidence = normalize_and_mass(
    foldl(
        bayesian_update(θ -> Normal(θ, 0.5); normalize = false),
        gauss_stream;
        init = Normal(0.0, 2.0),
    ),
)

nonconj_unnorm = foldl(
    bayesian_update(θ -> Normal(θ, 0.5); normalize = false),
    gauss_stream;
    init = Cauchy(0.0, 1.0),
)

(
    beta_trajectory_end = posterior_trajectory[end],
    beta_final = final_posterior,
    beta_sequence_evidence = stream_evidence,
    gaussian_final = gauss_post,
    gaussian_evidence = gauss_evidence,
    nonconjugate_logd_at_1_2 = logdensityof(nonconj_unnorm, 1.2),
)

# Plotting the evolving posterior trajectory produced by `accumulate`:

let
    fig = Figure(size = (760, 330))
    ax = Axis(fig[1, 1]; title = "Sequential Bayesian Updating via accumulate(bayesian_update(lik), data)", xlabel = "p", ylabel = "Posterior density")
    pg = range(0.005, 0.995; length = 250)
    lines!(ax, pg, [exp(logdensityof(Beta(2.0, 2.0), p)) for p in pg]; linestyle = :dash, linewidth = 2, label = "Prior Beta(2, 2)")
    for step_idx in (1, 3, 5, 8)
        d_step = posterior_trajectory[step_idx]
        lines!(ax, pg, [exp(logdensityof(d_step, p)) for p in pg]; linewidth = 2.2, label = "t = $step_idx: $d_step")
    end
    axislegend(ax; position = :lt, labelsize = 10)
    fig
end

# ## 3. Closing Under Conditioning: Downstream Decision Optimization
#
# In a closed measure algebra, a posterior is not the dead-end output of an MCMC
# table — it is an input measure to downstream probabilistic programs. Suppose we
# estimate a customer conversion rate from historical data (`5` conversions out of `20`
# trials) and push the posterior predictive demand for `N = 200` visitors into an
# `inventory` profit model:

demand_history = (@model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
    return p
end)(2.0, 6.0, 20) | (k = 5,)

rate_posterior = normalized_posterior(demand_history; unwrap_single = true)

demand_forecast = @model (rate_prior, visitors) begin
    p ~ rate_prior
    d ~ Binomial(visitors, p)
    return d
end

predictive_demand = return_measure(demand_forecast(rate_posterior, 200))

inventory = @model (demand, stock) begin
    d ~ demand
    sold = min(stock, d)
    waste = stock - sold
    profit = 10 * sold - 4 * stock - 2 * waste
    return profit
end

profit_60 = return_measure(inventory(demand = predictive_demand, stock = 60))

# Because `predictive_demand` collapses to `BetaBinomial(200, 7.0, 21.0)`,
# [`expectation`](@ref), [`prob_of`](@ref), and [`quantile_of`](@ref) evaluate
# exact finite-support sums over `0:200`, allowing exact expected-profit maximization
# — and revealing how a naive plug-in point estimate (`p_hat = 5/20`) chooses a
# different stock level by ignoring parameter uncertainty:

optimal_stock_full_bayes = argmax(
    s -> expectation(identity, return_measure(inventory(demand = predictive_demand, stock = s))),
    0:150,
)

plugin_demand = Binomial(200, 5 / 20)
optimal_stock_plugin = argmax(
    s -> expectation(identity, return_measure(inventory(demand = plugin_demand, stock = s))),
    0:150,
)

(
    predictive_demand = predictive_demand,
    expected_profit_at_60 = round(expectation(identity, profit_60); digits = 2),
    loss_probability_at_60 = round(prob_of(<(0), profit_60); digits = 4),
    var_05_at_60 = quantile_of(profit_60, 0.05),
    optimal_stock_full_bayes = optimal_stock_full_bayes,
    optimal_stock_plugin = optimal_stock_plugin,
)

# ## 4. Bayesian Channel Inversion as Reversing a Composed Computation
#
# Given a prior `source` $\mu$ and a stochastic channel $K : X \to Y$,
# [`invert`](@ref)`(channel, source)` constructs the reverse kernel
# $K^\dagger_\mu : y \mapsto P(X \mid Y = y)$. For two composed channels
# $X \xrightarrow{K} Y \xrightarrow{L} Z$, we can invert in two ways:
#
# 1. Compose forward ($K L$), then invert relative to $\mu$: $(K L)^\dagger_\mu$.
# 2. Invert $L$ relative to the forward marginal $\mu K$ and $K$ relative to $\mu$,
#    then compose in reverse order: $L^\dagger_{\mu K} \circ K^\dagger_\mu$.
#
# `MeasureTheory.Symbolic` verifies their exact equality:

source = Normal(1.0, 1.5)
K_channel = @model x begin
    y ~ Normal(x, 0.4)
    return y
end
L_channel = @model y begin
    z ~ Normal(y, 0.7)
    return z
end

rev_composed_then_inverted = invert(compose_kernels(K_channel, L_channel), source)

marginal_Y = push_kernel(source, K_channel)
rev_inverted_then_composed = compose_kernels(
    invert(L_channel, marginal_Y),
    invert(K_channel, source),
)

(
    direct_inverse_at_2_4 = rev_composed_then_inverted(2.4),
    factored_inverse_at_2_4 = rev_inverted_then_composed(2.4),
    different_prior_inverse = invert(K_channel, Normal(-3.0, 0.3))(2.4),
)

# ## 5. Causal Interventions vs Observational Conditioning
#
# Consider a confounded structural model $U \to X$, $(U, X) \to Y$:

causal_m = @model begin
    u ~ Normal(0.0, 1.0)
    x ~ Normal(u, 1.0)
    y ~ Normal(2 * x + u, 1.0)
    return y
end

# - **Conditioning** `causal_m() | (x = 2.0,)` updates $U \mid X = 2 \sim \mathcal{N}(1, \sqrt{1/2})$,
#   yielding $Y \mid X = 2 \sim \mathcal{N}(5, \sqrt{3/2})$.
# - **Intervening** [`intervene`](@ref)`(causal_m; x = 2.0)` replaces `x`'s generating
#   mechanism with `x = 2.0`, leaving $U \sim \mathcal{N}(0, 1)$ and yielding
#   $Y \mid \operatorname{do}(X = 2) \sim \mathcal{N}(4, \sqrt{2})$:

policy = @model u begin
    a ~ Normal(-0.5 * u, 0.5)
    return a
end

(
    observational_Y_given_X2 = return_measure(causal_m() | (x = 2.0,)),
    interventional_Y_do_X2 = return_measure(intervene(causal_m; x = 2.0)()),
    policy_replacement_Y = return_measure(intervene(causal_m; x = policy)()),
)

# Crucially, **two programs can denote the exact same observational joint measure
# while responding differently to interventions** — Tilde retains the program
# structure needed to distinguish them, while MeasureTheory computes the resulting laws:

prog_x_causes_y = @model begin
    x ~ Normal(0.0, 1.0)
    y ~ Normal(x, 1.0)
    return y
end

prog_y_causes_x = @model begin
    y ~ Normal(0.0, sqrt(2.0))
    x ~ Normal(0.5 * y, sqrt(0.5))
    return y
end

(
    obs_cov_prog1 = Matrix(MeasureBase.paramsof(joint_marginal(prog_x_causes_y(), :x, :y)).Σ),
    obs_cov_prog2 = Matrix(MeasureBase.paramsof(joint_marginal(prog_y_causes_x(), :x, :y)).Σ),
    do_x2_on_prog1 = return_measure(intervene(prog_x_causes_y; x = 2.0)()),
    do_x2_on_prog2 = return_measure(intervene(prog_y_causes_x; x = 2.0)()),
)

# Visualizing downstream decision optimization (full posterior predictive vs
# naive plug-in) alongside observational conditioning vs causal intervention:

let
    fig = Figure(size = (860, 340))

    ax1 = Axis(fig[1, 1]; title = "Downstream Inventory Expected Profit vs Stock", xlabel = "Stock level", ylabel = "Expected profit")
    stocks = collect(0:120)
    ep_bayes = [expectation(identity, return_measure(inventory(demand = predictive_demand, stock = s))) for s in stocks]
    ep_plugin = [expectation(identity, return_measure(inventory(demand = plugin_demand, stock = s))) for s in stocks]
    lines!(ax1, stocks, ep_bayes; linewidth = 2.5, color = :steelblue, label = "Full Bayes (opt = $optimal_stock_full_bayes)")
    lines!(ax1, stocks, ep_plugin; linewidth = 2.5, linestyle = :dash, color = :darkorange, label = "Plug-in p̂ (opt = $optimal_stock_plugin)")
    vlines!(ax1, [optimal_stock_full_bayes]; color = :steelblue, linestyle = :dot)
    vlines!(ax1, [optimal_stock_plugin]; color = :darkorange, linestyle = :dot)
    axislegend(ax1; position = :rb, labelsize = 10)

    ax2 = Axis(fig[1, 2]; title = "Conditioning Y | X=2 vs Intervention Y | do(X=2)", xlabel = "y", ylabel = "Density")
    yg = range(-3.5, 9.5; length = 300)
    d_cond = return_measure(causal_m() | (x = 2.0,))
    d_do   = return_measure(intervene(causal_m; x = 2.0)())
    d_pol  = return_measure(intervene(causal_m; x = policy)())
    lines!(ax2, yg, [exp(logdensityof(d_cond, y)) for y in yg]; linewidth = 2.5, label = "Y | X = 2 ~ N(5, √1.5)")
    lines!(ax2, yg, [exp(logdensityof(d_do, y)) for y in yg]; linewidth = 2.5, label = "Y | do(X = 2) ~ N(4, √2)")
    lines!(ax2, yg, [exp(logdensityof(d_pol, y)) for y in yg]; linewidth = 2.2, linestyle = :dash, label = "Y | do(X ~ policy(U))")
    axislegend(ax2; position = :lt, labelsize = 10)

    fig
end
