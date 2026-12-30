# Model Transformations as Ordinary Functions (Composability Examples 10–14)
#
# Demonstrates:
#   10. Refactoring a model with `prior(m, ...)` and `predictive(m, ...)`,
#       recombining with `compose_models`, swapping components, and contrasting
#       syntactic `predictive` with Bayesian `condition`.
#   11. Sequential Bayesian updating via `Base.foldl` and `Base.accumulate`
#       (both normalized and evidence-preserving `normalize = false` + `normalize_and_mass`).
#   12. Composing posterior predictive measures directly into downstream decision
#       models (`inventory`), computing exact expectation, loss probability, VaR quantile,
#       and optimal stock vs naive plug-in point estimates.
#   13. Bayesian channel inversion `invert(channel, source)` and exact verification
#       of the reverse factorization law `(K L)†_μ = L†_{μ K} ∘ K†_μ`.
#   14. Causal `intervene(m; x = ...)` vs observational `m | (x = ...,)`
#       (`N(4, sqrt(2))` vs `N(5, sqrt(3/2))`), policy models, and observationally
#       equivalent programs that respond differently to `intervene`.
#
# Run with:
#   julia +rc --project=. scripts/examples/model_transformations.jl

using Tilde
using LinearAlgebra: normalize
using Random: Xoshiro

function model_transformations_demo(; seed = 42)
    rng = Xoshiro(seed)

    # 10. Extract simulator & prior, recombine, swap prior
    reg_full = @model x begin
        α ~ Normal(0.0, 2.0)
        β ~ Normal(0.0, 2.0)
        σ ~ Exponential(1.0)
        y ~ For(x) do xi
            Normal(α + β * xi, σ)
        end
        return y
    end

    simulator = predictive(reg_full, :α, :β, :σ)
    param_prior = prior(reg_full, :α, :β, :σ)
    reconstructed = compose_models(param_prior, simulator)

    xs = [-1.0, 0.0, 1.0, 2.0]
    ys = [0.2, 1.1, 2.3, 3.0]
    ℓ_orig = logdensityof(reg_full(xs) | (y = ys,), (α = 1.0, β = 1.0, σ = 0.5))
    # Notice `reconstructed` inlines `param_prior` under `:θ`:
    ℓ_recon_nested = logdensityof(reconstructed(xs) | (y = ys,), (θ = (α = 1.0, β = 1.0, σ = 0.5),))

    heavy_prior = @model begin
        α ~ Cauchy(0.0, 1.0)
        β ~ Cauchy(0.0, 1.0)
        σ ~ HalfCauchy(1.0)
        return (; α, β, σ)
    end
    robust_reg = compose_models(heavy_prior, simulator)

    # 11. Sequential Bayesian updating as `foldl` and `accumulate`
    flips = [true, true, false, true, true, true, false, true]
    step_norm = bayesian_update(p -> Bernoulli(p); normalize = true)
    step_unnorm = bayesian_update(p -> Bernoulli(p); normalize = false)

    posterior_traj = accumulate(step_norm, flips; init = Beta(2.0, 2.0))
    joint_ev_measure = foldl(step_unnorm, flips; init = Beta(2.0, 2.0))
    seq_post, seq_evidence = normalize_and_mass(joint_ev_measure)

    batch_coin = (@model n begin
        p ~ Beta(2.0, 2.0)
        k ~ Binomial(n, p)
    end)(length(flips)) | (k = count(identity, flips),)
    # Note: ordered Bernoulli sequence probability differs from unordered Binomial by 1 / binomial(n, k)
    binom_coeff = binomial(length(flips), count(identity, flips))
    batch_ordered_evidence = massof(batch_coin) / binom_coeff

    # Same `foldl` on Gaussian location updating
    gauss_data = [1.2, 0.9, 1.5, 1.1]
    gauss_post, gauss_ev = normalize_and_mass(
        foldl(bayesian_update(θ -> Normal(θ, 0.5); normalize = false), gauss_data; init = Normal(0.0, 2.0)),
    )

    # 12. Compose posterior predictive measures with downstream inventory decisions
    demand_history = (@model (a, b, n) begin
        p ~ Beta(a, b)
        k ~ Binomial(n, p)
        return p
    end)(2.0, 6.0, 20) | (k = 5,)

    rate_posterior = normalized_posterior(demand_history; unwrap_single = true)
    forecast_model = @model (rate_prior, market_size) begin
        p ~ rate_prior
        d ~ Binomial(market_size, p)
        return d
    end
    predictive_demand = return_measure(forecast_model(rate_posterior, 200))

    inventory = @model (demand, stock) begin
        d ~ demand
        sold = min(stock, d)
        waste = stock - sold
        profit = 10 * sold - 4 * stock - 2 * waste
        return profit
    end

    profit_at_60 = return_measure(inventory(demand = predictive_demand, stock = 60))
    exp_profit_60 = expectation(identity, profit_at_60)
    loss_prob_60 = prob_of(<(0), profit_at_60)
    var05_60 = quantile_of(profit_at_60, 0.05)

    optimal_stock_bayes = argmax(
        s -> expectation(identity, return_measure(inventory(demand = predictive_demand, stock = s))),
        0:150,
    )
    # Compare with naive plug-in point estimate `p_hat = 5 / 20 = 0.25`
    plugin_demand = Binomial(200, 5 / 20)
    optimal_stock_plugin = argmax(
        s -> expectation(identity, return_measure(inventory(demand = plugin_demand, stock = s))),
        0:150,
    )

    # 13. Bayesian channel inversion & reverse composition law `(K L)†_μ = L†_{μ K} K†_μ`
    source = Normal(1.0, 1.5)
    channel1 = @model x begin
        y ~ Normal(x, 0.4)
        return y
    end
    channel2 = @model y begin
        z ~ Normal(y, 0.7)
        return z
    end

    composed_fwd = compose_kernels(channel1, channel2)
    rev_direct = invert(composed_fwd, source)

    marginal_y = push_kernel(source, channel1)
    rev_stage2 = invert(channel2, marginal_y)
    rev_stage1 = invert(channel1, source)
    rev_factored = compose_kernels(rev_stage2, rev_stage1)

    z_obs = 2.4
    d_direct = rev_direct(z_obs)
    d_factored = rev_factored(z_obs)

    # 14. Causal interventions vs conditioning + structural distinction on observationally equal models
    confounded = @model begin
        u ~ Normal(0.0, 1.0)
        x ~ Normal(u, 1.0)
        y ~ Normal(2 * x + u, 1.0)
        return y
    end

    y_given_x2 = return_measure(confounded() | (x = 2.0,))
    y_do_x2 = return_measure(intervene(confounded; x = 2.0)())

    policy = @model u begin
        a ~ Normal(-0.5 * u, 0.2)
        return a
    end
    y_under_policy = return_measure(intervene(confounded; x = policy)())

    # Two observationally identical bivariate Gaussian models (`X -> Y` vs `Y -> X`)
    scm_x_to_y = @model begin
        x ~ Normal(0.0, 1.0)
        y ~ Normal(x, 1.0)
        return y
    end
    scm_y_to_x = @model begin
        y ~ Normal(0.0, sqrt(2.0))
        x ~ Normal(0.5 * y, sqrt(0.5))
        return y
    end

    return (;
        refactoring = (;
            logd_match = isapprox(ℓ_orig, ℓ_recon_nested; rtol = 1e-12),
            robust_draw_len = length(predict(rng, robust_reg(xs))),
        ),
        sequential_foldl = (;
            trajectory_length = length(posterior_traj),
            final_posterior = seq_post,
            seq_evidence = seq_evidence,
            batch_ordered_evidence = batch_ordered_evidence,
            gaussian_posterior = gauss_post,
            gaussian_evidence = gauss_ev,
        ),
        decision_composition = (;
            predictive_demand = predictive_demand,
            expected_profit_at_60 = round(exp_profit_60; digits = 2),
            loss_prob_at_60 = round(loss_prob_60; digits = 4),
            quantile_05_at_60 = var05_60,
            optimal_stock_bayes = optimal_stock_bayes,
            optimal_stock_plugin = optimal_stock_plugin,
        ),
        channel_inversion = (;
            rev_direct_at_2_4 = d_direct,
            rev_factored_at_2_4 = d_factored,
        ),
        interventions = (;
            conditioned_x2 = y_given_x2,
            intervened_x2 = y_do_x2,
            policy_outcome = y_under_policy,
            scm_x_to_y_do_x2 = return_measure(intervene(scm_x_to_y; x = 2.0)()),
            scm_y_to_x_do_x2 = return_measure(intervene(scm_y_to_x; x = 2.0)()),
        ),
    )
end

result = model_transformations_demo()
display(result)
