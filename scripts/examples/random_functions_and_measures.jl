# Models Returning Functions and Probability Measures (Composability Examples 5–9)
#
# Demonstrates:
#   5. Random functions (`random_line`, `random_quadratic`, `random_fourier_series`)
#      paired with an agnostic `noisy_observations` model, exact posterior function
#      measures (`posterior_return`), and feeding posterior functions into downstream models.
#   6. Algebraic composition of random functions (`add_functions`, `multiply_functions`,
#      `compose_functions`, `shift_functions`, `differentiate_functions`).
#   7. Models returning probability measures (`random_coin`, `random_normal`, `random_mixture`).
#   8. Sharing vs resampling (`shared` vs `fresh` coins): identical 1D marginals,
#      different covariances, and exact CAS reduction to `BetaBinomial(n, a, b)` vs
#      `Binomial(n, a / (a + b))`.
#   9. Multilevel hierarchical exchangeability via repeated `exchangeable(population, n)`.
#
# Run with:
#   julia +rc --project=. scripts/examples/random_functions_and_measures.jl

using Tilde
using Random: Xoshiro

const _RFM_RANDOM_LINE = @model begin
    α ~ Normal(0.0, 2.0)
    β ~ Normal(0.0, 2.0)
    return x -> α + β * x
end

const _RFM_RANDOM_QUADRATIC = @model begin
    a ~ Normal(0.0, 1.0)
    b ~ Normal(0.0, 1.0)
    c ~ Normal(0.0, 1.0)
    return x -> a + b * x + c * x^2
end

const _RFM_RANDOM_FOURIER = @model begin
    a1 ~ Normal(0.0, 0.5)
    b1 ~ Normal(0.0, 0.5)
    a2 ~ Normal(0.0, 0.25)
    b2 ~ Normal(0.0, 0.25)
    return x -> a1 * cos(2π * x) + b1 * sin(2π * x) + a2 * cos(4π * x) + b2 * sin(4π * x)
end

const _RFM_NOISY_OBS = @model (functions, x, σ) begin
    f ~ functions
    y ~ For(x) do xi
        Normal(f(xi), σ)
    end
    return y
end

const _RFM_RANDOM_COIN = @model (a, b) begin
    p ~ Beta(a, b)
    return Bernoulli(p)
end

const _RFM_SINGLE_DRAW = @model population begin
    μ ~ population
    z ~ μ
    return z
end

const _RFM_FRESH_SUM = @model (population, n) begin
    x ~ For(1:n) do i
        _RFM_SINGLE_DRAW(population)
    end
    return sum(x)
end

const _RFM_SCHOOL_POP = @model μ_district begin
    μ_school ~ Normal(μ_district, 0.8)
    return Normal(μ_school, 0.4)
end

const _RFM_DISTRICT_POP = @model begin
    μ_district ~ Normal(0.0, 1.5)
    return return_measure(exchangeable(_RFM_SCHOOL_POP(μ_district), 10))
end

function random_functions_and_measures_demo(; seed = 42)
    rng = Xoshiro(seed)

    # 5. Distributions over functions + representation-agnostic observation model
    random_line = _RFM_RANDOM_LINE
    random_quadratic = _RFM_RANDOM_QUADRATIC
    random_fourier = _RFM_RANDOM_FOURIER
    noisy_observations = _RFM_NOISY_OBS

    prior_fns = return_measure(random_line())
    f0 = rand(rng, prior_fns)
    prior_fn_batch = rand(rng, prior_fns, 25)

    x_obs = collect(range(-2.0, 2.0; length = 30))
    y_obs = 1.25 .- 0.75 .* x_obs .+ 0.08 .* randn(rng, length(x_obs))

    posterior_fns = posterior_return(
        noisy_observations(functions = random_line(), x = x_obs, σ = 0.08) | (y = y_obs,),
        :f,
    )
    post_draws = rand(rng, posterior_fns, 200)
    mean_at_2_3 = sum(f(2.3) for f in post_draws) / length(post_draws)
    true_at_2_3 = 1.25 - 0.75 * 2.3

    # Feed posterior function measure directly into a new downstream observation model!
    future_obs = noisy_observations(functions = posterior_fns, x = [2.3, 3.0], σ = 0.1)
    future_sample = predict(rng, future_obs)

    # Same `noisy_observations` works unchanged on quadratic and Fourier priors
    quad_post_fns = posterior_return(
        noisy_observations(functions = random_quadratic(), x = x_obs, σ = 0.1) | (y = y_obs,),
        :f,
    )
    fourier_post_fns = posterior_return(
        noisy_observations(functions = random_fourier(), x = x_obs, σ = 0.1) | (y = sin.(2π .* x_obs),),
        :f,
    )

    # 6. Algebraic composition of random functions
    signal = add_functions(random_line(), random_fourier())
    signal_obs = noisy_observations(functions = signal, x = x_obs, σ = 0.2)
    non_gaussian_prod = multiply_functions(random_line(), random_quadratic())
    prod_obs = noisy_observations(functions = non_gaussian_prod, x = x_obs, σ = 0.2)
    deriv_line = differentiate_functions(random_line())

    # 7. Models returning probability distributions
    random_coin = _RFM_RANDOM_COIN

    random_normal = @model begin
        μ ~ Normal(0.0, 1.0)
        σ ~ Exponential(1.0)
        return Normal(μ, σ)
    end

    random_mixture = @model K begin
        w ~ Dirichlet(ones(K))
        μs ~ Normal(0.0, 3.0)^K
        return mixture(w, [Normal(μs[k], 0.5) for k in 1:K])
    end

    coin = rand(rng, return_measure(random_coin(2.0, 3.0)))
    coin_flips = [rand(rng, coin) for _ in 1:10]

    # 8. Sharing versus resampling (`BetaBinomial` vs `Binomial`)
    n_trials = 20
    a_beta, b_beta = 2.0, 3.0

    shared_sum = @model (population, n) begin
        μ ~ population
        x ~ μ^n
        return sum(x)
    end
    fresh_sum = _RFM_FRESH_SUM

    law_shared = return_measure(shared_sum(random_coin(a_beta, b_beta), n_trials))
    law_fresh = return_measure(fresh_sum(random_coin(a_beta, b_beta), n_trials))

    theoretical_shared_cov = (a_beta * b_beta) / ((a_beta + b_beta)^2 * (a_beta + b_beta + 1))

    # 9. Multilevel exchangeability through repeated application of `exchangeable`
    multilevel_districts = exchangeable(_RFM_DISTRICT_POP(), 4)
    hierarchy_sample = predict(rng, multilevel_districts)

    return (;
        random_functions = (;
            prior_f_at_1 = f0(1.0),
            batch_count = length(prior_fn_batch),
            posterior_mean_at_2_3 = round(mean_at_2_3; digits = 4),
            truth_at_2_3 = round(true_at_2_3; digits = 4),
            future_prediction = round.(future_sample; digits = 4),
            quad_and_fourier_eval = (rand(rng, quad_post_fns)(0.5), rand(rng, fourier_post_fns)(0.25)),
        ),
        function_algebra = (;
            additive_signal_draw_len = length(predict(rng, signal_obs)),
            multiplicative_signal_draw_len = length(predict(rng, prod_obs)),
            derivative_is_constant = let df = predict(rng, deriv_line); isapprox(df(0.0), df(5.0); atol = 1e-7) end,
        ),
        random_measures = (;
            sampled_coin = coin,
            flips = coin_flips,
            normal_experiment_len = length(predict(rng, exchangeable(random_normal(), 15))),
            mixture_experiment_len = length(predict(rng, exchangeable(random_mixture(3), 15))),
        ),
        sharing_vs_resampling = (;
            shared_sum_law = law_shared,
            fresh_sum_law = law_fresh,
            theoretical_pairwise_cov_shared = theoretical_shared_cov,
            theoretical_pairwise_cov_fresh = 0.0,
        ),
        multilevel_exchangeable = (;
            num_districts = length(hierarchy_sample),
            students_per_district = length(hierarchy_sample[1]),
        ),
    )
end

result = random_functions_and_measures_demo()
display(result)
