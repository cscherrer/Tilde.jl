# Models as Ordinary Building Blocks (Composability Examples 1–4)
#
# Demonstrates:
#   1. `observe(prior, sensor)` applied to a distribution, mixture, physical submodel,
#      and recursively to itself — collapsing to `Normal(0, sqrt(1 + 0.1^2 + 0.2^2))`
#      while retaining joint intermediate marginals and exact latent posteriors.
#   2. Distribution decorators (`contaminate`, `zero_inflate`, `round_to`, `censor`,
#      `truncated`, `missing_at_random`, `add_noise`, `quantize`), pipeline composition,
#      non-commutativity, and pushforward censoring vs normalized-restriction truncation.
#   3. Separation of concerns via `errors_in_variables(xprior, measurement, response)`.
#   4. Erasing the parameter vs hyperparameter boundary via `parameterize(model, prior)`,
#      including hierarchical priors, correlated priors, and exact `Dirac` collapse.
#
# Run with:
#   julia +rc --project=. scripts/examples/composability_building_blocks.jl

using Tilde
using LinearAlgebra: cholesky, Symmetric
using Random: Xoshiro

function building_blocks_demo(; seed = 42)
    rng = Xoshiro(seed)

    # 1. Higher-order measurement error (`observe` applied to itself)
    m_dist = observe(prior = Normal(0.0, 1.0), sensor = x -> Normal(x, 0.1))
    prior_mix = mixture([0.4, 0.6], [Normal(-2.0, 0.5), Normal(2.0, 0.5)])
    m_mix = observe(prior = prior_mix, sensor = x -> Normal(x, 0.1))

    ballistic_height = @model (v0, g, t) begin
        v ~ Normal(v0, 0.5)
        return v * t - 0.5 * g * t^2
    end
    m_phys = observe(prior = ballistic_height(12.0, 9.81, 1.0), sensor = h -> Normal(h, 0.2))

    m_self = observe(
        prior = observe(
            prior = Normal(0.0, 1.0),
            sensor = x -> Normal(x, 0.1),
        ),
        sensor = x -> Normal(x, 0.2),
    )

    final_obs_law = return_measure(m_self)
    joint_interm = joint_marginal(m_self, (:x, :y), :y)
    post_self = m_self | (y = 0.85,)
    post_original = marginal_posterior(post_self, (:x, :x))
    post_sensor1 = marginal_posterior(post_self, (:x, :y))

    # 2. Distribution decorators, mixed measures, non-commutativity, censor vs truncated
    robustnormal(μ, σ) = contaminate(Normal(μ, σ), Normal(μ, 10 * σ), 0.05)

    sensor_pipeline =
        Normal(50.0, 25.0) |>
        contaminate(Normal(50.0, 150.0), 0.08) |>
        round_to(0.1) |>
        censor(0.0, 100.0) |>
        missing_at_random(0.05)

    pipeline_draws = rand(rng, sensor_pipeline, 2000)
    missing_rate = count(ismissing, pipeline_draws) / length(pipeline_draws)
    observed_vals = Float64[v for v in pipeline_draws if !ismissing(v)]
    boundary_atom_rate = count(v -> v == 0.0 || v == 100.0, observed_vals) / length(observed_vals)

    # Non-commutativity: censor(round_to(μ, 1), 0, 10) vs round_to(censor(μ, 0.2, 9.8), 1)
    base_u = Uniform(-1.0, 11.0)
    d_round_then_censor = censor(round_to(base_u, 1), 0, 10)
    d_censor_then_round = round_to(censor(base_u, 0.2, 9.8), 1)
    # At 0.3: round_to(1) -> 0 -> censor(0,10) -> 0; censor(0.2,9.8) -> 0.3 -> round_to(1) -> 0
    # At -0.4: round_to(1) -> 0 -> censor(0,10) -> 0; censor(0.2,9.8) -> 0.2 -> round_to(1) -> 0
    # At 9.6: round_to(1) -> 10 -> censor(0,10) -> 10; censor(0.2,9.8) -> 9.6 -> round_to(1) -> 10
    # At 0.45: round_to(1) -> 0; whereas at -0.8: both give 0, at 0.49 vs 0.51...
    # Even simpler: evaluate probability of hitting boundary 0 on Normal(0.3, 0.2)!
    probe_norm = Normal(0.3, 0.2)
    p0_a = count(==(0), rand(Xoshiro(10), censor(round_to(probe_norm, 1), 0, 10), 5000)) / 5000
    p0_b = count(==(0), rand(Xoshiro(10), round_to(censor(probe_norm, 0.6, 9.4), 1), 5000)) / 5000

    # Censoring (pushforward with boundary atoms) vs Truncation (restriction + normalization)
    std_n = Normal(0.0, 1.0)
    cens_n = censor(std_n, -1.0, 1.0)
    trunc_n = truncated(std_n, -1.0, 1.0)
    cens_at_boundary = count(x -> abs(x) == 1.0, rand(Xoshiro(11), cens_n, 4000)) / 4000
    trunc_at_boundary = count(x -> abs(x) == 1.0, rand(Xoshiro(11), trunc_n^4000)) / 4000

    # 3. Generic errors-in-variables combinator
    regression = @model (x, α, β, σ) begin
        y ~ For(x) do xi
            Normal(α + β * xi, σ)
        end
        return y
    end

    n_eiv = 8
    eiv_model = errors_in_variables(
        xprior = Normal(0.0, 1.5)^n_eiv,
        measurement = x -> For(x) do xi
            Normal(xi, 0.25)
        end,
        response = x -> regression(x = x, α = 1.0, β = 2.0, σ = 0.3),
    )
    eiv_sample = predict(rng, eiv_model)
    eiv_post = eiv_model | (xobs = eiv_sample.xobs, y = eiv_sample.y)
    eiv_logd_at_zero = logdensityof(eiv_post, (x = zeros(n_eiv),))

    # 4. `parameterize`: independent prior, hierarchical prior, correlated prior, Dirac collapse
    indep_params = @model begin
        α ~ Normal(0.0, 2.0)
        β ~ Normal(0.0, 2.0)
        σ ~ Exponential(1.0)
        return (; α, β, σ)
    end
    bayes_reg = parameterize(regression, indep_params)

    param_family = @model (μ_ab, τ_ab) begin
        α ~ Normal(μ_ab, τ_ab)
        β ~ Normal(μ_ab, τ_ab)
        σ ~ Exponential(1.0)
        return (; α, β, σ)
    end
    hyperprior = @model begin
        μ_ab ~ Normal(0.0, 1.0)
        τ_ab ~ Exponential(1.0)
        return (; μ_ab, τ_ab)
    end
    hier_params = parameterize(param_family, hyperprior)
    hier_reg = parameterize(regression, hier_params)

    Σ_corr = cholesky(Symmetric([1.0 0.7; 0.7 1.0]))
    corr_params = @model Σ begin
        ab ~ MvNormal(μ = [0.0, 0.0], Σ = Σ)
        σ ~ Exponential(1.0)
        return (; α = ab[1], β = ab[2], σ)
    end
    corr_reg = parameterize(regression, corr_params(Σ_corr))

    fixed_dirac = Dirac((α = 1.0, β = 2.0, σ = 0.5))
    collapsed_reg = parameterize(regression, fixed_dirac)
    x_grid = [-1.0, 0.0, 1.0, 2.0]
    y_probe = [0.8, 1.1, 2.9, 5.2]
    dirac_logd_diff = abs(
        logdensityof(return_measure(collapsed_reg(x_grid)), y_probe) -
        logdensityof(return_measure(regression(x_grid, 1.0, 2.0, 0.5)), y_probe),
    )

    return (;
        self_applied_observe = (;
            collapsed_return = final_obs_law,
            expected_sigma = sqrt(1.0 + 0.1^2 + 0.2^2),
            joint_intermediate_cov = Matrix(MeasureBase.paramsof(joint_interm).Σ),
            posterior_original_latent = post_original,
            posterior_first_sensor = post_sensor1,
            other_targets_ok = (return_measure(m_dist) isa Normal, predict(rng, m_mix) isa Float64, return_measure(m_phys) isa Normal),
        ),
        decorators = (;
            robust_draw = predict(rng, robustnormal(0.0, 1.0)),
            missing_rate = round(missing_rate; digits = 4),
            boundary_atom_rate = round(boundary_atom_rate; digits = 4),
            noncommuting_p0 = (round_then_censor = p0_a, censor_then_round = p0_b),
            censor_vs_truncated_boundary_mass = (censored = cens_at_boundary, truncated = trunc_at_boundary),
            truncated_interior_logd = logdensityof(trunc_n, 0.0),
            untruncated_interior_logd = logdensityof(std_n, 0.0),
        ),
        errors_in_variables = (;
            n = n_eiv,
            post_logdensity_at_zero = round(eiv_logd_at_zero; digits = 4),
        ),
        parameterize = (;
            bayes_draw_len = length(predict(rng, bayes_reg(x_grid))),
            hier_draw_len = length(predict(rng, hier_reg(x_grid))),
            corr_draw_len = length(predict(rng, corr_reg(x_grid))),
            dirac_collapse_logd_diff = dirac_logd_diff,
        ),
    )
end

result = building_blocks_demo()
display(result)
