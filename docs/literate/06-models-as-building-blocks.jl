# # Models as Ordinary Building Blocks
#
# In ordinary Julia code, passing a function to another function — or wrapping a
# function in a decorator pipeline — requires no special ceremony. Because every
# applied Tilde `@model` is a `ModelClosure <: MeasureBase.AbstractMeasure`,
# models participate in the exact same operations as built-in distributions.

using Tilde
using CairoMakie
using LinearAlgebra: cholesky, Symmetric
using Random: Xoshiro

CairoMakie.activate!(type = "svg")

# ## 1. A Higher-Order Function That Adds Measurement Error to Any Model
#
# Consider the simplest higher-order probabilistic program, [`observe`](@ref):
#
# ```julia
# observe = @model (prior, sensor) begin
#     x ~ prior
#     y ~ sensor(x)
#     return y
# end
# ```
#
# We can apply `observe` to an elementary distribution, to a multi-component
# mixture, or to a mechanistic physical submodel — and in both Gaussian cases
# `MeasureTheory.Symbolic` collapses the return distribution analytically:

m_gaussian = observe(
    prior = Normal(0.0, 1.0),
    sensor = x -> Normal(x, 0.1),
);

prior_mixture = mixture([0.35, 0.65], [Normal(-2.0, 0.4), Normal(2.0, 0.4)])
m_mixture = observe(
    prior = prior_mixture,
    sensor = x -> Normal(x, 0.1),
);

ballistic_height = @model (v0, g, t) begin
    v ~ Normal(v0, 0.5)
    return v * t - 0.5 * g * t^2
end

m_physical = observe(
    prior = ballistic_height(12.0, 9.81, 1.0),
    sensor = h -> Normal(h, 0.2),
);

(
    gaussian_return = return_measure(m_gaussian),
    mixture_draw = predict(Xoshiro(1), m_mixture),
    physical_return = return_measure(m_physical),
)

# Because `observe(...)` is itself a measure, we can **apply `observe` to itself**:

m_nested = observe(
    prior = observe(
        prior = Normal(0.0, 1.0),
        sensor = x -> Normal(x, 0.1),
    ),
    sensor = x -> Normal(x, 0.2),
);

# `MeasureTheory.Symbolic` discovers that the collapsed return-value distribution
# is simply $\mathcal{N}(0, \sqrt{1 + 0.1^2 + 0.2^2})$ — never materializing either
# intermediate latent variable when sampling the final observation:

final_law = return_measure(m_nested)
(
    discovered = final_law,
    analytic_sigma = sqrt(1.0 + 0.1^2 + 0.2^2),
)

# Yet `m_nested` retains its full internal trace structure when we ask trace-level
# or conditional questions:
#
# - the joint distribution of the first sensor reading `(:x, :y)` and final reading `:y`,
# - the posterior over the original latent `(:x, :x)` given `y = 0.85`,
# - the posterior over the intermediate sensor reading `(:x, :y)` given `y = 0.85`:

joint_readings = joint_marginal(m_nested, (:x, :y), :y)
post_nested = m_nested | (y = 0.85,)

(
    joint_mean = MeasureBase.paramsof(joint_readings).μ,
    joint_cov = Matrix(MeasureBase.paramsof(joint_readings).Σ),
    posterior_original_latent = marginal_posterior(post_nested, (:x, :x)),
    posterior_first_sensor = marginal_posterior(post_nested, (:x, :y)),
    exact_log_evidence = log_evidence(post_nested),
)

# ## 2. Distribution Decorators and Mixed Measure Spaces
#
# In software engineering, decorators wrap functions with cross-cutting behavior.
# Tilde provides curried distribution decorators — [`contaminate`](@ref),
# [`zero_inflate`](@ref), [`round_to`](@ref), [`censor`](@ref), [`truncated`](@ref),
# [`missing_at_random`](@ref), [`add_noise`](@ref), and [`quantize`](@ref) — that
# wrap *any* measure or `@model`:

robustnormal(μ, σ) = contaminate(Normal(μ, σ), Normal(μ, 10 * σ), 0.05)

(
    robust_logd_at_0 = logdensityof(robustnormal(0.0, 1.0), 0.0),
    contaminated_poisson_draw = rand(Xoshiro(2), contaminate(Poisson(3.0), Poisson(300.0), 0.1)),
)

# Composing decorators via Julia's `|>` pipe builds realistic instrument models
# whose output space simultaneously combines quantized grid values, point-mass
# atoms at censoring limits `0.0` and `100.0`, heavy-tailed outlier contamination,
# and `missing` dropouts — supporting **both** generative sampling (`rand`) and
# exact probability/density evaluation (`logdensityof`) across all regimes:

sensor =
    Normal(50.0, 25.0) |>
    contaminate(Normal(50.0, 160.0), 0.08) |>
    round_to(0.1) |>
    censor(0.0, 100.0) |>
    missing_at_random(0.05)

draws = rand(Xoshiro(7), sensor, 2000)
non_missing = Float64[x for x in draws if !ismissing(x)]

(
    first_six_draws = draws[1:6],
    logp_missing = logdensityof(sensor, missing),
    logp_interior_50 = logdensityof(sensor, 50.0),
    logp_ceiling_atom_100 = logdensityof(sensor, 100.0),
    logp_off_grid_50_03 = logdensityof(sensor, 50.03),
)

# ### Non-Commutativity and Censoring vs Truncation
#
# Measure decorators are genuine mathematical operators, so order of composition
# matters. Rounding to integers before censoring to `[0, 10]` differs from censoring
# to `[0.6, 9.4]` before rounding (consider an input at `0.45`):

(
    round_then_censor_at_0_45 = rand(censor(round_to(Dirac(0.45), 1), 0, 10)),
    censor_then_round_at_0_45 = rand(round_to(censor(Dirac(0.45), 0.6, 9.4), 1)),
)

# Even more importantly, [`censor`](@ref) and [`truncated`](@ref) arise from two
# distinct measure-theoretic constructions:
#
# - **Censoring** (`censor(μ, a, b)`) is the **pushforward** $(\operatorname{clamp}_{[a,b]})_* \mu$,
#   sweeping tail probability into Dirac atoms at `a` and `b`.
# - **Truncation** (`truncated(μ, a, b) = normalize(truncate(μ, a .. b))`) is
#   **restriction** to `[a, b]` followed by **renormalization**, creating zero atoms
#   at the boundary and scaling interior density by $1 / \mu([a, b])$:

μ_base = Normal(0.0, 1.0)
μ_cens = censor(μ_base, -1.0, 1.0)
μ_trun = truncated(μ_base, -1.0, 1.0)

(
    censor_atom_mass_at_1 = exp(logdensityof(μ_cens, 1.0)),
    truncated_boundary_hits = count(x -> abs(x) == 1.0, rand(Xoshiro(3), μ_trun^4000)),
    base_logd_at_0 = logdensityof(μ_base, 0.0),
    truncated_logd_at_0 = logdensityof(μ_trun, 0.0),
)

# Plotting the structural distinction between pushforward censoring (interior
# density plus boundary point-mass atoms) and normalized-restriction truncation,
# alongside draws from our 5-stage `sensor` decorator pipeline:

let
    fig = Figure(size = (880, 350), figure_padding = 16)

    ax1 = Axis(
        fig[1, 1];
        title = "Censoring (pushforward) vs Truncation (restriction)",
        titlesize = 13,
        xlabel = "x",
        ylabel = "density / boundary atom mass",
    )
    ylims!(ax1, -0.02, 0.78)
    xg = range(-2.6, 2.6; length = 300)
    xi = range(-1.0, 1.0; length = 200)
    lines!(ax1, xg, [exp(logdensityof(μ_base, x)) for x in xg]; linestyle = :dash, linewidth = 2, label = "Base Normal(0, 1)")
    lines!(ax1, xi, [exp(logdensityof(μ_trun, x)) for x in xi]; linewidth = 2.5, label = "truncated(-1, 1) density")
    lines!(ax1, xi, [exp(logdensityof(μ_base, x)) for x in xi]; linewidth = 2.5, label = "censor(-1, 1) interior")
    tail_mass = exp(logdensityof(μ_cens, 1.0))
    stem!(ax1, [-1.0, 1.0], [tail_mass, tail_mass]; stemwidth = 3, trunkwidth = 0, markersize = 10, label = "censor atoms at ±1")
    axislegend(ax1; position = :rt, labelsize = 10)

    ax2 = Axis(
        fig[1, 2];
        title = "5-Stage Sensor Pipeline (5% missing, atoms at 0 & 100)",
        titlesize = 13,
        xlabel = "sensor reading",
        ylabel = "count (2,000 draws)",
    )
    hist!(ax2, non_missing; bins = 40)

    fig
end

# ## 3. Separation of Concerns: Generic Errors-in-Variables
#
# Suppose you have written an ordinary regression model assuming clean covariates `x`:

regression = @model (x, α, β, σ) begin
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end

# Later you learn the predictor measurements `xobs` carry instrument noise. Rather
# than rewriting `regression`, [`errors_in_variables`](@ref) wraps *any* response
# model (linear regression, GLM, mechanistic ODE, Gaussian process) independently
# of the measurement model:

eiv = errors_in_variables(
    xprior = Normal(0.0, 1.5)^6,
    measurement = x -> For(x) do xi
        Normal(xi, 0.25)
    end,
    response = x -> regression(x = x, α = 1.0, β = 2.0, σ = 0.3),
);

sim_eiv = predict(Xoshiro(9), eiv)
post_eiv = eiv | (xobs = sim_eiv.xobs, y = sim_eiv.y)
logdensityof(post_eiv, (x = sim_eiv.xobs,))

# ## 4. Erasing the Boundary Between Parameters and Hyperparameters
#
# Notice that `regression` above never decided whether `(α, β, σ)` were fixed
# constants or random variables. Supplying numbers gives a fixed-parameter model;
# lifting `regression` with [`parameterize`](@ref) splices any parameter measure
# directly into `regression` while preserving its observation sites:

indep_prior = @model begin
    α ~ Normal(0.0, 2.0)
    β ~ Normal(0.0, 2.0)
    σ ~ Exponential(1.0)
    return (; α, β, σ)
end;

bayesian_regression = parameterize(regression, indep_prior)

# The parameter prior can itself be parameterized by a hyperprior, or induce
# correlations across parameters via `MvNormal`:

param_family = @model (μ_0, τ_0) begin
    α ~ Normal(μ_0, τ_0)
    β ~ Normal(μ_0, τ_0)
    σ ~ Exponential(1.0)
    return (; α, β, σ)
end;

hyperprior = @model begin
    μ_0 ~ Normal(0.0, 1.0)
    τ_0 ~ Exponential(1.0)
    return (; μ_0, τ_0)
end;

hierarchical_regression = parameterize(regression, parameterize(param_family, hyperprior));

Σ_ab = cholesky(Symmetric([1.0 0.75; 0.75 1.0]))
correlated_prior = @model Σ begin
    ab ~ MvNormal(μ = [0.0, 0.0], Σ = Σ)
    σ ~ Exponential(1.0)
    return (; α = ab[1], β = ab[2], σ)
end;

correlated_regression = parameterize(regression, correlated_prior(Σ_ab));

# Finally, if we pass a point-mass `Dirac` measure for the parameters, the
# entire hierarchy collapses symbolically back to the fixed-parameter model via
# the `Dirac` measure laws:

point_prior = Dirac((α = 1.0, β = 2.0, σ = 0.5))
collapsed_fixed = parameterize(regression, point_prior);

xs = [-1.0, 0.0, 1.0, 2.0]
ys = [0.9, 1.1, 2.8, 5.1]

(
    hierarchical_sample = round.(predict(Xoshiro(4), hierarchical_regression(xs)); digits = 2),
    correlated_sample = round.(predict(Xoshiro(5), correlated_regression(xs)); digits = 2),
    collapsed_logd = logdensityof(return_measure(collapsed_fixed(xs)), ys),
    direct_fixed_logd = logdensityof(return_measure(regression(xs, 1.0, 2.0, 0.5)), ys),
)
