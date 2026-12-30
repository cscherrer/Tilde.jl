# # Models Returning Functions and Probability Measures
#
# Closure under composition becomes genuinely distinctive when models return
# **callable functions** or **probability measures** as ordinary first-class values.

using Tilde
using CairoMakie
using ForwardDiff
using Random: Xoshiro
using Statistics: mean, std

CairoMakie.activate!(type = "svg")

# ## 1. Distributions Over Functions
#
# Instead of hard-coding design matrices and parameter vectors into a regression
# API, we can define a model whose return value *is* a function — represented
# mathematically as a pushforward from a finite parameter record into closures:

random_line = @model begin
    α ~ Normal(0.0, 2.0)
    β ~ Normal(0.0, 2.0)
    return x -> α + β * x
end

f_sample = rand(Xoshiro(1), return_measure(random_line()))
(f_sample(1.0), f_sample(2.0), f_sample(3.0))

# Now write an observation model that knows nothing at all about linear regression:

noisy_observations = @model (functions, x, σ) begin
    f ~ functions
    y ~ For(x) do xi
        Normal(f(xi), σ)
    end
    return y
end

# We can swap out the function prior — quadratic polynomials, truncated Fourier
# series, splines, or Gaussian processes — and `noisy_observations` never changes:

random_quadratic = @model begin
    a ~ Normal(0.0, 1.0)
    b ~ Normal(0.0, 1.0)
    c ~ Normal(0.0, 1.0)
    return x -> a + b * x + c * x^2
end;

random_fourier_series = @model begin
    a1 ~ Normal(0.0, 0.6)
    b1 ~ Normal(0.0, 0.6)
    a2 ~ Normal(0.0, 0.3)
    b2 ~ Normal(0.0, 0.3)
    return x -> a1 * cos(2π * x) + b1 * sin(2π * x) + a2 * cos(4π * x) + b2 * sin(4π * x)
end;

x_grid = collect(range(-1.5, 1.5; length = 25))
(
    line_obs = length(predict(Xoshiro(2), noisy_observations(random_line(), x_grid, 0.2))),
    quad_obs = length(predict(Xoshiro(2), noisy_observations(random_quadratic(), x_grid, 0.2))),
    fourier_obs = length(predict(Xoshiro(2), noisy_observations(random_fourier_series(), x_grid, 0.2))),
)

# ### Conditioning to Obtain a Posterior Over Functions
#
# When we condition `noisy_observations` on data `y_data`, [`posterior_return`](@ref)
# derives the exact conjugate posterior over the underlying basis parameters and
# pushes it forward into a **posterior measure over functions**:

y_data = 1.4 .- 0.8 .* x_grid .+ 0.06 .* randn(Xoshiro(10), length(x_grid));

posterior_functions = posterior_return(
    noisy_observations(functions = random_line(), x = x_grid, σ = 0.06) | (y = y_data,),
    :f,
)

f_post = rand(Xoshiro(42), posterior_functions)
(
    sampled_posterior_f_at_2_3 = f_post(2.3),
    ground_truth_at_2_3 = 1.4 - 0.8 * 2.3,
)

# Because `posterior_functions` is an ordinary `AbstractMeasure` over functions,
# we can feed it straight back into `noisy_observations` at new locations `new_x`
# with a different sensor noise `σ = 0.1`:

new_x = [2.0, 2.3, 3.0]
future = noisy_observations(
    functions = posterior_functions,
    x = new_x,
    σ = 0.1,
);

(
    future_forecast = round.(predict(Xoshiro(99), future); digits = 3),
    true_noiseless = round.(1.4 .- 0.8 .* new_x; digits = 3),
)

# Plotting draws from `return_measure(random_line())` alongside draws from
# `posterior_functions` and $\pm 2\,\text{sd}$ predictive intervals from `future`
# shows closure under conditioning over function space:

let
    fig = Figure(size = (880, 340), figure_padding = 14)
    xs_plot = range(-2.0, 3.3; length = 120)

    ax1 = Axis(fig[1, 1]; title = "Prior draws: rand(return_measure(random_line()), 50)", titlesize = 13, xlabel = "x", ylabel = "f(x)", limits = ((-2.0, 3.3), (-5.0, 5.0)))
    for f in rand(Xoshiro(11), return_measure(random_line()), 50)
        lines!(ax1, xs_plot, [f(x) for x in xs_plot]; color = (:steelblue, 0.25), linewidth = 1.2)
    end

    ax2 = Axis(fig[1, 2]; title = "Posterior functions & future forecast (±2 sd)", titlesize = 13, xlabel = "x", ylabel = "f(x)", limits = ((-2.0, 3.3), (-2.2, 3.5)))
    for f in rand(Xoshiro(12), posterior_functions, 50)
        lines!(ax2, xs_plot, [f(x) for x in xs_plot]; color = (:darkorange, 0.25), linewidth = 1.2)
    end
    scatter!(ax2, x_grid, y_data; color = :black, markersize = 6, label = "Observed y")
    fut_draws = [predict(Xoshiro(100 + k), future) for k in 1:200]
    fut_mean = [mean(d[j] for d in fut_draws) for j in eachindex(new_x)]
    fut_2sd  = [2.0 * std(d[j] for d in fut_draws) for j in eachindex(new_x)]
    errorbars!(ax2, new_x, fut_mean, fut_2sd; color = :crimson, whiskerwidth = 8, linewidth = 1.8)
    scatter!(ax2, new_x, fut_mean; color = :crimson, marker = :diamond, markersize = 10, label = "Forecast (±2 sd)")
    axislegend(ax2; position = :rt, labelsize = 10)

    fig
end

# ## 2. Algebraic Composition of Random Functions
#
# Once distributions over functions are values, functional combinators —
# [`add_functions`](@ref), [`multiply_functions`](@ref), [`compose_functions`](@ref),
# [`shift_functions`](@ref), [`scale_functions`](@ref), and
# [`differentiate_functions`](@ref) — become probabilistic modeling combinators.
# (Note that `add_functions(F, G)` pushes $(f, g) \sim F \otimes G$ forward to the
# pointwise sum $x \mapsto f(x) + g(x)$, which is distinct from measure
# superposition `F + G`.)

trend = random_line()
season = random_fourier_series()
signal = add_functions(trend, season);

ts_times = collect(range(0.0, 2.0; length = 40));
ts_obs = sin.(2π .* ts_times) .+ 0.5 .* ts_times;

# Because `trend + season` remains affine in its independent Gaussian coefficients,
# `posterior_return` still extracts an exact closed-form Gaussian posterior over the
# combined function space! Multiplying two random functions (`multiply_functions`)
# leaves the conjugate Gaussian family — yet the model remains completely valid and
# executable:
#
# > *A mathematical optimization should increase the set of efficiently executable
# > models, not restrict the set of expressible models.*

ts_post_fns = posterior_return(
    noisy_observations(functions = signal, x = ts_times, σ = 0.1) | (y = ts_obs,),
    :f,
)

non_gaussian_product = multiply_functions(random_line(), random_quadratic());
deriv_quadratic = differentiate_functions(random_quadratic(); diff_op = ForwardDiff.derivative);

(
    fitted_additive_at_0_25 = rand(Xoshiro(7), ts_post_fns)(0.25),
    truth_at_0_25 = sin(2π * 0.25) + 0.5 * 0.25,
    product_obs_draw = round.(predict(Xoshiro(7), noisy_observations(non_gaussian_product, [0.5, 1.0], 0.1)); digits = 3),
    sampled_derivative_at_1 = predict(Xoshiro(7), deriv_quadratic)(1.0),
)

# Plotting posterior draws from the composed `add_functions(trend, season)` prior:

let
    fig = Figure(size = (760, 320))
    ax = Axis(fig[1, 1]; title = "Composed Random Function Posterior: trend + Fourier seasonality", xlabel = "t", ylabel = "signal(t)")
    tg = range(0.0, 2.0; length = 200)
    for f in rand(Xoshiro(21), ts_post_fns, 40)
        lines!(ax, tg, [f(t) for t in tg]; color = (:teal, 0.22), linewidth = 1.3)
    end
    lines!(ax, tg, sin.(2π .* tg) .+ 0.5 .* tg; color = :black, linestyle = :dash, linewidth = 2, label = "True signal")
    scatter!(ax, ts_times, ts_obs; color = :black, markersize = 6, label = "Observations")
    axislegend(ax; position = :lt)
    fig
end

# ## 3. Models Returning Probability Measures
#
# A `@model` can just as easily return a probability measure:

random_coin = @model (a, b) begin
    p ~ Beta(a, b)
    return Bernoulli(p)
end

coin = rand(Xoshiro(4), return_measure(random_coin(2.0, 3.0)))
(coin, [rand(Xoshiro(i), coin) for i in 1:8])

# An experimental protocol [`exchangeable`](@ref)`(population, n)` (`μ ~ population; x ~ μ^n; return x`)
# works identically regardless of how the random distribution was built:

random_normal = @model begin
    μ ~ Normal(0.0, 1.0)
    σ ~ Exponential(1.0)
    return Normal(μ, σ)
end;

random_mixture = @model K begin
    w ~ Dirichlet(ones(K))
    μs ~ Normal(0.0, 3.0)^K
    return mixture(w, [Normal(μs[k], 0.4) for k in 1:K])
end;

(
    coin_trial = predict(Xoshiro(5), exchangeable(random_coin(2.0, 3.0), 6)),
    normal_trial = round.(predict(Xoshiro(5), exchangeable(random_normal(), 4)); digits = 3),
    mixture_trial = round.(predict(Xoshiro(5), exchangeable(random_mixture(3), 4)); digits = 3),
)

# ## 4. Sharing vs Resampling: Two Lines That Mean Very Different Things
#
# Compare drawing *one* random coin and flipping it $n$ times (`shared`) against
# drawing a *fresh* random coin for each of the $n$ flips (`fresh`):

shared = @model (population, n) begin
    μ ~ population
    x ~ μ^n
    return x
end;

single_flip = @model population begin
    μ ~ population
    z ~ μ
    return z
end;

fresh = @model (population, n) begin
    x ~ For(1:n) do i
        single_flip(population)
    end
    return x
end;

# Both programs have the exact same 1D marginal $\mathbb{P}(X_i = 1) = \frac{a}{a+b}$,
# but radically different joint laws:
#
# - In `shared`, $\operatorname{Cov}(X_i, X_j) = \operatorname{Var}(p) = \frac{ab}{(a+b)^2(a+b+1)} > 0$
#   and $\sum_{i=1}^n X_i \sim \operatorname{BetaBinomial}(n, a, b)$.
# - In `fresh`, $\operatorname{Cov}(X_i, X_j) = 0$ and
#   $\sum_{i=1}^n X_i \sim \operatorname{Binomial}\!\left(n, \frac{a}{a+b}\right)$.
#
# Asking `MeasureTheory.Symbolic` for the return distribution of the total heads
# derives both closed-form laws analytically, exposing the Giry-monad non-identity
#
# $$\int \mu^{\otimes n}\,\Pi(d\mu) \quad\neq\quad \left(\int \mu\,\Pi(d\mu)\right)^{\otimes n}:$$

shared_heads = @model (population, n) begin
    μ ~ population
    x ~ μ^n
    return sum(x)
end;

fresh_heads = @model (population, n) begin
    x ~ For(1:n) do i
        single_flip(population)
    end
    return sum(x)
end;

n_flips, a0, b0 = 12, 2.0, 3.0
law_shared = return_measure(shared_heads(random_coin(a0, b0), n_flips))
law_fresh  = return_measure(fresh_heads(random_coin(a0, b0), n_flips))

(law_shared, law_fresh)

# Plotting the two exact probability mass functions side by side makes the
# overdispersion of `shared` (`BetaBinomial`) vs `fresh` (`Binomial`) unmistakable:

let
    ks = collect(0:n_flips)
    p_shared = [exp(logdensityof(law_shared, k)) for k in ks]
    p_fresh  = [exp(logdensityof(law_fresh, k)) for k in ks]

    fig = Figure(size = (760, 340))
    ax = Axis(
        fig[1, 1];
        title = "Sharing vs Resampling: BetaBinomial(12, 2, 3) vs Binomial(12, 0.4)",
        xlabel = "Total heads k out of 12 flips",
        ylabel = "Exact probability mass P(∑ Xᵢ = k)",
        xticks = ks,
    )
    barplot!(ax, ks .- 0.18, p_shared; width = 0.34, color = :steelblue, label = "shared: BetaBinomial(12, 2, 3)")
    barplot!(ax, ks .+ 0.18, p_fresh;  width = 0.34, color = :darkorange, label = "fresh: Binomial(12, 0.4)")
    axislegend(ax; position = :rt)
    fig
end

# ## 5. Multilevel Hierarchy via Repeated `exchangeable`
#
# Because [`exchangeable`](@ref) takes any measure over measures, applying it
# repeatedly builds 3-level hierarchical models (people within schools within
# districts) with **no special multilevel modeling DSL**:

school_population = @model μ_district begin
    μ_school ~ Normal(μ_district, 0.7)
    return Normal(μ_school, 0.3)
end;

district_population = @model begin
    μ_district ~ Normal(0.0, 1.5)
    return return_measure(exchangeable(school_population(μ_district), 8))
end;

districts = exchangeable(district_population(), 3)
sample_districts = predict(Xoshiro(12), districts)
(
    num_districts = length(sample_districts),
    people_per_district = length.(sample_districts),
    district_means = round.([sum(d) / length(d) for d in sample_districts]; digits = 3),
)
