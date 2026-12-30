# # Models Returning Functions and Probability Measures
#
# Closure under composition becomes genuinely distinctive when models return
# **callable functions** or **probability measures** as ordinary first-class values.

using Tilde
using CairoMakie #hide
using ForwardDiff
using Random: Xoshiro
using Statistics: mean, std

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Distributions Over Functions & Agnostic Observation Models
#
# Instead of hard-coding design matrices into a regression API, a `@model` can
# return a **callable function** directly — and an observation model
# `noisy_observations` can consume *any* measure over functions without changing
# a single line:

random_line = @model begin
    α ~ Normal(0.0, 2.0)
    β ~ Normal(0.0, 2.0)
    return x -> α + β * x
end;

random_quadratic = @model begin
    a ~ Normal(0.0, 1.0)
    b ~ Normal(0.0, 1.0)
    c ~ Normal(0.0, 1.2)
    return x -> a + b * x + c * x^2
end;

random_fourier_series = @model begin
    a1 ~ Normal(0.0, 0.7)
    b1 ~ Normal(0.0, 0.7)
    a2 ~ Normal(0.0, 0.35)
    b2 ~ Normal(0.0, 0.35)
    return x -> a1 * cos(2π * x) + b1 * sin(2π * x) + a2 * cos(4π * x) + b2 * sin(4π * x)
end;

noisy_observations = @model (functions, x, σ) begin
    f ~ functions
    y ~ For(x) do xi
        Normal(f(xi), σ)
    end
    return y
end;

# Sampling callable functions directly from all three function priors shows what
# `noisy_observations` sees when we swap its `functions` argument:

let #hide
    fig = Figure(size = (900, 290), figure_padding = 14) #hide
    xg = range(-1.5, 1.5; length = 160) #hide
    priors = [ #hide
        ("random_line()", random_line(), :steelblue), #hide
        ("random_quadratic()", random_quadratic(), :teal), #hide
        ("random_fourier_series()", random_fourier_series(), :darkorange), #hide
    ] #hide
    for (col, (ttl, m_fn, clr)) in enumerate(priors) #hide
        ax = Axis(fig[1, col]; title = ttl, titlesize = 12.5, xlabel = "x", ylabel = col == 1 ? "f(x)" : "", limits = ((-1.5, 1.5), (-4.2, 4.2))) #hide
        for f in rand(Xoshiro(10 + col), return_measure(m_fn), 25) #hide
            lines!(ax, xg, [f(x) for x in xg]; color = (clr, 0.34), linewidth = 1.4) #hide
        end #hide
    end #hide
    fig #hide
end #hide

# ### Conditioning to Obtain a Posterior Over Functions
#
# Conditioning `noisy_observations` on data `y_data` and calling [`marginal`](@ref)`(post, :f)`
# produces a **posterior measure over functions** — which can immediately be
# passed back into `noisy_observations` at new inputs `new_x`:

x_grid = collect(range(-1.5, 1.5; length = 25))
y_data = 1.4 .- 0.8 .* x_grid .+ 0.06 .* randn(Xoshiro(10), length(x_grid))

posterior_functions = marginal(
    noisy_observations(functions = random_line(), x = x_grid, σ = 0.06) | (y = y_data,),
    :f,
)

new_x  = [2.0, 2.3, 3.0]
future = noisy_observations(functions = posterior_functions, x = new_x, σ = 0.1)

f_post = rand(Xoshiro(42), posterior_functions)
(sampled_f_at_2_3 = round(f_post(2.3); digits = 3), truth_at_2_3 = 1.4 - 0.8 * 2.3)

# Plotting prior function draws alongside `posterior_functions` and future
# $\pm 2\,\text{sd}$ forecasts:

let #hide
    fig = Figure(size = (880, 380), figure_padding = 14) #hide
    xs_plot = range(-2.0, 3.3; length = 120) #hide
    ax1 = Axis(fig[1, 1]; title = "Prior Function Draws: random_line()", titlesize = 13, xlabel = "x", ylabel = "f(x)", limits = ((-2.0, 3.3), (-5.0, 5.0))) #hide
    for (k, f) in enumerate(rand(Xoshiro(11), return_measure(random_line()), 50)) #hide
        lines!(ax1, xs_plot, [f(x) for x in xs_plot]; color = (:steelblue, 0.25), linewidth = 1.2, label = k == 1 ? "50 prior f draws" : nothing) #hide
    end #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9)) #hide
    ax2 = Axis(fig[1, 2]; title = "Posterior Functions & Future Forecast (±2 sd)", titlesize = 13, xlabel = "x", ylabel = "f(x)", limits = ((-2.0, 3.3), (-2.2, 3.5))) #hide
    for (k, f) in enumerate(rand(Xoshiro(12), posterior_functions, 50)) #hide
        lines!(ax2, xs_plot, [f(x) for x in xs_plot]; color = (:darkorange, 0.28), linewidth = 1.3, label = k == 1 ? "Posterior f" : nothing) #hide
    end #hide
    scatter!(ax2, x_grid, y_data; color = :black, markersize = 6, label = "Observed y") #hide
    fut_draws = [predict(Xoshiro(100 + k), future) for k in 1:200] #hide
    fut_mean = [mean(d[j] for d in fut_draws) for j in eachindex(new_x)] #hide
    fut_2sd  = [2.0 * std(d[j] for d in fut_draws) for j in eachindex(new_x)] #hide
    errorbars!(ax2, new_x, fut_mean, fut_2sd; color = :crimson, whiskerwidth = 8, linewidth = 1.8) #hide
    scatter!(ax2, new_x, fut_mean; color = :crimson, marker = :diamond, markersize = 10, label = "Forecast (±2 sd)") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (14, 9), colgap = 10) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Algebraic Composition of Random Functions
#
# Functional combinators — [`add_functions`](@ref), [`multiply_functions`](@ref),
# [`compose_functions`](@ref), [`shift_functions`](@ref), [`scale_functions`](@ref),
# and [`differentiate_functions`](@ref) — compose random functions directly.
# Adding a linear trend and Fourier seasonality stays affine-Gaussian (admitting
# exact closed-form `marginal(post, :f)`), while multiplying or differentiating
# random functions remains seamlessly executable:
#
# > *A mathematical optimization should increase the set of efficiently executable
# > models, not restrict the set of expressible models.*

signal   = add_functions(random_line(), random_fourier_series())
ts_times = collect(range(0.0, 2.0; length = 40))
ts_obs   = sin.(2π .* ts_times) .+ 0.5 .* ts_times

ts_post_fns = marginal(
    noisy_observations(functions = signal, x = ts_times, σ = 0.1) | (y = ts_obs,),
    :f,
)

non_gaussian_product = multiply_functions(random_line(), random_quadratic())
deriv_quadratic = differentiate_functions(random_quadratic(); diff_op = ForwardDiff.derivative);

let #hide
    fig = Figure(size = (880, 390), figure_padding = 14) #hide
    tg = range(0.0, 2.0; length = 200) #hide
    ax1 = Axis(fig[1, 1]; title = "Additive Posterior: add_functions(trend, season)", titlesize = 13, xlabel = "t", ylabel = "signal(t)") #hide
    for (k, f) in enumerate(rand(Xoshiro(21), ts_post_fns, 40)) #hide
        lines!(ax1, tg, [f(t) for t in tg]; color = (:teal, 0.24), linewidth = 1.3, label = k == 1 ? "Posterior draws" : nothing) #hide
    end #hide
    lines!(ax1, tg, sin.(2π .* tg) .+ 0.5 .* tg; color = :black, linestyle = :dash, linewidth = 2, label = "True signal") #hide
    scatter!(ax1, ts_times, ts_obs; color = :black, markersize = 6, label = "Observations") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (14, 9), colgap = 10) #hide
    xg = range(-1.4, 1.4; length = 160) #hide
    ax2 = Axis(fig[1, 2]; title = "Non-Gaussian Product f(x)·g(x) & Derivative g'(x)", titlesize = 13, xlabel = "x", ylabel = "Value", limits = ((-1.4, 1.4), (-5.5, 5.5))) #hide
    for k in 1:14 #hide
        fp = predict(Xoshiro(50 + k), non_gaussian_product) #hide
        lines!(ax2, xg, [fp(x) for x in xg]; color = (:steelblue, 0.35), linewidth = 1.4, label = k == 1 ? "multiply_functions draws" : nothing) #hide
    end #hide
    for k in 1:10 #hide
        fd = predict(Xoshiro(70 + k), deriv_quadratic) #hide
        lines!(ax2, xg, [fd(x) for x in xg]; color = (:crimson, 0.40), linestyle = :dash, linewidth = 1.4, label = k == 1 ? "differentiate_functions draws" : nothing) #hide
    end #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (14, 9), rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Models Returning Probability Measures & Sharing vs Resampling
#
# A `@model` can return an entire probability distribution — a random `Bernoulli`
# coin, a random `Normal`, or a random $K$-component `mixture`:

random_coin = @model (a, b) begin
    p ~ Beta(a, b)
    return Bernoulli(p)
end;

random_mixture = @model K begin
    w ~ Dirichlet(ones(K))
    μs ~ Normal(0.0, 2.5)^K
    return mixture(w, [Normal(μs[k], 0.45) for k in 1:K])
end;

# Scope now distinguishes **sharing** one sampled measure across $n$ draws
# (`shared_heads`, collapsing to `BetaBinomial`) from **resampling** a fresh
# measure per draw (`fresh_heads`, collapsing to `Binomial`):
#
# $$\int \mu^{\otimes n}\,\Pi(d\mu) \quad\neq\quad \left(\int \mu\,\Pi(d\mu)\right)^{\otimes n}$$

shared_heads = @model (population, n) begin
    μ ~ population
    x ~ μ^n
    return sum(x)
end;

single_flip = @model population begin
    μ ~ population
    z ~ μ
    return z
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

# Plotting random mixture densities sampled from `random_mixture(3)` alongside
# the exact `BetaBinomial` vs `Binomial` total-heads distributions:

let #hide
    fig = Figure(size = (880, 395), figure_padding = 15) #hide
    xg = range(-5.5, 5.5; length = 260) #hide
    ax1 = Axis( #hide
        fig[1, 1]; #hide
        title = "6 Random Measures Drawn from random_mixture(3)", #hide
        titlesize = 13, #hide
        xlabel = "x", #hide
        ylabel = "Density of sampled measure μ(x)", #hide
    ) #hide
    palette = [:steelblue, :darkorange, :teal, :crimson, :purple, :goldenrod] #hide
    for (k, clr) in enumerate(palette) #hide
        μ_draw = predict(Xoshiro(80 + k), random_mixture(3)) #hide
        lines!(ax1, xg, [exp(logdensityof(μ_draw, x)) for x in xg]; color = (clr, 0.82), linewidth = 2.0, label = "Draw $k") #hide
    end #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (14, 9), colgap = 12, rowgap = 3) #hide
    ks = collect(0:n_flips) #hide
    p_shared = [exp(logdensityof(law_shared, k)) for k in ks] #hide
    p_fresh  = [exp(logdensityof(law_fresh, k)) for k in ks] #hide
    ax2 = Axis( #hide
        fig[1, 2]; #hide
        title = "Sharing vs Resampling: BetaBinomial vs Binomial", #hide
        titlesize = 13, #hide
        xlabel = "Total heads k out of 12 flips", #hide
        ylabel = "Exact P(∑ Xᵢ = k)", #hide
        xticks = 0:2:12, #hide
    ) #hide
    barplot!(ax2, ks .- 0.18, p_shared; width = 0.34, color = :steelblue, label = "shared: BetaBinomial(12, 2, 3)") #hide
    barplot!(ax2, ks .+ 0.18, p_fresh;  width = 0.34, color = :darkorange, label = "fresh: Binomial(12, 0.4)") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (14, 9), rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 4. Multilevel Hierarchy via Repeated `exchangeable`
#
# Because [`exchangeable`](@ref)`(population, n)` accepts any measure over measures,
# applying it repeatedly constructs 3-level hierarchical populations (students
# nested within schools nested within districts) without any special multilevel DSL:

school_population = @model μ_district begin
    μ_school ~ Normal(μ_district, 0.65)
    return Normal(μ_school, 0.25)
end;

district_population = @model begin
    μ_district ~ Normal(0.0, 2.2)
    return return_measure(exchangeable(school_population(μ_district), 5))
end;

districts_3lvl = @model begin
    d1 ~ exchangeable(school_population(-2.4), 5)
    d2 ~ exchangeable(school_population( 0.2), 5)
    d3 ~ exchangeable(school_population( 2.6), 5)
    return [d1, d2, d3]
end;

sample_districts = predict(Xoshiro(12), exchangeable(district_population(), 3))
round.([mean(d) for d in sample_districts]; digits = 2)

# Drawing 12 students per school across 5 schools in each of 3 districts makes
# the nested variance components immediately visible:

let #hide
    fig = Figure(size = (780, 365), figure_padding = 15) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "3-Level Exchangeable Hierarchy: Districts → Schools → Students", #hide
        titlesize = 13, #hide
        xlabel = "School index (grouped by District)", #hide
        ylabel = "Simulated student outcome", #hide
        xticks = (1:15, ["D$(cld(s, 5))·S$(mod1(s, 5))" for s in 1:15]), #hide
        xticklabelrotation = π / 5, #hide
    ) #hide
    clrs = [:steelblue, :teal, :darkorange] #hide
    d_means = [-2.3, 0.1, 2.5] #hide
    for d in 1:3 #hide
        sch_measures = [predict(Xoshiro(200 + 10 * d + s), school_population(d_means[d])) for s in 1:5] #hide
        for s in 1:5 #hide
            idx = 5 * (d - 1) + s #hide
            pts = rand(Xoshiro(300 + idx), sch_measures[s]^12) #hide
            scatter!(ax, fill(idx, 12) .+ 0.12 .* randn(Xoshiro(idx), 12), pts; color = (clrs[d], 0.65), markersize = 7, label = s == 1 ? "District $d" : nothing) #hide
            scatter!(ax, [idx], [mean(pts)]; color = clrs[d], marker = :hline, markersize = 16) #hide
        end #hide
    end #hide
    vlines!(ax, [5.5, 10.5]; color = (:black, 0.3), linestyle = :dash) #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 10, tellwidth = false, patchsize = (16, 9), colgap = 16) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
