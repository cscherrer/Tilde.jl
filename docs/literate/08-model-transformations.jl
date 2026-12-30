# # Model Transformations as Ordinary Functions
#
# Inheriting one of Soss.jl's signature ideas and pushing it much further through
# `MeasureTheory.Symbolic`, Tilde treats model transformations — refactoring,
# sequential conditioning, decision composition, Bayesian inversion, causal
# interventions, and posterior predictive checks — as ordinary functions returning
# first-class models and measures.

using Tilde
using CairoMakie #hide
using Random: Xoshiro
using Statistics: mean

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Refactoring into `prior` & `predictive` (vs Conditioning)
#
# [`predictive`](@ref) extracts a downstream simulator given selected sites and
# [`prior`](@ref) extracts the minimal upstream parameter submodel, while
# [`compose_models`](@ref) recombines or swaps pieces freely:

full_model = @model x begin
    α ~ Normal(0.0, 2.0)
    β ~ Normal(0.0, 2.0)
    σ ~ Exponential(1.0)
    y ~ For(x) do xi
        Normal(α + β * xi, σ)
    end
    return y
end;

simulator = predictive(full_model, :α, :β, :σ)
parameters_prior = prior(full_model, :α, :β, :σ)
reconstructed = compose_models(parameters_prior, simulator);

(prior_args = arguments(parameters_prior), simulator_args = arguments(simulator))

# Turning `:x` into an argument via `predictive(m, :x)` is **not** the same as
# conditioning `m() | (x = 2.0,)` when `x` depends on an upstream latent `u`:
# conditioning updates $U \mid X = 2 \sim \mathcal{N}(1, \sqrt{0.5})$, shifting
# $Y = X + U + \varepsilon$ upward compared to leaving $U \sim \mathcal{N}(0, 1)$:

upstream_dep = @model begin
    u ~ Normal(0.0, 1.0)
    x ~ Normal(u, 1.0)
    y ~ Normal(x + u, 1.0)
    return y
end;

law_pred = return_measure(predictive(upstream_dep, :x)(2.0))
law_cond = return_measure(upstream_dep() | (x = 2.0,))
(syntactic_predictive = law_pred, bayesian_conditioned = law_cond)

let #hide
    fig = Figure(size = (720, 350), figure_padding = 14) #hide
    yg = range(-2.5, 7.5; length = 260) #hide
    ax = Axis( #hide
        fig[1, 1]; #hide
        title = "Syntactic predictive(m, :x)(2.0) vs Conditioned m() | (x = 2.0)", #hide
        titlesize = 13, #hide
        xlabel = "Output y", #hide
        ylabel = "Exact density", #hide
    ) #hide
    lines!(ax, yg, [exp(logdensityof(law_pred, y)) for y in yg]; color = :darkorange, linestyle = :dash, linewidth = 2.6, label = "predictive(m, :x)(2.0) → N(2, √2)  [u stays N(0,1)]") #hide
    lines!(ax, yg, [exp(logdensityof(law_cond, y)) for y in yg]; color = :steelblue, linewidth = 2.6, label = "m() | (x = 2.0) → N(3, √1.5)  [u updated by x=2]") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Sequential Bayesian Updating as `foldl` and `accumulate`
#
# Because [`bayesian_update`](@ref) maps `(prior, obs) -> posterior` with concrete
# return-type inference, sequential updating is `Base.foldl` and streaming
# posterior trajectories are `Base.accumulate` (never `Vector{Any}`!):

observations_stream = [true, true, false, true, true, true, false, true]
posterior_trajectory = accumulate(
    bayesian_update(Bernoulli),
    observations_stream;
    init = Beta(2.0, 2.0),
)

final_posterior, stream_evidence = normalize_and_mass(
    foldl(bayesian_update(Bernoulli; normalize = false), observations_stream; init = Beta(2.0, 2.0)),
)
(eltype_trajectory = eltype(posterior_trajectory), final_posterior, stream_evidence = round(stream_evidence; digits = 5))

let #hide
    fig = Figure(size = (740, 365), figure_padding = 14) #hide
    ax = Axis(fig[1, 1]; title = "Sequential Bayesian Updating via accumulate(bayesian_update(Bernoulli), data)", titlesize = 13, xlabel = "Coin bias p", ylabel = "Posterior density") #hide
    pg = range(0.005, 0.995; length = 250) #hide
    lines!(ax, pg, [exp(logdensityof(Beta(2.0, 2.0), p)) for p in pg]; linestyle = :dash, color = :gray40, linewidth = 2, label = "Prior Beta(2, 2)") #hide
    for step_idx in (1, 3, 5, 8) #hide
        d_step = posterior_trajectory[step_idx] #hide
        lines!(ax, pg, [exp(logdensityof(d_step, p)) for p in pg]; linewidth = 2.3, label = "t = $step_idx: $d_step") #hide
    end #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 12, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Downstream Decision Optimization Under Posterior Uncertainty
#
# A posterior predictive measure is an ordinary input to downstream decision
# models. Observing `5` conversions out of `20` pilot trials yields an exact
# `BetaBinomial(200, 7, 21)` demand forecast for `n = 200` upcoming visitors,
# which feeds directly into an `inventory` profit model:

conversion_model = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
    return k
end;

demand_history = conversion_model(2.0, 6.0, 20) | (k = 5,)
predictive_demand = predictive(demand_history; n = 200)

inventory = @model (demand, stock) begin
    d ~ demand
    sold = min(stock, d)
    waste = stock - sold
    return 24 * sold - 4 * stock - 1 * waste
end;

profit_60 = return_measure(inventory(demand = predictive_demand, stock = 60))
plugin_demand = Binomial(200, 5 / 20)

opt_bayes  = argmax(s -> expectation(identity, return_measure(inventory(demand = predictive_demand, stock = s))), 0:150)
opt_plugin = argmax(s -> expectation(identity, return_measure(inventory(demand = plugin_demand, stock = s))), 0:150)

(
    predictive_demand,
    loss_prob_at_60 = round(prob_of(<(0), profit_60); digits = 4),
    opt_bayes,
    opt_plugin,
)

# Plotting the full profit distribution at `stock = 60` (highlighting downside
# loss probability) alongside the expected-profit optimization curve shows why
# naive plug-in $\hat{p} = 0.25$ under-stocks by 10 units:

let #hide
    fig = Figure(size = (880, 385), figure_padding = 15) #hide
    ks = collect(0:90) #hide
    p_dem = [exp(logdensityof(predictive_demand, d)) for d in ks] #hide
    prof_k = [24 * min(60, d) - 4 * 60 - (60 - min(60, d)) for d in ks] #hide
    ax1 = Axis(fig[1, 1]; title = "Profit Distribution at Stock = 60 (Loss Tail Highlighted)", titlesize = 12.5, xlabel = "Realized profit (\$)", ylabel = "Probability mass") #hide
    neg = prof_k .< 0 #hide
    barplot!(ax1, prof_k[neg], p_dem[neg]; width = 18.0, color = :crimson, label = "Loss (P < 0)") #hide
    barplot!(ax1, prof_k[.!neg], p_dem[.!neg]; width = 18.0, color = :steelblue, label = "Profitable") #hide
    vlines!(ax1, [expectation(identity, profit_60)]; color = :black, linestyle = :dash, linewidth = 2.0, label = "E[profit] = $(round(Int, expectation(identity, profit_60)))") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    stocks = collect(0:130) #hide
    ep_bayes  = [expectation(identity, return_measure(inventory(demand = predictive_demand, stock = s))) for s in stocks] #hide
    ep_plugin = [expectation(identity, return_measure(inventory(demand = plugin_demand, stock = s))) for s in stocks] #hide
    ax2 = Axis(fig[1, 2]; title = "Expected Profit Optimization: Full Bayes vs Plug-In", titlesize = 12.5, xlabel = "Stock level", ylabel = "Expected profit (\$)") #hide
    lines!(ax2, stocks, ep_bayes; linewidth = 2.6, color = :steelblue, label = "Full Bayes (opt = $opt_bayes)") #hide
    lines!(ax2, stocks, ep_plugin; linewidth = 2.4, linestyle = :dash, color = :darkorange, label = "Plug-in p̂ = 0.25 (opt = $opt_plugin)") #hide
    vlines!(ax2, [opt_bayes]; color = :steelblue, linestyle = :dot, linewidth = 2) #hide
    vlines!(ax2, [opt_plugin]; color = :darkorange, linestyle = :dot, linewidth = 2) #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 4. Bayesian Channel Inversion as Reversing a Chained Computation
#
# For chained stochastic channels $X \xrightarrow{K} Y \xrightarrow{L} Z$ under
# prior $\mu$, chaining forward then inverting $(K L)^\dagger_\mu$ agrees
# identically with inverting each stage relative to its forward marginal and
# chaining in reverse $L^\dagger_{\mu K} K^\dagger_\mu$:

source = Normal(1.0, 1.5)
K_channel = @model x begin
    y ~ Normal(x, 0.4)
    return y
end;
L_channel = @model y begin
    z ~ Normal(y, 0.7)
    return z
end;

rev_direct   = invert(chain_kernels(K_channel, L_channel), source)
rev_factored = chain_kernels(invert(L_channel, push_kernel(source, K_channel)), invert(K_channel, source))
rev_shifted  = invert(chain_kernels(K_channel, L_channel), Normal(-2.0, 0.6))

(direct_at_2_4 = rev_direct(2.4), factored_at_2_4 = rev_factored(2.4))

let #hide
    fig = Figure(size = (740, 360), figure_padding = 14) #hide
    xg = range(-4.0, 5.0; length = 280) #hide
    ax = Axis(fig[1, 1]; title = "Bayesian Channel Inversion at z = 2.4: (KL)†_μ = L†_{μK} K†_μ", titlesize = 13, xlabel = "Source state x", ylabel = "Density") #hide
    lines!(ax, xg, [exp(logdensityof(source, x)) for x in xg]; color = (:gray40, 0.7), linestyle = :dot, linewidth = 2.0, label = "Prior μ = Normal(1.0, 1.5)") #hide
    lines!(ax, xg, [exp(logdensityof(rev_direct(2.4), x)) for x in xg]; color = :steelblue, linewidth = 3.2, label = "Direct inverse (KL)†_μ(2.4)") #hide
    lines!(ax, xg, [exp(logdensityof(rev_factored(2.4), x)) for x in xg]; color = :darkorange, linestyle = :dash, linewidth = 2.2, label = "Factored reverse (L†_{μK} K†_μ)(2.4)") #hide
    lines!(ax, xg, [exp(logdensityof(rev_shifted(2.4), x)) for x in xg]; color = :teal, linewidth = 2.2, label = "Shifted prior N(-2, 0.6)") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 14, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 5. Causal Interventions vs Observational Conditioning
#
# In a confounded graph $U \to X$, $(U, X) \to Y$, conditioning on $X = 2$
# updates the confounder $U$, whereas [`intervene`](@ref)`(causal_m; x = 2.0)`
# severs $U \to X$ (or replaces $X$'s mechanism with a stochastic policy!).
# Moreover, two programs `prog_x_causes_y` and `prog_y_causes_x` with the **exact
# same observational joint law** respond differently to `intervene(...; x = 2.0)`:

causal_m = @model begin
    u ~ Normal(0.0, 1.0)
    x ~ Normal(u, 1.0)
    y ~ Normal(2 * x + u, 1.0)
    return y
end;

policy = @model u begin
    a ~ Normal(-0.5 * u, 0.5)
    return a
end;

prog_x_causes_y = @model begin
    x ~ Normal(0.0, 1.0)
    y ~ Normal(x, 1.0)
    return y
end;

prog_y_causes_x = @model begin
    y ~ Normal(0.0, sqrt(2.0))
    x ~ Normal(0.5 * y, sqrt(0.5))
    return y
end;

(
    Y_given_X2 = return_measure(causal_m() | (x = 2.0,)),
    Y_do_X2    = return_measure(intervene(causal_m; x = 2.0)()),
    do_x2_x_to_y = return_measure(intervene(prog_x_causes_y; x = 2.0)()),
    do_x2_y_to_x = return_measure(intervene(prog_y_causes_x; x = 2.0)()),
)

let #hide
    fig = Figure(size = (880, 390), figure_padding = 15) #hide
    yg = range(-3.8, 9.2; length = 280) #hide
    ax1 = Axis(fig[1, 1]; title = "Conditioning X = 2 vs Intervening do(X = 2)", titlesize = 12.5, xlabel = "y", ylabel = "Density") #hide
    d_cond = return_measure(causal_m() | (x = 2.0,)) #hide
    d_do   = return_measure(intervene(causal_m; x = 2.0)()) #hide
    d_pol  = return_measure(intervene(causal_m; x = policy)()) #hide
    lines!(ax1, yg, [exp(logdensityof(d_cond, y)) for y in yg]; color = :steelblue, linewidth = 2.5, label = "Y | X = 2 ~ N(5, √1.5)") #hide
    lines!(ax1, yg, [exp(logdensityof(d_do, y)) for y in yg]; color = :darkorange, linewidth = 2.5, label = "Y | do(X = 2) ~ N(4, √2)") #hide
    lines!(ax1, yg, [exp(logdensityof(d_pol, y)) for y in yg]; color = :teal, linestyle = :dash, linewidth = 2.2, label = "Y | do(X ~ policy(U))") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    yg2 = range(-4.2, 5.5; length = 260) #hide
    ax2 = Axis(fig[1, 2]; title = "Same Observational Law, Different do(X = 2)", titlesize = 12.5, xlabel = "y", ylabel = "Density under do(X = 2)") #hide
    d_p1 = return_measure(intervene(prog_x_causes_y; x = 2.0)()) #hide
    d_p2 = return_measure(intervene(prog_y_causes_x; x = 2.0)()) #hide
    lines!(ax2, yg2, [exp(logdensityof(d_p1, y)) for y in yg2]; color = :steelblue, linewidth = 2.5, label = "X → Y under do(X=2): N(2, 1)") #hide
    lines!(ax2, yg2, [exp(logdensityof(d_p2, y)) for y in yg2]; color = :crimson, linestyle = :dash, linewidth = 2.5, label = "Y → X under do(X=2): N(0, √2)") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 6. Posterior Predictive Checks (`y_rep`) and Closing Box's Loop
#
# When [`predictive`](@ref) exposes excess zeros in a plain Poisson
# model ($p \approx 0$ on zero fraction and realized Gelman–Meng–Stern $\chi^2(y, \theta)$),
# decorating the likelihood with [`zero_inflate`](@ref) closes Box's loop cleanly:

y_counts = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 2, 5, 3, 4, 3, 5, 2, 4, 0, 0, 4, 3]
zero_fraction(y) = count(==(0), y) / length(y)

plain_poisson = @model n begin
    logλ ~ Normal(0.5, 1.0)
    y ~ Poisson(exp(logλ))^n
    return y
end;

zi_poisson = @model n begin
    logλ ~ Normal(0.5, 1.0)
    p0 ~ Beta(2.0, 2.0)
    y ~ zero_inflate(Poisson(exp(logλ)), p0)^n
    return y
end;

y_rep_plain = predictive(plain_poisson(length(y_counts)) | (y = y_counts,); n_draws = 1_000, rng = Xoshiro(21))
y_rep_zi    = predictive(zi_poisson(length(y_counts))    | (y = y_counts,); n_draws = 1_000, rng = Xoshiro(23))

(
    plain_pval_zeros = round(prob_of(y -> zero_fraction(y) >= zero_fraction(y_counts), y_rep_plain; rng = Xoshiro(32), n_draws = 1_000); digits = 3),
    zi_pval_zeros    = round(prob_of(y -> zero_fraction(y) >= zero_fraction(y_counts), y_rep_zi;    rng = Xoshiro(35), n_draws = 1_000); digits = 3),
)

let #hide
    reps_plain = rand(Xoshiro(41), y_rep_plain, 800) #hide
    reps_zi    = rand(Xoshiro(42), y_rep_zi, 800) #hide
    fig = Figure(size = (880, 385), figure_padding = 15) #hide
    ax1 = Axis(fig[1, 1]; title = "PPC 1: Sample Mean T(y_rep) vs T(y_obs)", titlesize = 13, xlabel = "Mean count", ylabel = "Replicated datasets") #hide
    hist!(ax1, [mean(r) for r in reps_plain]; bins = 22, color = (:darkorange, 0.58), label = "Plain Poisson y_rep") #hide
    hist!(ax1, [mean(r) for r in reps_zi]; bins = 22, color = (:steelblue, 0.58), label = "zero_inflate(Poisson)") #hide
    vlines!(ax1, [mean(y_counts)]; color = :black, linewidth = 2.4, linestyle = :dash, label = "Observed mean") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    ax2 = Axis(fig[1, 2]; title = "PPC 2: Zero Fraction T(y_rep) vs T(y_obs)", titlesize = 13, xlabel = "Fraction of zeros", ylabel = "Replicated datasets") #hide
    hist!(ax2, [zero_fraction(r) for r in reps_plain]; bins = 0.0:0.04:0.85, color = (:darkorange, 0.62), label = "Plain Poisson (p ≈ 0)") #hide
    hist!(ax2, [zero_fraction(r) for r in reps_zi]; bins = 0.0:0.04:0.85, color = (:steelblue, 0.62), label = "zero_inflate (passes)") #hide
    vlines!(ax2, [zero_fraction(y_counts)]; color = :black, linewidth = 2.4, linestyle = :dash, label = "Observed = 0.50") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), colgap = 10, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
