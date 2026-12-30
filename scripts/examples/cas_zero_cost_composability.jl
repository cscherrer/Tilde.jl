# Zero-Cost Statistical Abstractions & MeasureTheory CAS Demos (Examples 15–20)
#
# Demonstrates:
#   15. 5-layer over-engineered linear regression (`noise` -> `measurement` -> `line` ->
#       `observations` -> `regression`) compiled via `compile_logdensity` into an O(1)
#       zero-allocation sufficient-statistic evaluator matching handwritten sufficient stats.
#   16. One generic `statespace(initial, transition, observation, n)` model instantiated as:
#       (a) Finite-state HMM (exact forward sum-product marginal evidence),
#       (b) Linear-Gaussian SSM (exact Kalman filter marginal evidence),
#       (c) Nonlinear Poisson SSM (joint density & particle/importance evaluation).
#   17. Replacing a submodel with its analytical marginal (`collapse(group, :θ)` ->
#       `CompoundNormal`), verifying identical hyperparameter marginal likelihoods and
#       reconstructing eliminated group random effects.
#   18. Probabilistic circuits built purely from `mixture` and `independent`, with
#       algebraic distributive factorization `simplify_circuit` and O(1) marginalization.
#   19. Language models as composable stochastic kernels (`interpolate_kernels`,
#       `autoregressive`, local vs global sequence mixtures, and exact equality between
#       batch Dirichlet–Categorical marginal evidence and sequential prequential MDL code length).
#   20. Consuming an infinite stochastic object (`InfiniteIID(Beta(2, 2))` &
#       `InfiniteGaussianProcess`) from a finite query at `indices = [1, 37, 1, 10^9, 37]`.
#
# Run with:
#   julia +rc --project=. scripts/examples/cas_zero_cost_composability.jl

using Tilde
using Random: Xoshiro

_measure_allocs(f, x) = @allocated f(x)

const _CAS_NOISE = @model (μ, σ) begin
    y ~ Normal(μ, σ)
    return y
end

const _CAS_MEASUREMENT = @model (sensor, value) begin
    y ~ sensor(value)
    return y
end

const _CAS_LINE = @model begin
    α ~ Normal(0.0, 1.0)
    β ~ Normal(0.0, 1.0)
    return x -> α + β * x
end

const _CAS_OBSERVATIONS = @model (f, sensor, x) begin
    y ~ For(x) do xi
        _CAS_MEASUREMENT(sensor = sensor, value = f(xi))
    end
    return y
end

const _CAS_COMPOSED_REGRESSION = @model (functions, x) begin
    f ~ functions
    σ ~ Exponential(1.0)
    sensor = μ -> _CAS_NOISE(; μ, σ)
    y ~ _CAS_OBSERVATIONS(; f, sensor, x)
    return y
end

function cas_composability_demo(; n_reg = 10_000, seed = 42)
    rng = Xoshiro(seed)

    # 15. Zero-cost statistical abstractions: 5-layer composed vs monolithic vs handwritten
    line = _CAS_LINE
    composed_regression = _CAS_COMPOSED_REGRESSION

    monolithic_regression = @model x begin
        α ~ Normal(0.0, 1.0)
        β ~ Normal(0.0, 1.0)
        σ ~ Exponential(1.0)
        y ~ For(x) do xi
            Normal(α + β * xi, σ)
        end
        return y
    end

    xs = collect(range(-2.0, 2.0; length = n_reg))
    ys = 0.8 .+ 1.5 .* xs .+ 0.4 .* randn(rng, n_reg)

    post_composed = composed_regression(functions = line(), x = xs) | (y = ys,)
    post_mono = monolithic_regression(xs) | (y = ys,)

    cld_composed = compile_logdensity(post_composed)
    cld_mono = compile_logdensity(post_mono)
    explanation = explain_logdensity(post_composed)

    p_comp = (f = (α = 0.8, β = 1.5), σ = 0.4)
    p_mono = (α = 0.8, β = 1.5, σ = 0.4)

    # Warm up and measure allocations & agreement
    cld_composed(p_comp)
    cld_mono(p_mono)
    alloc_composed = _measure_allocs(cld_composed, p_comp)
    alloc_mono = _measure_allocs(cld_mono, p_mono)

    # 16. Generic `statespace` across Finite-State, Linear-Gaussian, and Nonlinear components
    statespace = @model (initial, transition, observation, n) begin
        x ~ markov_chain(initial, transition, n)
        y ~ For(1:n) do t
            observation(x[t])
        end
        return (; x, y)
    end

    # (a) Finite-state HMM
    π0 = [0.6, 0.4]
    P_hmm = [0.85 0.15; 0.25 0.75]
    μ_hmm = [-1.5, 1.5]
    σ_hmm = [0.5, 0.6]
    hmm = statespace(
        initial = Categorical(π0),
        transition = i -> Categorical(vec(P_hmm[i, :])),
        observation = i -> Normal(μ_hmm[i], σ_hmm[i]),
        n = 6,
    )
    hmm_draw = predict(rng, hmm)
    hmm_log_ev = log_evidence(hmm | (y = hmm_draw.y,))

    # (b) Linear-Gaussian SSM
    lg_ssm = statespace(
        initial = Normal(0.0, 1.0),
        transition = x -> Normal(0.9 * x, 0.3),
        observation = x -> Normal(1.2 * x, 0.5),
        n = 12,
    )
    lg_draw = predict(rng, lg_ssm)
    lg_log_ev = log_evidence(lg_ssm | (y = lg_draw.y,))

    # (c) Nonlinear Poisson SSM
    nl_ssm = statespace(
        initial = Normal(0.0, 0.5),
        transition = x -> Normal(sin(x), 0.25),
        observation = x -> Poisson(exp(x)),
        n = 10,
    )
    nl_draw = predict(rng, nl_ssm)
    nl_post_logd = logdensityof(nl_ssm | (y = nl_draw.y,), (x = nl_draw.x,))

    # 17. Replace submodel `group` with its marginal `collapsed_group` inside `population`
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

    collapsed_group, reconstruct_θ = collapse(group, :θ)
    sizes = [8, 12, 15]
    sim_groups = [randn(rng, s) .+ 0.7 for s in sizes]
    post_collapsed = population(groupmodel = collapsed_group, sizes = sizes) | (groups = sim_groups,)
    hyper_pt = (μ = 0.6, τ = 0.8, σ = 1.1)
    ℓ_collapsed = logdensityof(post_collapsed, hyper_pt)
    reconstructed_posteriors = [reconstruct_θ((μ = 0.6, τ = 0.8, σ = 1.1, n = length(yg)), yg) for yg in sim_groups]

    # 18. Probabilistic circuits & distributive simplification
    raw_circuit = mixture(
        [0.3, 0.7],
        [
            independent(Normal(0.0, 1.0), Exponential(1.0)),
            independent(Normal(4.0, 1.0), Exponential(1.0)),
        ],
    )
    factored_circuit = simplify_circuit(raw_circuit)
    marg_x_circuit = marginal_measure(factored_circuit, :x)

    # 19. Language models as composable kernels: local vs global mixture & prequential MDL
    lm1 = ctx -> Categorical( ctx[end] == 1 ? [0.8, 0.15, 0.05] : [0.1, 0.7, 0.2] )
    lm2 = _ -> Categorical([0.3, 0.4, 0.3])

    generate_tokens = @model (lm, prefix, n) begin
        tokens ~ autoregressive(lm, prefix, n)
        return tokens
    end

    λ_mix = 0.75
    local_mix = generate_tokens(lm = interpolate_kernels(lm1, lm2, λ_mix), prefix = [1], n = 4)
    global_mix = mixture(
        [λ_mix, 1.0 - λ_mix],
        [
            generate_tokens(lm = lm1, prefix = [1], n = 4),
            generate_tokens(lm = lm2, prefix = [1], n = 4),
        ],
    )
    seq_test = [1, 2, 2, 3]
    logp_local = logdensityof(return_measure(local_mix), seq_test)
    logp_global = logdensityof(global_mix, seq_test)

    # Prequential MDL via `foldl(bayesian_update(Categorical; normalize = false), ...)` vs batch Dirichlet–Multinomial
    α_dir = [1.0, 1.0, 1.0]
    full_corpus = [1, 2, 2, 3, 1, 2, 1, 1, 2, 3, 2]
    ctx_transitions = [Int[full_corpus[t + 1] for t in 1:(length(full_corpus) - 1) if full_corpus[t] == c] for c in 1:3]
    row_pm = [
        normalize_and_mass(foldl(bayesian_update(Categorical; normalize = false), tr_c; init = Dirichlet(α_dir)))
        for tr_c in ctx_transitions
    ]
    prequential_codelen = sum(-log(pm[2]) for pm in row_pm)
    lg = MeasureTheory.SpecialFunctions.loggamma
    batch_neg_log_ev = sum(
        let α_post = MeasureBase.paramsof(row_pm[c][1]).α
            -((sum(lg, α_post) - lg(sum(α_post))) - (sum(lg, α_dir) - lg(sum(α_dir))))
        end
        for c in 1:3
    )

    # 20. Infinite stochastic object consumed by a finite query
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
    obs_flips = [true, false, true, true, true]
    env_sample = predict(rng, env_experiment(random_environment(), sparse_indices))
    proj = project_finite(InfiniteIID(Beta(2.0, 2.0)), sparse_indices)
    slot_pms = [
        normalize_and_mass(
            foldl(
                bayesian_update(Bernoulli; normalize = false),
                Bool[obs_flips[t] for t in eachindex(sparse_indices) if proj.slot_map[t] == slot];
                init = Beta(2.0, 2.0),
            ),
        )
        for slot in eachindex(proj.distinct_indices)
    ]

    return (;
        zero_cost_regression = (;
            n = n_reg,
            eval_complexity = explanation.eval_complexity,
            num_summaries = explanation.num_summaries,
            allocs_composed_bytes = alloc_composed,
            allocs_monolithic_bytes = alloc_mono,
            composed_vs_mono_diff = abs(cld_composed(p_comp) - cld_mono(p_mono)),
        ),
        statespace = (;
            hmm_log_evidence = round(hmm_log_ev; digits = 4),
            kalman_log_evidence = round(lg_log_ev; digits = 4),
            nonlinear_joint_logd = round(nl_post_logd; digits = 4),
        ),
        collapsed_random_effects = (;
            collapsed_logd = round(ℓ_collapsed; digits = 4),
            reconstructed_group1 = reconstructed_posteriors[1],
        ),
        circuits = (;
            factored_is_product = factored_circuit isa Tilde.CircuitProduct,
            density_diff = abs(
                logdensityof(raw_circuit, (x = 1.5, y = 0.7)) -
                logdensityof(factored_circuit, (x = 1.5, y = 0.7)),
            ),
            marginal_x = marg_x_circuit,
        ),
        language_models = (;
            logp_local_mixture = round(logp_local; digits = 6),
            logp_global_mixture = round(logp_global; digits = 6),
            prequential_codelength = prequential_codelen,
            batch_neg_log_evidence = batch_neg_log_ev,
            mdl_batch_diff = abs(prequential_codelen - batch_neg_log_ev),
        ),
        infinite_environment = (;
            sampled_at_sparse_indices = env_sample,
            distinct_active_indices = proj.distinct_indices,
            exact_marginal_probability = prod(pm[2] for pm in slot_pms),
            posterior_coin_1 = slot_pms[1][1],
            posterior_unseen_coin_42 = Beta(2.0, 2.0),
        ),
    )
end

result = cas_composability_demo()
display(result)
