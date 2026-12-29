# # Exact Evidence-Preserving Inference & Trace-Aware Collapse
#
# Conventional symbolic updaters discard normalizing constants and return only a
# posterior distribution family. In `MeasureTheory.Symbolic` + `Tilde`,
# conditioning is an **exact measure disintegration** that preserves marginal
# evidence alongside the normalized posterior, while query-directed extraction
# chooses whether to collapse or retain latent trace variables.

using Tilde
using LinearAlgebra: normalize
import MeasureTheory.Symbolic as MTS
using Random: Xoshiro

# ## 1. Evidence-Preserving Beta–Binomial Disintegration & Exact Bayes Factors
#
# Conditioning `p ~ Beta(a, b); k ~ Binomial(n, p)` on `k` establishes the exact
# unnormalized measure identity
#
# $$\mu_k(dp) = \operatorname{BetaBinomial}(n, a, b)(\{k\})\,\operatorname{Beta}(a + k, b + n - k)(dp).$$
#
# A single Tilde `ModelPosterior` simultaneously answers prior-predictive,
# normalized-posterior, exact-sampling, and marginal-evidence queries:

coin_model = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
end

skeptical_prior = coin_model(20.0, 20.0, 20)
diffuse_prior   = coin_model(1.0, 1.0, 20)

# Suppose we observe `k = 17` heads out of `n = 20` tosses:

post_skeptical = skeptical_prior | (k = 17,)
post_diffuse   = diffuse_prior   | (k = 17,)

log_bf_diffuse_vs_skeptical = log_evidence(post_diffuse) - log_evidence(post_skeptical)

(
    prior_predictive_diffuse = marginal_measure(diffuse_prior, :k),
    exact_posterior_diffuse = normalized_posterior(post_diffuse; unwrap_single = true),
    log_evidence_diffuse = log_evidence(post_diffuse),
    log_evidence_skeptical = log_evidence(post_skeptical),
    bayes_factor = exp(log_bf_diffuse_vs_skeptical),
    exact_posterior_draw = rand(Xoshiro(42), normalize(post_diffuse)),
)

# Notice that `posterior_measure(post_diffuse; unwrap_single = true)` retains the
# exact evidence weight: its log-density at any `p` equals the joint log-density
# $\log p(p) + \log p(k \mid p)$ to machine precision:

unnorm = posterior_measure(post_diffuse; unwrap_single = true)
(
    unnorm_logd = logdensityof(unnorm, 0.8),
    joint_logd = logdensityof(Beta(1.0, 1.0), 0.8) + logdensityof(Binomial(20, 0.8), 17),
)

# ## 2. Trace-Sensitive Gaussian Marginalization
#
# Consider a two-stage Gaussian hierarchy returning only `y`:

hier_gauss = @model (m, s, t) begin
    x ~ Normal(m, s)
    y ~ Normal(x, t)
    return y
end

mc = hier_gauss(1.5, 2.0, 3.0)

# A **return-value query** (`required_sites = :none`) is free to marginalize out
# `x`, extracting the closed-form 1D marginal $\mathcal{N}(1.5, \sqrt{2^2 + 3^2})$:

plan_return = query_plan(mc, ExecutionContext(required_sites = :none, query_kind = :return_value))
d_collapsed = return_measure(mc)
(plan_return, d_collapsed)

# A **trace query** (`required_sites = (:x, :y)`) cannot discard `x` without
# changing the trace space; Tilde preserves the full two-site `Joint` while
# still giving closed-form access to the conditional reconstruction kernel $P(X \mid Y = y)$:

plan_trace = query_plan(mc, ExecutionContext(required_sites = (:x, :y), query_kind = :trace))
recon_x_given_y = normalized_posterior(mc | (y = 2.2,); unwrap_single = true)

(
    trace_draw = rand(Xoshiro(7), mc),
    reconstruction_kernel_at_y_2_2 = recon_x_given_y,
)
