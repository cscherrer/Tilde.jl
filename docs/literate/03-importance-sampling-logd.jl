# # Importance Sampling via Radon–Nikodym Derivatives
#
# Importance sampling is fundamentally an application of the Radon–Nikodym
# derivative: to estimate expectations under a target measure $\mu$ using draws
# from a proposal measure $\nu$ ($\mu \ll \nu$), each draw $x_i \sim \nu$ carries
# log-weight
#
# $$\log w(x_i) = \log \frac{d\mu}{d\nu}(x_i) = \text{logdensity\_rel}(\mu, \nu, x_i).$$
#
# Computing $\log p_\mu(x) - \log p_\nu(x)$ naively wastes work on every factor
# shared between $\mu$ and $\nu$, and fails outright when shared nuisance
# coordinates carry improper reference measures such as `Lebesgue()`.

using Tilde
import MeasureTheory.Symbolic as MTS
using Random: Xoshiro
using Statistics: mean

# ## Symbolic Cancellation of Shared (Even Improper!) Priors
#
# Suppose our target posterior has an improper flat intercept `α ~ Lebesgue()`, a
# weakly informative slope `β ~ Normal(0.0, 10.0)`, and an observation
# `y ~ Normal(α + β, 1.0)`. We construct a proposal sharing `α ~ Lebesgue()` (or
# a proper shared nuisance prior) while proposing `β` near the data:

target_model = @model y_obs begin
    α ~ Lebesgue()
    β ~ Normal(0.0, 10.0)
    y ~ Normal(α + β, 1.0)
end

proposal_model = @model begin
    α ~ Lebesgue()
    β ~ Normal(2.0, 1.2)
end

target_post = target_model(2.5) | (y = 2.5,)
proposal_mc = proposal_model();

# Inspecting `symbolic_logdensity_rel` shows that `MeasureTheory.Symbolic`
# cancels the improper `α ~ Lebesgue()` factor symbolically, leaving only the
# observation likelihood and the `β` relative log-density:

pt_sym = MTS.variable(:tr)
symbolic_logdensity_rel(target_post, proposal_mc, pt_sym)

# Tilde compiles `logdensity_rel(target_post, proposal_mc, x)` via a `@generated`
# function into flat, closure-free machine code with **zero heap allocations**:

_rel_alloc(μ, ν, x) = @allocated logdensity_rel(μ, ν, x)
probe = (α = 0.5, β = 2.0)
logdensity_rel(target_post, proposal_mc, probe)
(
    value = logdensity_rel(target_post, proposal_mc, probe),
    allocated_bytes = _rel_alloc(target_post, proposal_mc, probe),
)

# ## Self-Normalized Importance Sampling with Shared Nuisance Structure
#
# Now take a proper two-parameter model where `α ~ Cauchy(0.0, 2.0)` is shared
# between target and proposal — Tilde never evaluates the Cauchy log-density
# when weighting samples:

is_target = @model begin
    α ~ Cauchy(0.0, 2.0)
    β ~ Normal(0.0, 3.0)
    y ~ Normal(0.2 * α + β, 0.5)
end

is_proposal = @model begin
    α ~ Cauchy(0.0, 2.0)
    β ~ Normal(1.3, 0.6)
end

post_is = is_target() | (y = 1.5,)
prop_is = is_proposal();

symbolic_logdensity_rel(post_is, prop_is, pt_sym)

#-

rng = Xoshiro(2026)
N = 4_000
draws = [rand(rng, prop_is) for _ in 1:N]
log_ws = [logdensity_rel(post_is, prop_is, d) for d in draws]
max_lw = maximum(log_ws)
ws = exp.(log_ws .- max_lw)
ws ./= sum(ws)

ess_is = 1.0 / sum(abs2, ws)
β_mean_is = sum(w * d.β for (w, d) in zip(ws, draws))

(
    posterior_mean_β = round(β_mean_is; digits = 3),
    effective_sample_size = round(ess_is; digits = 1),
    alloc_per_weight_bytes = _rel_alloc(post_is, prop_is, draws[1]),
)
