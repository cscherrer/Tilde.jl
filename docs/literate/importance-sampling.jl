# # Importance sampling
#
# Suppose you can draw from one distribution but care about another. Importance sampling draws from
# the first, and gives each draw a weight equal to the ratio of the two densities.

using Tilde
import MeasureTheory.Symbolic as MTS
using Random: Xoshiro

target = @model begin
    α ~ Cauchy(0, 2)
    β ~ Normal(0, 3)
    y ~ Normal(0.2 * α + β, 0.5)
end

proposal = @model begin
    α ~ Cauchy(0, 2)
    β ~ Normal(1.3, 1.4)
end

post = target() | (y = 1.5,);

# `logdensity_rel` is the log of the ratio:

rng = Xoshiro(1)
draws = [rand(rng, proposal()) for _ in 1:10_000]
logw = [logdensity_rel(post, proposal(), d) for d in draws]
w = exp.(logw .- maximum(logw))
w ./= sum(w);

# With the weights, we can estimate the posterior mean of `β`:

sum(w .* [d.β for d in draws])

# How good are the weights? They're worth about this many draws from the posterior itself:

1 / sum(abs2, w)

# ## Terms that cancel
#
# Both models use the same prior for `α`, so it can't affect the ratio. Tilde notices that, and leaves
# it out of the calculation:

symbolic_logdensity_rel(post, proposal(), MTS.variable(:θ))

# This isn't only about speed. With a flat prior on `α`, neither density could be normalized, and one
# at a time they'd be hard to make sense of. The ratio is fine, because the flat priors cancel:

flat_target = @model begin
    α ~ Lebesgue()
    y ~ Normal(α, 1)
end

flat_proposal = @model begin
    α ~ Lebesgue()
end

logdensity_rel(flat_target() | (y = 2.5,), flat_proposal(), (α = 2.0,))

#-

logdensityof(Normal(2.0, 1), 2.5)
