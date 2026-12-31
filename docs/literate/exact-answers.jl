# # Exact answers
#
# Some posteriors have a formula. When Tilde can find it, you get the formula. When it can't, you get
# samples. You don't have to say which one you want.

using Tilde
using Random: Xoshiro
using Statistics: mean, std

coin = @model (a, b, n) begin
    p ~ Beta(a, b)
    k ~ Binomial(n, p)
end

post = coin(1, 1, 20) | (k = 17,)
marginal(post, :p)

# That's the exact posterior for `p`, and drawing from it gives independent samples. Before we saw
# any data, `k` had this distribution:

marginal(coin(1, 1, 20), :k)

# ## Comparing models
#
# Two people look at the same 17 heads in 20 flips. One started out thinking the coin was close to
# fair. The other had no idea:

fair = coin(20, 20, 20)
no_idea = coin(1, 1, 20);

# Who made the better prediction? [`log_evidence`](@ref) is the log probability of the data under a
# model. This is a Bayes factor:

exp(log_evidence(no_idea | (k = 17,)) - log_evidence(fair | (k = 17,)))

#-

@assert 9 < exp(log_evidence(no_idea | (k = 17,)) - log_evidence(fair | (k = 17,))) < 11 #hide

# The data favors the second model by about 10 to 1.
#
# ## Any amount of data
#
# A straight line with a known amount of noise has an exact answer too. Here it is for 100,000 points,
# where the true slope is 2:

line = @model x begin
    α ~ Normal(0, 1)
    β ~ Normal(0, 1)
    y ~ For(x) do xi
        Normal(α + β * xi, 0.5)
    end
end

rng = Xoshiro(1)
x = randn(rng, 100_000)
y = 1 .+ 2 .* x .+ 0.5 .* randn(rng, 100_000)

marginal(line(x) | (; y), :β)

# ## Only what you ask for
#
# A model has variables along the way, and it has a return value. If you only want the return value,
# Tilde gets rid of the rest:

two_steps = @model (s, t) begin
    x ~ Normal(0, s)
    y ~ Normal(x, t)
    return y
end

return_measure(two_steps(3, 4))

# In the other direction, here's `x` once we know `y`:

marginal(two_steps(3, 4) | (y = 5.0,), :x)

# ## Fewer things to sample
#
# Sometimes there's a formula for part of a model. Each of these schools has its own mean, and we'd
# rather not sample all of them:

school = @model (μ, τ, σ, n) begin
    θ ~ Normal(μ, τ)
    y ~ Normal(θ, σ)^n
    return y
end;

# [`collapse`](@ref) gives you the same distribution over `y` with `θ` already averaged out. It also
# gives you a function that brings `θ` back when you want it:

collapsed, recover = collapse(school, :θ)

y = [1.2, 0.4, 0.9]
logdensityof(return_measure(collapsed(0.0, 1.0, 0.5, 3)), y)

#-

recover((μ = 0.0, τ = 1.0, σ = 0.5, n = 3), y)

# ## Improper priors
#
# A flat prior isn't a probability distribution, because its total is infinite. Tilde keeps track of
# that:

flat = @model begin
    μ ~ Lebesgue()
    y ~ Normal(μ, 1)
    return μ
end

massof(return_measure(flat()))

# Once you've seen some data, the posterior is an ordinary distribution:

draws = [d.μ for d in sample(Xoshiro(1), flat() | (y = 2.0,), 20_000)]
round.((mean(draws), std(draws)); digits = 1)

#-

@assert round.((mean(draws), std(draws)); digits = 1) == (2.0, 1.0) #hide

# With a flat prior and one observation, that's just the likelihood turned around: a Normal
# distribution centered at 2.

# ## How to tell
#
# An exact answer prints as a distribution, like `Beta(α = 18, β = 4)`. When there's no formula, you
# get a set of draws that you can use in the same way:

heavy_tails = @model begin
    μ ~ Normal(0, 1)
    y ~ StudentT(3, μ, 1)
end

marginal(heavy_tails() | (y = 2.0,), :μ)
