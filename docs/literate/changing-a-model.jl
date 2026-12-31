# # Changing a model
#
# You've written a model. Now you want to simulate from it, use only part of it, or ask what would
# happen if you stepped in. You don't need to rewrite it. These functions take a model and return a
# new one.

using Tilde
using Random: Xoshiro

# ## Split it
#
# Most models have two halves: a prior for the parameters, and a simulator that turns parameters into
# data.

regression = @model x begin
    α ~ Normal(0, 2)
    β ~ Normal(0, 2)
    y ~ For(x) do xi
        Normal(α + β * xi, 1)
    end
    return y
end;

# Name the parameters, and [`predictive`](@ref) turns them into arguments:

simulator = predictive(regression, :α, :β)

# So you can choose them yourself:

predict(Xoshiro(1), simulator(α = 10.0, β = 100.0, x = [0.0, 1.0, 2.0]))

# [`prior`](@ref) keeps the other half:

prior(regression, :α, :β)

# ## Step in
#
# Healthy people exercise more. Exercise makes you feel better, and so does being healthy:

wellbeing = @model begin
    health ~ Normal(0, 1)
    exercise ~ Normal(health, 1)
    mood ~ Normal(2 * exercise + health, 1)
    return mood
end;

# Suppose we meet somebody who exercises a lot. How do they feel?

return_measure(wellbeing() | (exercise = 2.0,))

# Now suppose we take a random person and *get* them to exercise that much:

return_measure(intervene(wellbeing; exercise = 2.0)())

# The second answer is lower. Exercising by choice is a sign of good health, and exercising because we
# asked isn't. [`intervene`](@ref) makes that change to the model, which you can see by printing it:

intervene(wellbeing; exercise = 2.0)

# ## Run it backwards
#
# A model or function that goes from `x` to a distribution over `y` can be turned around. Here a
# message passes through two noisy channels:

first_channel = x -> Normal(x, 0.4)
second_channel = y -> Normal(y, 0.7)
both = chain_kernels(first_channel, second_channel)

both(1.0)

# Given a prior for what was sent, [`invert`](@ref) goes from what we received back to the original:

decode = invert(both, Normal(1, 1.5))

decode(2.4)

# ## Use some of the data
#
# With a very large data set, it can help to look at a small random part of it at a time.
# [`subsample`](@ref) rewrites the loop over the data to do that. See
# [Sampling without all the data](@ref).
