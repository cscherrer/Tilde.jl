# # Writing models
#
# The body of a `@model` is Julia code, with one addition: `x ~ d` says that `x` is drawn from the
# distribution `d`. This page covers what you can write there.

using Tilde
using Random: Xoshiro

# ## Repeating a distribution
#
# There are three ways to describe many values at once. Use a power when they all have the same
# distribution:

iid = @model n begin
    x ~ Normal(0, 1)^n
end
rand(Xoshiro(1), iid(3))

# Use `For` when the distribution depends on an index or on some data:

indexed = @model μ begin
    x ~ For(μ) do m
        Normal(m, 1)
    end
end
rand(Xoshiro(1), indexed([0.0, 10.0, 20.0]))

# Or write an ordinary loop. Allocate the array first, so that Tilde knows its size:

looped = @model μ begin
    x = zeros(length(μ))
    for i in eachindex(μ)
        x[i] ~ Normal(μ[i], 1)
    end
end
rand(Xoshiro(1), looped([0.0, 10.0, 20.0]))

# These two are the same model to Tilde. When the steps of a loop don't depend on each other, it
# finds that out for itself, and does whatever it would do with `For`.
#
# ## Loops with memory
#
# A step can also depend on the one before:

walk = @model n begin
    x = zeros(n)
    x[1] ~ Normal(0, 1)
    for t in 2:n
        x[t] ~ Normal(x[t-1], 1)
    end
end
rand(Xoshiro(1), walk(4))

# `if` and `while` work too, so a model can decide as it goes how much to draw. Here `n` counts the
# tries until the first success:

tries = @model p begin
    n = 0
    done = false
    while !done
        n += 1
        done ~ Bernoulli(p)
    end
    return n
end
[predict(Xoshiro(s), tries(0.2)) for s in 1:8]

# ## Functions
#
# Call any Julia function, or define one inside the model. A model can even return a function, as in
# [Random functions and distributions](random-functions.md):

curve = @model x begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    f(t) = a * sin(t) + b * cos(t)
    y ~ For(xi -> Normal(f(xi), 0.1), x)
end
rand(Xoshiro(1), curve([0.0, 1.0])).y

# There is one thing to avoid. If a variable changes after a function captures it, Julia has to store
# it in a box, and code that uses it gets slow without telling you:
#
# ```julia
# @model begin
#     s = 1.0
#     f = x -> x + s
#     s = 2.0
#     y ~ Normal(f(0.0), 1)
# end
# ```
#
# Tilde stops you instead, and says how to fix it:

try #hide
    @eval @model begin #hide
        s = 1.0 #hide
        f = x -> x + s #hide
        s = 2.0 #hide
        y ~ Normal(f(0.0), 1) #hide
    end #hide
catch e #hide
    msg = sprint(showerror, e isa LoadError ? e.error : e) #hide
    msg = replace(msg, r" \(at [^)]*\)" => "") #hide
    println(strip(replace(msg, r"(.{1,88})(?: |$)" => s"\1\n"))) #hide
end #hide

# ## Probabilities near 0 and 1
#
# Distributions take several parameterizations. For a probability that comes from a linear
# predictor, give `Bernoulli` or `Binomial` the logit directly:

clicks = @model x begin
    β ~ Normal(0, 2)
    y ~ For(xi -> Bernoulli(logitp = β * xi), x)
end;

# If you write out the inverse logit yourself, Tilde notices and uses the logit anyway. That matters
# when `1 / (1 + exp(-η))` would round to 1:

by_hand = @model η begin
    y ~ Bernoulli(1 / (1 + exp(-η)))
end
logdensityof(by_hand(50.0), (y = false,))

#-

logdensityof(Bernoulli(1 / (1 + exp(-50.0))), false)

# ## Priors that aren't probabilities
#
# A model describes a measure, and its total mass doesn't have to be 1. `Lebesgue()` is a flat prior
# on the real line:

flat = @model y begin
    μ ~ Lebesgue()
    y ~ For(yi -> Normal(μ, 1), y)
end;

# ## When the data doesn't fit
#
# A value the model can't produce has log density `-Inf`:

positive = @model n begin
    x ~ Exponential(1)^n
end
logdensityof(positive(2), (x = [1.0, -1.0],))

# Data of the wrong type or size is a mistake, so it throws an error. Here `x` has three elements
# instead of two:
#
# ```julia
# logdensityof(positive(2), (x = [1.0, 1.0, 1.0],))
# ```

try #hide
    logdensityof(positive(2), (x = [1.0, 1.0, 1.0],)) #hide
catch e #hide
    println(sprint(showerror, e)) #hide
end #hide
