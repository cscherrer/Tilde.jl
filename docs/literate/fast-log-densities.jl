# # Fast log densities
#
# Samplers spend most of their time evaluating log densities. This page shows how to make that much
# faster, even for a model built from many small parts.

using Tilde
using Random: Xoshiro
using ForwardDiff

# ## A model in pieces
#
# This is a linear regression split into three models. That's more than anybody needs, which is the
# point:

line = @model begin
    α ~ Normal(0, 1)
    β ~ Normal(0, 1)
    return x -> α + β * x
end

reading = @model (value, σ) begin
    y ~ Normal(value, σ)
    return y
end

regression = @model (functions, sensor, x) begin
    f ~ functions
    σ ~ Exponential(1)
    y ~ For(x) do xi
        sensor(f(xi), σ)
    end
    return y
end;

# Give it a million data points:

x = collect(range(-2, 2; length = 1_000_000))
y = 0.75 .+ 1.4 .* x .+ 0.35 .* randn(Xoshiro(42), 1_000_000)

post = regression(line(), reading, x) | (; y)

θ = (f = (α = 0.75, β = 1.4), σ = 0.35)
logdensityof(post, θ)

# That had to visit every data point. [`compile_logdensity`](@ref) looks for a shorter way:

fast = compile_logdensity(post)
fast(θ)

#-

@assert fast(θ) ≈ logdensityof(post, θ) #hide

# It's the same answer, but the data is no longer involved. Tilde saw through the three models and
# found that a few sums, like `sum(y)` and `sum(x .* y)`, say everything that matters. It computed those once.
#
# How long does each one take? We'll use slightly different parameters each time, so the computer
# can't reuse its last answer:

θs = [(f = (α = 0.75 + i / 1000, β = 1.4), σ = 0.35) for i in 1:16]

function nanoseconds(f, θs, n)
    total = 0.0
    t = @elapsed for i in 1:n
        total += f(θs[mod1(i, 16)])
    end
    return round(1e9 * t / n; digits = 1)
end

nanoseconds(fast, θs, 10) #hide
nanoseconds(θ -> logdensityof(post, θ), θs, 1) #hide
nanoseconds(fast, θs, 10^6)

#-

nanoseconds(θ -> logdensityof(post, θ), θs, 20)

#-

@assert 10_000 * nanoseconds(fast, θs, 10^6) < nanoseconds(θ -> logdensityof(post, θ), θs, 20) #hide

# The first number doesn't depend on how much data there is.
#
# Derivatives are fast too, and they work with ForwardDiff as usual:

ForwardDiff.gradient(v -> fast((f = (α = v[1], β = v[2]), σ = v[3])), [0.75, 1.4, 0.35])

# You don't need to do any of this to use [`sample`](@ref), which compiles the log density for you.
#
# ## New data, same model
#
# If you fit the same model over and over, [`recondition`](@ref) swaps in new data and skips the
# compiling:

faster = recondition(fast, (y = y .+ 1,))
faster(θ)

# ## When it can't help
#
# Not every model has a shortcut like this. A Student t likelihood has to look at every point:

robust = @model x begin
    α ~ Normal(0, 1)
    y ~ For(x) do xi
        StudentT(3, α + xi, 1)
    end
end

compile_logdensity(robust(x) | (; y))

# `loops` counts the loops over the data that are left. The regression doesn't have any:

fast
