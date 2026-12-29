# Definitions shared by the benchmark scripts in this directory
using Tilde
using DelimitedFiles: readdlm
using LinearAlgebra: dot
using Statistics: mean, var

# Bayesian logistic regression on `lr.data`
const model_lr = @model (At, y, σ) begin
    d, n = size(At)
    θ ~ Normal(σ = σ)^d
    for j in 1:n
        logitp = dot(view(At, :, j), θ)
        y[j] ~ Bernoulli(logitp = logitp)
    end
end

# The design matrix is returned transposed, one observation per column
function readlrdata(fname = joinpath(@__DIR__, "lr.data"))
    z = readdlm(fname)
    At = permutedims([ones(size(z, 1)) z[:, 1:(end-1)]])
    y = z[:, end] .== 2
    return At, y
end

# `n` events of a ZigZagBoomerang sampler, with each position mapped by `f`
function collect_samples(f, sampler, n)
    event, state = iterate(sampler)
    x1 = f(event[2])
    samples = Vector{typeof(x1)}(undef, n)
    samples[1] = x1
    for i in 2:n
        event, state = iterate(sampler, state)
        samples[i] = f(event[2])
    end
    (acc, num), c = state[3], state[4]
    return samples, (; acceptance = acc / num, bound = c.c, time = event[1])
end

# Effective sample size of one coordinate, by the method of batch means
function ess(x; nbatches = isqrt(length(x)))
    len = length(x) ÷ nbatches
    means = [mean(view(x, (1:len).+(k-1)*len)) for k in 1:nbatches]
    return min(length(x), length(x) * var(x) / (len * var(means)))
end
