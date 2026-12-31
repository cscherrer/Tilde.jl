# # Sampling without all the data
#
# Suppose you have a lot of data, and each step of your sampler reads all of it. That's slow. Could a
# step use a small random part of the data instead, and still get the right posterior?
#
# It can, with the right sampler. This example comes from Moritz Schauer, who wrote it for the
# [first version of Tilde](https://github.com/cscherrer/Tilde.jl/pull/24) using his package
# [ZigZagBoomerang.jl](https://github.com/mschauer/ZigZagBoomerang.jl).

using Tilde
using Tilde: as
using ForwardDiff, ZigZagBoomerang
using ZigZagBoomerang: LocalBound
using ZigZagBoomerang.PDMats: PDMat
using LinearAlgebra
using Random: Xoshiro
using Statistics: mean, std, quantile
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

# ## The model
#
# Each of 100,000 customers lives in one of 10 regions, and either bought something or didn't:

logistic = @model (region, R) begin
    α ~ Normal(0, 1)
    β ~ Normal(0, 1)^R
    for i in eachindex(region)
        y[i] ~ Bernoulli(logitp = α + β[region[i]])
    end
end

rng = Xoshiro(1)
N, R = 100_000, 10
region = rand(rng, 1:R, N)
α, β = -0.5, randn(rng, R)
y = [rand(rng, Bernoulli(logitp = α + β[r])) for r in region]

post = logistic(; region, R) | (; y);

# ## Rewrite the loop
#
# [`subsample`](@ref) takes a model and the name of a variable, and changes the loop that produces it:

batched = subsample(logistic, :y)

# There's a new argument, `batch`, with the rows to visit. Each row counts for more, to make up for the
# ones we skipped. One batch gives a rough estimate of the log density, and on average it's exactly
# right:

θ = (; α, β)
function estimate()
    batch = rand(rng, 1:N, 500)
    return logdensityof(batched(; region, R, batch) | (; y), θ)
end
estimates = [estimate() for _ in 1:2_000]

(estimate = mean(estimates), exact = logdensityof(post, θ))

#-

@assert abs(mean(estimates) - logdensityof(post, θ)) < 4 * std(estimates) / sqrt(2_000) #hide

# ## Make the estimates better
#
# One batch on its own is too noisy to be much use. But we can find the peak of the posterior first,
# using all of the data. Then for any other point, we only need to estimate how it differs from the
# peak. Using the same rows for both, most of the noise cancels.

t = as(post)
U(x) = -logdensityof(post, transform(t, x))
U(x, batch) = -logdensityof(batched(; region, R, batch) | (; y), transform(t, x))

function find_peak(U, x)
    for _ in 1:10
        x -= ForwardDiff.hessian(U, x) \ ForwardDiff.gradient(U, x)
    end
    return x
end

peak = find_peak(U, zeros(R + 1))
g = ForwardDiff.gradient(U, peak)
H = Symmetric(ForwardDiff.hessian(U, peak));

# ## Run the sampler
#
# The sampler moves in straight lines and sometimes bounces. It needs the gradient, and how fast the
# log density changes along the way. Both come from one batch of 500 rows:

rows_at(time) = rand(Xoshiro(hash(time)), 1:N, 500)

function gradient!(out, time, x, args...)
    rows = rows_at(time)
    ∇U(x) = ForwardDiff.gradient(x -> U(x, rows), x)
    out .= ∇U(x) .- ∇U(peak) .+ g
end

function rate(time, x, v, args...)
    rows = rows_at(time)
    along(s) = U(x + s * v, rows) - U(peak + s * v, rows)
    slope(s) = ForwardDiff.derivative(along, s)
    return slope(0.0) + dot(g, v), ForwardDiff.derivative(slope, 0.0) + dot(v, H, v)
end

sampler = BouncyParticle(missing, peak, 1.0, 0.0, PDMat(Symmetric(inv(H))), missing)
direction = cholesky(Symmetric(inv(H))).L * normalize(randn(rng, R + 1))

path, _, _, _ = pdmp(
    rate, gradient!, 0.0, copy(peak), direction, 1500.0, LocalBound(1.0), sampler;
    adapt = true, subsample = true, seed = (UInt64(1), UInt64(2)),
)
_, xs = ZigZagBoomerang.sep(ZigZagBoomerang.discretize(path, 0.5))
length(xs)

# ## Is it right?
#
# With this much data the posterior is very close to a Normal distribution, so we know what to expect.
# Its center is the peak, and `H` tells us how wide it is. Here's the largest error in any of the
# means, in posterior standard deviations:

sd = sqrt.(diag(inv(H)))
maximum(abs.(mean(xs) .- peak) ./ sd)

#-

@assert maximum(abs.(mean(xs) .- peak) ./ sd) < 0.15 #hide

# And here are the smallest and largest ratios of the sampled width to the expected one:

extrema(std(xs) ./ sd)

#-

@assert all(r -> 0.9 < r < 1.1, std(xs) ./ sd) #hide

#-

# In more familiar terms, here is how far off we are about the chance of a purchase in each region:

chance(α, βr) = 1 / (1 + exp(-(α + βr)))
errors = [[100 * (chance(x[1], x[r + 1]) - chance(α, β[r])) for x in xs] for r in 1:R];

#-

@assert count(e -> quantile(e, 0.05) < 0 < quantile(e, 0.95), errors) == 9 #hide

#-

let #hide
    fig = Figure(size = (720, 320)) #hide
    ax = Axis(fig[1, 1]; xlabel = "region", ylabel = "error (percentage points)", xticks = 1:R) #hide
    hlines!(ax, [0]; color = GRAY, linestyle = :dash, label = "true value") #hide
    rangebars!(ax, 1:R, quantile.(errors, 0.05), quantile.(errors, 0.95); color = BLUE, linewidth = 5, label = "posterior, 90% interval") #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide

# One in ten of these intervals should miss, and one does. Each step of the sampler only read 500 rows out
# of 100,000.
