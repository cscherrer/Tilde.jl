# # Finding the variables that matter
#
# You've measured many things, and only a few of them affect the outcome. Which ones? This page finds
# out with [ZigZagBoomerang.jl](https://github.com/mschauer/ZigZagBoomerang.jl), whose samplers can
# set a coefficient to exactly zero.

using Tilde
using ForwardDiff, ZigZagBoomerang
using ZigZagBoomerang: StickyBarriers, StickyFlow, StickyUpperBounds
using ZigZagBoomerang: StructuredTarget, EndTime, stickyzz
using LinearAlgebra, SparseArrays
using Random: Xoshiro
using Statistics: mean
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

# ## The model
#
# There are 12 coefficients. Only the first, fourth, and eighth aren't zero:

truth = [-0.8, 0, 0, 1.1, 0, 0, 0, -0.9, 0, 0, 0, 0]

rng = Xoshiro(11)
X = randn(rng, 12, 800)
X[1, :] .= 1
y = [rand(rng, Bernoulli(logitp = dot(view(X, :, j), truth))) for j in 1:800]

logistic = @model X begin
    d, n = size(X)
    θ ~ Normal(0, 1)^d
    y ~ For(1:n) do j
        Bernoulli(logitp = dot(view(X, :, j), θ))
    end
end

post = logistic(X) | (; y);

# ## The sampler
#
# These samplers move in straight lines, and turn when the gradient tells them to.
# [`pdmp_functions`](@ref) gives them the derivatives they need:

F = pdmp_functions(post)
F.∂neglogp(zeros(12), 4)

# In a *sticky* sampler, a coefficient that reaches zero stays there for a while. The barriers say how
# quickly it leaves. A smaller rate means that we expect more zeros:

d = F.dim
rate = 0.4
barriers = [StickyBarriers((0.0, 0.0), (:sticky, :sticky), (rate, rate)) for _ in 1:d]

Γ = sparse(1.0I, d, d)
flow = StickyFlow(ZigZag(Γ, zeros(d)))
target = StructuredTarget([i => 1:d for i in 1:d], F.∂neglogp)
bounds = StickyUpperBounds(
    target.G, [i => [i] for i in 1:d], Γ, fill(0.2, d);
    adapt = true, strong = false, multiplier = 1.7,
);

# Start at the peak of the posterior, which takes a few Newton steps to find:

U(θ) = -F.ℓ(θ)

function find_peak(U, x)
    for _ in 1:10
        x -= ForwardDiff.hessian(U, x) \ ForwardDiff.gradient(U, x)
    end
    return x
end

peak = find_peak(U, zeros(d))
start = (zeros(d), copy(peak), rand(rng, (-1.0, 1.0), d))

path, = stickyzz(start, target, flow, bounds, barriers, EndTime(1_500.0); progress = false)
_, xs = ZigZagBoomerang.sep(ZigZagBoomerang.discretize(path, 0.5))
length(xs)

# ## Which ones matter?
#
# Count how often each coefficient is something other than zero:

included = [mean(x -> x[i] != 0, xs) for i in 1:d]
findall(>(0.5), included)

#-

@assert findall(>(0.5), included) == findall(!iszero, truth) #hide
H = ForwardDiff.hessian(U, peak) #hide
sd = sqrt.(diag(inv(H))) #hide
at_zero = @. exp(-(peak / sd)^2 / 2) / (sd * sqrt(2π)) #hide
@assert maximum(abs.(included .- rate ./ (rate .+ at_zero))) < 0.06 #hide

#-

let #hide
    fig = Figure(size = (720, 320)) #hide
    ax = Axis(fig[1, 1]; xlabel = "coefficient", ylabel = "probability it isn't zero", xticks = 1:12) #hide
    real = findall(!iszero, truth) #hide
    zero_ = findall(iszero, truth) #hide
    barplot!(ax, real, included[real]; color = BLUE, strokewidth = 0, width = 0.6, label = "really isn't zero") #hide
    barplot!(ax, zero_, included[zero_]; color = GRAY, strokewidth = 0, width = 0.6, label = "really is zero") #hide
    ylims!(ax, 0, 1.05) #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide
