# # Random functions
#
# A model can return anything, including a function. Then it's a distribution over functions.

using Tilde
using Random: Xoshiro
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

line = @model begin
    α ~ Normal(0, 2)
    β ~ Normal(0, 2)
    return x -> α + β * x
end

f = predict(Xoshiro(1), line())
f(10)

# ## Learning a function
#
# This model takes any distribution over functions, draws one, and observes it with some noise:

noisy = @model (functions, x, σ) begin
    f ~ functions
    y ~ For(x) do xi
        Normal(f(xi), σ)
    end
    return y
end;

# Some data from a straight line:

x = [-1.2, -0.9, -0.5, -0.1, 0.2]
y = 1.4 .- 0.8 .* x .+ 0.3 .* randn(Xoshiro(10), 5)

posterior = marginal(noisy(line(), x, 0.3) | (; y), :f);

# `posterior` is a distribution over functions too. Draw one and use it:

g = rand(Xoshiro(1), posterior)
g(2.5)

#-

let #hide
    xs = range(-1.5, 3; length = 60) #hide
    fig = Figure(size = (720, 340)) #hide
    ax1 = Axis(fig[1, 1]; title = "before", xlabel = "x", ylabel = "f(x)") #hide
    ax2 = Axis(fig[1, 2]; title = "after five observations", xlabel = "x") #hide
    for i in 1:40 #hide
        lines!(ax1, xs, predict(Xoshiro(i), line()).(xs); color = (GRAY, 0.55), linewidth = 1.2) #hide
        lines!(ax2, xs, rand(Xoshiro(i), posterior).(xs); color = (BLUE, 0.4), linewidth = 1.2) #hide
    end #hide
    scatter!(ax2, x, y; color = INK) #hide
    linkyaxes!(ax1, ax2); hideydecorations!(ax2; grid = false) #hide
    fig #hide
end #hide

# It also fits back into `noisy`, in place of `line()`. That gives predictions at new points:

future = noisy(posterior, [2.0, 3.0], 0.3)
predict(Xoshiro(3), future)

# ## Adding functions
#
# Suppose sales have a trend and also change with the seasons. You could write one big model, or add
# two small ones:

seasons = @model begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    return t -> a * cos(2π * t) + b * sin(2π * t)
end

trend_and_seasons = add_functions(line(), seasons());

# Nothing else has to change:

t = range(0, 3; length = 36)
sales = 1 .+ 0.8 .* t .+ sin.(2π .* t) .+ 0.4 .* randn(Xoshiro(6), 36)

fitted = marginal(noisy(trend_and_seasons, t, 0.4) | (y = sales,), :f);

#-

let #hide
    ts = range(0, 4; length = 200) #hide
    fig = Figure(size = (720, 340)) #hide
    ax = Axis(fig[1, 1]; xlabel = "year", ylabel = "sales") #hide
    band_and_median!(ax, ts, [rand(Xoshiro(i), fitted).(ts) for i in 1:400]; color = BLUE, label = "trend and seasons, 90% band") #hide
    scatter!(ax, t, sales; color = INK, label = "data") #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide

# There are also [`multiply_functions`](@ref), [`compose_functions`](@ref),
# [`shift_functions`](@ref), [`scale_functions`](@ref), and [`differentiate_functions`](@ref).
#
# ## Random distributions
#
# A model can return a distribution too. This one makes a coin with an unknown bias:

coins = @model begin
    p ~ Beta(2, 3)
    return Bernoulli(p)
end

predict(Xoshiro(1), coins()).p

# With 12 flips, it matters whether we use one coin or 12 different ones. In a program, that depends on
# where you put the line that picks the coin. It's the same here:

one_coin = @model begin
    coin ~ coins()
    x ~ coin^12
    return sum(x)
end

flip = @model begin
    coin ~ coins()
    x ~ coin
    return x
end

new_coin_each_time = @model begin
    x ~ For(1:12) do i
        flip()
    end
    return sum(x)
end;

# Tilde works out the distribution of the number of heads in each case:

return_measure(one_coin())

#-

return_measure(new_coin_each_time())

#-

@assert return_measure(one_coin()) isa BetaBinomial && return_measure(new_coin_each_time()) isa Binomial #hide

# The averages are the same, but the first one varies much more. If the one coin is unfair, all 12
# flips are affected.
