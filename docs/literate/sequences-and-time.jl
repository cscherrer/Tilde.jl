# # Sequences and time
#
# Sometimes data arrives a piece at a time, or each value depends on the one before.

using Tilde
using Random: Xoshiro
using Statistics: quantile
include(joinpath(pkgdir(Tilde), "docs", "plotting.jl")) #hide

# ## Learning as you go
#
# Today's posterior is tomorrow's prior. Julia already has a function for carrying a value through a
# sequence, and [`bayesian_update`](@ref) works with it:

flips = [true, true, false, true]

foldl(bayesian_update(Bernoulli), flips; init = Beta(1, 1))

# Use `accumulate` to keep every step:

accumulate(bayesian_update(Bernoulli), flips; init = Beta(1, 1))

# Here's the same thing with 100 flips of a coin that lands heads 70% of the time:

many_flips = rand(Xoshiro(2), 100) .< 0.7
steps = accumulate(bayesian_update(Bernoulli), many_flips; init = Beta(1, 1));

let #hide
    q(p) = [quantile([rand(Xoshiro(j), s) for j in 1:4000], p) for s in steps] #hide
    fig = Figure(size = (720, 320)) #hide
    ax = Axis(fig[1, 1]; xlabel = "flips so far", ylabel = "chance of heads") #hide
    band!(ax, 1:100, q(0.05), q(0.95); color = (BLUE, 0.2)) #hide
    lines!(ax, 1:100, q(0.5); color = BLUE, label = "posterior, 90% band") #hide
    hlines!(ax, [0.7]; color = GRAY, linestyle = :dash, linewidth = 1.5, label = "true value") #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide

# ## Something hidden that changes
#
# Often what we care about moves over time, and we only see a noisy version of it. This model covers
# all of those cases, because it doesn't say how the hidden state moves or how we see it:

hidden = @model (start, step, look, n) begin
    x ~ markov_chain(start, step, n)
    y ~ For(1:n) do t
        look(x[t])
    end
    return (; x, y)
end;

# Say the state drifts, and we count something whose rate depends on it, like calls to a help desk:

calls = hidden(Normal(0, 1), x -> Normal(0.9x, 0.35), x -> Poisson(exp(1 + x)), 40)
(; x, y) = predict(Xoshiro(17), calls)

draws = sample(Xoshiro(1), calls | (; y), 2_000);

#-

let #hide
    fig = Figure(size = (720, 340)) #hide
    ax = Axis(fig[1, 1]; xlabel = "hour", ylabel = "calls") #hide
    scatter!(ax, 1:40, y; color = INK, label = "calls received") #hide
    band_and_median!(ax, 1:40, [exp.(1 .+ d.x) for d in draws]; color = BLUE, label = "estimated rate, 90% band") #hide
    lines!(ax, 1:40, exp.(1 .+ x); color = GRAY, linestyle = :dash, linewidth = 1.8, label = "true rate") #hide
    legend_below!(fig, ax) #hide
    fig #hide
end #hide

# ## The same model, two famous special cases
#
# If every step is Normal, this is the model behind the Kalman filter:

drifting = hidden(Normal(0, 1), x -> Normal(0.9x, 0.35), x -> Normal(x, 0.5), 40);

# If the state jumps between a few values, it's a hidden Markov model:

stay_or_switch = [0.9 0.1; 0.2 0.8]
level = [-1.0, 1.0]

jumping = hidden(
    Categorical([0.5, 0.5]),
    s -> Categorical(stay_or_switch[s, :]),
    s -> Normal(level[s], 0.5),
    40,
);

# In both cases Tilde can sum over every possible path of the hidden state exactly. That gives the
# probability of the data under each model, so we can ask which one made it:

signal = predict(Xoshiro(15), jumping).y

log_evidence(jumping | (y = signal,)) - log_evidence(drifting | (y = signal,))

#-

@assert log_evidence(jumping | (y = signal,)) - log_evidence(drifting | (y = signal,)) > 2 #hide

# A positive number favors the jumping model, which is the right answer. Neither special case needed
# its own code.
#
# ## A sequence that never ends
#
# You don't have to say how long a sequence is. This model returns infinitely many values:

forever = @model begin
    μ ~ Normal(0, 1)
    x ~ InfiniteIID(Normal(μ, 1))
    return x
end

x = predict(Xoshiro(1), forever())
x[1], x[1_000_000_000]

# Each value is made when you first ask for it, and stays the same after that.
