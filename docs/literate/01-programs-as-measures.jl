# # Programs as Measure Algebra
#
# Most probabilistic programming languages identify a program with a *normalized
# probability density*. Tilde instead compiles each `@model` into an algebraic
# **measure expression** in `MeasureTheory.Symbolic`, where improper measures,
# mass-preserving projections, and singular pushforwards obey exact equations.

using Tilde
using CairoMakie #hide
import MeasureTheory.Symbolic as MTS
using Random: Xoshiro

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Unifying `For` Combinators and Imperative `for` Loops
#
# Whether you write a functional `For(1:n) do i ... end` combinator or an
# imperative `for i in 1:n; y[i] ~ ...; end` loop, Tilde proves loop independence
# and lowers both programs to alpha-identical `IndexedProduct` expressions:

m_combinator = @model (μ, σ, n) begin
    y ~ For(1:n) do i
        Normal(μ[i], σ)
    end
    return y
end;

m_imperative = @model (μ, σ, n) begin
    y = zeros(n)
    for i in 1:n
        y[i] ~ Normal(μ[i], σ)
    end
    return y
end;

μ_vec = [1.0, -0.5, 2.0, 0.25]
sym_comb = MTS.simplify(return_measure_sym(m_combinator(μ_vec, 1.5, 4)))
sym_loop = MTS.simplify(return_measure_sym(m_imperative(μ_vec, 1.5, 4)))

(MTS.alphaequiv(sym_comb, sym_loop), sym_loop)

# Because the binder `i` is mathematically transparent, `MeasureTheory.Symbolic`
# projects onto finite coordinate subsets `(1, 3)` via [`marginal`](@ref) without
# touching unused indices, collapses `i`-invariant loops to `Normal(m0, σ)^n`,
# and distinguishes independent products from sequential `Scan` loops:

proj_13 = marginal(m_imperative(μ_vec, 1.5, 4), :y; indices = (1, 3))

m_iid_loop = @model (m0, σ, n) begin
    y = zeros(n)
    for i in 1:n
        y[i] ~ Normal(m0, σ)
    end
    return y
end;

m_markov = @model (σ, n) begin
    y = zeros(n)
    y[1] ~ Normal(0.0, σ)
    for i in 2:n
        y[i] ~ Normal(0.85 * y[i - 1], σ)
    end
    return y
end;

(
    collapsed_iid = return_measure(m_iid_loop(2.0, 0.5, 100)),
    markov_factor = only(model_semantics(m_markov).trace_measure.factors),
)

# Plotting the projected `(y₁, y₃)` marginal density alongside trajectories from
# the independent `IndexedProduct` loop vs the autoregressive `Scan` loop:

let #hide
    fig = Figure(size = (880, 380), figure_padding = 15) #hide
    y1g = collect(range(-3.0, 5.0; length = 90)) #hide
    y3g = collect(range(-2.0, 6.0; length = 90)) #hide
    z13 = [exp(logdensityof(proj_13, (u, v))) for u in y1g, v in y3g] #hide
    ax1 = Axis(fig[1, 1]; title = "Finite Projection marginal(..., :y; indices = (1, 3))", titlesize = 12.5, xlabel = "Coordinate y₁ (μ₁ = 1.0)", ylabel = "Coordinate y₃ (μ₃ = 2.0)") #hide
    contourf!(ax1, y1g, y3g, z13; levels = 12, colormap = :Blues) #hide
    scatter!(ax1, [1.0], [2.0]; color = :crimson, marker = :xcross, markersize = 12, label = "Exact mean (1.0, 2.0)") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9)) #hide
    ax2 = Axis(fig[1, 2]; title = "IndexedProduct (Independent) vs Scan (Markov AR(1))", titlesize = 12.5, xlabel = "Index i", ylabel = "y[i]") #hide
    ts = collect(1:28) #hide
    for k in 1:3 #hide
        lines!(ax2, ts, predict(Xoshiro(10 + k), m_iid_loop(0.0, 0.55, 28)); color = (:gray50, 0.55), linestyle = :dash, linewidth = 1.5, label = k == 1 ? "IndexedProduct (i.i.d.)" : nothing) #hide
        lines!(ax2, ts, predict(Xoshiro(20 + k), m_markov(0.55, 28)); color = (:steelblue, 0.85), linewidth = 2.2, label = k == 1 ? "Scan (y[i] ~ N(0.85 y[i-1], σ))" : nothing) #hide
    end #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.0, tellwidth = false, patchsize = (15, 9), rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Mass-Preserving Projection & Improper Measures
#
# In a general measure calculus, projecting out an unused coordinate multiplies
# by its total mass: $(\pi_X)_*(\mu \otimes \nu) = \nu(Y)\,\mu$. Tilde preserves
# exact infinite mass when projecting out `Lebesgue()`, and induces the exact
# marginal-likelihood potential $Z(K(\theta)) = e^\theta$ when eliminating an
# unnormalized kernel `x ~ weightedmeasure(θ, Exponential(1.0))`:

m_improper = @model begin
    x ~ Normal()
    y ~ Lebesgue()
    return x
end;

m_dependent_mass = @model begin
    θ ~ Normal(0.0, 1.0)
    x ~ weightedmeasure(θ, Exponential(1.0))
    return θ
end;

ret_θ = return_measure(m_dependent_mass())
(
    improper_mass = massof(return_measure(m_improper())),
    induced_potential_term = MTS.simplify(return_measure_sym(m_dependent_mass())),
    logd_at_1_5 = logdensityof(ret_θ, 1.5),
)

# Plotting the induced density of `return_measure(m_dependent_mass())` against the
# base `Normal(0, 1)` prior shows how eliminating `x` tilts the measure by $e^\theta$
# (shifting the peak to $\theta = 1$ and scaling total mass to $e^{1/2} \approx 1.65$):

let #hide
    fig = Figure(size = (740, 355), figure_padding = 14) #hide
    θg = range(-3.2, 4.2; length = 260) #hide
    ax = Axis(fig[1, 1]; title = "Mass-Preserving Projection Induces Marginal Potential e^θ", titlesize = 13, xlabel = "θ", ylabel = "Density wrt Lebesgue") #hide
    lines!(ax, θg, [exp(logdensityof(Normal(0.0, 1.0), u)) for u in θg]; color = :gray45, linestyle = :dash, linewidth = 2.2, label = "Base prior Normal(0, 1)  (mass = 1)") #hide
    lines!(ax, θg, [exp(logdensityof(ret_θ, u)) for u in θg]; color = :steelblue, linewidth = 2.7, label = "Projected return_measure  e^θ · Normal(0, 1)  (mass = √e ≈ 1.65)") #hide
    vlines!(ax, [0.0, 1.0]; color = [:gray45, :steelblue], linestyle = :dot, linewidth = 1.8) #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 3. Variable Sharing `(x, x)` vs Independence `(x, y)`
#
# Returning `(x, x)` pushes a 1D `Normal()` forward onto the diagonal of $\mathbb{R}^2$
# (mutually singular with 2D Lebesgue measure!), whereas drawing `x` and `y`
# independently fills $\mathbb{R}^2$ with $\mathcal{N}(0,1) \otimes \mathcal{N}(0,1)$:

m_shared = @model begin
    x ~ Normal()
    return (x, x)
end;

m_indep = @model begin
    x ~ Normal()
    y ~ Normal()
    return (x, y)
end;

s_sym = MTS.simplify(return_measure_sym(m_shared()))
i_sym = MTS.simplify(return_measure_sym(m_indep()))
leb2  = MTS.Product(Lebesgue(), Lebesgue())

(
    shared_singular_wrt_leb2 = MTS.is_mutually_singular(s_sym, leb2),
    indep_singular_wrt_leb2  = MTS.is_mutually_singular(i_sym, leb2),
)

let #hide
    fig = Figure(size = (840, 365), figure_padding = 15) #hide
    pts_s = [rand(Xoshiro(100 + k), return_measure(m_shared())) for k in 1:220] #hide
    pts_i = [rand(Xoshiro(300 + k), return_measure(m_indep()))  for k in 1:220] #hide
    ax1 = Axis(fig[1, 1]; title = "Diagonal Sharing (x, x): Singular wrt Lebesgue²", titlesize = 12.5, xlabel = "First coordinate", ylabel = "Second coordinate", limits = ((-3.3, 3.3), (-3.3, 3.3)), aspect = 1) #hide
    lines!(ax1, [-3.2, 3.2], [-3.2, 3.2]; color = (:crimson, 0.35), linewidth = 2.0) #hide
    scatter!(ax1, first.(pts_s), last.(pts_s); color = (:crimson, 0.65), markersize = 7, label = "220 draws on 1D diagonal") #hide
    Legend(fig[2, 1], ax1; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9)) #hide
    ax2 = Axis(fig[1, 2]; title = "Product (x, y): Normal(0,1) ⊗ Normal(0,1)", titlesize = 12.5, xlabel = "First coordinate", ylabel = "Second coordinate", limits = ((-3.3, 3.3), (-3.3, 3.3)), aspect = 1) #hide
    scatter!(ax2, first.(pts_i), last.(pts_i); color = (:steelblue, 0.65), markersize = 7, label = "220 draws in ℝ²") #hide
    Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (15, 9)) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide
