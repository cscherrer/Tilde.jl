# # Plain Julia Without Compromise
#
# Tilde lowers `@model` bodies through `Base.JuliaLowering`, giving you real
# Julia lexical scoping, zero-overhead submodel composition, overflow-proof link
# canonicalization, and compile-time protection against accidental heap-allocated
# `Core.Box` closures.

using Tilde
using CairoMakie #hide
import ForwardDiff

CairoMakie.activate!(type = "svg"); #hide

# ## 1. Overflow-Proof Automatic Link Canonicalization
#
# In IEEE `Float64`, `1.0 / (1.0 + exp(-50.0))` rounds to `1.0`, causing a naive
# `Bernoulli(1 / (1 + exp(-η)))` likelihood to evaluate to `-Inf` at `y = false`
# and break gradient-based samplers. Tilde's `MeasureTheory.Symbolic` pass
# automatically rewrites inverse-link expressions to `MeasureTheory`'s canonical
# log/logit parameterizations (`logitp`, `logσ`, `logλ`):

naive_p    = 1.0 / (1.0 + exp(-50.0))
naive_logd = logdensityof(Bernoulli(naive_p), false)

m_canonical = @model η begin
    s ~ Normal(0.0, 1.0)
    y ~ Bernoulli(1 / (1 + exp(-η)))
end;

tilde_logd = logdensityof(m_canonical(50.0) | (y = false,), (s = 0.0,)) - logdensityof(Normal(0.0, 1.0), 0.0)
(naive_float64_logd = naive_logd, tilde_canonical_logd = round(tilde_logd; digits = 4))

# Sweeping linear predictors $\eta \in [-10, 75]$ shows naive `Float64`
# cliff-diving to `-Inf` at $\eta \approx 36.7$, while Tilde's canonicalized
# `@model` tracks the exact analytical log-likelihood $-\log(1 + e^\eta)$ smoothly:

let #hide
    fig = Figure(size = (760, 365), figure_padding = 15) #hide
    ηs = collect(range(-10.0, 75.0; length = 180)) #hide
    s0_lp = logdensityof(Normal(0.0, 1.0), 0.0) #hide
    tilde_lps = [logdensityof(m_canonical(η) | (y = false,), (s = 0.0,)) - s0_lp for η in ηs] #hide
    naive_lps = [logdensityof(Bernoulli(1.0 / (1.0 + exp(-η))), false) for η in ηs] #hide
    fin = isfinite.(naive_lps) #hide
    ax = Axis(fig[1, 1]; title = "Overflow-Proof Link Canonicalization: log P(y = false | η) vs η", titlesize = 13, xlabel = "Linear predictor η", ylabel = "Log-likelihood log P(y = false | η)") #hide
    lines!(ax, ηs, tilde_lps; color = :steelblue, linewidth = 3.0, label = "Tilde canonicalized @model (exact ∀ η)") #hide
    lines!(ax, ηs[fin], naive_lps[fin]; color = :darkorange, linestyle = :dash, linewidth = 2.4, label = "Naive Float64 1 / (1 + exp(-η))") #hide
    vlines!(ax, [36.74]; color = :crimson, linestyle = :dot, linewidth = 2.2, label = "Float64 precision cliff (η ≈ 36.7 → -Inf)") #hide
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 9.5, tellwidth = false, patchsize = (16, 9), colgap = 14, rowgap = 3) #hide
    rowgap!(fig.layout, 1, 6) #hide
    fig #hide
end #hide

# ## 2. Zero-Allocation Composable Submodels & Dual Differentiation
#
# Hierarchical submodels inline hygienically at staging time with prefixed
# `SitePath`s, and `PowerMeasure` / `For` sites use scalar first-element-typed
# accumulators so `ForwardDiff.Dual` evaluation allocates **0 bytes**:

prior_block = @model d begin
    β ~ Normal(0.0, 2.0)^d
end;

regression = @model (sub, X, y) begin
    n, d = size(X)
    p ~ sub(d = d)
    y ~ For(1:n) do i
        Normal(sum(X[i, k] * p.β[k] for k in 1:d), 1.0)
    end
end;

X_demo = [1.0 0.5; -1.0 2.0; 0.3 -0.7; 1.5 1.1]
y_demo = [1.2, 0.4, -0.3, 2.1]
post_reg = regression(prior_block, X_demo, y_demo) | (y = y_demo,)

_dual_alloc(post, pars) = @allocated logdensityof(post, pars); #hide
dual_pars = (p = (β = [ForwardDiff.Dual(0.8, 1.0, 0.0), ForwardDiff.Dual(0.3, 0.0, 1.0)],),)
logdensityof(post_reg, dual_pars)

(
    dual_val = logdensityof(post_reg, dual_pars),
    dual_alloc_bytes = _dual_alloc(post_reg, dual_pars),
)

# Evaluating the inlined submodel posterior surface and `0`-byte `ForwardDiff`
# gradient field over `(p.β[1], p.β[2])`:

let #hide
    fig = Figure(size = (760, 320), figure_padding = 15) #hide
    b1g = collect(range(-0.6, 2.4; length = 90)) #hide
    b2g = collect(range(-0.8, 1.8; length = 90)) #hide
    zmat = [logdensityof(post_reg, (p = (β = [b1, b2],),)) for b1 in b1g, b2 in b2g] #hide
    ax = Axis(fig[1, 1]; title = "Inlined Submodel Log-Posterior & 0-Byte ForwardDiff.Dual Gradient Field", titlesize = 12.5, xlabel = "Submodel parameter p.β[1]", ylabel = "Submodel parameter p.β[2]") #hide
    cf = contourf!(ax, b1g, b2g, zmat; levels = 14, colormap = :Blues) #hide
    for u in range(-0.3, 2.1; length = 7), v in range(-0.5, 1.5; length = 6) #hide
        dv = logdensityof(post_reg, (p = (β = [ForwardDiff.Dual(u, 1.0, 0.0), ForwardDiff.Dual(v, 0.0, 1.0)],),)) #hide
        g1, g2 = ForwardDiff.partials(dv, 1), ForwardDiff.partials(dv, 2) #hide
        gn = hypot(g1, g2) #hide
        if gn > 1e-6 #hide
            s = 0.14 * min(1.0, gn / 4.0) / gn #hide
            lines!(ax, [u, u + s * g1], [v, v + s * g2]; color = :crimson, linewidth = 1.8) #hide
            scatter!(ax, [u + s * g1], [v + s * g2]; color = :crimson, markersize = 5) #hide
        end #hide
    end #hide
    Colorbar(fig[1, 2], cf; label = "logdensityof(post_reg, θ)") #hide
    fig #hide
end #hide

# ## 3. Compile-Time `BoxedCaptureError` Diagnostics
#
# In standard Julia, reassigning a local variable that is also captured by an
# inner closure forces the compiler to heap-allocate a `Core.Box`, silently
# destroying type stability inside MCMC hot loops. Tilde catches boxed captures
# at `@model` expansion time with a clear, actionable `BoxedCaptureError` (which
# can be opted into explicitly via `@allow_boxed_captures` when intended):

err = try
    @eval @model n begin
        acc = 0.0
        f = x -> x + acc
        acc = 1.0
        y ~ Normal(f(2.0), 1.0)
    end
    nothing
catch e
    e isa LoadError ? e.error : e
end

(error_type = typeof(err), message = sprint(showerror, err))
