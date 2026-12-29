# # Plain Julia Without Compromise
#
# Tilde lowers `@model` bodies through `Base.JuliaLowering`, giving you real
# Julia lexical scoping, zero-overhead submodel composition, overflow-proof link
# canonicalization, and compile-time protection against accidental heap-allocated
# `Core.Box` closures.

using Tilde
import ForwardDiff

# ## 1. Overflow-Proof Automatic Link Canonicalization
#
# In IEEE `Float64`, `1.0 / (1.0 + exp(-50.0))` rounds to `1.0`, causing a naive
# `Bernoulli(1 / (1 + exp(-η)))` likelihood to evaluate to `-Inf` at `y = false`
# and break gradient-based samplers. Tilde's `MeasureTheory.Symbolic` pass
# automatically rewrites inverse-link expressions to `MeasureTheory`'s canonical
# log/logit parameterizations (`logitp`, `logσ`, `logλ`):

naive_p = 1.0 / (1.0 + exp(-50.0))
naive_logd = logdensityof(Bernoulli(naive_p), false)

m_canonical = @model η begin
    s ~ Normal(0.0, exp(-500.0))
    y ~ Bernoulli(1 / (1 + exp(-η)))
end

post_extreme = m_canonical(50.0) | (y = false,)
tilde_logd = logdensityof(post_extreme, (s = 0.0,))

(naive_float64_logd = naive_logd, tilde_canonical_logd = tilde_logd)

# ## 2. Zero-Allocation Composable Submodels & Dual Differentiation
#
# Hierarchical submodels inline hygienically at staging time with prefixed
# `SitePath`s, and `PowerMeasure` / `For` sites use scalar first-element-typed
# accumulators so `ForwardDiff.Dual` evaluation allocates **0 bytes**:

prior_block = @model d begin
    β ~ Normal(0.0, 2.0)^d
end

regression = @model (sub, X, y) begin
    n, d = size(X)
    p ~ sub(d = d)
    y ~ For(1:n) do i
        Normal(sum(X[i, k] * p.β[k] for k in 1:d), 1.0)
    end
end

X_demo = [1.0 0.5; -1.0 2.0; 0.3 -0.7; 1.5 1.1]
y_demo = [1.2, 0.4, -0.3, 2.1]
post_reg = regression(prior_block, X_demo, y_demo) | (y = y_demo,)

_dual_alloc(post, pars) = @allocated logdensityof(post, pars)
dual_pars = (p = (β = [ForwardDiff.Dual(0.8, 1.0, 0.0), ForwardDiff.Dual(0.3, 0.0, 1.0)],),)
logdensityof(post_reg, dual_pars)

(
    dual_val = logdensityof(post_reg, dual_pars),
    dual_alloc_bytes = _dual_alloc(post_reg, dual_pars),
)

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
