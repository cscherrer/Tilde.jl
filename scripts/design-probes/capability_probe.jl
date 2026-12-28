# Capabilities as plain functions with a sentinel fallback: is the
# compatibility check folded away at compile time? Run with `julia +rc`.
using InteractiveUtils

struct NoFactorization end
struct Factorization{F,I}
    term::F
    indices::I
end

# Default: capability not available (any measure)
factorization(μ) = NoFactorization()

struct ProductLike{V}
    xs::V
end
factorization(μ::ProductLike) = Factorization(i -> -abs2(μ.xs[i]), eachindex(μ.xs))

struct Opaque end

# An algorithm that requires the capability
function subsampled_estimate(μ, S)
    f = factorization(μ)
    f isa NoFactorization && throw(ArgumentError("measure lacks capability `factorization`"))
    n = length(f.indices)
    return n / length(S) * sum(f.term(i) for i in S)
end

function capability_probe()
    μ = ProductLike(randn(100))
    ci = only(code_typed(subsampled_estimate, (typeof(μ), UnitRange{Int}))).first
    has_branch_on_cap = any(st -> st isa Core.GotoIfNot &&
                            occursin("NoFactorization", string(ci.code[st.cond.id])), ci.code)
    err = try
        subsampled_estimate(Opaque(), 1:3); "no error"
    catch e
        sprint(showerror, e)
    end
    (value = subsampled_estimate(μ, 1:10), runtime_capability_branch = has_branch_on_cap,
     opaque_error = err)
end

capability_probe()
