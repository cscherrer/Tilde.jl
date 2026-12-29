# Does ZigZagBoomerang 0.13 install and run on Julia 1.14? Run with
# `julia +rc --project=zzbenv`.
using ZigZagBoomerang, SparseArrays, LinearAlgebra

function zzb_probe()
    d = 2
    ∇ϕ(x, i) = x[i]                     # standard normal target, partial i
    t0, x0, θ0 = 0.0, randn(d), randn(d)
    Z = ZigZag(sparse(1.0I, d, d), zeros(d))
    trace, final, (acc, num) = spdmp(∇ϕ, t0, x0, θ0, 100.0, fill(1.0, d), Z)
    (version = VERSION, zzb = pkgversion(ZigZagBoomerang), events = length(trace))
end

zzb_probe()
