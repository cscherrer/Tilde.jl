# Julia 1.14: closure-free staged codegen with RGF-backed lifted closures.
# Lambdas/comprehension bodies are turned into RGFs ahead of time (as @model
# would at macro time), captures become explicit leading arguments, and the
# @generated function only emits `Closure(rgf, captures)`: no opaque closures,
# no Core.Box. Run with `julia +rc --project=env114`.
module LiftedClosureProbe

using RuntimeGeneratedFunctions, BenchmarkTools, Test
RuntimeGeneratedFunctions.init(@__MODULE__)

# Defined once in the library: a generic closure over an RGF body.
struct Closure{F,C<:Tuple} <: Function
    f::F
    captures::C
end
@inline (c::Closure)(args...) = c.f(c.captures..., args...)

# "Macro time": one RGF per lambda, captured variables first.
const COMP_BODY = @RuntimeGeneratedFunction(:((a, x) -> x^2 + a))
const MAP_BODY = @RuntimeGeneratedFunction(:((a, x) -> x * a))

plain_version(xs) = (a = 1.5; s1 = sum([x^2 + a for x in xs]); s2 = sum(map(x -> x * a, xs)); s1 + s2)

# "Inference time": staged on argument types, emits closure-free code.
@generated function staged_version(xs)
    quote
        a = 1.5
        s1 = sum(collect(Base.Generator($Closure($COMP_BODY, (a,)), xs)))
        s2 = sum(map($Closure($MAP_BODY, (a,)), xs))
        s1 + s2
    end
end

function lifted_probe(n = 1000)
    xs = rand(n)
    inferred = try
        @inferred(staged_version(xs)); true
    catch
        false
    end
    plain_version(xs); staged_version(xs)
    (
        same = plain_version(xs) ≈ staged_version(xs),
        inferred_staged = inferred,
        plain_ns = median(@benchmark(plain_version($xs))).time,
        staged_ns = median(@benchmark(staged_version($xs))).time,
        plain_allocs = @allocated(plain_version(xs)),
        staged_allocs = @allocated(staged_version(xs)),
    )
end

end # module

LiftedClosureProbe.lifted_probe()
