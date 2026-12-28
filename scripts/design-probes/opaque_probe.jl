# Julia 1.14: cost of RGF's closures_to_opaque inside a @generated function,
# for the kinds of closures model bodies contain (comprehension, map with a
# lambda capturing a local). Run with `julia +rc --project=env114`.
using RuntimeGeneratedFunctions, BenchmarkTools, Test
const C2O = RuntimeGeneratedFunctions.closures_to_opaque

const BODY = quote
    a = 1.5
    s1 = sum([x^2 + a for x in xs])
    s2 = sum(map(x -> x * a, xs))
    s1 + s2
end

plain_version(xs) = (a = 1.5; s1 = sum([x^2 + a for x in xs]); s2 = sum(map(x -> x * a, xs)); s1 + s2)

@generated function generated_opaque(xs)
    C2O(BODY)
end

function opaque_probe(n = 1000)
    xs = rand(n)
    inferred = try
        @inferred(generated_opaque(xs)); true
    catch
        false
    end
    (
        same = plain_version(xs) ≈ generated_opaque(xs),
        inferred_opaque = inferred,
        plain_ns = median(@benchmark(plain_version($xs))).time,
        opaque_ns = median(@benchmark(generated_opaque($xs))).time,
        plain_allocs = @allocated(plain_version(xs)),
        opaque_allocs = @allocated(generated_opaque(xs)),
    )
end

opaque_probe()
