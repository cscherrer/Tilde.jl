# Is there any residual overhead in the RGF-lifted closures? Check inlining in
# typed code and compare minimum times over repeated trials.
# Run with `julia +rc --project=env114`.
include("rgf_closure_probe.jl")
using .LiftedClosureProbe: plain_version, staged_version
using BenchmarkTools, InteractiveUtils

# Calls left un-inlined in optimized typed code (method calls that survived).
function residual_calls(f, types)
    ci = only(code_typed(f, types; optimize = true)).first
    calls = String[]
    for stmt in ci.code
        if Meta.isexpr(stmt, :invoke)
            push!(calls, string(stmt.args[1] isa Core.CodeInstance ? stmt.args[1].def.def.name :
                                stmt.args[1] isa Core.MethodInstance ? stmt.args[1].def.name : stmt.args[1]))
        end
    end
    calls
end

function overhead_check(n = 1000; trials = 7)
    xs = rand(n)
    plain_min = Float64[]
    staged_min = Float64[]
    for _ in 1:trials            # interleave to cancel drift
        push!(plain_min, minimum(@benchmark(plain_version($xs))).time)
        push!(staged_min, minimum(@benchmark(staged_version($xs))).time)
    end
    (
        plain_invokes = residual_calls(plain_version, (Vector{Float64},)),
        staged_invokes = residual_calls(staged_version, (Vector{Float64},)),
        plain_min_ns = round.(plain_min; digits = 1),
        staged_min_ns = round.(staged_min; digits = 1),
    )
end

overhead_check()
