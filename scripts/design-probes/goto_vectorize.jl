# Does a resumable jump-table entry into a loop body cost us LLVM vectorization?
using InteractiveUtils

function plain_sum(x::Vector{Int})
    acc = 0
    @inbounds for i in eachindex(x)
        acc += x[i]
    end
    return acc
end

# Same loop, plus a second entry point into the body (resume at saved i, acc)
function jt_sum(x::Vector{Int}, state::Int, i0::Int, acc0::Int)
    acc = acc0
    i = i0
    state == 1 && @goto L1
    i = 1
    acc = 0
    while i <= length(x)
        @label L1
        @inbounds acc += x[i]
        i += 1
    end
    return acc
end

# Alternative: resume by calling a structured loop with explicit carried state
function resume_sum(x::Vector{Int}, i0::Int, acc0::Int)
    acc = acc0
    @inbounds for i in i0:lastindex(x)
        acc += x[i]
    end
    return acc
end

has_vector_ops(f, types) = occursin(r"<\d+ x i64>", sprint(code_llvm, f, types))

using BenchmarkTools

# Loop written as a higher-order function with explicit carried state
step_sum(x::Vector{Int}, i0::Int = 1, acc0::Int = 0) =
    foldl(+, @view(x[i0:end]); init = acc0)

function probe_vectorize(n = 10^6)
    x = rand(1:100, n)
    (
        same_result = plain_sum(x) == jt_sum(x, 0, 0, 0) == resume_sum(x, 1, 0),
        resume_ok = jt_sum(x, 1, 500, sum(x[1:499])) == plain_sum(x),
        vectorized = (
            plain = has_vector_ops(plain_sum, (Vector{Int},)),
            jump_table = has_vector_ops(jt_sum, (Vector{Int}, Int, Int, Int)),
            structured_resume = has_vector_ops(resume_sum, (Vector{Int}, Int, Int)),
        ),
        step_ok = step_sum(x) == plain_sum(x) && step_sum(x, 500, sum(x[1:499])) == plain_sum(x),
        step_vectorized = has_vector_ops(step_sum, (Vector{Int}, Int, Int)),
        median_μs = (
            plain = 1e6 * median(@benchmark(plain_sum($x))).time / 1e9,
            jump_table = 1e6 * median(@benchmark(jt_sum($x, 0, 0, 0))).time / 1e9,
            structured_resume = 1e6 * median(@benchmark(resume_sum($x, 1, 0))).time / 1e9,
            step_fn = 1e6 * median(@benchmark(step_sum($x, 1, 0))).time / 1e9,
        ),
    )
end

probe_vectorize()
