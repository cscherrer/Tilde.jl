include("goto_vectorize.jl")

# All scalar arguments interpolated as runtime values, so the jump table
# cannot be constant-folded away.
function bench_runtime_args(n)
    x = rand(1:100, n)
    s, i0, a0, one_ = 0, 0, 0, 1
    (
        plain = median(@benchmark(plain_sum($x))).time,
        jump_table = median(@benchmark(jt_sum($x, $s, $i0, $a0))).time,
        structured_resume = median(@benchmark(resume_sum($x, $one_, $a0))).time,
    )  # nanoseconds
end

(n4096_ns = bench_runtime_args(4096), n1024_ns = bench_runtime_args(1024))
