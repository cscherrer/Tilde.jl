# Probe: can a runtime-selected jump table of @goto's resume inside loops?

# 1. Jump table into a `while` loop with hoisted state: should work.
function resume_while(state::Int, i0::Int, n::Int)
    i = i0
    acc = 0
    state == 1 && @goto L1
    state == 2 && @goto L2
    i = 1
    while i <= n
        @label L1
        acc += i
        @label L2
        acc += 100
        i += 1
    end
    return acc
end
probe_while() = (start = resume_while(0, 1, 3), resume_L2_i3 = resume_while(2, 3, 3), resume_L1_i2 = resume_while(1, 2, 3))
probe_while()
