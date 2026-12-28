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

# 2. Same, but jumping into a `for` loop body. Julia's lowering of `for`
#    introduces hidden iterator state, so this is the interesting case.
probe_for = quote
    function resume_for(state::Int, n::Int)
        acc = 0
        state == 1 && @goto L1
        for i in 1:n
            @label L1
            acc += 1
        end
        return acc
    end
end

function run_probes()
    out = Dict{String,Any}()
    out["while: start"] = resume_while(0, 1, 3)    # (1+100)+(2+100)+(3+100) = 306
    out["while: resume at L2, i=3"] = resume_while(2, 3, 3)  # 100 only
    out["for: define"] = try
        eval(probe_for)
        "defined"
    catch e
        sprint(showerror, e)
    end
    out["for: call state=1"] = try
        Base.invokelatest(resume_for, 1, 3)
    catch e
        sprint(showerror, e)
    end
    out
end

run_probes()
