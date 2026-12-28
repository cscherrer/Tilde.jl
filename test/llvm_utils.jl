# Optimized LLVM IR with names, metadata and debug info normalized away, so that
# two functions can be compared for identical code. Copied from
# `scripts/design-probes/rgf_llvm_diff.jl`.
using InteractiveUtils: code_llvm

function normalized_llvm(f, types)
    ir = sprint(io -> code_llvm(io, f, types; debuginfo = :none, raw = false, dump_module = false))
    lines = String[]
    for l in split(ir, '\n')
        s = strip(l)
        (isempty(s) || startswith(s, ";")) && continue
        s = replace(
            s,
            r"%[\w\.\"]+" => "%v",
            r"@[\w\.\"\#]+" => "@g",
            r"![\w\.]+(\s+![\w\.]+)?" => "",
            r"#\d+" => "",
        )
        push!(lines, s)
    end
    lines
end
