# Compare optimized LLVM IR of plain vs RGF-lifted versions, with names and
# metadata normalized away. Run with `julia +rc --project=env114`.
include("rgf_closure_probe.jl")
using .LiftedClosureProbe: plain_version, staged_version
using InteractiveUtils

function normalized_llvm(f, types)
    ir = sprint(io -> code_llvm(io, f, types; debuginfo = :none, raw = false, dump_module = false))
    lines = String[]
    for l in split(ir, '\n')
        s = strip(l)
        (isempty(s) || startswith(s, ";")) && continue
        s = replace(s, r"%[\w\.\"]+" => "%v", r"@[\w\.\"\#]+" => "@g", r"![\w\.]+(\s+![\w\.]+)?" => "", r"#\d+" => "")
        push!(lines, s)
    end
    lines
end

function llvm_diff()
    a = normalized_llvm(plain_version, (Vector{Float64},))
    b = normalized_llvm(staged_version, (Vector{Float64},))
    (plain_lines = length(a), staged_lines = length(b), identical = a == b,
     only_plain = setdiff(a, b)[1:min(end, 8)], only_staged = setdiff(b, a)[1:min(end, 8)])
end

llvm_diff()
