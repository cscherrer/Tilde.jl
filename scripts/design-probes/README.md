# Design probes

Small experiments behind the measured claims in
`docs/superpowers/specs/2026-12-28-tilde-revival-design.md` (§3). Each file defines
functions and calls one at the bottom. Run from this directory.

## Environment

The Julia 1.14 probes need a throwaway environment with:

```julia
# julia +rc   (or any Julia 1.14)
using Pkg
Pkg.activate(; temp = true)
Pkg.add(["RuntimeGeneratedFunctions", "BenchmarkTools", "JuliaVariables",
         "MLStyle", "MacroTools", "Accessors"])
```

The goto probes need only Base and BenchmarkTools, and run on 1.13 or 1.14.

## Files

| File | Julia | What it shows |
|---|---|---|
| `goto_probe.jl` | 1.13+ | Jump table into a `while` loop works; `@goto` into a `for` body **crashes Julia** (expected; run it in a separate process). |
| `goto_while.jl` | 1.13+ | The working `while` part of the above, alone. |
| `goto_vectorize.jl` | 1.13+ | Vectorization check plus timings of plain / jump-table / structured-resume / fold loops (`probe_vectorize(n)`). |
| `goto_bench2.jl` | 1.13+ | Same timings with every argument a runtime value (no constant folding). |
| `opaque_probe.jl` | 1.14 | RGF `closures_to_opaque` inside `@generated`: ~70× slower, not inferred. |
| `rgf_closure_probe.jl` | 1.14 | Lambdas lifted to RGFs + generic `Closure`: inferred, same allocations. |
| `rgf_closure_check.jl` | 1.14 | Same un-inlined calls in typed code; repeated minimum times. |
| `rgf_llvm_diff.jl` | 1.14 | Normalized LLVM IR identical to the plain function. |
| `jl114_scope_probe.jl` | 1.14 | JuliaLowering up to `resolve_scopes`: unique binding ids, `for` desugaring. |
| `jl114_capture_probe.jl` | 1.14 | `BindingInfo` flags for captured-and-reassigned variables. |
| `scope_oracle.jl` | 1.13 | `code_lowered` slot names are not a clean binding map. |
| `jv114_probe.jl` | 1.14 | Current front-end dependencies load and work on 1.14. |
| `capability_probe.jl` | 1.14 | Capabilities as plain functions with sentinel fallbacks: the check folds at compile time; a missing capability errors clearly. |
| `zzb114_probe.jl` | 1.14 | ZigZagBoomerang 0.13.1 installs and runs (sparse ZigZag, standard normal target). |
