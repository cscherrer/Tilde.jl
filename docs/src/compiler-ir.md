```@meta
CurrentModule = Tilde
```

# Compiler & Measure IR Architecture

Tilde separates **program analysis and staged code generation** (owned by `Tilde.jl`) from **mathematical measure algebra and symbolic reasoning** (owned by `MeasureTheory.jl`).

```text
@model syntax
  │
  ▼  1. Base.JuliaLowering Front-End (`src/frontend/`, `src/codegen/captures.jl`)
  │     • Exact lexical scope resolution (`BindingId`)
  │     • Rejects boxed mutable captures at macro time (`BoxedCaptureError`)
  │
  ▼  2. Level 1 Structured Program IR (`L1Model`, `src/ir/level1.jl`)
  │     • Preserves transparent `L1Lambda` ASTs alongside fallback RGFs
  │     • Canonicalizes inverse-link parameterizations (`logitp`, `logσ`, `logλ`)
  │     • Inlines concrete submodels hygienically (`src/ir/inline.jl`)
  │
  ├──▶ 3a. Semantic Lowering to MeasureTheory.Symbolic (`src/lowering/`)
  │        • Produces `ModelSemantics(trace_measure, return_map, site_maps, ...)`
  │        • Unifies `For` and proven-independent `for` loops to `IndexedProduct`
  │        • Recognizes first-order Markov loops as `Scan`
  │        • Runs `Metatheory.jl` v3 equality saturation & query-directed extraction
  │        • Emits 0-byte `@generated` `logdensity_rel` and closed-form measures
  │
  ├──▶ 3b. Multi-Stage Sufficient-Statistic Compilation (`src/lowering/staged_logdensity.jl`)
  │        • Bridges `MeasureTheory.Symbolic` log-densities to `MeasureTheory.SymbolicCodegen`
  │        • Discovers distribution-agnostic variable separation (`STAGE_MODEL_ARGS`, `STAGE_CONDITION`, `STAGE_EVAL`)
  │        • Stabilizes reductions via centered `Welford`, 3-stage thin-`QR`, and 512-chunk IEEE `SumLog`
  │        • Fuses per-stage data reductions & short-circuiting `AllTrue` support guards into single passes
  │        • Compiles 0-byte `CompiledLogDensity` RGFs with content-hashed `recondition` cache reuse
  │
  └──▶ 3c. Level 2 & Level 3 Imperative Staged Codegen (`src/ir/level2.jl`, `level3.jl`)
           • Classifies `L2MapLoop` vs stateful `L2UnfoldLoop`
           • Backward liveness & dead-write elimination per primitive config
           • Allocation-free `ForwardDiff.Dual` accumulators for `PowerMeasure` and `For`
```

## Two Hard Architectural Invariants

1. **Zero Tilde Leakage into `MeasureTheory`:** Every symbolic variable, binder (`@λ`), measure constructor (`Joint`, `SymBind`, `IndexedProduct`, `SymPushforward`, `LogWeight`, `Scale`, `Scan`), equational theory, and query in `MeasureTheory.Symbolic` is usable and tested without importing `Tilde`.
2. **E-Graph Independence of Mathematical IR:** `MeasureTheory.Symbolic` terms are plain `TermInterface.jl` v2 algebraic data structures that support alpha-canonicalization, capture-avoiding substitution, and direct `materialize` evaluation without requiring an e-graph. Equality saturation is a reasoning engine over those terms, invoked selectively by `optimize`, `simplify`, `samplingplan`, and `densityplan`.
