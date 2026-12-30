```@meta
CurrentModule = Tilde
```

# Compiler & Measure IR Architecture

Tilde separates **program syntax, lexical scope, trace addressing, and staged Julia code generation** (owned by `Tilde.jl`) from **mathematical measure algebra, symbolic simplification, and multi-stage reduction compilation** (owned by `MeasureTheory.jl`).

```mermaid
flowchart TD
    A["@model surface syntax"] --> B["1. Front-End & Closure Lifting (Tilde: src/frontend/, src/codegen/)"]
    B --> C["2. Level 1 Structured Program IR (Tilde: L1Model, src/ir/)"]
    C --> T["Program Transformations (Tilde: predictive, prior, parameterize, intervene)"]
    T --> C
    C --> D["3a. Semantic Lowering (Tilde: src/lowering/ -> ModelSemantics)"]
    D --> E["MeasureTheory.Symbolic CAS (e-graph saturation, disintegration, densityplan, samplingplan)"]
    E --> F["Multi-Stage Reduction Compiler (MeasureTheory.Symbolic: StageEnv, Welford, QR, SumLog)"]
    F --> G["0-byte CompiledLogDensity & @generated logdensity_rel (Tilde)"]
    C --> H["3b. Residual Imperative Codegen (Tilde: src/ir/level2.jl, level3.jl)"]
```

## Pipeline Stages and Package Ownership

### 1. Front-End Scope Resolution & Closure Lifting (`Tilde`: `src/frontend/`, `src/codegen/`)
- **`Base.JuliaLowering` front-end (`src/frontend/lowering.jl`)**: Resolves exact lexical bindings (`BindingId`) across nested scopes before any IR construction.
- **Macro-time capture safety (`src/codegen/captures.jl`)**: Rejects boxed mutable local captures at macro expansion time (`BoxedCaptureError`) so model execution never allocates heap boxes silently.
- **Zero-overhead closure lifting (`src/codegen/closures.jl`)**: Lifts inner closures bottom-up on `LoweredSyntax` into module-cached `RuntimeGeneratedFunction`s wrapped in `Tilde.Closure` *before* constructing `L1Model`, while `display_body` unsugars lowered AST constructs back into idiomatic surface Julia for display.

### 2. Level 1 Program IR, Transformations & Staging-Time Inlining (`Tilde`: `src/ir/`)
- **Structured `L1Model` (`src/ir/level1.jl`)**: Preserves transparent `L1Lambda` ASTs alongside fallback RGFs, tracks explicit site optics and `BindingMeta`, and canonicalizes top-level inverse-link parameterizations (`logitp`, `logσ`, `logλ`; lambda bodies inside `For` are canonicalized later during symbolic lowering so fallback RGF signatures remain consistent).
- **First-class `L1Model -> L1Model` program transformations (`src/composability/transforms.jl`, `combinators.jl`)**: Syntactic and causal transformations — [`predictive`](@ref), [`prior`](@ref), [`parameterize`](@ref), and [`intervene`](@ref) — rewrite `L1Model` directly and return ordinary `Model`s.
- **Staging-time submodel inlining (`src/ir/inline.jl`)**: Once concrete `(argsT, obsT, parsT)` types are known at query or staging time, `inline_submodels` hygienically splices submodels and higher-order `ModelClosure` arguments across arbitrarily nested layers, keyed on `(module, body_id, closure_arg_schema)` so finite self-applications (`observe(prior = observe(...))`) inline completely while true recursive loops remain guarded. Single-site identity-return wrappers unwrap automatically when conditioned on scalar/array observations.

### 3a. Semantic Lowering to `MeasureTheory.Symbolic` (`Tilde` $\longrightarrow$ `MeasureTheory`)
- **Semantic lowering (`Tilde`: `src/lowering/`)**: Lowers `L1Model` into `ModelSemantics(trace_measure, return_map, site_maps, arg_vars, site_order, ...)`:
  - Unifies `For` combinators and proven-independent imperative `for` loops into 1-based `MeasureTheory.Symbolic.IndexedProduct` terms.
  - Lowers [`markov_chain`](@ref) and first-order autoregressive loops into `MeasureTheory.Symbolic.Scan`.
  - Flattens hierarchical `SitePath`s (`(:f, :α)`) into stage variables for symbolic algebra while reconstructing nested `NamedTuple` traces (`GaussianTraceMeasure`, `_pack_paths_nested_nt`) at the user boundary.
- **Algebraic reasoning (`MeasureTheory.Symbolic`)**: Owns the symbolic measure terms (`Joint`, `SymBind`, `IndexedProduct`, `SymPushforward`, `LogWeight`, `Scale`, `Superpose`, `Scan`, `Conditioned`, `LogDensityRel`), `Metatheory.jl` v3 equality saturation, and query-directed extraction (`optimize`, `simplify`, `samplingplan`, `densityplan`). Tilde emits 0-byte `@generated` `logdensity_rel` evaluators directly from `MeasureTheory.Symbolic.densityplan` without `invokelatest`.
- **Transitional symbolic bridges (`Tilde`: `src/lowering/integrate.jl`)**: Multi-stage Giry-monad return collapse, affine-Gaussian DAG posterior/marginal elimination, and `Scan` forward-filtering log-evidence helpers currently reside in `src/lowering/integrate.jl` as transitional passes slated to migrate upstream into `MeasureTheory.Symbolic`.

### 3b. Multi-Stage Sufficient-Statistic Compilation (`Tilde` $\longrightarrow$ `MeasureTheory.Symbolic`)
- **Binding classification (`Tilde`: `src/lowering/staged_logdensity.jl`)**: Specializes higher-order callable, model, and measure arguments while classifying numeric model arguments, observations, and latent parameters into `MeasureTheory.Symbolic.StageEnv` (`STAGE_MODEL_ARGS`, `STAGE_CONDITION`, `STAGE_EVAL`), wrapping the compiled RGFs in [`CompiledLogDensity`](@ref) with content-hashed [`recondition`](@ref) cache reuse.
- **Reduction discovery & numerical stabilization (`MeasureTheory.Symbolic`)**: `compile_measure_logdensity`, `StagedPlan`, and `StagedRunner` in `MeasureTheory.Symbolic` perform distribution-agnostic stage separation, stabilize monoid reductions (centered `Welford`, 3-stage thin-`QR`, 512-chunk IEEE `SumLog`), fuse single-pass data reductions and short-circuiting `AllTrue` support guards, and emit allocation-free Stage-2 parameter expressions.

### 3c. Residual Imperative Staged Codegen (`Tilde`: `src/ir/level2.jl`, `level3.jl`)
- Models containing imperative constructs outside the algebraic symbolic fragment (`while` loops, arbitrary in-place array mutation) execute through Tilde's Level-2/Level-3 staged compiler, using backward liveness analysis, dead-write elimination per primitive configuration, and allocation-free `ForwardDiff.Dual` accumulators.

---

## Two Hard Architectural Invariants

1. **Zero Tilde Leakage into `MeasureTheory`:** Every symbolic variable, binder (`@λ`), measure constructor, equational theory, and staged reduction pass in `MeasureTheory.Symbolic` is usable and tested without importing `Tilde`.
2. **E-Graph Independence of Mathematical IR:** `MeasureTheory.Symbolic` terms are plain `TermInterface.jl` v2 algebraic data structures supporting alpha-canonicalization, capture-avoiding substitution, and direct `materialize` evaluation without requiring an e-graph; equality saturation is invoked selectively by `optimize`, `simplify`, `samplingplan`, and `densityplan`.
