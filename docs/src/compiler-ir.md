```@meta
CurrentModule = Tilde
```

# Compiler & Measure IR Architecture

Tilde separates **program syntax, lexical scope, trace addressing, and staged Julia code generation** (owned by `Tilde.jl`) from **mathematical measure algebra, symbolic simplification, and multi-stage reduction compilation** (owned by `MeasureTheory.jl`).

````@raw html
<svg viewBox="0 0 820 496" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Tilde and MeasureTheory Compiler and Measure IR Pipeline" style="max-width: 820px; width: 100%; height: auto; display: block; margin: 1.4rem auto; font-family: Lato, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
  <defs>
    <marker id="ir-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="currentColor" fill-opacity="0.65"/>
    </marker>
  </defs>

  <!-- Legend -->
  <g font-size="11.5" fill="currentColor" fill-opacity="0.85">
    <rect x="95" y="8" width="13" height="13" rx="3" fill="#3b82f6" fill-opacity="0.20" stroke="#3b82f6" stroke-width="1.4"/>
    <text x="114" y="18.5">Tilde.jl (Syntax &amp; IR)</text>

    <rect x="255" y="8" width="13" height="13" rx="3" fill="#8b5cf6" fill-opacity="0.20" stroke="#8b5cf6" stroke-width="1.4"/>
    <text x="274" y="18.5">L1 Program Transforms</text>

    <rect x="432" y="8" width="13" height="13" rx="3" fill="#0d9488" fill-opacity="0.22" stroke="#0d9488" stroke-width="1.4"/>
    <text x="451" y="18.5">MeasureTheory.Symbolic</text>

    <rect x="618" y="8" width="13" height="13" rx="3" fill="#d97706" fill-opacity="0.22" stroke="#d97706" stroke-width="1.4"/>
    <text x="637" y="18.5">Staged Machine Code</text>
  </g>

  <!-- Row 1: @model Surface Syntax -->
  <rect x="120" y="34" width="360" height="48" rx="8" fill="#3b82f6" fill-opacity="0.13" stroke="#3b82f6" stroke-opacity="0.78" stroke-width="1.6"/>
  <text x="300" y="54" text-anchor="middle" font-size="13.5" font-weight="700" fill="currentColor">@model Surface Syntax</text>
  <text x="300" y="72" text-anchor="middle" font-size="11.2" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.76">Julia AST · lexical scope · closures · submodels</text>

  <line x1="300" y1="82" x2="300" y2="105" stroke="currentColor" stroke-opacity="0.58" stroke-width="1.7" marker-end="url(#ir-arrow)"/>

  <!-- Row 2: Front-End & Closure Lifting -->
  <rect x="80" y="107" width="440" height="52" rx="8" fill="#3b82f6" fill-opacity="0.13" stroke="#3b82f6" stroke-opacity="0.78" stroke-width="1.6"/>
  <text x="300" y="128" text-anchor="middle" font-size="13.5" font-weight="700" fill="currentColor">1. Front-End &amp; Closure Lifting (Tilde)</text>
  <text x="300" y="147" text-anchor="middle" font-size="11" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.76">Base.JuliaLowering · BoxedCaptureError · lifted RGFs</text>

  <line x1="300" y1="159" x2="300" y2="182" stroke="currentColor" stroke-opacity="0.58" stroke-width="1.7" marker-end="url(#ir-arrow)"/>

  <!-- Row 3: Level 1 Structured Program IR + Program Transformations -->
  <rect x="80" y="184" width="440" height="56" rx="8" fill="#3b82f6" fill-opacity="0.13" stroke="#3b82f6" stroke-opacity="0.78" stroke-width="1.6"/>
  <text x="300" y="206" text-anchor="middle" font-size="13.5" font-weight="700" fill="currentColor">2. Level 1 Structured Program IR (Tilde: L1Model)</text>
  <text x="300" y="226" text-anchor="middle" font-size="11" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.76">inline_submodels · link canonicalization · site optics</text>

  <!-- Round-trip arrows to Program Transformations -->
  <line x1="520" y1="203" x2="566" y2="203" stroke="currentColor" stroke-opacity="0.58" stroke-width="1.6" marker-end="url(#ir-arrow)"/>
  <line x1="568" y1="221" x2="522" y2="221" stroke="currentColor" stroke-opacity="0.58" stroke-width="1.6" marker-end="url(#ir-arrow)"/>

  <rect x="568" y="180" width="238" height="64" rx="8" fill="#8b5cf6" fill-opacity="0.13" stroke="#8b5cf6" stroke-opacity="0.78" stroke-width="1.6"/>
  <text x="687" y="200" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Program Transformations</text>
  <text x="687" y="218" text-anchor="middle" font-size="10.8" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.78">predictive · prior</text>
  <text x="687" y="234" text-anchor="middle" font-size="10.8" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.78">parameterize · intervene</text>

  <!-- Branch Left (3a Symbolic) and Branch Right (3c Residual Imperative) -->
  <line x1="250" y1="240" x2="250" y2="269" stroke="currentColor" stroke-opacity="0.58" stroke-width="1.7" marker-end="url(#ir-arrow)"/>
  <path d="M 455 240 L 455 256 L 653 256 L 653 423" fill="none" stroke="currentColor" stroke-opacity="0.55" stroke-width="1.7" stroke-dasharray="5,4" marker-end="url(#ir-arrow)"/>
  <text x="644" y="344" text-anchor="end" font-size="11" fill="currentColor" fill-opacity="0.70">imperative fallback (while / array mutation)</text>

  <!-- Row 4 Left: 3a Semantic Lowering -->
  <rect x="40" y="271" width="420" height="54" rx="8" fill="#3b82f6" fill-opacity="0.13" stroke="#3b82f6" stroke-opacity="0.78" stroke-width="1.6"/>
  <text x="250" y="293" text-anchor="middle" font-size="13.5" font-weight="700" fill="currentColor">3a. Semantic Lowering → ModelSemantics</text>
  <text x="250" y="312" text-anchor="middle" font-size="11" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.76">IndexedProduct · Scan · Joint · hierarchical SitePath</text>

  <line x1="250" y1="325" x2="250" y2="348" stroke="currentColor" stroke-opacity="0.58" stroke-width="1.7" marker-end="url(#ir-arrow)"/>

  <!-- Row 5 Left: MeasureTheory.Symbolic CAS & Multi-Stage Reductions -->
  <rect x="40" y="350" width="420" height="56" rx="8" fill="#0d9488" fill-opacity="0.15" stroke="#0d9488" stroke-opacity="0.82" stroke-width="1.6"/>
  <text x="250" y="372" text-anchor="middle" font-size="13.5" font-weight="700" fill="currentColor">MeasureTheory.Symbolic CAS &amp; Reductions</text>
  <text x="250" y="392" text-anchor="middle" font-size="10.8" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.78">e-graph saturation · disintegration · Welford / QR / SumLog</text>

  <line x1="250" y1="406" x2="250" y2="425" stroke="currentColor" stroke-opacity="0.58" stroke-width="1.7" marker-end="url(#ir-arrow)"/>

  <!-- Row 6 Left: 3b Staged CompiledLogDensity & @generated logdensity_rel -->
  <rect x="40" y="427" width="420" height="58" rx="8" fill="#d97706" fill-opacity="0.15" stroke="#d97706" stroke-opacity="0.82" stroke-width="1.6"/>
  <text x="250" y="449" text-anchor="middle" font-size="13.2" font-weight="700" fill="currentColor">3b. CompiledLogDensity &amp; @generated logdensity_rel</text>
  <text x="250" y="469" text-anchor="middle" font-size="10.8" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.78">0-byte O(1) STAGE_EVAL · recondition · exact marginals</text>

  <!-- Row 6 Right: 3c Residual Imperative Staged Codegen -->
  <rect x="500" y="427" width="306" height="58" rx="8" fill="#d97706" fill-opacity="0.15" stroke="#d97706" stroke-opacity="0.82" stroke-width="1.6"/>
  <text x="653" y="449" text-anchor="middle" font-size="13.2" font-weight="700" fill="currentColor">3c. Residual Imperative Codegen</text>
  <text x="653" y="469" text-anchor="middle" font-size="10.8" font-family="JuliaMono, monospace" fill="currentColor" fill-opacity="0.78">Level 2/3 liveness &amp; 0-byte Dual PDMPs</text>
</svg>
````

## Pipeline Stages and Package Ownership

### 1. Front-End Scope Resolution & Closure Lifting (`Tilde`: `src/frontend/`, `src/codegen/`)
- **`Base.JuliaLowering` front-end (`src/frontend/lowering.jl`)**: Resolves exact lexical bindings (`BindingId`) across nested scopes before any IR construction.
- **Macro-time capture safety (`src/codegen/captures.jl`)**: Rejects boxed mutable local captures at macro expansion time (`BoxedCaptureError`) so model execution never allocates heap boxes silently.
- **Zero-overhead closure lifting (`src/codegen/closures.jl`)**: Lifts inner closures bottom-up on `LoweredSyntax` into module-cached `RuntimeGeneratedFunction`s wrapped in `Tilde.Closure` *before* constructing `L1Model`, while `display_body` unsugars lowered AST constructs back into idiomatic surface Julia for display.

### 2. Level 1 Program IR, Transformations & Staging-Time Inlining (`Tilde`: `src/ir/`)
- **Structured `L1Model` (`src/ir/level1.jl`)**: Preserves transparent `L1Lambda` ASTs alongside fallback RGFs, tracks explicit site optics and `BindingMeta`, and canonicalizes top-level inverse-link parameterizations (`logitp`, `logσ`, `logλ`; lambda bodies inside `For` are canonicalized later during symbolic lowering so fallback RGF signatures remain consistent).
- **First-class `L1Model -> L1Model` program transformations (`src/composability/transforms.jl`, `combinators.jl`)**: Syntactic and causal transformations — [`predictive`](@ref), [`prior`](@ref), [`parameterize`](@ref), and [`intervene`](@ref) — rewrite `L1Model` directly and return ordinary `Model`s.
- **Staging-time submodel inlining (`src/ir/inline.jl`)**: Once concrete `(argsT, obsT, parsT)` types are known at query or staging time, `inline_submodels` hygienically splices submodels and higher-order `ModelClosure` arguments across arbitrarily nested layers, keyed on `(module, body_id, closure_arg_schema)` so finite self-applications (`observe(prior = observe(...))`) inline completely while true recursive loops remain guarded. Single-site identity-return wrappers unwrap automatically when conditioned on scalar/array observations.

### 3a. Semantic Lowering to `MeasureTheory.Symbolic` (`Tilde` → `MeasureTheory`)
- **Semantic lowering (`Tilde`: `src/lowering/`)**: Lowers `L1Model` into `ModelSemantics(trace_measure, return_map, site_maps, arg_vars, site_order, ...)`:
  - Unifies `For` combinators and proven-independent imperative `for` loops into 1-based `MeasureTheory.Symbolic.IndexedProduct` terms.
  - Lowers [`markov_chain`](@ref) and first-order autoregressive loops into `MeasureTheory.Symbolic.Scan`.
  - Flattens hierarchical `SitePath`s (`(:f, :α)`) into stage variables for symbolic algebra while reconstructing nested `NamedTuple` traces (`GaussianTraceMeasure`, `_pack_paths_nested_nt`) at the user boundary.
- **Algebraic reasoning (`MeasureTheory.Symbolic`)**: Owns the symbolic measure terms (`Joint`, `SymBind`, `IndexedProduct`, `SymPushforward`, `LogWeight`, `Scale`, `Superpose`, `Scan`, `Conditioned`, `LogDensityRel`), `Metatheory.jl` v3 equality saturation, and query-directed extraction (`optimize`, `simplify`, `samplingplan`, `densityplan`). Tilde emits 0-byte `@generated` `logdensity_rel` evaluators directly from `MeasureTheory.Symbolic.densityplan` without `invokelatest`.
- **Transitional symbolic bridges (`Tilde`: `src/lowering/integrate.jl`)**: Multi-stage Giry-monad return collapse, affine-Gaussian DAG posterior/marginal elimination, and `Scan` forward-filtering log-evidence helpers currently reside in `src/lowering/integrate.jl` as transitional passes slated to migrate upstream into `MeasureTheory.Symbolic`.

### 3b. Multi-Stage Sufficient-Statistic Compilation (`Tilde` → `MeasureTheory.Symbolic`)
- **Binding classification (`Tilde`: `src/lowering/staged_logdensity.jl`)**: Specializes higher-order callable, model, and measure arguments while classifying numeric model arguments, observations, and latent parameters into `MeasureTheory.Symbolic.StageEnv` (`STAGE_MODEL_ARGS`, `STAGE_CONDITION`, `STAGE_EVAL`), wrapping the compiled RGFs in [`CompiledLogDensity`](@ref) with content-hashed [`recondition`](@ref) cache reuse.
- **Reduction discovery & numerical stabilization (`MeasureTheory.Symbolic`)**: `compile_measure_logdensity`, `StagedPlan`, and `StagedRunner` in `MeasureTheory.Symbolic` perform distribution-agnostic stage separation, stabilize monoid reductions (centered `Welford`, 3-stage thin-`QR`, 512-chunk IEEE `SumLog`), fuse single-pass data reductions and short-circuiting `AllTrue` support guards, and emit allocation-free Stage-2 parameter expressions.

### 3c. Residual Imperative Staged Codegen (`Tilde`: `src/ir/level2.jl`, `level3.jl`)
- Models containing imperative constructs outside the algebraic symbolic fragment (`while` loops, arbitrary in-place array mutation) execute through Tilde's Level-2/Level-3 staged compiler, using backward liveness analysis, dead-write elimination per primitive configuration, and allocation-free `ForwardDiff.Dual` accumulators.

---

## Two Hard Architectural Invariants

1. **Zero Tilde Leakage into `MeasureTheory`:** Every symbolic variable, binder (`@λ`), measure constructor, equational theory, and staged reduction pass in `MeasureTheory.Symbolic` is usable and tested without importing `Tilde`.
2. **E-Graph Independence of Mathematical IR:** `MeasureTheory.Symbolic` terms are plain `TermInterface.jl` v2 algebraic data structures supporting alpha-canonicalization, capture-avoiding substitution, and direct `materialize` evaluation without requiring an e-graph; equality saturation is invoked selectively by `optimize`, `simplify`, `samplingplan`, and `densityplan`.
