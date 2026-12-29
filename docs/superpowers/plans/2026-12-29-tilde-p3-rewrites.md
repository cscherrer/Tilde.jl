# Tilde P3 & MeasureTheory#cas Implementation Plan

> **For agentic workers:** Work spans two isolated `jj` workspaces:
> 1. `/home/chad/git/MeasureTheory.jl-cas` (workspace `mt-cas`, bookmark `cas` branched off `release-0.20` — **never touch** `/home/chad/git/MeasureTheory.jl` `default` workspace!).
> 2. `/home/chad/git/Tilde.jl-p3` (workspace `tilde-p3`, bookmark `p3-rewrites` — **never touch** `/home/chad/git/Tilde.jl` or `/home/chad/git/Tilde.jl-design`).

**Goal:** Build the foundational multi-sorted symbolic Measure IR and `Metatheory#ale/3.0` reasoning engine directly in `MeasureTheory.jl` (`cas` branch, zero `Tilde` dependency, usable with or without e-graphs), connect `Tilde.jl` (`p3` branch) to lower `@model` programs into `MeasureTheory` symbolic expressions (`ModelSemantics`), pass all five vertical acceptance slices (A–E) with zero regressions on P1–P2, and revive Tilde's executed `Documenter.jl` + `Literate.jl` showcase docs.

**Tech Stack:** Julia 1.14 (`julia +rc`), `MeasureBase` 0.15, `MeasureTheory` (`cas` branch), `TermInterface` 2.0, `Metatheory` 3.0 (`ale/3.0`), `Base.JuliaLowering`, `RuntimeGeneratedFunctions` 0.5, `ZigZagBoomerang` 0.13, `ForwardDiff`, `Documenter` 1.x, `Literate` 2.x, `jj`.

**Spec:** `docs/superpowers/specs/2026-12-29-tilde-p3-rewrites-design.md`.

## Global Constraints

- **One-way dependency (`MeasureBase` ← `MeasureTheory#cas` ← `Tilde#p3`):** `MeasureTheory` must never import or mention `Tilde`. Every mathematical feature and vertical slice (A–E) must have standalone tests in `MeasureTheory/test/symbolic/` before being tested through `Tilde`.
- **E-Graph-independent IR:** `MeasureTheory.Symbolic` expressions must construct, alpha-canonicalize, substitute, pretty-print, and evaluate/materialize to concrete `MeasureBase`/`MeasureTheory` measures without invoking `Metatheory.EGraphs`.
- **Keep `MeasureTheory` `release-0.20` clean:** Only the `cas` branch of `MeasureTheory` adds `TermInterface` and `[sources]` `Metatheory#ale/3.0`.
- **Zero P1–P2 regressions:** All 450 existing Tilde tests pass with `0` warnings and `0`-byte hot-path allocations.

---

## Tasks

### Task 1 (P3.1 — MeasureTheory#cas): Multi-Sorted Symbolic IR, Mathematical Binders & Standalone Evaluation

**Repo:** `MeasureTheory.jl-cas` (`src/symbolic/{variables.jl,binders.jl,substitution.jl,maps.jl,terms.jl,queries.jl,eval.jl}`, `test/symbolic/ir_tests.jl`)

- [ ] Branch `cas` workspace `/home/chad/git/MeasureTheory.jl-cas` off `release-0.20`; add `TermInterface = "2"` and `Metatheory` (`rev = "ale/3.0"` in `[sources]`) to `MeasureTheory`'s `Project.toml`.
- [ ] Implement multi-sorted algebraic terms (`TermInterface` v2 + structural `==`/`hash`, zero `EGraph` dependency):
  - Variables & binders: `Variable`, `variable(:x)`, `Lambda` (`@λ`), `Apply`, `OpaqueMap`, `freevars`, capture-avoiding `substitute`, `rename`, `alphacanonicalize`.
  - Symbolic maps & log-potentials: arithmetic/tuple/field-access maps, `LogMonomialPotential`, `QuadraticPotential1D`.
  - Symbolic measure & kernel constructors: `ZeroMeasure`, `DiracTerm`, `CountingTerm`, `LebesgueTerm`, `Scale`, `Weight`, `LogWeight`, `Product`, `NamedProduct`, `Power`, `IndexedProduct`, `Pushforward`, `Bind`, `Joint`, `Scan`, and symbolic parametric families (`Normal`, `Beta`, `Binomial`, `BetaBinomial`, `Exponential`, `Poisson`, `Bernoulli`).
  - Symbolic queries: `Mass`, `LogMass`, `Integral`, `Marginal`, `Disintegrate`, `Normalize`, `NormalizeAndMass`, `LogDensity`, `LogDensityRel`.
- [ ] Implement `materialize(term, env)` evaluating closed symbolic measure/map expressions into concrete `MeasureBase`/`MeasureTheory` measures (`productmeasure`, `powermeasure`, `For`, `mbind(..., merge)`, `pushfwd`, `weightedmeasure`, `DensityMeasure`) without touching `Metatheory`.
- [ ] Verify standalone `MeasureTheory` symbolic IR unit tests pass (capture-avoiding substitution, alpha equivalence, materialization, no `Tilde` imported).

### Task 2 (P3.2–P3.4 — MeasureTheory#cas): Modular `Metatheory` v3 Theories, Mass Preservation, Conditioning & Query Extraction

**Repo:** `MeasureTheory.jl-cas` (`src/symbolic/{egraph.jl,theories.jl,conditioning.jl,optimize.jl}`, `test/symbolic/slices_tests.jl`)

- [ ] Implement `MeasureTheory` `EGraph` adapter & query-directed `optimize(query; theories, objective, budget)` (`simplify`, `samplingplan`, `densityplan`, `explain`) with bounded `SaturationParams`.
- [ ] Implement modular selectable theories:
  - `core_cone_weight_theory`: `Scale(1, μ) == μ`, `LogWeight(0, μ) == μ`, `LogWeight(f, LogWeight(g, μ)) == LogWeight(f + g, μ)`, projection formula `LogWeight(g, Pushforward(f, μ)) == Pushforward(f, LogWeight(g ∘ f, μ))`.
  - `pushforward_product_theory`: `Pushforward(id, μ) == μ`, `Pushforward(g, Pushforward(f, μ)) == Pushforward(g ∘ f, μ)`, `Pushforward(f, Dirac(x)) == Dirac(f(x))`, keeping diagonal `Pushforward(@λ(x -> (x, x)), μ)` distinct from `Product(μ, μ)` (Slice C).
  - `mass_and_marginal_theory`: symbolic `Mass`/`LogMass` rules (`Mass(Normal(...)) == 1`, `Mass(Lebesgue()) == ∞`, `Mass(Product(μ, ν)) == Mass(μ) * Mass(ν)`, `Mass(Pushforward(f, μ)) == Mass(μ)`), `Marginal_X(μ ⊗ ν) == Scale(Mass(ν), μ)`, and dependent `Marginal_X(μ ⋉ K) == LogWeight(@λ(x -> LogMass(K(x))), μ)` (Slice B).
  - `indexed_product_theory`: `IndexedProduct(1:n, @λ i -> d)` → `Power(d, n)` when `i ∉ freevars(d)`, plus finite subset projection `Marginal(IndexedProduct(I, f), J)` (Slice A).
  - `reference_rel_theory`: `LogDensityRel(μ, μ, x) == 0` (within support), chain rule `LogDensityRel(LogWeight(f, μ), μ, x) == f(x)`, product factorization `LogDensityRel(μ₁ ⊗ μ₂, ν₁ ⊗ ν₂, (x₁, x₂)) == LogDensityRel(μ₁, ν₁, x₁) + LogDensityRel(μ₂, ν₂, x₂)`, and singularity detection for diagonal pushforward vs 2D Lebesgue (Slice C).
  - `statistical_identities_theory`: link canonicalizations (`logitp`, `logσ`, `logλ`), guarded evidence-preserving Beta–Binomial marginal & disintegration `LogWeight(logdensityof(BetaBinomial(n, a, b), k), Beta(a + k, b + n - k))` (Slice D), and 1D linear-Gaussian marginalization `x ~ Normal(m, s); y ~ Normal(x, t)` → `Normal(m, √(s² + t²))` + conditional kernel `P_{X|Y}` (Slice E).
- [ ] Pass standalone `MeasureTheory` tests for **all 5 vertical slices (A–E)** with zero `Tilde` dependency, plus existing `MeasureTheory` test suite.

### Task 3 (P3.1 — Tilde#p3): Transparent `L1Lambda` Preservation & `MeasureTheory#cas` Dependency Wiring

**Repo:** `Tilde.jl-p3` (`Project.toml`, `src/codegen/closures.jl`, `src/ir/level1.jl`, `src/ir/level3.jl`, `test/storage.jl`, `test/closures.jl`)

- [ ] Point `Tilde`'s `Project.toml` (`[sources]`) and `test/storage.jl` (`probe_env`) at `MeasureTheory#cas` (and `Metatheory#ale/3.0`).
- [ ] Replace eager `L1Closure` in `L1Model` with `L1Lambda(params, captures, body, fallback_rgf)` so inner lambdas and `For(...) do i ... end` blocks remain mathematically transparent in Level 1 while retaining world-age-safe `fallback_rgf` for residual Level-3 codegen.
- [ ] Add zero-allocation `_power_logdensity` and inline `For` scalar-accumulator specialization in `src/ir/level3.jl` (eliminating `MeasureBase._sum_leading_logd`'s `96 B` / `288 B` `ForwardDiff.Dual` allocation).
- [ ] Verify all 450 existing P2 tests (`closures`, `captures`, `storage`, `lowering`, `ir`, `primitives`, `zzb`, `core`) continue to pass with `0` allocations.

### Task 4 (P3.2–P3.4 — Tilde#p3): Semantic Lowering (`Tilde/src/lowering/`) & `ModelSemantics`

**Repo:** `Tilde.jl-p3` (`src/lowering/{mathematical_variables.jl,maps.jl,measures.jl,loops.jl,observations.jl}`, `src/Tilde.jl`, `test/cas_lowering.jl`)

- [ ] Implement `LoweringContext(variables::Dict{BindingId, MT.Variable}, ...)` and `ModelSemantics(trace_measure, return_map, site_maps, residual)` in `src/lowering/`.
- [ ] Lower straight-line sites & deterministic assignments to `MT.NamedProduct`, `MT.Joint`, and `MT.Pushforward`; lower `return` expressions to `return_map` (preserving sharing `(x, x)` vs independence `(x, y)` for Slice C!).
- [ ] Lower both `y ~ For(1:n) do i ... end` and proven-independent `L2MapLoop`-eligible `for i in 1:n; y[i] ~ ...; end` loops to alpha-equivalent `MT.IndexedProduct` terms (Slice A), and autoregressive `for i in 2:n; y[i] ~ f(y[i-1]); end` loops to `MT.Scan`.
- [ ] Lower `post = m(args) | obs` through `site_maps` into `MeasureTheory` conditioning/disintegration queries, and implement `MeasureBase.logdensity_rel_def` between Tilde models via `MT.LogDensityRel`.

### Task 5 (P3.5–P3.6 — Tilde#p3): Query Integration, Trace-vs-Return Extraction, and End-to-End Slices A–E

**Repo:** `Tilde.jl-p3` (`src/lowering/integrate.jl`, `src/primitives/{runmodel.jl,predict.jl,logdensity_rel.jl}`, `test/vertical_slices.jl`, `test/runtests.jl`)

- [ ] Implement `ExecutionContext` (`required_sites`, `query_kind`) and connect `MeasureTheory.Symbolic.optimize` back to Tilde's staged code generator (`return_measure(mc)`, `normalize_and_mass(post)`, `rand`, `predict`, `logdensityof`, `logdensity_rel`, `massof`), beta-reducing transparent `MT.Lambda`s into flat closure-free Julia code and falling back cleanly to Level 2–3 staged codegen for residual imperative control flow (`while`, general loops).
- [ ] Write comprehensive end-to-end test suite `test/vertical_slices.jl` testing **all 5 required vertical slices (A, B, C, D, E)** through `@model`, verifying:
  - **A:** `For` vs `for` produce alpha-identical `MT.IndexedProduct` (`alphacanonicalize(t1) == alphacanonicalize(t2)`), binder inspection, IID `Power` reduction, and finite index projection.
  - **B:** Improper `y ~ Lebesgue()` preserves `massof(return_measure(m())) == Inf`; normalized `y ~ Exponential(1.0)` simplifies to `Normal()`; dependent `x ~ K(θ)` weights `θ` by `Mass(K(θ))`.
  - **C:** `x ~ Normal(); return (x, x)` vs `x ~ Normal(); y ~ Normal(); return (x, y)` produce distinct `Pushforward` vs `Product` semantics and singular vs finite 2D Lebesgue relative density.
  - **D:** `p ~ Beta(a, b); k ~ Binomial(n, p)` conditioned on `k` yields exact unnormalized posterior, normalized `Beta(a + k, b + n - k)`, exact `BetaBinomial(n, a, b)` evidence, and `BetaBinomial` prior predictive for `k`.
  - **E:** `x ~ Normal(m, s); y ~ Normal(x, t); return y` extracts 1D collapsed `Normal(m, √(s² + t²))` for return-value queries while preserving `(x, y)` for full-trace queries.

### Task 6: Showcase Documentation (`Tilde/docs/`) & Benchmarks (`p3-rewrites.md`)

**Repos:** `MeasureTheory.jl-cas` (`cas` PR/branch) & `Tilde.jl-p3` (`docs/*`, `.github/workflows/CI.yml`, `benchmarks/p3_rewrites.jl`, `benchmarks/results/p3-rewrites.md`)

- [ ] Fix `Tilde/docs/Project.toml` (`Tilde` UUID `73a6ac3c-4b34-4cca-a813-308f7589d80d`), rewrite `index.md`, `getting-started.md`, `compiler-ir.md`, `api.md`, author & execute the 5 `Literate.jl` showcase tutorials (`01`–`05`), and re-enable the `docs` job in `.github/workflows/CI.yml`.
- [ ] Benchmark P3 vs P2 (`benchmarks/p3_rewrites.jl` → `benchmarks/results/p3-rewrites.md`, plus `benchmarks/baseline.jl` and `benchmarks/bouncy.jl`), run full `Pkg.test(coverage = true)` in both `MeasureTheory.jl-cas` and `Tilde.jl-p3`, push `MeasureTheory#cas` and `Tilde#p3-rewrites`, open PRs, and verify green CI.
