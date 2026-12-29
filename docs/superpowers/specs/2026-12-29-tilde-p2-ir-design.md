# Tilde P2 Detailed Design: JuliaLowering Front End and Structured IR (Levels 1–3)

Date: 2026-12-29 · Status: Active · Follows `docs/superpowers/specs/2026-12-28-tilde-revival-design.md` (§4–§6)

## 1. Scope and Acceptance Bar for P2

P2 replaces Tilde's `JuliaVariables` front end and syntax-level `make_body` code generator with the `Base.JuliaLowering` adapter and three structured IR levels (Levels 1–3), **without enabling algebraic rewrites yet** (rewrites land in P3; resumable/subsampled inference lands in P4).

Per revival spec §6, §7.5, and §9 (calls #12, #14, #17, #19), P2 is accepted when:

1. **Drop-in compatibility:** All P1 tests (`Aqua`, `storage`, `closures`, `captures`, `primitives`, `zzb`, `core`, `doctests`), plus new `lowering` and `ir` test groups and `benchmarks/bouncy.jl`, pass on Julia 1.14 with `JuliaVariables` removed from `Project.toml`.
2. **Whole-model zero-overhead bar closed:** Generated `logdensityof`, ForwardDiff gradients, and partials match hand-written MeasureTheory code (`≤ 1.02×`, `0` allocations), and concrete submodels inline at staging time (§5.4) with **`0` allocations** (turning `@test_broken zzb_partial_allocs(H, z, 3) == 0` in `test/zzb_ext.jl` into `@test`).
3. **Optimization-ready IR:** Every optimization in the target catalogue (§3) is expressible as a local term rule or structured analysis on Level 1 or Level 2, and Level 1–2 terms implement `TermInterface.jl` v2 (`isexpr`, `iscall`, `head`, `children`, `operation`, `arguments`, `metadata`, `maketerm`) for P3's rewrite engine (§6).
4. **Source provenance:** `@model`-time errors (`BoxedCaptureError`, unsupported control flow, `~` inside lambdas) report source `file:line` provenance extracted from `Base.Syntax`.

---

## 2. Measured Facts Guiding P2 (Julia 1.14.0-rc2)

1. **P1 whole-model benchmark gap (`lr.data`, `d = 25`, `n = 500`):**
   - Against hand-written MeasureTheory (`Normal(σ)^d` + `Bernoulli(logitp)`), Tilde P1's raw gradient overhead is `0.3%` (`78.10 μs` vs `77.87 μs`), and its `logdensityof` gap is `1.12 μs` (`17.37 μs` vs `16.25 μs`, `1.07×`), caused by (a) writing `y[j] = xj` back into the observed `BitVector` `y` on every loop iteration (`~0.6 μs`, also non-thread-safe on shared `post`) and (b) `(ℓ = …,)` context wrapping + `Base.promote_op` (`~0.5 μs`). Eliminating dead writes on observed leaf sites and threading a scalar `_ℓ` closes this completely.
2. **Submodel `208`-byte allocation root cause:**
   - Calling `logdensityof` on a conditioned model with a submodel (`outer(inner = inner) | (y = 1.0,)`) recursively re-enters the same `@generated function runmodel` method (`predict` + `logdensityof` + `Base.promote_op`), tripping Julia's `typeinf_edge` recursion heuristic (`dynamic invoke Tilde.tilde`), compounded by `Model` holding non-`isbits` fields (`args::Vector{Symbol}`, `body::Expr`). Making `Model{A,Tag,Id}` a zero-field `isbits` singleton (§5.1) and inlining concrete submodels at staging time (§5.4) eliminates both.
3. **`Base.JuliaLowering` `Base.Syntax` representation on Julia 1.14.0-rc2:**
   - `Base.Syntax` has fields `(:head, :children, :value, :source, :context, :jl_source, :meta, :mod, :syntax_flags)` where `node.head` is a `Symbol`.
   - `expand_forms_1` expands all user macros while keeping `:for`, `:while`, `:if`, `:let`, `:comprehension`, `:->`, `:function`, `:kw`, and `~` intact.
   - Rewriting `~` sites after `expand_forms_1` and before `expand_forms_2` + `resolve_scopes` ensures site variables bind as `:local` with unique `BindingId`s (`1..N` in `ctx4.bindings.info`), indices in `x[i] ~ d` (including `x[end]` / `x[begin]`) lower as read expressions (`top.lastindex` / `top.firstindex` with zero closures), and all assignments/arguments lower into exact evaluation order with `LambdaBindings` and `BindingInfo` (`id`, `name`, `kind`, `mod`, `type`, `lambda_id`, `is_ssa`, `is_internal`, `is_captured`, `is_assigned_once`).

---

## 3. Catalogue of Target Optimizations (§5.0 Gate)

| ID | Target Optimization / Analysis | Phase | IR Level | Representation Requirement |
|---|---|---|---|---|
| **O1** | **Parameterization canonicalization** (`Bernoulli(logistic(η))` → `Bernoulli(logitp = η)`, `Normal(μ, exp(s))` → `Normal(μ = μ, logσ = s)`) | Macro (P3) | Level 1 | Measure calls keep constructor + keyword pairs as structural `L1Measure` terms rather than lowered `Core.kwcall` blocks. |
| **O2** | **IID loop → `PowerMeasure`** (`for i in 1:n; x[i] ~ d; end` → `x ~ d^n` when `i ∉ free(d)`) | Macro (P3) | Level 1 | `L1For` preserves index `BindingId`, domain `1:n`, and pure term tree so `i ∉ free_bindings(d)` is a local check. |
| **O3** | **Independent loop → `For` / batched kernel** (`for i in 1:n; y[i] ~ d(i); end` → `MeasureBase.logdensities` / `For`) | Macro / Stage (P3) | Level 1 → 2 | Loop carried-state analysis classifies loop as `L2MapLoop` (`carried == ∅`) with disjoint index lens `_[i]`. |
| **O4** | **Soss structural transforms** (`prior`, `likelihood`, `predictive`, `Do`, `prune`, `markovBlanket`, `merge`) | Macro / API (P2–P3) | Level 1 | Exact def-use DAG over unique `BindingId`s and `SitePath`s; works across straight-line code and `L2MapLoop`s. |
| **O5** | **Concrete submodel inlining** (`a ~ sub(args...)` or `μ ~ m_closure` spliced when submodel type is concrete) | Staging (P2) | Level 1 → 2 | `Model{A,Tag,Id}` carries `Tag` + `Id` to retrieve `L1Model` at staging time; sites carry hierarchical `SitePath` (`(:a, :β)`). |
| **O6** | **Primitive-specific dead-write & dead-code elimination** (drop `set(y, …)` on observed leaf sites; drop unused `_params` tuple) | Staging (P2) | Level 2 | Observedness (`SiteSource`) and primitive demand are staging-time analyses before Level 3 emission; site observation vs variable update are separated. |
| **O7** | **Conjugacy, sufficient statistics & marginalization** | Staging (P3) | Level 1 / 2 | Staging-time access to Level-1 structural `L1Measure` terms annotated with `SiteSource`. |
| **O8** | **Loop-invariant code motion & loop fusion** | Stage (P3) | Level 2 | Explicit `reads` and `carried` sets on `L2MapLoop` / `L2UnfoldLoop` θ-nodes. |
| **O9** | **First-iteration loop peeling** (stabilize carried accumulator types; prep for Reactant `@trace while`) | Stage (P3) | Level 2 | `L2UnfoldLoop` has explicit `(carried_in → carried_body_in → carried_body_out → carried_out)` θ-signature. |
| **O10** | **Inference-side subsampling & control variates** (`1:N` → subsample `S` with scale `N/\|S\|`) | Stage (P4) | Level 2 | Only legal on `L2MapLoop`; statically rejected on `L2UnfoldLoop`. |
| **O11** | **Resumable loops & jump-around partial re-execution** | Stage (P4) | Level 2 → 3 | Structured loop entry functions parameterized by explicit carried state (never a mid-loop `@goto`). |

---

## 4. Pipeline Architecture

1. **Macro time (`@model`):**
   - `src/frontend/lowering.jl`: `expand_forms_1` → check/tag `~` sites & rejected forms (`for outer`, bare `function g end`, `g()::T`, `g(...) where ...`) → `expand_forms_2` → `resolve_scopes` → build `BindingTable` + `SourceRef`s.
   - `src/codegen/captures.jl` & `src/codegen/closures.jl`: run capture check, `@allow_boxed_captures` `RefValue{Any}` boxing, and bottom-up RGF closure lifting directly on `BindingId`-resolved syntax trees.
   - `src/ir/level1.jl`: construct `L1Model` (`L1Site`, `L1For`, `L1While`, `L1If`, `L1Assign`, `L1Measure`, `L1Closure`, `L1Return`, `L1Break`) and cache both the display/compatibility `Expr` (`#_TILDE_BODIES`) and `L1Model` (`#_TILDE_IRS`) under the model's `UInt64` id in its defining module.
2. **Staging time (`@generated runmodel`):**
   - `src/ir/inline.jl`: inline concrete submodels (`sub(args...)`, literal `@model`, or concrete `ModelClosure` arguments `μ ~ m`) with hygienic `BindingId` remapping and `SitePath` prefixing (`(:a, :β)`), falling back to opaque measure sites for recursive or dynamically-typed submodels.
   - `src/ir/level2.jl`: classify site sources (`SRC_OBS`, `SRC_PAR`, `SRC_ARG_DEFAULT`, `SRC_FRESH`), classify loops into `L2MapLoop` (no carried state) vs `L2UnfoldLoop` (explicit carried state tuple), and run backward liveness + observed dead-write elimination.
   - `src/ir/level3.jl`: emit closure-free Julia `Expr` specialized per primitive (`LogdensityConfig`, `InsupportConfig`, `RandConfig`, `PredictConfig`, `MeasuresConfig`, `BasemeasureConfig`) using direct scalar accumulators for log-density / support and nested `NamedTuple` builders for latent draws / measures / base measures.

---

## 5. Component Specifications

### 5.1 Zero-Size `isbits` `Model{A,Tag,Id}` and Per-Module IR Cache (`src/codegen/storage.jl`, `src/core/models/model.jl`)

- `struct Model{A,Tag,Id} <: AbstractModel{A,Tag,Id} end` (`sizeof(Model) == 0`, `isbits(m) == true`).
- `Base.propertynames(::Model) = (:args, :body)` and `Base.getproperty(m::Model, s::Symbol)` return `Symbol[fieldnames(argstype(m))...]` for `:args` and `body(m)` for `:body` (keeping `m.args`, `m.body`, `n1.body === n2.body`, `convert(Expr, m)`, `dropreturn`, `setreturn` 100% compatible).
- `init_module!(mod)` initializes `#_TILDE_BODIES` (`Snapshot{Dict{UInt64,Expr}}`, preserving all P1 storage APIs and tests unchanged) and `#_TILDE_IRS` (`Snapshot{Dict{UInt64,Any}}`, storing `L1Model` under the same `UInt64` id, serialized into precompiled `.ji` images identically to `#_TILDE_BODIES`).

### 5.2 `JuliaLowering` Adapter (`src/frontend/lowering.jl`)

- **Isolation:** `Base.JuliaLowering` and `Base.JuliaSyntax` are referenced **only** in `src/frontend/lowering.jl`.
- **Site tagging on `st2`:**
  - Rejects `~` inside inner lambdas, comprehensions, generators, and `do` blocks with `ArgumentError` + `file:line`.
  - Bare site `x ~ rhs` → `x = __tilde_site__(Val(:x), rhs)`.
  - Optic site `x[i] ~ rhs` / `x[end] ~ rhs` / `x.a ~ rhs` → `x = __tilde_optic_site__(Val(:x), x, lhs, rhs)` so `expand_forms_2` lowers `lhs` (including `end`/`begin`) as a pure read expression (`top.getindex` / `top.getproperty`) while marking `x` as assigned.
  - Explicit tuple optic `(x, lens) ~ rhs` → `x = __tilde_dynamic_site__(Val(:x), x, lens, rhs)`.
- **Error translation:** Catches `JuliaLowering.LoweringError` (such as `"cannot add method to a function argument"`) and rethrows `ArgumentError` with `file:line` provenance.

### 5.3 Level 1 IR & `TermInterface` v2 (`src/ir/level1.jl`)

- Typed nodes: `BindingId`, `BindingMeta`, `SourceRef`, `L1Optic` (`L1IdentityOptic`, `L1IndexOptic`, `L1PropertyOptic`, `L1ComposedOptic`, `L1DynamicOptic`), `L1Expr` (`L1Var`, `L1Global`, `L1Lit`, `L1Tuple`, `L1NamedTuple`, `L1Call`, `L1KwCall`, `L1Measure`, `L1Closure`, `L1BlockExpr`), `L1Stmt` (`L1Site`, `L1Assign`, `L1SetIndex`, `L1If`, `L1For`, `L1While`, `L1Return`, `L1Break`, `L1ExprStmt`), `L1Block`, `L1Model`.
- Implements `TermInterface` v2 (`import TermInterface`): `isexpr`, `iscall`, `head`, `children`, `operation`, `arguments`, `metadata`, `maketerm` on `L1Expr` and `L1Stmt`.

### 5.4 Staging-Time Submodel Inlining (`src/ir/inline.jl`)

- Tracks concrete `Model{A2,Tag2,Id2}` and `ModelClosure{Model{A2,Tag2,Id2}, V2}` values through `ArgsT` and literal `Model` constants in `L1Model`.
- When an `L1Site` with `L1IdentityOptic` has a concrete non-recursive submodel target (and any observation/parameter for that site in `obsT`/`parsT` is either absent or a `NamedTuple`), splices `lookup_ir(parentmodule(Tag2), Id2)` directly into the parent IR with fresh `BindingId`s and `SitePath((prefix..., child_site))`.
- Binds the parent site's `target` variable to the child's `return` value (if `child_ir` has `L1Return`) or to the `NamedTuple` of the child's site bindings otherwise.

### 5.5 Level 2 IR & Level 3 Staged Codegen (`src/ir/level2.jl`, `src/ir/level3.jl`)

- **Level 2 (`L2Region`, `L2Site`, `L2MapLoop`, `L2UnfoldLoop`):**
  - Classifies each `L1For` into `L2MapLoop` (no carried outer bindings, no `break`/`return`, indexed site writes only depend on `ivar`) or `L2UnfoldLoop` (explicit carried state bindings `carried_in` / `carried_out`).
  - Liveness + dead-write analysis marks `needs_var_update = false` on observed/parameter non-submodel sites when updating the container is a guaranteed no-op or dead write, and omits `_params` construction whenever the active primitive ignores it.
- **Level 3 (`src/ir/level3.jl`):**
  - Emits specialized, `@inline`d, closure-free Julia `Expr`:
    - `LogdensityConfig`: direct scalar `_ℓ` accumulator (`_add_logdensity` without `NamedTuple` wrapping or recursive `Base.promote_op`).
    - `InsupportConfig`: direct `Bool` `_ok` accumulator.
    - `RandConfig`, `PredictConfig`, `MeasuresConfig`, `BasemeasureConfig`: clean per-site variable and nested `NamedTuple` emission supporting hierarchical `SitePath`s from inlined submodels.

---

## 6. Rewrite Engine Choice & P4 Capability Draft

- **Rewrite engine (§4, call #14):** Hybrid — deterministic `MLStyle` passes for structural/control-flow/loop lowering (P2–P3) + `Metatheory.jl` v3 e-graphs over `TermInterface` v2 `L1Expr`/`L1Measure` subterms in P3 (kept out of core `[deps]` until Metatheory 3.0 releases; `TermInterface = "2"` added in P2).
- **Draft P4 structural capabilities (§5.9, call #19):**
  1. `logdensity_factorization(μ)` → `AdditiveFactorization(prior, domain, term)` | `NoFactorization()` (from `L2MapLoop`)
  2. `coordinate_structure(μ)` → `CoordinateStructure(transform, dim, neighbors, partial, directional)` | `NoCoordinateStructure()` (from site-to-parameter dependency graph)
  3. `sequential_structure(μ)` → `SequentialStructure(init, step, horizon)` | `NoSequentialStructure()` (from Markovian `L2UnfoldLoop`)
  4. `local_conditional(μ, site_path)` → `LocalConditional(blanket, delta_logp)` | `NoLocalConditional()` (from Level 1/2 site blanket slice)
