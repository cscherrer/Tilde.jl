# Tilde P3 & MeasureTheory#cas Detailed Design: Measure IR Integration and Five Vertical Slices

Date: 2026-12-29 · Status: Active · Follows `docs/superpowers/specs/2026-12-28-tilde-revival-design.md` and `docs/superpowers/specs/2026-12-29-tilde-p2-ir-design.md`

## 1. Guiding Principle & Three-Package Ownership Boundary

> **`MeasureBase` defines what measures are.**
> **`MeasureTheory` reasons about measures.**
> **`Tilde` makes measures expressible as programs.**

P3 establishes the clean compiler boundary between **`Tilde.jl`** (`p3` branch) and **`MeasureTheory.jl`** (`cas` development branch, kept separate from `release-0.20` so `MeasureTheory v0.20` can be registered independently in General), exercising the full pipeline end-to-end across five foundational vertical slices (A–E) and reviving Tilde's executed `Documenter.jl` + `Literate.jl` showcase documentation.

### Package Responsibilities

| Responsibility | `MeasureBase` | `MeasureTheory#cas` | `Tilde#p3` |
|---|:---:|:---:|:---:|
| Concrete measure interface, combinators (`Bind`, `ProductMeasure`, `PowerMeasure`, `PushforwardMeasure`, `WeightedMeasure`, `DensityMeasure`, `Likelihood`), `logdensity_rel`, reference witnesses | ✓ | | |
| Named statistical families (`Normal`, `Beta`, `Binomial`, `BetaBinomial`, `Poisson`, `For`, …) | | ✓ | |
| Multi-sorted mathematical IR (`Variable`, `Lambda`, `Apply`, `OpaqueMap`, symbolic maps, potentials, measures, kernels, queries) — usable **without** an e-graph and **without** importing `Tilde` | | ✓ | |
| Mathematical binders, free-variable analysis, capture-avoiding substitution, alpha canonicalization | | ✓ | |
| Modular equational theories (`Metatheory#ale/3.0`), mass/evidence preservation, disintegration, query-directed extraction | | ✓ | |
| Julia `@model` / `~` syntax, `Base.JuliaLowering` lexical bindings (`BindingId`), control-flow & effect/aliasing analysis | | | ✓ |
| Preserving transparent program lambdas; mapping `BindingId`s to `MeasureTheory` mathematical `Variable`s | | | ✓ |
| Recognizing `IndexedProduct` / `Scan` / `Joint` structure in imperative loops & straight-line code | | | ✓ |
| Separating `trace_measure`, `return_map`, and `site_maps` (`ModelSemantics`); enforcing trace vs return-value requirements | | | ✓ |
| Integrating extracted `MeasureTheory` plans with residual imperative Julia control flow, RGF closure lowering, and Level-3 staged codegen | | | ✓ |

### Two Non-Negotiable Architectural Tests

1. **Zero Tilde Leakage:** Every mathematical construct, rewrite theory, query, and test in `MeasureTheory/src/symbolic/` must run and pass **without importing `Tilde`**.
2. **E-Graph Independence of Mathematical IR:** Every `MeasureTheory` symbolic expression (`Joint`, `Bind`, `IndexedProduct`, `Pushforward`, `LogWeight`, `Lambda`, `Marginal`, `Disintegrate`, `Mass`, …) is plain algebraic data (`TermInterface` v2 terms) that can be built, inspected, alpha-canonicalized, substituted, pretty-printed, and evaluated/materialized into concrete `MeasureBase`/`MeasureTheory` objects without engaging `Metatheory` equality saturation.

---

## 2. End-to-End Architecture

```text
Tilde.jl (@model, ~, for, if, while)
  │
  ▼  Front end (`src/frontend/lowering.jl`, `captures.jl`) + Program IR (`src/ir/level1.jl`)
  │  • Keeps `L1Lambda` transparent (carrying pre-built fallback RGF only for residual codegen)
  │  • Analyzes effects, loop independence, distinct indexing, and site addressing
  │
  ▼  Semantic Lowering (`Tilde/src/lowering/`)
  │  • Maps `BindingId` → `MT.Variable` (`LoweringContext`)
  │  • Produces `ModelSemantics(trace_measure, return_map, site_maps, residual)`
  │
  ▼  MeasureTheory.jl (`MeasureTheory/src/symbolic/`)
  │  • Multi-sorted terms: `Variable`, `Lambda`, `OpaqueMap`, maps/potentials,
  │    `Dirac`, `Lebesgue`, `Counting`, `Scale`, `LogWeight`, `Product`, `NamedProduct`,
  │    `Power`, `IndexedProduct`, `Pushforward`, `Bind`, `Joint`, `Scan`, distributions
  │  • Queries: `Mass`, `Integral`, `Marginal`, `Disintegrate`, `Normalize`,
  │    `NormalizeAndMass`, `LogDensity`, `LogDensityRel`
  │
  ▼  Equality Saturation & Query-Directed Extraction (`Metatheory#ale/3.0`)
  │  • Modular theories + exact denotational `==` + domain/query cost models
  │  • Extracts simplified mathematical term / computational plan for `ExecutionContext`
  │
  ▼  Tilde Program Integration & Staged Codegen (`src/ir/level2.jl`, `level3.jl`)
     • Beta-reduces transparent mathematical lambdas inline (0 closures / 0 allocations)
     • Preserves or reconstructs trace sites per `trace_requirements`
     • Compiles residual imperative control flow (`while`, general loops) with RGF fallbacks
```

---

## 3. Core Design Specifications

### 3.1 Mathematical Binders vs Program Bindings

- **`MeasureTheory/src/symbolic/`**:
  - `Variable(id::UInt64, name::Symbol)` (`variable(name::Symbol)` allocates a fresh globally unique mathematical variable).
  - `Lambda(vars::Tuple{Vararg{Variable}}, body)` (`@λ x -> ...`), `Apply(fn, args)`, and `OpaqueMap(f)` (wraps an arbitrary black-box Julia callable `f`; blocks only rules requiring inspection of `f`'s body).
  - Operations: `freevars(t)`, `substitute(t, v => s)` (capture-avoiding via fresh renaming when `v_bound ∈ freevars(s)`), `rename(t, v1 => v2)`, and `alphacanonicalize(t)` (deterministic binder renumbering for alpha-equivalence).
- **`Tilde`**:
  - `L1Lambda(params::Vector{BindingId}, captures::Vector{BindingId}, body::L1Expr, fallback_rgf::RuntimeGeneratedFunction)` replaces eager `L1Closure` in `L1Model`:
    - Because `@RuntimeGeneratedFunction` cannot be constructed inside `@generated` functions (Julia world-age restriction), `@model` macro time still pre-builds `fallback_rgf` for any source lambda, *while keeping `params` and `body` completely transparent* in `L1Model`!
    - During semantic lowering, `L1Lambda` translates directly to `MT.Lambda` (unless it contains constructs outside the symbolic map fragment, in which case it lowers to `MT.OpaqueMap(Closure(fallback_rgf, captures))`).
    - During Level-3 emission of extracted `MeasureTheory` plans, transparent `MT.Lambda`s inline directly into flat, closure-free Julia statements and loops.

### 3.2 `ModelSemantics`: Separating Trace Measure, Return-Value Measure, and Reconstruction

A Tilde model closure `m(args)` denotes a `ModelSemantics`:
- **`trace_measure`**: symbolic measure over the execution trace (e.g. `Joint(Named(:x, Normal(m, s)), @λ x -> Named(:y, Normal(x.x, t)))`).
- **`return_map`**: symbolic map from trace space to the model's return value (e.g. `@λ tr -> tr.y`, or `@λ tr -> (tr.x, tr.x)`). The **return-value measure** is `Pushforward(return_map, trace_measure)`.
- **`site_maps`**: projection maps for each addressable site path, used for conditioning (`observations`) and partial marginalization.
- **`reconstruction_kernels`**: when a latent site `x` is eliminated by disintegration / marginalization $P(dx, dy) = P_Y(dy) P_{X \mid Y}(y, dx)$, retains $P_{X \mid Y}$ whenever full-trace reconstruction is requested.

Consequently:
- Queries on the **return-value measure** (e.g. `return_measure(mc)` / `predict`-only sampling when trace sites aren't requested) optimize `Pushforward(return_map, trace_measure)` directly — freely eliminating internal sites like `x` in `x ~ Normal(m, s); y ~ Normal(x, t); return y` → `Normal(m, √(s² + t²))`.
- Queries requiring the **full trace** (`rand(mc)` returning `(x = ..., y = ...)`, or `logdensityof(mc, (x = ..., y = ...))`) pass `required_sites = (:x, :y)` in `ExecutionContext`, preventing destructive elimination of `x` (or pairing collapsed `y` with `x ~ P_{X|Y}(y)`).

### 3.3 Intrinsic Mass & Evidence Preservation

Dead-site projection is **never** an unconditional DCE pass; it is an exact measure equation using first-class symbolic `Mass(μ)` / `LogMass(μ)`:
- Independent projection:
  $$\operatorname{Marginal}_X(\mu \otimes \nu) == \operatorname{Scale}(\operatorname{Mass}(\nu), \mu)$$
- Dependent projection:
  $$\operatorname{Marginal}_X(\mu \ltimes K) == \operatorname{Weight}(x \mapsto \operatorname{Mass}(K(x)), \mu) == \operatorname{LogWeight}(x \mapsto \operatorname{LogMass}(K(x)), \mu)$$
- Mass algebra:
  - `Mass(Normal(m, s)) == 1`, `Mass(Beta(a, b)) == 1`, `Mass(Binomial(n, p)) == 1`, `Mass(Exponential(λ)) == 1`, … (guarded by valid parameter domain / support)
  - `Mass(Lebesgue()) == ∞`, `Mass(Counting()) == ∞`
  - `Mass(Product(μ, ν)) == Mass(μ) * Mass(ν)`
  - `Mass(Power(μ, n)) == Mass(μ)^n`
  - `Mass(Pushforward(f, μ)) == Mass(μ)`
  - `Mass(Scale(c, μ)) == c * Mass(μ)` (`c ≥ 0`)
  - `Scale(1, μ) == μ` and `LogWeight(@λ(_ -> 0), μ) == μ`

When `Z(K(θ)) = 1`, `Marginal_θ(prior ⋉ K)` simplifies algebraically to `prior`. When `y ~ Lebesgue()`, `Marginal_x(Normal() ⊗ Lebesgue())` simplifies to `Scale(∞, Normal())` (retaining infinite mass!). When `K(θ)` is a conditioned/weighted measure `LogWeight(ℓ(θ, y), ...)`, `Mass(K(θ))` induces the exact marginal likelihood weight on `θ`!

### 3.4 Potentials Separated from Measures (`LogWeight` + Potential Algebra)

Rather than conflating potentials with measures, potentials are their own sort (`Potential` / `LogPotential`), connected to measures via `Weight(w, μ)` and `LogWeight(ℓ, μ)`:
- `LogWeight(f, LogWeight(g, μ)) == LogWeight(f + g, μ)`
- `LogWeight(0, μ) == μ`
- Pushforward projection formula: `LogWeight(g, Pushforward(f, μ)) == Pushforward(f, LogWeight(g ∘ f, μ))`
- Distribution-specific recognition enters and leaves structured log-potentials (`LogMonomialPotential` $a \log p + b \log(1-p) + c$, `QuadraticPotential` $-\frac{1}{2} x^\top J x + h^\top x + c$) while keeping exact observation normalizing constants (such as $\log \binom{n}{k}$) in the constant term `c` so **evidence is always preserved**.

---

## 4. Roadmap (`P3.1`–`P3.6`) & Five Required Vertical Acceptance Slices

### Staged Milestones

| Milestone | `MeasureTheory#cas` (`MeasureTheory/src/symbolic/`) | `Tilde#p3` (`Tilde/src/`) |
|---|---|---|
| **P3.1** | Multi-sorted symbolic IR (`variables.jl`, `binders.jl`, `substitution.jl`, `maps.jl`, `terms.jl`, `queries.jl`, `eval.jl`), alpha equivalence, standalone tests (no `EGraph`, no `Tilde`) | Keep `L1Lambda` transparent in `L1Model` (delay RGF use to residual codegen); map `BindingId` → `MT.Variable` |
| **P3.2** | `Metatheory#ale/3.0` core theories: `Scale`/`LogWeight`, `Product`, `Pushforward`, `Joint`/`Bind`, symbolic `Mass`, mass-preserving `Marginal` | Lower straight-line models into `ModelSemantics(trace_measure, return_map, site_maps)`; distinguish trace vs return queries |
| **P3.3** | `IndexedProduct` & `Power` algebra, binder free-var hoisting (`i ∉ freevars(d)` → `Power(d, n)`), finite index projection, `Scan` term | Lower both `For(1:n) do i ... end` and proven-independent `for i in 1:n; y[i] ~ ...; end` to `MT.IndexedProduct` (and autoregressive loops to `MT.Scan`) |
| **P3.4** | Evidence-preserving conditioning / `Disintegrate` & `NormalizeAndMass` + `LogDensityRel` (`log𝒹`) symbolic cancellation | Lower `m(args) \| obs` through `site_maps` into `MeasureTheory` conditioning/disintegration queries; revive `Tilde` `logdensity_rel` |
| **P3.5** | `optimize(query; theories, objective, budget)` + `samplingplan` / `densityplan` / `explain` | Integrate extracted `MeasureTheory` plans with residual imperative Level 2–3 codegen (`0 B` hot-path allocations, including `Power`/`For` `Dual` accumulator fix) |
| **P3.6** | Guarded statistical identities for Beta–Binomial, 1D Gaussian convolution/conditioning, and MeasureTheory 0.20 link canonicalizations (`logitp`, `logσ`, `logλ`) | End-to-end tests for Slices A–E, P3 vs P2 benchmarks, and revived `Documenter` + `Literate` showcase docs |

### The Five Vertical Acceptance Slices

1. **Slice A — Transparent Independent Products (`For` vs `for`):**
   - `y ~ For(1:n) do i; Normal(μ[i], σ); end` and `for i in 1:n; y[i] ~ Normal(μ[i], σ); end` lower to alpha-equivalent `MT.IndexedProduct` terms; `MeasureTheory` inspects the binder `i`, computes `freevars`, reduces `i`-invariant bodies to `Power(d, n)`, and projects finite index subsets.
2. **Slice B — Mass-Preserving Projection:**
   - `x ~ Normal(); y ~ Lebesgue(); return x` → return measure has `mass == ∞` (`Scale(∞, Normal())`).
   - `x ~ Normal(); y ~ Exponential(1.0); return x` → return measure simplifies to `Normal()`.
   - `θ ~ prior; x ~ K(θ); return θ` → return measure simplifies to `LogWeight(@λ(θ -> LogMass(K(θ))), prior)`.
3. **Slice C — Sharing vs Independence:**
   - `x ~ Normal(); return (x, x)` lowers to `Pushforward(@λ(x -> (x, x)), Normal())` (singular w.r.t. `Lebesgue()^2`), whereas `x ~ Normal(); y ~ Normal(); return (x, y)` lowers to `Product(Normal(), Normal())` (finite `logdensityof` w.r.t. `Lebesgue()^2`). Verified never equated.
4. **Slice D — Evidence-Preserving Beta–Binomial Conditioning:**
   - Both standalone in `MeasureTheory` and via `@model (a, b, n) begin p ~ Beta(a, b); k ~ Binomial(n, p); end` conditioned on `k`:
     - Unnormalized posterior: `LogWeight(logdensityof(BetaBinomial(n, a, b), k), Beta(a + k, b + n - k))`
     - Normalized posterior: `Beta(a + k, b + n - k)`
     - Marginal likelihood (evidence): `exp(logdensityof(BetaBinomial(n, a, b), k))`
     - Prior predictive marginal of `k`: `BetaBinomial(n, a, b)`.
5. **Slice E — Simple Gaussian Marginalization with Trace-Sensitive Extraction:**
   - `x ~ Normal(m, s); y ~ Normal(x, t); return y`:
     - CAS discovers return-value measure `Normal(μ = m, σ = sqrt(s^2 + t^2))` (variance `s^2 + t^2`) and conditional reconstruction kernel `x | y`.
     - Return-value sampler / density eliminates `x` completely; full-trace query retains `(x, y)`.

---

## 5. Showcase Documentation (`Tilde/docs/` & Standalone `MeasureTheory` CAS Examples)

Revive Tilde's `Documenter.jl` + `Literate.jl` site (`docs/Project.toml` fixed to Tilde UUID `73a6ac3c-4b34-4cca-a813-308f7589d80d`, `docs` job re-enabled in `.github/workflows/CI.yml`) with executed tutorials highlighting what conventional PPLs cannot do:
1. **Programs as Measure Algebra (`01-programs-as-measures.jl`)**: Slices A, B, and C — `for` vs `For` unifying to `IndexedProduct`, mass-preserving projection with improper/weighted measures, and sharing `(x, x)` vs independence `μ ⊗ μ`.
2. **Exact Evidence-Preserving Inference & Collapsed Sampling (`02-exact-conditioning-and-collapse.jl`)**: Slices D and E — symbolic Beta–Binomial disintegration (simultaneously yielding normalized posterior, exact marginal evidence, and predictive law) and trace-aware Gaussian collapse (`return y` vs full trace `(x, y)`).
3. **Importance Sampling as Radon–Nikodym Derivatives (`03-importance-sampling-logd.jl`)**: `log𝒹(target, proposal)` canceling shared priors and shared model sites symbolically without evaluating redundant densities.
4. **Exact Spike-and-Slab & Sparse Graphical PDMPs (`04-sticky-and-sparse-pdmp.jl`)**: Continuous-time Sticky Zig-Zag with Dirac spikes at zero and sparse AR(1) Zig-Zag via `0`-byte coordinate partials `∂neglogp`.
5. **Plain Julia Without Compromise (`05-zero-overhead-julia.jl`)**: Transparent mathematical maps + zero-overhead RGF residual closures matching hand-written Julia LLVM IR, with compile-time `BoxedCaptureError` diagnostics.
