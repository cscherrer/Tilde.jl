# Tilde revival: design

Date: 2026-12-28. Status: draft for review.

This document covers the overall architecture of a revived Tilde.jl and the
detailed design of its first project (P1). Later projects (P2–P4) get their own
detailed designs when they start; the architecture here constrains them.

Evidence for the measured claims below is in `scripts/design-probes/` (see
§11). "Your posts" refers to Chad's Discourse and Zulip posts from 2021–22,
linked in §11.

## 1. Intent

Tilde is a probabilistic programming language in which a model is ordinary
Julia code (loops, conditionals, comprehensions, lambdas) with `~`
statements. Inference primitives (`rand`, `logdensityof`, …) are generated
code, specialized on the types of the model's arguments, observations and
parameters.

As in Soss, the point of a model is to be a more powerful way to express a
measure. A model applied to arguments is a measure, built from MeasureTheory
measures, and it composes with them.

The organising principle (Chad): "the right interface is that we have a
measure and an inference algorithm. These have to be compatible in order to
work together. And critically, a model is just a measure (or a kernel) on a
different space." See §5.9.

The revival has three aims, in this order of priority:

1. **No compromise on performance.** Generated code must match hand-written
   Julia. "Match" means the same optimized code where that can be checked (for
   example identical LLVM IR), and benchmarks otherwise.
2. **Inference that can jump around a model** without a dictionary trace: an
   MCMC step that changes a few choices re-runs only what depends on them; a
   sequential method can pause and resume a loop. In Chad's words (Discourse,
   Mar 2022): "the 'trace' could just be made of local variables, so it's all
   in code with no data structure at all."
3. **Optimization through several IR levels:** at each level, rewrite, then
   lower to the next level. Each level's representation is designed to make
   the best possible optimizations available (§5.0). Metatheory.jl v3
   e-graphs are the leading candidate for the rewrite engine, but the choice
   is open (§4).

Why now:

- MeasureBase 0.15 (released 2026-12-22) is a new, actively maintained
  foundation, with batched kernels, transports through standard measures, and
  GPU/Reactant support. It breaks Tilde's current dependencies.
- Julia 1.14 (rc2 released 2026-12-27) makes JuliaLowering the default
  lowering. Its scope resolution gives every binding a unique id, which is the
  front end this design needs.
- Metatheory 3.0 (`ale/3.0` branch, PR #185), the leading rewrite-engine
  candidate, is close to release.
- Wren.jl (announced 2026-12-01, "inspired by Tilde.jl") shows interest in this
  design space. It leaves loops largely unsolved: loops are plain Julia, loop
  vectorization needs an explicit `@batch` that rejects loop-carried
  dependencies, and under Reactant `@trace for` cannot contain `~` (their issue
  #445).

## 2. Goals, non-goals, anti-goals

### Goals

1. Model bodies accept plain Julia: `~`, assignments, `for`, `while`, `if`,
   comprehensions, lambdas, `let`.
2. Every inference primitive is generated code with no overhead over
   hand-written Julia. In particular, lambdas and comprehensions inside models
   cost nothing (§5.3).
3. A structured, multi-level IR (§5.1), with rewrites at each level (P3).
   Each representation is designed for the optimizations it must enable
   (§5.0), and the rewrite engine is chosen by explicit criteria (§4).
4. Resumable inference: a loop can be re-entered at a saved iteration with its
   saved carried state, and inference can re-run only the parts of a model
   affected by a change (P4).
5. Inference-side transformations requested by a primitive, without changing
   the model: subsampling with reweighting, control variates, peeling a loop's
   first iteration, batching onto MeasureBase kernels.
6. Models are MeasureBase 0.15 measures (or kernels, before arguments are
   applied) and compose with MeasureTheory measures: a model closure can appear on the right of `~`, inside `For` and
   `^`, and in products, and conditioning yields a measure. Distributions.jl
   is not a target vocabulary. Composition at least matches Soss: submodels, higher-order
   models, nested definitions, conditioning through submodels, `merge`
   (§5.10).
7. A runtime interface for sequential and particle methods that drive a
   model step by step (P4). DynamicIterators.jl's command protocol
   (`drive(iter, command)` with `Start`, `Resume`, `Step`, `Observe`, …) is a
   candidate. So far it's only identified as potentially useful, and P4
   evaluates it.
8. Subsume Soss (§5.8): Soss's model transformations and symbolic
   log-density simplification become IR transformations and rewrites, and
   they extend beyond Soss's straight-line DAG models where the IR can prove
   what they need.
9. Inference pairs a measure with an algorithm through a capability protocol
   (§5.9). No algorithm special-cases Tilde models, and Tilde models supply
   capabilities from the IR.

### Planned later (not in P1–P4, but the design must keep them possible)

- **Reactant/GPU execution** (Chad: "would be useful. Definitely keep it open
  as coming later"). P2's representations must keep it possible:
  - explicit loop-carried state with types fixed across iterations, which is
    what Reactant's `@trace while` requires;
  - branch-free kernels wherever a condition may be a traced value, which is
    also MeasureBase 0.15's rule for device code;
  - batching onto MeasureBase kernels, which already have GPU and Reactant
    paths.
- **Gen-style custom proposals written as models.** This fits the design but
  isn't scheduled.
- **Model-tailored inference, e.g. involutive MCMC** (Chad: "something more
  tailored to a specific model, say involutive MCMC like Gen has (but more
  Tilde-ish)… could be a follow-up"). It's a follow-up after P4. The design
  must keep it possible:
  - models are measures on structured spaces with path-identified sites
    (§5.9, §5.10);
  - involutions are functions on those spaces;
  - log-abs-det Jacobians come from MeasureBase transports
    (`with_logabsdet_jacobian`).

### Non-goals

- User-written `@goto`/`@label` in model bodies. These are rejected.
- Compatibility with Turing/DynamicPPL model syntax.

### Anti-goals (a failure even if it "works")

- Any closure or boxing overhead in generated code. A reassigned captured
  variable must be a `@model`-time error, not a silent `Core.Box`.
- Performance that depends on the optimizer happening to constant-fold
  something staging could have guaranteed. Chad's stated preference (Discourse,
  "Constant propagation vs generated functions", Jul 2022) is staged code
  generation on types.
- Silent wrong answers. The vendored GeneralizedGenerated copy does this today
  (§3).
- Duplicated models to express an inference variant. Today
  `benchmarks/bouncy_ss.jl` keeps a second, subsampled copy of the model. That
  pattern must go away.
- Dictionary traces on hot paths.

## 3. Constraints and measured facts

### Platform

- Julia ≥ 1.14. JuliaLowering is the default lowering there. Its pass
  functions (`expand_forms_1`, `expand_forms_2`, `resolve_scopes`) are
  internal, so all use goes through one small adapter module with its own
  tests.
- MeasureBase 0.15 (which requires Julia ≥ 1.10).
- MeasureTheory 0.20, the modelling vocabulary (keyword parameterizations such
  as `Bernoulli(logitp)`, `For`, TransformVariables `as` methods). It's being
  updated for MeasureBase 0.15 in JuliaMath/MeasureTheory.jl PR #274 (branch
  `cs-dev`, version 0.20.0, compat MeasureBase 0.15, TransformVariables 0.8,
  Julia 1.10). Until it's released, Tilde uses it through Project.toml
  `[sources]`. P1 can't be released before MeasureTheory 0.20 is.
- If Metatheory v3 is chosen, it comes from the unreleased `ale/3.0` branch
  via Project.toml `[sources]`. That blocks registering a Tilde release until
  Metatheory 3.0 is released, so the rewrite engine is used only from P3,
  kept behind a package extension or an optional component until then.
- Chad uses jj, works from the REPL, and wants scripts as functions with a call
  at the bottom (global CLAUDE.md).

### Measured facts

All measured on Julia 1.13.5 or 1.14.0-rc2; the scripts are in §11.

| Fact | Evidence |
|---|---|
| A jump-table `@goto` into a `while` loop body works when the iterator state is an explicit variable. | `goto_probe.jl`: results 306, 100, 205 as expected |
| A `@goto` into a `for` loop body compiles, then crashes Julia ("Unreachable reached", illegal instruction in `iterate`). | `goto_probe.jl` on 1.13.5 |
| A loop with a mid-body jump-table entry is not vectorized by LLVM: 775 ns vs 49 ns (4,096 Ints) with runtime arguments. Re-entering a structured loop at a saved index costs nothing (50 ns). | `goto_vectorize.jl`, `goto_bench2.jl` |
| RuntimeGeneratedFunctions' `closures_to_opaque` rewrite, used inside a `@generated` function, makes a comprehension plus `map` with a lambda about 70× slower (47.5 µs vs 0.68 µs), 14× the allocation, and not type-inferred. | `opaque_probe.jl` on 1.14 rc2 |
| Lambdas lifted to RGFs at macro time and called through a generic `Closure{F,C}` struct give LLVM IR identical (after name normalization) to the plain function: 668 lines each. | `rgf_closure_probe.jl`, `rgf_closure_check.jl`, `rgf_llvm_diff.jl` |
| JuliaLowering on 1.14, stopped after `resolve_scopes`, gives every binding a unique id. Shadowed `let` variables, per-iteration locals and closure arguments are distinct, and assignments in loops resolve to the outer binding. `for` becomes a labelled loop with explicit `iterate` calls and a named iterator-state binding. | `jl114_scope_probe.jl` |
| JuliaLowering's `BindingInfo` flags `is_captured && !is_assigned_once` exactly for the variable that would be boxed. | `jl114_capture_probe.jl` |
| The vendored GG (`src/GG`) has its `Core.Box` conversion commented out (`closure_conv.jl` lines 20–22, 79). A closure incrementing a captured variable twice returns 0 (upstream GG returns 2). | dependency audit, re-run |
| JuliaVariables, MLStyle, MacroTools, Accessors and RuntimeGeneratedFunctions load and work on 1.14 rc2. | `jv114_probe.jl` |

## 4. Approaches

### Core IR

**A. Goto state machine as the core IR.** Desugar `for` → `while` → labelled
blocks, put a block boundary at each `~`, hoist every live variable into a
typed state struct, and emit one function with a jump table.

- For: resuming at any `~` is free, and it's closest to the 2021–22 plan in
  Chad's posts.
- Against:
  - Loops entered mid-body lose vectorization (16× in the probe).
  - A control-flow graph isn't a term, so e-graph rewrites only apply inside
    straight-line blocks.
  - Model structure (an iid loop is a power measure) is lost before
    optimization.
  - All live state must be typed up front. ResumableFunctions does this with
    an inference pass that its own comments call not really safe, and it gives
    up on recursion.

**B. Structured IR with explicit loop state (chosen).** Loops are terms whose
loop-carried values are explicit inputs and outputs. This is the
θ-node/RVSDG style that equality-saturation compilers use for loops (Tate et
al. 2009 PEGs; eggcc).

- For:
  - Every level is a term, so Metatheory applies at each one.
  - Loops stay natural loops and vectorize.
  - Resuming means calling a loop's lowered code at iteration k with its saved
    state, which costs nothing.
  - Explicit carried state is also what Reactant needs.
- Against:
  - Resuming at a `~` in the middle of a loop body means splitting the body
    there, or re-running from the start of that iteration.
  - `break`, `continue` and early `return` must be encoded, as exit flags in
    the carried state.
  - Carried-state analysis must be built.

**Dropped: rewriting Julia's typed SSA IR** through a compiler plugin. The
`~` and measure structure are gone by then, compiler internals change every
release, and it doesn't fit "optimize at each level".

Chad's decision: B ("Generally I prefer structured IR").

### Code generation

| Option | Outcome |
|---|---|
| Keep the vendored GG | Rejected: silent wrong answers (§3), unmaintained since 2022, and it loads a second copy alongside the registered GG pulled in by NestedTuples/TupleVectors. |
| RGF with opaque closures (`closures_to_opaque`) | Rejected: about 70× slower and not inferred (§3). |
| Write a new GG | Unnecessary given the next row. |
| **Staged `@generated` code + closures lifted to RGFs at `@model` time + generic `Closure` struct (chosen)** | Identical LLVM to plain Julia (§3). Chad: "Better if we can get RGF working cleanly without overhead". |

### Scope resolution

| Option | Outcome |
|---|---|
| JuliaVariables (current) | Kept for P1 only. It works on 1.14, but its code is unchanged since 2021 and Chad's issues #28/#29 are still open. |
| Write our own resolver | Unnecessary on Julia ≥ 1.14. |
| **JuliaLowering, behind an adapter (chosen, from P2)** | Verified on 1.14 rc2 (§3). Chad: "I'd also be ok depending on Julia 1.14+". |

### Rewrite engine (open)

Metatheory.jl v3 is the leading candidate. Chad: "Metatheory is a strong
contender here but we can consider alternatives", and "I expect Metatheory
will be useful in at least some levels". So the likely outcome is Metatheory
at some levels, possibly alongside another approach elsewhere (see Hybrid
below). The decision is made during P2's detailed design, because the
representation and the engine constrain each other (§5.0).

| Candidate | Notes |
|---|---|
| Metatheory.jl v3 (`ale/3.0`) | Julia-native e-graphs. Active (commits through Dec 2026), unreleased. Chad is already experimenting with it in MeasureTheory (WIP change "symbolic sum / Metatheory experiments"). |
| Rule-based term rewriting (e.g. SymbolicUtils.jl rewriters) | Deterministic and cheap, but has phase-ordering problems. |
| Hand-written passes (MLStyle pattern matching) | Most predictable, and the cheapest at compile time. No equality saturation. |
| Hybrid | E-graphs where rewrites are algebraic and profitability is unclear (measure and expression terms at level 1). Directed passes where a transformation's profitability is clear (peeling, fusion, hoisting at level 2). |

Dropped:

- **egg (Rust)**, even though Chad's `dslcompile` uses egg 0.10. Development
  focus has moved to egglog: egg's last commit was 2026-09-28 and it gets a
  few a year, while egglog is active (PR #1100 merged 2026-12-20).
- **egglog.** Chad: it "seems nice but isn't so programmable". It's a
  declarative language, and Tilde's rewrites need to be driven from Julia
  code.
- Both also carry an FFI boundary, term marshalling, and a Rust build
  dependency.

Criteria:

1. Can rules be stated over loop terms with explicit state, and over terms
   with binders? Binders are a known weak spot for e-graphs. The θ-node
   encoding (explicit loop inputs and outputs) avoids binders inside loops.
2. Analyses: types, support, observed/unobserved, conditional independence.
3. Extraction under custom cost models per level (flops, allocations,
   vectorizability, batchability).
4. Compile-time cost when run inside staged code generation (bounded, and
   cached per model hash and types).
5. Determinism: the same model and types always give the same generated code.
6. Maintenance and release status; Julia-native vs FFI.

### Subsampling and similar inference variants

Subsampling is an inference concern, with the model exposing the structure
that makes it valid (§5.5). Chad agreed and compared it to Gen's programmable
inference (§5.6).

## 5. Architecture

### 5.0 IR representation requirements

The representation at each level decides which optimizations are even
expressible, so each level is designed against a catalogue of target
optimizations. A representation is accepted only if each target can be
stated as a local rule or an analysis on it. This is the core of P2's
detailed design. Requirements known now:

- **Effects are explicit.** A `~` site is an explicit node with a stable
  identity (binding id plus loop indices). Randomness and the context
  (`_ctx`) never flow through hidden mutation. That's what jump-around
  inference, resumption and dependency tracking need.
- **Loop state is explicit.** Loops have explicit carried values and index
  sets, so the representation can say whether a loop is Map-like or
  Unfold-like (§5.5), and peeling, fusion, hoisting and batching are rules on
  it.
- **Measures are structural terms.** Power, product, `For`, bind, pushforward,
  conditioning and weighting stay as terms rather than opaque calls, so
  algebraic laws (iid loop → power measure, conjugacy, reparameterization,
  marginalization, `Bernoulli(logistic(v))` → `Bernoulli(logitp = v)`) apply.
- **Some rewrites depend on the observed set and the primitive.** Conjugacy
  needs to know what's observed, and dead-code elimination needs to know which
  primitive is running. Those rewrites run at staging time, inside the
  generator where the obs/pars/cfg types are known, not at macro time. So the
  IR must be retrievable at staging time (§5.2), and rewrites are split into a
  macro-time set (type- and observation-agnostic) and a staging-time set.
- **Facts are analyses, not annotations.** Types, supports, observedness and
  conditional independence are computed (e-class analyses, or equivalent), so
  rewrites can depend on them.
- **Each level has a cost model,** used to choose among equivalent forms
  (flops, allocations, vectorizability and batchability onto MeasureBase
  kernels).
- **Provenance is kept.** Every node links back to source syntax (from
  JuliaLowering), so errors point at user code.
- **Compile time is bounded.** Staging-time rewriting has limits and is
  cached per model hash and types.

### 5.1 Pipeline

```
@model body (Julia syntax with ~)
  │  macro time
  ▼
Front end: JuliaLowering expand + resolve_scopes (via adapter)
  → unique bindings, explicit `iterate`, capture check (§5.4),
    lambdas lifted to RGFs (§5.3), model IR stored under a hash (§5.2)
  ▼
Level 1, model terms: sites (~), assignments, measures, loops, conditionals
  rewrites (P3; engine per §4): iid loop → powermeasure, data loop → productmeasure,
  conjugacy, reparameterization, marginalization; later, Mitosis-style
  backward filtering
  ▼
Level 2, loop terms with explicit carried state
  classification: Map-like (no carried state) vs Unfold-like (carried state)
  rewrites (P3/P4): hoist invariants, fuse loops, peel first iteration
  (type-stable carried state), batch onto MeasureBase `logdensities`, drop
  work a primitive doesn't need, subsample / control variates (on request)
  ▼
Level 3, Julia code: staged @generated per (model, args, obs, pars, cfg) types
  closure-free: `while` loops, `Closure(rgf, captures)`, resumable entry
  points as functions of explicit loop state (never a jump into a loop body)
```

In P1, only the front end's closure lifting and capture check are new. P1
codegen is today's `make_body` with GG removed. Levels 1–3 arrive in P2.

### 5.2 Storing the model

Today the model body and module are encoded in the model's type through GG's
`to_type`/`from_type` (`AbstractModel{A,B,M}`). The replacement stores the
model's expression (later its IR) in a precompile-safe cache keyed by a hash
held in the type, the way RuntimeGeneratedFunctions does it. Two ways to do
that, builder's choice:

- create an RGF for the model function at macro time and read it back with
  `RuntimeGeneratedFunctions.get_expression` (public API) inside the
  `@generated` generator;
- or a Tilde-owned cache using the same `init(@__MODULE__)` pattern.

### 5.3 Closures: lifted to RGFs, zero overhead

At `@model` time, every lambda and comprehension/generator body in the model
is rewritten into an RGF whose leading arguments are its captured variables.
The generated code then constructs `Tilde.Closure(rgf, captures)`, defined once
in Tilde:

```julia
struct Closure{F,C<:Tuple} <: Function
    f::F
    captures::C
end
@inline (c::Closure)(args...) = c.f(c.captures..., args...)
```

A comprehension `[g(x) for x in xs]` becomes
`collect(Base.Generator(Closure(rgf, caps), xs))`, which is what Julia's own
lowering produces. The RGF objects are created at macro time (where creating
an RGF is allowed) and interpolated as constants into the `@generated` output,
so the output contains no closures, no opaque closures and no `Core.Box`. This
is the probed design (§3: identical LLVM).

Nested lambdas are lifted recursively. RGFs must be constructed with
`opaque_closures = false`: the constructor's default applies
`closures_to_opaque`, which is the slow path rejected in §3.

A `~` inside a lambda or comprehension is a `@model`-time error in P1. The
reason: `_ctx` is an immutable value replaced at each `~`, so an update made
inside a lambda would be lost silently. No current test uses this. In P2, maps
over sites are lowered to loop IR, which threads state explicitly.

### 5.4 Captured variables

Lifted closures capture by value when they are created. They match Julia's
semantics exactly unless a captured variable is reassigned after the closure is
created. In that case Julia's closure would see the new value through a
`Core.Box`. Following OhMyThreads (`BoxedVariableError`,
`@allow_boxed_captures`):

- **The rule:** reject a captured binding if any assignment to it can execute
  after the closure is created. Structurally, that's an assignment that is
  textually later in the closure's enclosing blocks, or anywhere inside a loop
  that encloses the closure's creation (the back edge). Reassignment before
  creation is fine.
  - This accepts the common "fill `x[i]` in a loop, then capture `x`" pattern.
  - Julia's stricter boxing flags (JuliaVariables `is_shared && is_mutable`,
    JuliaLowering `is_captured && !is_assigned_once`) would wrongly reject
    that pattern.
  - The check runs on the scope-resolved body after `~` has been rewritten, so
    the `x = set(x, …)` assignments from `x[i] ~ d` count where they should.
- **Where it runs:**
  - P1: on the JuliaVariables-resolved `Expr`, using the unique names to
    identify bindings.
  - P2 onward: on the JuliaLowering tree, and the error points at the source
    location (the binding's `node_id` syntax).
- **The error** names the variable. An opt-out macro is offered; with it,
  semantics are correct but performance isn't guaranteed, because the variable
  is boxed explicitly.
- **Backstop for closures passed in as model arguments:** an OhMyThreads-style
  walk of the argument closure types for `Core.Box` fields, done in the
  generator, so it's free when types are concrete.

### 5.5 Subsampling and other inference-side rewrites

Subsampling is one instance of the capability protocol (§5.9). A
subsampling algorithm requires the capability "the log density factors as a
sum over an index set". Any measure that provides it is compatible: a
MeasureTheory `For`, product or power measure, or a Tilde model.

For a Tilde model, the model states the target: `for i in 1:N; y[i] ~ …` is a
product over `i`. At level 2, a loop with no carried state whose body depends
on `i` only through indexing is Map-like: a product of conditionally
independent terms over an index set. That's where the model gets the
capability. The algorithm can then request a rewrite of such a loop:

- **subsampled estimate:** index set → `S`, scale by `N/|S|` (on MeasureBase
  0.15, `logdensities` over a view of the data batch);
- **control variates:** `ℓᵢ(θ) − ℓᵢ(θ̂)` plus the full sum at `θ̂`, precomputed.

The IR refuses these on Unfold-like loops (carried state), which gives a
validity check the hand-written `ss_model` doesn't have. The subsample and its
RNG belong to the inference algorithm. For example, ZigZag uses
`seed = hash(t)` so the rate and its derivative at event time `t` see the same
subsample (`bouncy_ss.jl` line 68). An explicit weight in the model is reserved
for cases that change the target on purpose (tempered posteriors, coresets).
If analysis can't prove independence, an annotation may assert it.
MeasureBase 0.15 removed power-weighted measures (`↑`), so issue #23's
approach needs replacing anyway.

### 5.6 Relationship to Gen

The same split as Gen's programmable inference: a fixed model, with inference
as separate code that exploits structure. Gen's `Map` and `Unfold`
combinators correspond to the Map-like and Unfold-like loops at level 2. The
differences:

- Tilde infers this structure from plain `for` loops. Gen's static language
  forbids top-level `if`/`for`/`while` and closures, so users write the
  combinators by hand.
- Tilde's trace is local variables, not choice maps.
- An inference primitive can rewrite the model's IR at compile time, in
  addition to running it.

### 5.7 Models as MeasureBase 0.15 measures

- `AbstractConditionalModel` (closures and posteriors) stays
  `<: AbstractMeasure`.
- `AbstractModel` stops subtyping `AbstractTransitionKernel` (removed in 0.15:
  "kernels are plain functions"). A model is callable, `m(args)` returns a
  `ModelClosure`, which is all `likelihoodof` needs.
- Primitives use the 0.15 extension points:
  - `MeasureBase.logdensityof_impl`, or `logdensity_def` with `basemeasure`, in
    place of direct `logdensityof` specializations;
  - `insupportof` in place of `insupport`;
  - `rand_impl` with a HeterogeneousComputing `GenContext`, keeping
    `rand(rng, T, mc)` as the convenience entry point;
  - `testvalue(T, μ)`.
- The modelling vocabulary is MeasureTheory 0.20 (keyword parameterizations,
  `For`, `^`). Tilde does not target Distributions.jl directly.
- Conditioning keeps Tilde's `ModelPosterior` with `|`. `mintegrate` is
  available where a likelihood/prior split is wanted.

### 5.8 Subsuming Soss

Soss restricted models to straight-line DAGs (each statement `x = rhs` or
`x ~ rhs`) and offered transformations and symbolic simplification on that
form. In 2021 Chad said Soss "is about syntax-level representation and
manipulation, and run-time codegen", and in 2022 that "the DAG
transformations from Soss are possible [in Tilde], but building them is more
involved". Level 1 makes them less involved, because binding ids give exact
dependencies.

| Soss feature | In this design | Scope |
|---|---|---|
| `prior`, `likelihood`, `predictive`, `Do`, `prune`, `markovBlanket`, `parents`/`children`, `toposort` (`src/transforms`, `graph.jl`) | Level-1 transformations on dependencies derived from binding ids | Exact for straight-line models, which is all of Soss's fragment. Extended to loops and conditionals where the IR proves what's needed: Map-like loops split cleanly. Unfold-like loops and branches on random values limit some transformations, such as an exact Markov blanket. |
| `symlogdensity`, `sourceCodegen`, `symbolic/rules.jl` (SymbolicUtils) | Rewrites at levels 1–2. Chad's MeasureTheory "symbolic sum / Metatheory" experiments are this capability, e.g. sums over iid data → sufficient statistics. | P3 |
| Inference wrappers: `dynamicHMC`, `advancedHMC`, importance, rejection, power posterior, `particles`, `getMAP` | Tilde primitives or package extensions, ported as needed | Not scheduled in P1–P4, except where a benchmark needs one |
| SampleChains integration; SossMLJ | Extensions; a TildeMLJ is mentioned in Tilde's to-do list | Not scheduled |

So, in capability, Tilde is intended to subsume Soss: everything Soss does on
DAG models, plus models with control flow. This is call #15 in §9.

### 5.9 Measures, kernels and inference algorithms

Chad: "we have a measure and an inference algorithm. These have to be
compatible in order to work together. And critically, a model is just a
measure (or a kernel) on a different space."

- **Composition follows from this** (§5.10): a submodel is a measure on a
  sub-space, and a higher-order model is a kernel taking a kernel.
- **A model is a kernel or a measure.**
  - An unapplied model is a kernel, `args ↦ measure`. In MeasureBase 0.15,
    "kernels are plain functions" (`mkernel`, `mbind`).
  - A `ModelClosure` or `ModelPosterior` is a measure on the model's own space:
    the structured space of its sites' values (a NamedTuple of site values;
    arrays for sites in loops; nested for submodels).
  - Composition (a model on the right of `~`, in `For` or `^`, or in a bind)
    is measure and kernel composition.
- **An inference run is a measure plus an algorithm.** Algorithms are values,
  and nothing in an algorithm special-cases Tilde models.
- **Compatibility is a capability protocol.** An algorithm declares the
  capabilities it requires; a measure provides capabilities. Examples:

  | Algorithm | Required capabilities |
  |---|---|
  | HMC / NUTS / FFFSampler | log density and gradient on an unconstrained space (via a transport) |
  | ZigZag / sticky ZigZag | per-coordinate partial derivatives, sparsity structure |
  | Subsampled ZigZag, SG-MCMC | log density as a sum over an index set (§5.5) |
  | SMC / particle filters | a sequential decomposition (step, observe) |
  | Gibbs, jump-around MCMC | local conditional updates; re-running only dependents |

  - **Basic capabilities** (sampling, log density, transport, gradients) come
    from MeasureBase/MeasureTheory for any measure.
  - **Structural capabilities** (factorisation, sequential decomposition,
    conditional structure) come from the measure's structure. MeasureTheory
    combinators (`For`, product, power, bind) can provide them. Tilde models
    provide them from the IR: Map-like loops give factorisation, Unfold-like
    loops give sequential decomposition, binding-level dependencies give
    conditional structure.
- **Capabilities are plain functions, not a separate trait system.** Each
  capability is an ordinary function, e.g. `factorization(μ)`, with a
  fallback that returns a sentinel such as `NoFactorization()`. This is the
  convention MeasureBase 0.15 already uses (`NoFastInsupport`, `NoDOF`,
  `NoFastDOF`).
  - Because the return type is inferred, an algorithm's check
    (`f isa NoFactorization`) is folded away at compile time. A missing
    capability throws an error naming it on the first call, before any work.
    Probe: `capability_probe.jl`, which shows no runtime branch in optimized
    code.
  - User friction (Chad: "Fine if we do, but I want low user friction"):
    - **Model users write nothing.** Tilde derives a model's capabilities from
      the IR.
    - **Measure authors** implement the methods they can, as they already do
      for MeasureBase.
    - **Algorithm authors** call capability functions, with a small helper
      that produces the "missing capability" error.
- **Requesting a capability can produce a derived object.** For example, a
  subsampled log-density estimator, or a resumable stepper. For a Tilde model,
  that's an IR rewrite at staging time (§5.0). The model itself never
  changes.
- **The protocol lives in a small interface package** (Chad: "I generally
  like the approach of an 'interface' package"), separate from Tilde.
  - **Contents:** the capability functions, their sentinel fallbacks, a
    `require`-style helper for the "missing capability" error, and test
    helpers for implementers.
  - **It builds on existing interfaces** for the basic capabilities:
    DensityInterface (`logdensityof`) and LogDensityProblems. LogDensityProblems
    already uses the same pattern: `capabilities(T::Type) = nothing` by
    default, and `LogDensityOrder{K}()` when log density (K = 0) or gradient
    (K ≥ 1) is available. The new package adds the structural capabilities
    (factorisation, sequential decomposition, conditional structure).
  - **Dependencies are minimal.** MeasureBase/MeasureTheory measures implement
    it (directly or through package extensions), Tilde implements it for
    models, and samplers consume it. ZigZagBoomerang and FFFSampler are
    candidate first external users.
  - **Open (P2/P4):** which capabilities exist and their exact signatures,
    and the package's name and home.

### 5.10 Composability (Soss-level)

Chad: "I want the kind of composability Soss has. Submodels, etc." Soss's
README: "models are first class, and can be composed or nested … inference
will handle both together."

**What must work.** The first four already work today and are covered by
`test/runtests.jl`; P1 must keep them working.

1. **Submodels:** `m ~ sub(a = a, b = b)` with any model, including one passed
   in as an argument (`outer(sub = inner)`). The latent value is the
   submodel's site values, nested; `predict` gives its return value.
2. **Higher-order models:** models as arguments, and functions returning
   models (e.g. Soss's HMM demo, where `step(s)` returns a model closure).
3. **Models defined inside a model body** (`obs = @model params begin … end`,
   `params ~ (@model …)()`). An inner model must not capture the outer
   model's locals implicitly: a model's body is stored by hash (§5.2), not as
   a closure. Outer values must be passed as arguments, and the capture
   check (§5.4) reports violations.
4. **Conditioning through submodels:** observing a submodel's value or its
   nested sites (`outer(sub = inner) | (m = x,)`).
5. **Models inside combinators:** `For(…) do j … end` over submodels, `^`,
   products and binds of model closures.
6. **`merge` of models,** as Soss has. Planned as a level-1 transformation
   (P2/P3); Tilde doesn't have it yet.

**IR requirements (for P2):**

- **Inline what's known.** When a submodel's type is concrete at staging
  time, its type carries its hash (§5.2), so its IR is inlined into the
  parent's. Then optimizations, capabilities (§5.9), subsampling and
  jump-around inference work across the boundary.
- **Otherwise, treat it as a measure.** When the submodel isn't known
  statically, it's an opaque measure. It still provides its own capabilities,
  so composition never depends on inlining.
- **Sites have path identities.** A site inside a submodel is identified by
  its path (parent site, then child site, plus loop indices). Conditioning,
  resumption and dependency tracking need that.

## 6. Projects and order

1. **P1, port and modernize:** Julia 1.14, MeasureBase 0.15, dependencies,
   GG → RGF with lifted closures, capture check, baseline benchmarks. Today's
   codegen semantics otherwise. Detailed in §7.
2. **P2, front end and IR levels, no rewrites yet:** the JuliaLowering adapter
   and levels 1–3 as in §5.1, reaching parity with P1 on all benchmarks and
   tests. P2's detailed design produces the catalogue of target optimizations
   and the representation for each level (§5.0), and chooses the rewrite
   engine (§4).
3. **P3, rewrites:** one level at a time, with the chosen engine, each
   rewrite benchmarked against P2.
4. **P4, inference:** resumable loops, re-running only what a change
   affects, subsampling/control-variate primitives, and a runtime interface
   for sequential methods (evaluating DynamicIterators as a candidate). Adds
   the state-space benchmark. The capability interface package (§5.9) is
   created here, when its first consumers arrive. Its capability list is
   drafted in P2's detailed design, together with the IR.

Each project gets its own detailed design and plan when it starts.

## 7. P1 detailed design: port and modernize

**Outcome:** Tilde loads on Julia 1.14 with MeasureBase 0.15. Its test suite
passes, with model semantics unchanged except where §7.4 says otherwise.
Vendored GG is gone. Lambdas and comprehensions in models are zero-overhead.
Baseline benchmark numbers are recorded.

### 7.0 Order of work

MeasureTheory PR #274 is "getting close but needs a little fine-tuning"
(Chad). The plan was to do the MeasureTheory-independent work first, but the
old stack **can't load on Julia 1.14** at all: the old DistributionMeasures
fails to parse ("invalid syntax in left-hand side of assignment"), so
MeasureTheory 0.17 and Tilde are skipped. MeasureTheory `cs-dev` (0.20.0)
does load and work on 1.14 rc2 (`Bernoulli(logitp = …)`, `For`, `as`). So
P1's order is:

1. A minimal port that loads on 1.14 against `cs-dev` through `[sources]`,
   with dependency cleanup, keeping GG for the moment (it loads on 1.14).
   Add `.vscode/` to `.gitignore` (Chad: ".vscode should be dropped"; his
   local file is left alone).
2. Model storage (§5.2), GG → RGF with lifted closures (§5.3), and the
   capture check (§5.4). None of this depends on MeasureTheory's API.
3. The MeasureTheory-sensitive parts last: primitives on MeasureBase 0.15
   extension points (§7.3), the ZigZagBoomerang extension and bouncy demo
   (§7.7), and the baseline benchmarks (§7.6).

The implementation plan is `docs/superpowers/plans/2026-12-28-tilde-p1-port.md`.

### 7.1 Dependencies (`Project.toml`)

| Package | Action |
|---|---|
| julia | `"1.14"` |
| MeasureBase | `"0.15"` |
| MeasureTheory | `"0.20"`, via `[sources]` on `cs-dev` (PR #274) until released. Keeps the modelling vocabulary and the `as` methods. |
| DistributionMeasures | Drop (doesn't support MeasureBase 0.15; not needed with MeasureTheory 0.20). |
| Vendored `src/GG`, DataStructures, Serialization | Delete (GG's only users). |
| RuntimeGeneratedFunctions | Add (current 0.5.x). |
| TransformVariables | `"0.8"` for P1, matching MeasureTheory 0.20, which keeps the per-measure `as` methods (e.g. `src/combinators/transforms.jl`). Tilde's own glue only combines them (`src/primitives/measures.jl`). Keeping it long-term or moving to an alternative (e.g. MeasureBase transports) is open (§9, call 3). |
| NestedTuples, TupleVectors | Inline what Tilde uses (`lazymerge`, `rmap`, `schema`, `TypelevelExpr`, `unwrap`, `chainvec`; about 35 matching lines). The current releases can't be installed alongside MeasureBase 0.15 (Static 0.6 / ArraysOfArrays 0.6 bounds). |
| SampleChains, SampleChainsDynamicHMC (`@require`) | Move the DynamicHMC glue to a package extension. It stays inactive until those packages get releases compatible with MeasureBase 0.15. |
| Requires | Drop (package extensions). |
| IfElse | Drop (archived; use `Base.ifelse`). |
| Tricks | Drop (`hasmethod` on ≥ 1.10). |
| NamedTupleTools | Drop (one use; `NamedTuple{K}(vals)`). |
| StatsBase, ChainRulesCore | Drop (unused; MeasureBase has a ChainRulesCore extension). |
| StatsFuns | Drop the `@reexport`. Depend on it only if used directly, at "1, 2". |
| Static | `"1"` |
| DensityInterface | `"0.4, 1"` |
| Accessors, MacroTools, MLStyle, JuliaVariables | Keep. Accessors internals (`opticcompose`, `setmacro`, …) are used and aren't public API, so pin and test. |

### 7.2 Code generation

- **Model storage:** per §5.2, replacing `to_type`/`from_type` for the model
  body and module. `AbstractModel`'s type parameters change accordingly.
- **`runmodel`:** stays `@generated`. `make_body` keeps its current logic
  (observed vs unobserved decided from the obs/pars types at generation time).
  Its output is passed through the closure lifting of §5.3 rather than GG's
  `mk_function`/closure conversion.
- **Closure lifting needs `@model`-time knowledge of each lambda,** so it runs
  in the `@model` macro on the scope-resolved body (JuliaVariables in P1),
  producing RGFs that `make_body` references.
- **Capture check:** per §5.4, P1 variant.

### 7.3 Primitives

Update `rand`, `logdensityof`/`unsafe_logdensityof`/`logdensity_def`,
`insupport` → `insupportof`, `testvalue`, `basemeasure`, `measures` and
`predict` to the 0.15 extension points in §5.7. `basemeasure(m, pars)`
(two-argument) has no 0.15 counterpart: use `localmeasure(μ, x)` or keep it
Tilde-internal (builder's call).

### 7.4 API changes users will see

Model syntax doesn't change: MeasureTheory 0.20 keeps `Normal(μ = …)`,
`Bernoulli(logitp = …)`, `For` and `^`.

- `rand(mc, N)` currently returns a TupleVector. MeasureBase 0.15's convention
  is that `rand(μ, n)` throws and `rand(μ^n)` is used instead. P1 follows the
  convention if `rand(mc^N)` can be made to work for model closures; otherwise
  Tilde keeps its method on its own type and documents the exception (my call,
  see §9).
- `insupport` → `insupportof`, following MeasureBase.
- Models with a reassigned captured variable now error at `@model` time,
  unless the opt-out is used.

### 7.5 Tests

- **What must pass:** the testsets `test/runtests.jl` actually runs today (it
  includes `examples-list.jl` and `doctests.jl`), updated for §7.4.
- **Soss-era files stay disabled:** `tests.jl`, `linear-model.jl`,
  `transforms.jl` and `MyPackageTests.jl`. They test functions that no longer
  exist (`prior`, `likelihood`, `prune`, `predictive`, `Do`, `simulate`,
  `dynamicHMC`, the old `logdensity`). They're listed for Chad to decide on
  deletion; P1 doesn't delete them.
- **Composition tests that exist today must keep passing:** the submodel
  test (`outer(sub = inner)` with conditioning through it) and "Nested
  models" (§5.10).
- **Regression test for the GG `Core.Box` bug class:** a model that reassigns
  a captured variable after the closure is created errors at `@model` time,
  and with the opt-out it gives the right answer. A fill-then-capture model is
  accepted.
- **Zero-overhead test, which blocks P1:** a model with a comprehension and a
  `map` with a lambda has inferred `logdensityof`/`rand`. Its optimized code
  must be identical (the `rgf_llvm_diff.jl` method) to the same model with each
  lambda replaced by a named top-level function. This isolates the closure
  machinery.
- **Whole-model test, measured but not blocking:** generated `logdensityof`
  against a fully hand-written Julia log-density. P1 records the gap, which
  comes from today's `make_body` (ctx threading, `Observed`/`Unobserved`
  wrappers). Closing it is part of P2's acceptance, because P2 replaces that
  code generation.

### 7.6 Baseline benchmarks

Recorded at the end of P1; later projects are measured against them.

1. Logistic regression from Moritz Schauer's Tilde example (Discourse case
   study, Sep 2022; `benchmarks/bouncy.jl` with `lr.data`): `logdensityof`,
   full gradient, and per-coordinate partial derivatives as ZigZag uses them.
2. The subsampled ZigZag of `benchmarks/bouncy_ss.jl`, in its current
   two-model form. This is a baseline to be replaced in P4 by an
   inference-side rewrite of the single model. Its `↑(N / K)` reweighting
   (power-weighted measures no longer exist) becomes a small weighted-measure
   type defined in the benchmark file, not in Tilde. Tilde's API gains no
   weight construct before §5.5's design.
3. A hand-written Julia log-density for model 1, which is the no-overhead bar.

### 7.7 ZigZagBoomerang extension and the bouncy demo

Chad: "bouncy.jl is a nice demo I think? needs an extension for ZZB."

- **The extension.** A package extension, loaded when ZigZagBoomerang is
  present, takes over the glue `benchmarks/bouncy.jl` currently writes by
  hand: the posterior's transform, the full gradient, per-coordinate partial
  derivatives, and the sparsity structure ZigZag needs. Partials were the
  StructArrays-of-Duals path that issue #41 found broken; the extension must
  at least restore working, allocation-free partials.
- **Verified:** ZigZagBoomerang 0.13.1 installs and runs on Julia 1.14 rc2
  (`zzb114_probe.jl`).
- **The demo.** `bouncy.jl` becomes a short demo against the extension. It's
  an acceptance item: it runs end to end on Julia 1.14 with the `lr.data`
  logistic regression, and reports sampling diagnostics. It also feeds
  baseline benchmark 1 (§7.6). The formatting change in Chad's uncommitted
  copy (`1:(end-1)`) is folded into the rewrite.
- **Later:** once the capability interface package exists (§5.9), the
  extension's glue is expressed through capabilities.

## 8. Left to the builder

- File and module layout, internal names, and how P1 is split into
  commits/PRs.
- Which of the two model-storage mechanisms in §5.2 to use.
- Benchmark harness details, and which AD backends beyond ForwardDiff to
  include.
- Error-message wording, and the opt-out macro's name.
- What happens to `basemeasure(m, pars)` (§7.3).

## 9. Calls I made (please check)

1. **Project order** P1 → P2 → P3 → P4 (§6), with the rewrite engine used
   only from P3 (Metatheory, if chosen, is unreleased).
2. **First benchmarks** (§7.6): Moritz's logistic regression (gradients and
   partials) plus the existing subsampled ZigZag. The state-space benchmark
   (sequential methods) moves to P4.
3. **TransformVariables:** keep 0.8 through P1, as MeasureTheory 0.20 does.
   Whether to keep it longer or move to an alternative (e.g. MeasureBase 0.15
   transports) is open, and is decided in P2 or P4 by benchmarks and
   ergonomics.
4. **Inline the NestedTuples/TupleVectors helpers** rather than releasing new
   versions of those packages.
5. **Park the SampleChains/DynamicHMC integration** in an inactive extension
   until those packages support MeasureBase 0.15.
6. **`rand(mc, N)`** follows MeasureBase's `rand(μ^n)` convention if feasible
   (§7.4).
7. **Keep JuliaVariables in P1** and switch to JuliaLowering in P2, to keep P1
   focused.
8. **Capture-check opt-out:** with it, boxing is explicit and correct but not
   fast.
9. **Capture rule** (§5.4): reject only assignments that can run after the
   closure is created, not Julia's stricter boxing rule. That accepts
   fill-then-capture models.
10. **`~` inside lambdas** is rejected in P1 (§5.3).
11. **Tests** (§7.5): P1 must pass what `runtests.jl` runs today. The
    Soss-era files stay disabled pending your decision.
12. **Zero-overhead bar for P1** is the closure-isolating test. The
    whole-model gap against hand-written code is recorded in P1 and closed in
    P2.
13. **Baseline reweighting** for `bouncy_ss.jl` lives in the benchmark file,
    not in Tilde.
14. **The rewrite engine is chosen in P2's detailed design,** together with
    the representations, rather than at the start of P3 (§4, §5.0).
15. **Subsuming Soss is a goal** (goal 8, §5.8). Soss's transformations land
    at level 1 (P2/P3) and its symbolic simplification as rewrites (P3). Its
    inference wrappers and MLJ integration aren't scheduled.
16. **Capabilities are plain functions with sentinel fallbacks, not a trait
    system** (§5.9). Checks fold at compile time, and model users write
    nothing.
17. **Submodels are inlined at staging time when their type is concrete,**
    and treated as opaque measures with their own capabilities otherwise
    (§5.10).
18. **Models defined inside a model body can't implicitly capture outer
    locals** (§5.10); outer values are passed as arguments.
19. **The interface package is created in P4,** when it has consumers, with
    its capability list drafted in P2 (§5.9, §6).

## 10. Decided after review

**P1 ordering:** MeasureTheory-independent work first, because PR #274 still
needs fine-tuning (§7.0).

**ZigZagBoomerang extension and bouncy demo** in P1 (§7.7). `.vscode/` is
gitignored.

**Capability protocol in a separate interface package** (§5.9), building on
DensityInterface and LogDensityProblems.

**egg and egglog dropped** as rewrite-engine candidates (Chad: "maybe drop
egg? As I understand devs are now focused on egglog, which seems nice but
isn't so programmable"). See §4.

**DynamicIterators:** a candidate only, "identified as potentially useful"
(goal 7, P4).

**Reactant/GPU:** planned later, and the design must keep it possible (§2).

**TransformVariables:** "open to keeping it or to an alternative" (call 3).

**Rewrite engine: open, Metatheory v3 leading** (Chad: "Metatheory is a strong
contender here but we can consider alternatives. And of course we need to be
very careful with each representation to make best possible optimizations
available"). See §4 and §5.0.

**Modelling vocabulary: MeasureTheory 0.20** (Chad: "I'm not so interested in
Distributions.jl. In Soss the idea was to give a more powerful way to express a
measure… MeasureTheory update is in the works"). The update is PR #274. P1
depends on it through `[sources]` until it's released.

## 11. Sources and evidence

Probe scripts are in `scripts/design-probes/` (README there says how to run
them). Key ones:

- `goto_probe.jl`, `goto_while.jl`: jump tables into loops; jumping into a
  `for` body crashes.
- `goto_vectorize.jl`, `goto_bench2.jl`: vectorization and timing of
  jump-table vs structured loops.
- `opaque_probe.jl`: RGF opaque-closure overhead inside `@generated`.
- `rgf_closure_probe.jl`, `rgf_closure_check.jl`, `rgf_llvm_diff.jl`: lifted
  closures, inference, and identical LLVM.
- `jl114_scope_probe.jl`, `jl114_capture_probe.jl`: JuliaLowering scope
  resolution and capture flags on 1.14.
- `scope_oracle.jl`: Julia 1.13 `code_lowered` slot names (not a clean
  binding map).
- `jv114_probe.jl`: current front-end dependencies on 1.14.

Chad's posts:

- Discourse: "Programmatic goto" (69271), "New Soss interface – request for
  feedback" (65118), "Source code of a function" (4499, post 17), "Counting
  iterations to a type fixpoint" (75876), "Constant propagation vs generated
  functions" (83788).
- Zulip: #blogs › "Probabilistic Modeling with Tilde.jl" (2022-03-24).

External:

- MeasureBase 0.15: release notes and `docs/src/migration.md`.
- Wren.jl: `docs/src/explanations/compilation.md`, `batch.md`, `reactant.md`.
- Gen.jl: `docs/src/ref/modeling/sml.md`, `combinators.md`.
- OhMyThreads.jl: `src/implementation.jl` (`throw_if_boxed_captures`).
- LogDensityProblems.jl: `capabilities(T::Type)` and `LogDensityOrder{K}`.
- MeasureBase 0.15 sentinels: `NoFastInsupport`, `NoDOF`, `NoFastDOF`
  (`src/MeasureBase.jl:281`).
- RuntimeGeneratedFunctions.jl: `closures_to_opaque`, `get_expression`.
- JuliaLowering, in the julia repo at `release-1.14`; Julia 1.14 NEWS:
  "Syntax lowering is now done by JuliaLowering".
- eqsat dialect paper (arXiv 2505.09363), related work on eggcc/PEGs.
- Moritz Schauer:
  - Discourse: Tilde sticky ZigZag (topic 87681), "Skipping parts of a for loop
    in the first iteration" (16252).
  - AutoBayes.jl, Mitosis.jl.
