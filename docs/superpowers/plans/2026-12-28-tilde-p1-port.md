# Tilde P1 (port and modernize) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tilde loads and passes its tests on Julia 1.14 with MeasureBase 0.15 and
MeasureTheory 0.20. The vendored GeneralizedGenerated is gone, lambdas and
comprehensions in models have zero overhead, there's a ZigZagBoomerang
extension with a working bouncy demo, and baseline benchmark numbers are
recorded.

**Architecture:** Code generation stays a staged `@generated` `runmodel`.

- **Model bodies** live in a per-module cache keyed by a hash held in the model
  type. They are no longer encoded into the type with GG's `to_type`.
- **Lambdas and comprehensions** are lifted at `@model` time to
  RuntimeGeneratedFunctions (RGFs) and called through a generic
  `Tilde.Closure`.
- **Free globals** in generated code are qualified with the model's defining
  module.
- **A capture check** at `@model` time rejects closures whose by-value capture
  would differ from Julia's semantics.
- **Primitives** move to MeasureBase 0.15's extension points.

**Tech Stack:** Julia 1.14 (`julia +1.14`, currently 1.14.0-rc2), MeasureBase 0.15,
MeasureTheory 0.20 (`cs-dev`), RuntimeGeneratedFunctions 0.5, JuliaVariables,
MLStyle, MacroTools, Accessors, TransformVariables 0.8, ZigZagBoomerang 0.13
(extension), ForwardDiff (extension), jj.

**Spec:** `docs/superpowers/specs/2026-12-28-tilde-revival-design.md`. §7 is
P1; §5.2–§5.4 cover storage, closures and captures; §3 has the measured facts.
Executors read both documents.

## Global Constraints

- `julia = "1.14"` in `[compat]`.
- `MeasureBase = "0.15"`.
- `MeasureTheory = "0.20"` through `[sources]`:
  `MeasureTheory = {url = "https://github.com/JuliaMath/MeasureTheory.jl", rev = "cs-dev"}`
  (PR #274, still being fine-tuned; the API may shift slightly).
- `TransformVariables = "0.8"`, `Static = "1"`, `DensityInterface = "0.4, 1"`.
- No GeneralizedGenerated, vendored or registered. No opaque closures: every
  RGF is constructed with `opaque_closures = false`.
- Zero closure overhead. The test is identical normalized LLVM IR, using the
  method of `scripts/design-probes/rgf_llvm_diff.jl`.
- Model syntax doesn't change (MeasureTheory vocabulary: `Normal(μ = …)`,
  `Bernoulli(logitp = …)`, `For`, `^`).
- Distributions.jl isn't a target vocabulary. It stays a **test-only**
  dependency, to check interop through MeasureBase's Distributions extension.
- Scripts and demos are functions, with a call at the bottom (Chad's
  CLAUDE.md).
- **jj:**
  - Work in workspace `tilde-p1` at `/home/chad/git/Tilde.jl-p1`, based on
    bookmark `tilde-revival-design`.
  - **Never modify** `/home/chad/git/Tilde.jl` (Chad's working copy, which has
    uncommitted edits).
  - One described change per task. Bookmark `p1-port` at the end.
  - No `jj abandon`, `restore` or `bookmark delete`.
- Test command (all tasks):
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test(test_args=[<groups>])'`
  from the workspace root. With no groups, everything runs.

## Review Focus

1. **A model defined at top level in a precompiled package** must still
   sample after the package is loaded from its cache, so the body cache and
   the RGFs survive precompilation. Test in Task 2.
2. **Model bodies that call functions defined in their own module** (not
   Tilde, not Main), including the same body text in two modules with
   different definitions. Each must use its own module's definitions. Test in
   Tasks 2 and 3.
3. **Parameters outside the support** (e.g. `p = 1.5` for `Uniform()`):
   `logdensityof` returns `-Inf` and doesn't throw. Test in Task 5.
4. **Closures inside loops:**
   - A lambda capturing the loop variable is accepted and gives the correct
     value each iteration.
   - A closure capturing a site array that a later `x[t] ~ …` reassigns is
     rejected (spec call #9). The error must name the variable and say how to
     fix it.

   Test in Task 4.
5. **A submodel from another module whose body contains lambdas or
   comprehensions,** used inside a model in the test module. The lifted RGFs
   belong to the inner model's module. Test in Task 3.

---

### Task 1: Load on Julia 1.14 with MeasureBase 0.15 and MeasureTheory 0.20

The old stack can't load on 1.14: DistributionMeasures fails to parse. So
this task ports just enough to load and keep today's tests green. GG stays
for now (verified to load on 1.14).

**Files:**
- Modify: `Project.toml`, `.gitignore`, `src/Tilde.jl`,
  `src/core/models/abstractmodel.jl`, `src/distributions/iid.jl`,
  `src/primitives/rand.jl`, `src/primitives/testvalue.jl`,
  `src/primitives/predict.jl`, `src/primitives/logdensity.jl`,
  `src/primitives/measures.jl`, `src/core/utils.jl`,
  `src/core/models/posterior.jl`, `test/runtests.jl`
- Create: `src/utils/nested.jl`, `ext/TildeSampleChainsDynamicHMCExt.jl` (moved
  from `src/inference/dynamichmc.jl`)

**Interfaces:**
- Produces:
  - `Tilde.rmap(f, x)`, `Tilde.schema(T)`, `Tilde.lazymerge(a, b)` (internal,
    with the same semantics as NestedTuples 0.3.12);
  - a test runner that takes group names in `ARGS`
    (`Pkg.test(test_args=["storage"])`);
  - `Tilde.AbstractModel{A,B,M}` with no supertype.

- [ ] **Step 1: Create the workspace.**
  `cd /home/chad/git/Tilde.jl && jj workspace add --name tilde-p1 -r tilde-revival-design ../Tilde.jl-p1`,
  then work in `/home/chad/git/Tilde.jl-p1`.
- [ ] **Step 2: Make `test/runtests.jl` select groups.** Add
  `const GROUPS = isempty(ARGS) ? nothing : Set(ARGS)` and
  `enabled(g) = GROUPS === nothing || g in GROUPS`. Wrap the existing
  testsets as group `"core"` (Aqua stays unconditional). At the top, add
  `import Distributions as Dists`, so the existing `Dists.*` tests keep
  working.
- [ ] **Step 3: Rewrite `Project.toml` to the Global Constraints.**
  - Remove: DistributionMeasures, NestedTuples, TupleVectors, SampleChains,
    Requires, IfElse, Tricks, NamedTupleTools, StatsBase, ChainRulesCore.
  - Keep StatsFuns only if a `src` file uses it after removing the
    `@reexport`.
  - Add `[weakdeps] SampleChainsDynamicHMC` with
    `[extensions] TildeSampleChainsDynamicHMCExt = "SampleChainsDynamicHMC"`.
    It stays inactive until that package supports MeasureBase 0.15.
  - Test target: Aqua, Distributions, Documenter, Random, StableRNGs, Test.
- [ ] **Step 4: Add `.vscode/` to `.gitignore`.**
- [ ] **Step 5: Run the tests to see the failures.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test(test_args=["core"])'`.
  Expected: FAIL at load (removed packages, `AbstractTransitionKernel`
  undefined).
- [ ] **Step 6: Port to load.**
  - **Supertype:** `abstract type AbstractModel{A,B,M} end`, dropping
    `<: AbstractTransitionKernel`.
  - **Imports:** drop `Returns` from the `using MeasureBase:` line (use
    `Base.Returns`), and drop `using IfElse` (use `Base.ifelse`).
  - **Inline the helpers** Tilde uses from NestedTuples and TupleVectors into
    `src/utils/nested.jl`. Copy them from NestedTuples 0.3.12 (Chad's MIT
    package) with a comment crediting it. Grep for each symbol (`rmap`,
    `schema`, `lazymerge`, `TypelevelExpr`, `unwrap`, `chainvec`) and copy
    only those still used.
  - **Remove the `rand(mc, N…)` methods** and the `chainvec`/TupleVectors
    imports. Task 5 replaces them.
  - **`iid`:** `src/distributions/iid.jl` becomes
    `iid(dist, n...) = AbstractMeasure(dist)^n`, with no reference to `Dists`.
  - **Extension:** move `src/inference/dynamichmc.jl` into the extension
    module and delete the `__init__`/`@require` block.
  - Fix any further load errors the minimal way. Don't redesign primitives;
    that's Task 5.
- [ ] **Step 7: Run the tests.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test()'`.
  Expected: PASS, including `Aqua.test_all(Tilde; ambiguities = false)`
  (stale-dependency and compat checks).
- [ ] **Step 8: Commit.**
  `jj describe -m "Port to Julia 1.14, MeasureBase 0.15, MeasureTheory 0.20 (cs-dev); drop dead deps" && jj new`

### Task 2: Store model bodies in a per-module cache

**Files:**
- Create: `src/codegen/storage.jl`, `test/storage.jl`, `test/PrecompileProbe/`
  (written by the test into a temp dir; don't commit a package)
- Modify: `src/core/models/model.jl`, `src/core/models/abstractmodel.jl`,
  `src/core/utils.jl` (drop `const TypeLevel`), `src/Tilde.jl`,
  `Project.toml` (add `RuntimeGeneratedFunctions = "0.5"`),
  `test/runtests.jl` (group `"storage"`)

**Why a Tilde-owned cache rather than an RGF holding the body:**
RuntimeGeneratedFunctions' public `get_expression` needs an RGF *instance*,
and `runmodel`'s generator only sees types. Keeping the cache in the user's
module (like `RuntimeGeneratedFunctions.init`) is what makes it survive
precompilation.

**Interfaces:**
- Produces:
  - `Tilde.init_module!(mod::Module)::Nothing`, which is idempotent. It
    defines in `mod`: `const var"#_TILDE_BODIES" = Dict{UInt64,Expr}()` and
    `struct var"#_TILDE_ModTag" end`, and calls
    `RuntimeGeneratedFunctions.init(mod)`.
  - `Tilde.body_id(ex::Expr)::UInt64 = hash(string(Base.remove_linenums!(deepcopy(ex))))`.
    It hashes the string, because a `Symbol`'s hash isn't stable across
    sessions.
  - `Tilde.register_body!(mod::Module, ex::Expr)::UInt64`.
  - `struct Model{A,Tag,Id} <: AbstractModel{A,Tag,Id}`, with fields
    `args::Vector{Symbol}` and `body::Expr`. Here `parentmodule(Tag)` is the
    defining module.
  - `body(::Type{<:AbstractModel{A,Tag,Id}})` looks up
    `getfield(parentmodule(Tag), Symbol("#_TILDE_BODIES"))[Id]`.
  - `getmodule(::Type{<:AbstractModel{A,Tag}}) = parentmodule(Tag)`.
  - `type2model` and `body`/`getmodule` on instances keep their names.
- Consumes: Task 1's test groups.

- [ ] **Step 1: Write the failing tests in `test/storage.jl`.**
  - `@testset "body round-trips through the type"`:
    `m = @model begin p ~ Uniform() end`;
    `@test Tilde.body(typeof(m)) == m.body`;
    `@test Tilde.getmodule(typeof(m)) === @__MODULE__`.
  - `@testset "distinct bodies, distinct types"`: two models that differ in
    one site, so `@test typeof(m1) !== typeof(m2)`.
  - `@testset "same body text in two modules uses each module's globals"`
    (Review Focus 2):
    - modules `StoreA` and `StoreB`, each defining `scale() = 1.0` or
      `scale() = 100.0` respectively;
    - each with `m = @model begin x ~ Normal(μ = scale()) end`;
    - `@test abs(rand(StoreA.m()).x) < 20`;
    - `@test abs(rand(StoreB.m()).x - 100) < 20`.
  - `@testset "model in a precompiled package samples"` (Review Focus 1):
    - write a temp package `PrecompileProbe` whose `src` defines
      `const m = @model begin p ~ Uniform(); x ~ Bernoulli(p) end`, and
      `Pkg.develop` it into a temp environment together with this Tilde
      (`Pkg.develop(path = <this workspace>)`);
    - run `$(Base.julia_cmd()) --project=<tmpenv> -e 'using PrecompileProbe'`
      once to precompile;
    - then run a second process that prints
      `rand(PrecompileProbe.m()).x isa Bool`;
    - `@test` that the output is `true`.
- [ ] **Step 2: Run them to see them fail.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test(test_args=["storage"])'`.
  Expected: FAIL (`body`/`getmodule` still use `from_type`; the
  module-globals test may pass already through GG).
- [ ] **Step 3: Implement `src/codegen/storage.jl` and switch `Model`.**
  - `@model` calls `init_module!(__module__)` and `register_body!` at
    expansion time, then constructs `Model{A,Tag,Id}`.
  - Defining bindings in `__module__` advances the world age, so use
    `Base.invokelatest` for anything that reads them in the same expansion.
    Wren does the same (`WrenCore/src/model/model.jl:496-512`).
  - Remove every `to_type`/`from_type` use for the body and module.
  - `runmodel` still uses GG's `mk_function` in this task.
- [ ] **Step 4: Run all tests.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test()'`.
  Expected: PASS.
- [ ] **Step 5: Commit.**
  `jj describe -m "Store model bodies in a per-module cache keyed by hash" && jj new`

### Task 3: Closure-free code generation without GG

**Files:**
- Create: `src/codegen/closures.jl`, `test/closures.jl`, `test/llvm_utils.jl`
  (normalization helper copied from `scripts/design-probes/rgf_llvm_diff.jl`)
- Modify: `src/core/models/model.jl` (the `@model` macro runs the lifting),
  `src/core/utils.jl` (`unsolve` qualifies globals),
  `src/primitives/runmodel.jl` (no `mk_function`/`_get_gg_func_body`),
  `src/Tilde.jl` (delete the `MeasureTheory.For(f::GG.Closure, …)` method
  and the GG include), `Project.toml` (drop DataStructures and
  Serialization if GG was their only user)
- Delete: `src/GG/`

**Interfaces:**
- Consumes: `init_module!`, `register_body!` (Task 2).
- Produces:
  - `struct Closure{F,C<:Tuple} <: Function; f::F; captures::C; end` and
    `@inline (c::Closure)(args...) = c.f(c.captures..., args...)`.
  - `Tilde.lift_closures(mod::Module, ex::Expr)::Expr`, run inside `@model`
    on the macro-expanded body before `register_body!`. It replaces each
    lambda with
    `Closure(RuntimeGeneratedFunction(mod, mod, :((caps..., args...) -> body); opaque_closures = false), (caps...,))`.
    "Lambda" here means `->`, an anonymous `function`, a `do` block, or a
    non-recursive named local function, which is rewritten as
    `name = Closure(...)`.
  - **Comprehensions and generators** become
    `collect(Base.Generator(Closure(...), iter))`:
    - several iterators: `Iterators.product`, with the lifted RGF taking a
      destructured tuple;
    - `if` filters: `Iterators.filter` with a second lifted closure.
  - **Captures** are the free variables the lambda's JuliaVariables scope
    reports that aren't global.
  - **Free globals in generated code** become `GlobalRef(getmodule(m), name)`
    (as GG's `closure_conv.jl:77` did).
  - **Errors** (`ArgumentError` at `@model` time):
    - a `~` inside a lambda: "`~` inside a lambda or comprehension is not
      supported yet (P1); write the loop explicitly";
    - a recursive named local function.

- [ ] **Step 1: Write the failing tests in `test/closures.jl`.**
  - `@testset "comprehension and map are zero-overhead"`:
    - a model with
      `c = sum([x^2 + a for x in xs]); s = sum(map(x -> x * a, xs)); y ~ Normal(μ = c + s)`;
    - a twin model using top-level `f1(a, x) = x^2 + a` and
      `f2(a, x) = x * a` in place of the lambdas;
    - for the same posterior and parameters, `@inferred logdensityof(...)` on
      both, and
      `@test normalized_llvm(logdensityof, (typeof(post1), typeof(pars))) == normalized_llvm(logdensityof, (typeof(post2), typeof(pars)))`.
  - `@testset "For with do-block"`: the existing issue-305 model gives a
    `Float64` from `logdensityof(m(), rand(m()))`.
  - `@testset "multi-iterator comprehension"`: a model returning
    `[i * j for i in 1:2, j in 1:3]`, with
    `@test size(predict(m(), NamedTuple())) == (2, 3)`.
  - `@testset "filtered comprehension"`: returning
    `[x for x in -2:2 if x > 0]`, so `@test predict(m(), NamedTuple()) == [1, 2]`.
  - `@testset "nested lambdas"`: returning
    `map(i -> sum(map(j -> i * j, 1:2)), 1:3)`, so
    `@test predict(m(), NamedTuple()) == [3, 6, 9]`.
  - `@testset "submodel from another module with comprehension"` (Review
    Focus 5):
    - a module `InnerMod` whose model is
      `inner = @model n begin z ~ Normal()^n; s = sum([zi^2 for zi in z]); return s end`;
    - an outer test-module model `w ~ InnerMod.inner(3)`;
    - `@test logdensityof(outer(), rand(outer())) isa Float64`.
  - `@testset "~ inside lambda is rejected"`: `@test_throws` on
    `macroexpand(@__MODULE__, :(@model begin y = map(i -> (z ~ Normal()), 1:3) end))`,
    and check that the error text contains "inside a lambda".
- [ ] **Step 2: Run them to see them fail.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test(test_args=["closures"])'`.
  Expected: FAIL (LLVM differs under GG closures, or the reject test
  doesn't throw).
- [ ] **Step 3: Implement `src/codegen/closures.jl` and wire it in.**
  - Wire `lift_closures` into `@model`.
  - `runmodel`'s generator returns the body expression directly, with the
    existing `_args`/`_obs` bindings and `retfun`. No closures remain to
    convert.
  - Qualify globals in `unsolve`.
  - Delete `src/GG`. `grep -rn "GG\.\|GeneralizedGenerated" src` must print
    nothing.
- [ ] **Step 4: Run all tests.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test()'`.
  Expected: PASS.
- [ ] **Step 5: Commit.**
  `jj describe -m "Lift model closures to RGFs, qualify globals, remove vendored GG" && jj new`

### Task 4: Capture check, opt-out, and the argument-closure backstop

**Files:**
- Create: `src/codegen/captures.jl`, `test/captures.jl`
- Modify: `src/core/models/model.jl` (run the check in `@model`, after
  lifting analysis and before registering), `src/primitives/runmodel.jl`
  (backstop in the generator), `src/Tilde.jl` (export
  `@allow_boxed_captures`, `BoxedCaptureError`)

**Interfaces:**
- Consumes: the scope-resolved body and the closure sites from Task 3.
- Produces:
  - `struct BoxedCaptureError <: Exception; vars::Vector{Symbol}; detail::String; end`,
    whose `showerror` names the variables and gives the fix.
  - `Tilde.check_captures(solved::Expr)::Nothing`, which throws
    `BoxedCaptureError`.
  - `macro allow_boxed_captures(ex)`: a marker around one closure expression
    inside a model body.
  - `Tilde.boxed_argument_fields(::Type)::Vector{Symbol}`, a generator-time
    walk of argument types that finds `Core.Box` fields in closures,
    recursively (OhMyThreads `src/implementation.jl:441-500`).
- **The rule** (spec §5.4): a captured binding is rejected if any assignment
  to the *same binding* can execute after the closure is created. Concretely,
  that's an assignment textually later in one of the closure's enclosing
  blocks, or anywhere in a loop body that encloses the creation. Binding
  identity is the JuliaVariables `Expr(:scoped, scope, …)` that binds the
  name (`Var` has no unique id). Assignments from `~` rewriting
  (`x = set(x, Lens!!(…), xj)`) count.
- **The opt-out:** for each captured-and-reassigned variable of a marked
  closure, that variable is rewritten throughout its scope to a
  `Base.RefValue`:
  - its first assignment becomes `v = Ref(init)`;
  - reads become `v[]`;
  - writes become `v[] = …`.

  Opting out a variable that is assigned by `~` is an `ArgumentError`.
- **A nested `@model` literal** whose body's free globals include an outer
  local in scope at that point raises `BoxedCaptureError`, with detail "pass
  it as an argument".

- [ ] **Step 1: Write the failing tests in `test/captures.jl`.**
  - `"reassigned after creation is rejected"`: body
    `s = 0.0; f = () -> s + 1; s = 2.0; y ~ Normal(μ = f())`, so
    `@test_throws BoxedCaptureError` on the macroexpansion (unwrap the
    `LoadError`), and the message contains "s".
  - `"fill then capture is accepted"`: model
    `fm = @model x begin for i in 1:3; x[i] ~ Normal(); end; mu = sum(map(j -> x[j], 1:3)); y ~ Normal(μ = mu) end`,
    so `@test logdensityof(fm(x = zeros(3)) | (y = 0.0,), NamedTuple()) isa Float64`.
    `x` is an argument, so `runmodel` takes it from the arguments.
  - `"reassigned inside an enclosing loop is rejected"`: `s` updated each
    iteration after a closure that captures it, inside a `for`. Expect
    `BoxedCaptureError`.
  - `"let-shadowed is accepted"`: `s = 0.0; let s = 1.0; f = () -> s; end; s = 2.0`
    compiles.
  - `"loop-variable capture is correct"` (Review Focus 4): body
    `acc = 0.0; for i in 1:3; g = t -> t + i; acc += g(0.0); end; return acc`,
    so `@test predict(m(), NamedTuple()) == 6.0`.
  - `"site array reassigned in later iteration gives a helpful error"`
    (Review Focus 4): body
    `for t in 2:3; x[t] ~ Normal(μ = sum(j -> x[j], 1:t-1)); end`, so expect
    `BoxedCaptureError` whose message contains "x" and "allow_boxed_captures".
  - `"opt-out gives Julia's answer"`: body
    `s = 0; inc = @allow_boxed_captures(() -> (s += 1)); inc(); inc(); return s`,
    so `@test predict(m(), NamedTuple()) == 2`. That's the vendored-GG
    regression, which returned 0.
  - `"nested model capturing outer local is rejected"`: body
    `p = 0.5; inner = @model begin x ~ Bernoulli(p) end; z ~ inner()`, so
    expect `BoxedCaptureError` mentioning "argument".
  - `"boxed closure argument is caught"`:
    `make() = (s = 0; inc = () -> (s += 1); inc)`, and model
    `@model f begin x ~ Normal(μ = f()) end`, so
    `@test_throws BoxedCaptureError rand(m(f = make()))`.
- [ ] **Step 2: Run them to see them fail.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test(test_args=["captures"])'`.
  Expected: FAIL.
- [ ] **Step 3: Implement `src/codegen/captures.jl`,** the opt-out rewrite,
  the nested-model check, and the generator backstop (no runtime cost when
  argument types are concrete).
- [ ] **Step 4: Run all tests.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test()'`.
  Expected: PASS.
- [ ] **Step 5: Commit.**
  `jj describe -m "Capture check with opt-out and boxed-argument backstop" && jj new`

### Task 5: Primitives on MeasureBase 0.15 extension points

Exact hook signatures, from MeasureBase 0.15 source:
- `MeasureBase.logdensityof_impl(μ, x)` (`density-core.jl:55`).
  `logdensityof(μ::AbstractMeasure, x::NamedTuple)` calls it
  (`density-batched.jl:349`).
- `MeasureBase.insupportof(μ, x)`, which may return
  `MeasureBase.NoFastInsupport{typeof(μ)}()`.
- `MeasureBase.rand_impl(ctx::GenContext, μ)`.
  `Base.rand(rng, T, μ) = rand(GenContext{T}(rng), μ)` (`rand.jl`).
- `MeasureBase.batched_rand_impl(ctx::GenContext, μ, sz)`.
- `MeasureBase.testvalue(::Type{T}, μ)`, which defaults to `ConstantRNG`
  sampling.

**Files:**
- Modify: `src/primitives/logdensity.jl`, `src/primitives/insupport.jl`,
  `src/primitives/rand.jl`, `src/primitives/basemeasure.jl`,
  `src/primitives/testvalue.jl` (delete it if MeasureBase's generic
  `testvalue` works), `src/Tilde.jl` (exports), `docs/src/api.md`
- Test: `test/primitives.jl` (group `"primitives"`)

**Interfaces:**
- Consumes: `runmodel` and the `tilde(cfg, z_obs, lens, d, ctx)` convention
  (unchanged).
- Produces:
  - `MeasureBase.logdensityof_impl(cm::AbstractConditionalModel, pars::NamedTuple)`,
    replacing the direct `logdensityof` specialization. The
    `unsafe_logdensityof` and `logdensity_def` methods on Tilde types stay.
  - `MeasureBase.insupportof(cm::AbstractConditionalModel, pars::NamedTuple)::Bool`.
    The per-site check treats `NoFastInsupport` as `true`. `insupport` is no
    longer exported.
  - `MeasureBase.rand_impl(ctx::GenContext, mc::ModelClosure)`. `RandConfig`
    holds a `GenContext`, each site draws with `rand(ctx, d)`, and Tilde's own
    `Base.rand` methods for `ModelClosure` are deleted (MeasureBase supplies
    them).
  - **Batches:** `MeasureBase.batched_rand_impl(ctx::GenContext, mc::ModelClosure, sz)`
    returns a NamedTuple of batches. Scalar sites give a `Vector`; an array
    site with variate size `s` gives an array of size `(s..., sz...)`. That
    makes `rand(m()^N)` work.
    - **Fallback** if MeasureBase's power-measure path needs more
      declarations than this: keep `Base.rand(mc::ModelClosure, N::Integer)`
      returning the same NamedTuple of batches, and record why in the
      commit message.
  - `basemeasure(m::AbstractConditionalModel)` stays public. The
    two-argument form becomes internal `Tilde._basemeasure(m, pars)`.

- [ ] **Step 1: Write the failing tests in `test/primitives.jl`.**
  - `"out of support is -Inf"` (Review Focus 3):
    `m = @model begin p ~ Uniform(); x ~ Bernoulli(p) end`, so
    `@test logdensityof(m(), (p = 1.5, x = true)) == -Inf`, and the call
    doesn't throw.
  - `"insupportof"`: `@test insupportof(m(), (p = 0.3, x = true))` and
    `@test !insupportof(m(), (p = 1.5, x = true))`.
  - `"rand with rng and precision"`:
    `r = rand(StableRNG(1), Float32, m())`, so `@test r.p isa Float32`. Also
    `@test rand(StableRNG(1), m()) == rand(StableRNG(1), m())`.
  - `"batches"`: `r = rand(m()^5)`, so `@test r.p isa AbstractVector{Float64}`,
    `length(r.p) == 5` and `r.x isa AbstractVector{Bool}`. For
    `m2 = @model begin z ~ Normal()^3 end`, `rz = rand(m2()^4)` gives
    `@test size(rz.z) == (3, 4)`.
  - `"testvalue"`: `@test testvalue(m()) isa NamedTuple`, and
    `testvalue(m())` is repeatable.
- [ ] **Step 2: Run them to see them fail.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test(test_args=["primitives"])'`.
  Expected: FAIL.
- [ ] **Step 3: Implement the five hooks, delete superseded methods,** and
  update `docs/src/api.md` (`insupportof`, `rand(m()^N)`).
- [ ] **Step 4: Run all tests.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test()'`.
  Expected: PASS.
- [ ] **Step 5: Commit.**
  `jj describe -m "Primitives on MeasureBase 0.15 extension points; rand(m()^N)" && jj new`

### Task 6: ZigZagBoomerang extension and the bouncy demo

**Files:**
- Create: `ext/TildeZigZagBoomerangExt.jl`, `test/zzb_ext.jl` (group `"zzb"`)
- Modify:
  - `Project.toml`: add `[weakdeps] ZigZagBoomerang, ForwardDiff` and
    `[extensions] TildeZigZagBoomerangExt = ["ZigZagBoomerang", "ForwardDiff"]`;
    add both to the test target;
  - `src/Tilde.jl`: declare `function pdmp_functions end`, with its
    docstring;
  - `benchmarks/bouncy.jl`, `benchmarks/Project.toml`.

**Interfaces:**
- Produces `Tilde.pdmp_functions(post::AbstractConditionalModel)`, which
  returns
  `(; transform, dim, ℓ, dneglogp, ∇neglogp!, ∂neglogp)`:
  - `transform`: `as(post)` (TransformVariables);
  - `ℓ(θ)`: the log density on the unconstrained space, with log-Jacobian;
  - `dneglogp(t, x, v)`: returns `(value, derivative)` of the negative log
    density along `x + t*v` at `t`, which is ZigZagBoomerang's
    `NotFactSampler` convention (today's `bouncy.jl`);
  - `∇neglogp!(y, t, x)`: an in-place gradient;
  - `∂neglogp(x, i)`: the i-th partial, allocation-free after the first call.
    It uses a preallocated `Vector{ForwardDiff.Dual}` buffer, not the broken
    StructArrays path from issue #41.

- [ ] **Step 1: Write the failing tests in `test/zzb_ext.jl`**, on the
  logistic-regression model from `benchmarks/bouncy.jl` with a small
  synthetic dataset (`n = 50`, `d = 4`, `StableRNG(1)`):
  - `"gradient"`: `∇neglogp!` matches `-ForwardDiff.gradient(F.ℓ, x)` to
    `rtol = 1e-10`;
  - `"partials"`: `F.∂neglogp(x, i)` equals the gradient entry for every `i`,
    and `@test (F.∂neglogp(x, 2); @allocated F.∂neglogp(x, 2)) == 0`;
  - `"directional"`: `F.dneglogp(0.0, x, v)[2]` matches `dot(grad, v)`.
- [ ] **Step 2: Run them to see them fail.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test(test_args=["zzb"])'`.
  Expected: FAIL (`pdmp_functions` has no method).
- [ ] **Step 3: Implement `ext/TildeZigZagBoomerangExt.jl`.**
- [ ] **Step 4: Run the tests.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test(test_args=["zzb"])'`.
  Expected: PASS.
- [ ] **Step 5: Rewrite `benchmarks/bouncy.jl` as the demo.**
  - Define `function bouncy_demo(; n = 2000, seed = 1)`, which reads
    `lr.data`, builds `post`, calls `pdmp_functions`, runs the
    `BouncyParticle` `NotFactSampler` as today, and returns
    `(; samples, μ̂, elapsed)`. End the file with a call to it.
  - Drop the DynamicHMC comparison; SampleChainsDynamicHMC is parked.
  - Keep the reference `μ̂` vector already in the file.
  - Initialise with Pathfinder if
    `julia +1.14 --project=benchmarks -e 'using Pathfinder'` works.
    Otherwise use an Optim MAP plus a diagonal metric from the ForwardDiff
    Hessian, and note which in the file.
  - Remove `Revise`, `SampleChainsDynamicHMC` and `TupleVectors` from
    `benchmarks/Project.toml`, and add
    `[sources] Tilde = {path = ".."}`.
- [ ] **Step 6: Run the demo as an acceptance check.** Run:
  `cd benchmarks && julia +1.14 --project=. bouncy.jl`.
  Expected:
  - it finishes;
  - `cor(result.μ̂, μ̂_reference) > 0.99`;
  - `maximum(abs, result.μ̂ .- μ̂_reference) < 0.3`.

  Print both at the end of `bouncy_demo`.
- [ ] **Step 7: Commit.**
  `jj describe -m "ZigZagBoomerang extension (pdmp_functions) and bouncy demo" && jj new`

### Task 7: Baseline benchmarks

**Files:**
- Create: `benchmarks/baseline.jl`, `benchmarks/results/p1-baseline.md`
- Modify: `benchmarks/bouncy_ss.jl`

**Interfaces:**
- Consumes: `pdmp_functions` (Task 6).
- Produces:
  - **`benchmarks/baseline.jl`** defines:
    - `lr_logdensity_hand(θ, At, y, σ)`, a hand-written log density for the
      bouncy model (normal prior with scale `σ`, Bernoulli-logit
      likelihood);
    - `function baseline_benchmarks()`, which returns a NamedTuple of
      BenchmarkTools median times;
    - `write_baseline(path)`, which writes them to the results file with the
      Julia version, date and CPU.
  - **`bouncy_ss.jl`** uses a benchmark-local
    `struct Reweighted{M,W} <: AbstractMeasure; base::M; w::W; end` in place
    of `↑(N / K)`, with
    `MeasureBase.logdensityof_impl(μ::Reweighted, x) = μ.w * logdensityof(μ.base, x)`,
    `MeasureBase.insupportof(μ::Reweighted, x) = insupportof(μ.base, x)`,
    and `MeasureBase.rand_impl(ctx::GenContext, μ::Reweighted) = rand_impl(ctx, μ.base)`.
    It doesn't go in Tilde (spec §7.6).

- [ ] **Step 1: Write `baseline_benchmarks()`.** It covers these entries, all
  on `lr.data` with `σ = 100.0`, each as a Tilde vs hand-written pair:
  - `logdensity_tilde` and `logdensity_hand`;
  - `gradient_tilde` and `gradient_hand` (ForwardDiff);
  - `partial_tilde` (`∂neglogp(x, 7)`) and `partial_hand`;
  - `ss_gradient`: one stochastic gradient from `bouncy_ss.jl` at `K = 500`.

  It also records `gap_logdensity = logdensity_tilde / logdensity_hand`.
  That's the whole-model gap: measured, not blocking (spec §7.5).
- [ ] **Step 2: Run it and write the results file.** Run:
  `cd benchmarks && julia +1.14 --project=. -e 'include("baseline.jl"); write_baseline("results/p1-baseline.md")'`.
  Expected: the file exists with all seven numbers and the gap ratio.
- [ ] **Step 3: Run the full test suite once more.** Run:
  `julia +1.14 --project=. -e 'using Pkg; Pkg.test()'`.
  Expected: PASS.
- [ ] **Step 4: Commit and bookmark.**
  `jj describe -m "P1 baseline benchmarks; bouncy_ss without power-weighted measures" && jj new && jj bookmark create p1-port -r @-`.
  Don't push; Chad decides about remotes.
