```@meta
CurrentModule = Tilde
```

# Closure Under Composition

In ordinary programming, we take **closure under composition** for granted:

- A function can take another function as an argument, or return a function as a result.
- Wrapping, currying, or composing functions produces an ordinary function that works everywhere the original did.
- Refactoring monolithic code into small, reusable abstractions does not force you to execute it inefficiently — a good compiler inlines across abstraction boundaries and discovers fast execution plans.

In most probabilistic programming systems, this closure breaks down almost immediately. Submodels require special macros or site-prefix conventions; a conditioned model is an inference-engine configuration rather than a measure; a posterior cannot be plugged back in as a prior; and modularizing a likelihood into five small helper models destroys the compiler's ability to see sufficient statistics.

Tilde + `MeasureTheory.Symbolic` are built around restoring this exact property:

> **The result of manipulating a model is itself a model, or more generally a measure, which can participate in all the same operations as the original.**
>
> Not a specially designated submodel. Not a callback that samples from a model. Not an object locked to a particular inference algorithm. A regular mathematical object.

---

## Programming Concepts $\leftrightarrow$ Probabilistic Analogues

Rather than organizing probabilistic programming around rigid statistical model families, Tilde organizes modeling and inference around familiar software abstractions:

| Ordinary programming | Probabilistic programming analogue | In Tilde + MeasureTheory |
|---|---|---|
| **Functions as arguments** | Models as arguments | [`observe`](@ref)`(prior = m, sensor = s)` ([Models as Building Blocks](tutorials/06-models-as-building-blocks.md)) |
| **Higher-order functions** | Model combinators | [`errors_in_variables`](@ref), [`parameterize`](@ref), [`exchangeable`](@ref) ([Models as Building Blocks](tutorials/06-models-as-building-blocks.md), [Functions & Measures](tutorials/07-random-functions-and-measures.md)) |
| **Function composition** | Stochastic kernel chaining & inversion | [`chain_kernels`](@ref), [`push_kernel`](@ref), [`invert`](@ref) ([Model Transformations](tutorials/08-model-transformations.md)) |
| **Closures** | Models returning random functions | `return x -> α + β * x`, [`marginal`](@ref)`(post, :f)`, [`add_functions`](@ref) ([Functions & Measures](tutorials/07-random-functions-and-measures.md)) |
| **Partial application** | Fixing model arguments / curried pipelines | `m(args...)` $\to$ `ModelClosure <: AbstractMeasure` ([Models as Building Blocks](tutorials/06-models-as-building-blocks.md)) |
| **Decorators** | Noise, contamination, censoring, missingness | [`contaminate`](@ref), [`zero_inflate`](@ref), [`round_to`](@ref), [`censor`](@ref), [`truncated`](@ref), [`missing_at_random`](@ref) ([Models as Building Blocks](tutorials/06-models-as-building-blocks.md)) |
| **`map`** | Independent indexed products | `For(x) do xi ... end` $\leftrightarrow$ `IndexedProduct` ([Programs as Measure Algebra](tutorials/01-programs-as-measures.md), [Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **`foldl`** | Sequential Bayesian updating & MDL codelength | `foldl(`[`bayesian_update`](@ref)`(lik), data; init = prior)` ([Model Transformations](tutorials/08-model-transformations.md), [Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **`scan` / `accumulate`** | Typed posterior trajectories & state-space models | `accumulate(...)`, [`markov_chain`](@ref), `MTS.Scan` ([Model Transformations](tutorials/08-model-transformations.md), [Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **Recursion & trees** | Probabilistic circuits & hierarchical compositions | [`mixture`](@ref), [`independent`](@ref), [`simplify_circuit`](@ref), [`marginal`](@ref) ([Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **Generic programming** | Distribution-independent model templates | Generic `noisy_observations`, `statespace`, `inventory` ([Functions & Measures](tutorials/07-random-functions-and-measures.md)–[Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **Multiple dispatch** | Unified queries & algebraic inference specialization | [`marginal`](@ref), [`predictive`](@ref), [`prior`](@ref), [`normalize`](@ref) across priors/posteriors/circuits; HMM vs Kalman vs numerical `statespace` ([Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **Partial evaluation** | Conditioning & multi-stage sufficient statistics | [`compile_logdensity`](@ref), [`recondition`](@ref), [`explain_logdensity`](@ref) ([Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **Compiler inlining** | Eliminating submodel abstraction overhead | Staging-time `inline_submodels` + symbolic beta-reduction ([Plain Julia Without Compromise](tutorials/05-zero-overhead-julia.md), [Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **Program transformation** | Refactoring, replication (`y_rep`), collapse, intervention | [`predictive`](@ref), [`prior`](@ref), [`collapse`](@ref), [`intervene`](@ref) ([Model Transformations](tutorials/08-model-transformations.md), [Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **Memoization** | Persistent infinite random objects | [`InfiniteIID`](@ref), [`InfiniteGaussianProcess`](@ref), [`project_finite`](@ref) ([Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |
| **Differentiation** | Differentiating probabilistic programs & functions | `ForwardDiff` through [`CompiledLogDensity`](@ref), [`pdmp_functions`](@ref), [`differentiate_functions`](@ref) ([Sticky & Sparse Graphical PDMPs](tutorials/04-sticky-and-sparse-pdmp.md), [Functions & Measures](tutorials/07-random-functions-and-measures.md), [Zero-Cost CAS Abstractions](tutorials/09-zero-cost-cas-composability.md)) |

---

## Why the Three-Package Architecture Matters

Closure under composition works in Tilde because each layer of the stack has a single mathematical job:

1. **[`MeasureBase.jl`](https://github.com/JuliaMath/MeasureBase.jl) defines what measures are.**
   Measures do not have to be normalized, purely continuous, or purely discrete. A single composed sensor pipeline (`Normal |> contaminate |> round_to |> censor |> missing_at_random`) naturally combines quantized grid support, boundary point-mass atoms, outlier contamination, and a distinguished `missing` value — all as one `AbstractMeasure` supporting both `rand` and exact `logdensityof`.
2. **[`MeasureTheory.jl`](https://github.com/JuliaMath/MeasureTheory.jl) reasons about measures as a CAS.**
   `MeasureTheory.Symbolic` represents products, pushforwards, monadic binds, conditionings, disintegrations, superpositions, scans, and monoid reductions as first-class algebraic data. Equality saturation and multi-stage reduction compilation discover closed-form convolutions, Beta–Binomial collapses, Radon–Nikodym cancellations, and centered Welford sufficient statistics without knowing anything about `@model` macro syntax.
3. **`Tilde.jl` makes measures expressible as Julia programs.**
   Tilde keeps lexical scope, program structure, and trace addressing intact — distinguishing `shared` vs `fresh` scope ($\int \mu^{\otimes n}\,\Pi(d\mu) \ne (\int \mu\,\Pi(d\mu))^{\otimes n}$) and observational conditioning ($Y \mid X = x$) vs causal intervention ($Y \mid \operatorname{do}(X = x)$) — while lowering transparent program fragments into `MeasureTheory.Symbolic` so modular abstractions compile to zero-allocation machine code.

---

## Four Escalating Levels of Abstraction

The composability tutorials build progressively through four levels:

1. **[Models as Ordinary Building Blocks](tutorials/06-models-as-building-blocks.md)** — Pass distributions, mixtures, models, and `observe` itself into higher-order models; build curried distribution decorator pipelines with exact mixed densities; separate measurement error from regression via `errors_in_variables`; and unify fixed, Bayesian, hierarchical, and `Dirac`-collapsed models with `parameterize`.
2. **[Models Returning Functions and Measures](tutorials/07-random-functions-and-measures.md)** — Sample random functions (`random_line`, `random_quadratic`, `random_fourier_series`), condition on observations to obtain a posterior measure *over functions*, compose random functions algebraically (`add_functions` vs `multiply_functions`), sample probability distributions as values (`random_coin`), and see how lexical scope separates `BetaBinomial` sharing from `Binomial` resampling.
3. **[Model Transformations as Ordinary Functions](tutorials/08-model-transformations.md)** — Refactor models with `prior` and `predictive`, run type-stable sequential Bayesian inference with `Base.foldl` and `Base.accumulate`, feed [`predictive`](@ref) forecasts into downstream decision optimizations, invert chained stochastic channels (`(KL)†_μ = L†_{μK} K†_μ`), contrast `condition` with `intervene`, and close Box's loop with `y_rep` predictive checks and decorators.
4. **[Zero-Cost Statistical Abstractions with the CAS](tutorials/09-zero-cost-cas-composability.md)** — Compile a deliberately over-engineered 5-model linear regression into a `0`-byte $O(1)$ sufficient-statistic evaluator; specialize one `statespace` model across discrete HMM, linear-Gaussian Kalman, and nonlinear regimes; swap submodels for their analytical marginals (`collapse`); factor probabilistic circuits; equate batch Bayesian language modeling with `foldl` prequential MDL; and query an infinite stochastic environment at index $10^9$ in finite time.
